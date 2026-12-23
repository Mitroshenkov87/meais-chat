import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import images_worker
from _meais_wire import DomainError, GpuUnavailable, InvalidRequest


class Tensor:
    def __init__(self, shape):
        self.shape = shape


class Scalar:
    dtype = "bfloat16"

    def __init__(self, value):
        self.value = value

    def to(self, **_kwargs):
        return self

    def __mul__(self, other):
        return Scalar(self.value * value(other))

    __rmul__ = __mul__

    def __add__(self, other):
        return Scalar(self.value + value(other))

    def __sub__(self, other):
        return Scalar(self.value - value(other))

    def __rsub__(self, other):
        return Scalar(value(other) - self.value)

    def __truediv__(self, other):
        return Scalar(self.value / value(other))


def value(item):
    return item.value if isinstance(item, Scalar) else item


class ImagesWorkerNoisingTests(unittest.TestCase):
    def test_shifted_flow_schedule_uses_non_integer_timestep_without_matching(self):
        class Scheduler:
            config = type("Config", (), {"num_train_timesteps": 1000, "shift": 3.0})()

            def scale_noise(self, *_args, **_kwargs):
                raise AssertionError("scale_noise must not perform timestep matching")

            def index_for_timestep(self, *_args):
                raise AssertionError("index_for_timestep must not be called")

        noisy, target, model_timestep = images_worker._training_noising(
            Scheduler(), Scalar(2), Scalar(4), 250, True
        )
        sigma = 3.0 * 0.251 / (1.0 + 2.0 * 0.251)
        timestep = sigma * 1000
        self.assertNotEqual(timestep, round(timestep))
        self.assertAlmostEqual(noisy.value, (1.0 - sigma) * 2 + sigma * 4)
        self.assertEqual(target.value, -2)
        self.assertAlmostEqual(model_timestep, (1000 - timestep) / 1000)

    def test_flow_and_add_noise_paths_keep_their_prediction_targets(self):
        flow = type("Flow", (), {
            "config": type("Config", (), {"num_train_timesteps": 1000, "shift": 1.0})(),
        })()
        _noisy, target, timestep = images_worker._training_noising(flow, Scalar(2), Scalar(4), 250, False)
        self.assertEqual(target.value, 2)
        self.assertEqual(timestep, 251)
        epsilon = type("Epsilon", (), {"add_noise": lambda self, latent, noise, timestep: latent})()
        _noisy, target, _timestep = images_worker._training_noising(epsilon, Scalar(2), Scalar(4), Scalar(250), False)
        self.assertEqual(target.value, 4)


class ImagesWorkerMissingModelTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_canvas_generation_saves_atomically_and_returns_absolute_paths(self):
        from PIL import Image

        relative_dir = self.root / "relative-out"
        fake = (Image.new("RGB", (16, 16), (10, 20, 30)), 16, 16, {"engine": "fake"})
        with mock.patch.object(images_worker, "_canvas_model_generate", return_value=fake):
            output, artifacts = images_worker.canvas_generate("request", {
                "id": "job-1",
                "model_id": "fake-model",
                "output_directory": str(relative_dir),
                "output_format": "png",
            }, {})
        expected = (relative_dir / "job-1.png").resolve()
        self.assertEqual(Path(output["output_path"]), expected)
        self.assertEqual([Path(path) for path in artifacts], [expected])
        self.assertTrue(expected.is_absolute())
        self.assertTrue(expected.is_file())
        self.assertFalse(Path(str(expected) + ".part").exists())
        with Image.open(expected) as reopened:
            self.assertEqual(reopened.format, "PNG")
            self.assertEqual(reopened.size, (16, 16))

    def test_missing_canvas_cuda_fails_without_a_baseline_file(self):
        output = self.root / "canvas.png"
        with mock.patch.object(images_worker, "_canvas_model_generate", return_value=None), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_cuda", return_value=False), \
                mock.patch.object(images_worker, "has_torch", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]):
            with self.assertRaisesRegex(DomainError, "missing-canvas.*CUDA.*no output was written"):
                images_worker.canvas_generate("request", {
                    "model_id": "missing-canvas",
                    "output_path": str(output),
                }, {})
        self.assertFalse(output.exists())

    def test_missing_caption_runtime_fails_instead_of_returning_a_baseline_caption(self):
        with mock.patch.object(images_worker, "_caption_model", return_value=None):
            with self.assertRaisesRegex(DomainError, "missing-captioner.*torch, transformers, and model files"):
                images_worker.caption_generate("request", {
                    "image_path": str(self.root / "image.png"),
                    "model_id": "missing-captioner",
                })

    def test_missing_age_model_fails_instead_of_estimating_from_a_hash(self):
        with mock.patch.object(images_worker, "_age_model", return_value=None):
            with self.assertRaisesRegex(DomainError, "missing-age-estimator.*ONNX model file and onnxruntime"):
                images_worker.age_estimate({
                    "image_path": str(self.root / "image.png"),
                    "model_id": "missing-age-estimator",
                })


class ImagesWorkerTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "source.safetensors"
        self.output = self.root / "output.safetensors"
        self.write_source(self.source, rank=16, base_model_id="z-image")

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write_source(path, rank, base_model_id):
        header = {
            "transformer.blocks.0.attn.lora_A.weight": {
                "dtype": "F32",
                "shape": [rank, 4],
                "data_offsets": [0, 0],
            },
            "transformer.blocks.0.attn.lora_B.weight": {
                "dtype": "F32",
                "shape": [4, rank],
                "data_offsets": [0, 0],
            },
            "__metadata__": {
                "meais.lora.base": base_model_id,
                "meais.lora.rank": str(rank),
            },
        }
        encoded = json.dumps(header).encode("utf-8")
        path.write_bytes(len(encoded).to_bytes(8, "little") + encoded)

    def config(self, mode="continue"):
        return {
            "mode": mode,
            "source_lora": str(self.source),
            "dataset_root": "",
            "output_directory": str(self.root),
            "output_path": str(self.output),
            "base_model": {"kind": "custom", "model_id": "z-image"},
            "rank": 16,
            "steps": 100,
            "training_seed": 7,
        }

    def test_uncensored_request_requires_a_dataset(self):
        with self.assertRaisesRegex(InvalidRequest, "requires a dataset"):
            images_worker.train_lora("request", self.config("make_uncensored"))
        self.assertFalse(self.output.exists())

    def test_sexual_training_requires_twenty_dataset_images(self):
        paths = []
        for index in range(20):
            path = self.root / f"dataset-{index}.png"
            path.write_bytes(b"dataset image")
            paths.append(path)

        for mode in ("new", "make_uncensored"):
            config = self.config(mode)
            config["adult_context"] = "sexual" if mode == "new" else "general"
            config["model_age"] = 18
            with self.subTest(mode=mode, count=19):
                data = {
                    "config": config,
                    "dataset": {"entries": [{"path": str(path)} for path in paths[:19]]},
                }
                with self.assertRaisesRegex(InvalidRequest, "at least 20 dataset images"):
                    images_worker.train_lora("request", data)

            with self.subTest(mode=mode, count=20):
                data = {
                    "config": config,
                    "dataset": {"entries": [{"path": str(path)} for path in paths]},
                }
                with mock.patch.object(images_worker, "_train_diffusion", return_value=1.0):
                    output, _ = images_worker.train_lora("request", data)
                self.assertEqual(output["final_loss"], 1.0)

    def test_sexual_continuation_without_dataset_is_accepted(self):
        config = self.config("continue")
        config["adult_context"] = "sexual"
        config["model_age"] = 18
        with mock.patch.object(images_worker, "_train_diffusion", return_value=1.0):
            output, _ = images_worker.train_lora("request", config)
        self.assertEqual(output["final_loss"], 1.0)

    def test_sexual_training_rejects_missing_or_invalid_model_age(self):
        paths = []
        for index in range(20):
            path = self.root / f"age-gate-{index}.png"
            path.write_bytes(b"dataset image")
            paths.append(path)

        missing = object()
        for mode in ("new", "make_uncensored"):
            for model_age in (missing, None, 17, "18", 18.0, True, False):
                config = self.config(mode)
                config["adult_context"] = "sexual" if mode == "new" else "general"
                if model_age is not missing:
                    config["model_age"] = model_age
                data = {
                    "config": config,
                    "dataset": {"entries": [{"path": str(path)} for path in paths]},
                }
                with self.subTest(mode=mode, model_age=model_age):
                    with self.assertRaisesRegex(InvalidRequest, "NSFW LoRA requires Model age 18 or more"):
                        images_worker.train_lora("request", data)

    def test_general_training_allows_empty_and_under_eighteen_model_age(self):
        for model_age in (None, 17):
            config = self.config("new")
            config["model_age"] = model_age
            with self.subTest(model_age=model_age):
                with mock.patch.object(images_worker, "_train_diffusion", return_value=1.0):
                    output, _ = images_worker.train_lora("request", config)
                self.assertEqual(output["final_loss"], 1.0)

    def test_source_rank_and_base_family_are_enforced(self):
        config = self.config()
        config["rank"] = 32
        with self.assertRaisesRegex(InvalidRequest, "rank 16"):
            images_worker.train_lora("request", config)

        config = self.config()
        config["base_model"]["model_id"] = "other-diffusion"
        with self.assertRaisesRegex(InvalidRequest, "base model family"):
            images_worker.train_lora("request", config)

    def test_output_cannot_overwrite_source(self):
        config = self.config()
        config["output_path"] = str(self.source)
        with self.assertRaisesRegex(InvalidRequest, "must differ"):
            images_worker.train_lora("request", config)

    def test_adapter_state_requires_exact_names_and_shapes(self):
        expected = {
            "block.lora_A.weight": Tensor((16, 4)),
            "block.lora_B.weight": Tensor((4, 16)),
        }
        images_worker._validate_adapter_state(
            {name: Tensor(tensor.shape) for name, tensor in expected.items()}, expected
        )
        with self.assertRaisesRegex(images_worker.DomainError, "shape mismatches"):
            images_worker._validate_adapter_state(
                {
                    "block.lora_A.weight": Tensor((8, 4)),
                    "block.lora_B.weight": Tensor((4, 8)),
                },
                expected,
            )
        with self.assertRaisesRegex(images_worker.DomainError, "unexpected tensors"):
            images_worker._validate_adapter_state({"other.weight": Tensor((1,))}, expected)

    def test_other_continuation_modes_do_not_require_a_dataset(self):
        with mock.patch.object(images_worker, "force_cpu", return_value=True):
            for mode in ("continue", "correct", "make_censored"):
                with self.subTest(mode=mode):
                    with self.assertRaisesRegex(GpuUnavailable, "no output was written"):
                        images_worker.train_lora("request", self.config(mode))
        self.assertFalse(self.output.exists())

    def test_correction_and_censored_requests_allow_empty_captions(self):
        (self.root / "image.png").write_bytes(b"dataset image")
        with mock.patch.object(images_worker, "force_cpu", return_value=True):
            for mode in ("correct", "make_censored"):
                with self.subTest(mode=mode):
                    config = self.config(mode)
                    config["dataset_root"] = str(self.root)
                    with self.assertRaisesRegex(GpuUnavailable, "no output was written"):
                        images_worker.train_lora("request", config)
        self.assertFalse(self.output.exists())

    def test_new_training_fails_when_gpu_training_is_unavailable(self):
        with mock.patch.object(images_worker, "force_cpu", return_value=True):
            with self.assertRaisesRegex(GpuUnavailable, "z-image.*no output was written"):
                images_worker.train_lora("request", self.config("new"))
        self.assertFalse(self.output.exists())

    def test_continuation_fails_when_gpu_training_is_unavailable(self):
        (self.root / "image.png").write_bytes(b"dataset image")
        config = self.config()
        config["dataset_root"] = str(self.root)
        with mock.patch.object(images_worker, "force_cpu", return_value=True):
            with self.assertRaisesRegex(GpuUnavailable, "no output was written"):
                images_worker.train_lora("request", config)
        self.assertFalse(self.output.exists())


class ImagePipelineCacheTests(unittest.TestCase):
    def tearDown(self):
        images_worker.unload_pipelines()

    def test_cache_reuses_same_key_and_evicts_on_model_switch(self):
        first = object()
        second = object()
        with mock.patch.object(images_worker, "_load_diffusion_pipeline", side_effect=[first, second]) as loader:
            self.assertIs(images_worker._cached_diffusion_pipeline("m1", "text_to_image", {}), first)
            self.assertIs(images_worker._cached_diffusion_pipeline("m1", "text_to_image", {}), first)
            self.assertEqual(loader.call_count, 1)

            self.assertIs(images_worker._cached_diffusion_pipeline("m2", "text_to_image", {}), second)
            self.assertEqual(loader.call_count, 2)
            self.assertNotIn(("m1", "text_to_image", "cpu", "staged"), images_worker._PIPELINE_CACHE)
            self.assertIn(("m2", "text_to_image", "cpu", "staged"), images_worker._PIPELINE_CACHE)

    def test_unload_pipelines_clears_cache_and_empties_cuda_cache(self):
        fake_torch = mock.Mock()
        fake_torch.cuda.is_available.return_value = True
        images_worker._PIPELINE_CACHE[("m", "op", "bf16", "staged")] = object()
        with mock.patch.object(images_worker, "has_torch", return_value=True), \
            mock.patch.object(images_worker, "has_cuda", return_value=True), \
            mock.patch.dict("sys.modules", {"torch": fake_torch}):
            images_worker.unload_pipelines()
        self.assertEqual(images_worker._PIPELINE_CACHE, {})
        fake_torch.cuda.empty_cache.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
