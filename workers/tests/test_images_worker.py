import inspect
import json
import os
import sys
import tempfile
import types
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

    def test_canvas_generation_defaults_to_webp_output(self):
        from PIL import Image

        fake = (Image.new("RGB", (16, 16), (10, 20, 30)), 16, 16, {"engine": "fake"})
        with mock.patch.object(images_worker, "_canvas_model_generate", return_value=fake):
            output, artifacts = images_worker.canvas_generate("request", {
                "id": "job-webp",
                "model_id": "fake-model",
                "output_directory": str(self.root),
            }, {})
        expected = (self.root / "job-webp.webp").resolve()
        self.assertEqual(Path(output["output_path"]), expected)
        self.assertEqual([Path(path) for path in artifacts], [expected])
        self.assertTrue(expected.is_file())
        with Image.open(expected) as reopened:
            self.assertEqual(reopened.format, "WEBP")
            self.assertEqual(reopened.size, (16, 16))

        output_path = images_worker._output_path({}, {}, "baseline-job", False)
        self.assertEqual(output_path.suffix, ".webp")

    def test_canvas_generation_saves_explicit_avif_when_supported(self):
        from PIL import Image, features

        if not features.check("avif"):
            self.skipTest("Pillow build has no AVIF encoder")
        fake = (Image.new("RGB", (16, 16), (10, 20, 30)), 16, 16, {"engine": "fake"})
        with mock.patch.object(images_worker, "_canvas_model_generate", return_value=fake):
            output, _ = images_worker.canvas_generate("request", {
                "id": "job-avif",
                "model_id": "fake-model",
                "output_directory": str(self.root),
                "output_format": "avif",
            }, {})
        expected = self.root / "job-avif.avif"
        self.assertEqual(Path(output["output_path"]), expected.resolve())
        with Image.open(expected) as reopened:
            self.assertEqual(reopened.format, "AVIF")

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

    def test_dataset_images_scans_avif_alongside_other_supported_formats(self):
        nested = self.root / "nested"
        nested.mkdir()
        names = [
            "a.avif",
            "b.AVIF",
            "c.png",
            "d.jpg",
            "e.jpeg",
            "f.webp",
            "nested/g.avif",
        ]
        for name in names:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"image bytes")
        (self.root / "notes.txt").write_text("caption", encoding="utf-8")
        (self.root / "weights.safetensors").write_bytes(b"weights")

        found = images_worker._dataset_images({"dataset_root": str(self.root)}, {})
        self.assertEqual(len(found), len(names))
        self.assertEqual({Path(path).name for path in found}, {Path(name).name for name in names})

        from_data = images_worker._dataset_images({}, {"dataset_root": str(self.root)})
        self.assertEqual(from_data, found)
        self.assertEqual(
            images_worker._dataset_images(
                {"dataset_root": str(self.root)},
                {"dataset": {"entries": [{"path": str(self.root / "a.avif")}]}},
            ),
            [str(self.root / "a.avif")],
        )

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
            self.assertNotIn(("m1", "bf16", "staged"), images_worker._PIPELINE_CACHE)
            self.assertIn(("m2", "bf16", "staged"), images_worker._PIPELINE_CACHE)

    def test_cache_key_tracks_precision_and_offload_switches(self):
        pipes = [object() for _ in range(4)]
        with mock.patch.object(images_worker, "_load_diffusion_pipeline", side_effect=pipes) as loader:
            first = images_worker._cached_diffusion_pipeline("m1", "text_to_image", {})
            same = images_worker._cached_diffusion_pipeline("m1", "text_to_image", {"precision": "bfloat16"})
            self.assertIs(first, same)
            self.assertEqual(loader.call_count, 1)

            fp8_pipe = images_worker._cached_diffusion_pipeline("m1", "text_to_image", {"precision": "fp8"})
            self.assertIs(fp8_pipe, pipes[1])
            self.assertIn(("m1", "fp8", "staged"), images_worker._PIPELINE_CACHE)
            self.assertNotIn(("m1", "bf16", "staged"), images_worker._PIPELINE_CACHE)

            seq_pipe = images_worker._cached_diffusion_pipeline("m1", "text_to_image", {"precision": "fp8", "offload": "sequential"})
            self.assertIs(seq_pipe, pipes[2])
            self.assertIn(("m1", "fp8", "sequential"), images_worker._PIPELINE_CACHE)

            model_offload = images_worker._cached_diffusion_pipeline("m1", "text_to_image", {"precision": "bf16", "offload": "model"})
            self.assertIs(model_offload, pipes[3])
            self.assertIn(("m1", "bf16", "model"), images_worker._PIPELINE_CACHE)
            self.assertEqual(loader.call_count, 4)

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


class FakeLoadedPipeline:
    def __init__(self, with_methods=True, fail_with=None):
        self.calls = []
        if with_methods:
            self.enable_model_cpu_offload = mock.Mock()
            self.enable_sequential_cpu_offload = mock.Mock()
            self.enable_vae_tiling = mock.Mock()
            self.enable_vae_slicing = mock.Mock()
        self.fail_with = fail_with

    def __call__(self, **_kwargs):
        if self.fail_with is not None:
            raise self.fail_with
        return type("Result", (), {"images": [object()]})()


class ImagesWorkerPrecisionOffloadTests(unittest.TestCase):
    def setUp(self):
        images_worker.unload_pipelines()

    def tearDown(self):
        images_worker.unload_pipelines()

    def _torch(self, with_fp8=True):
        torch = mock.Mock(name="torch")
        torch.bfloat16 = "torch.bfloat16"
        torch.float32 = "torch.float32"
        if with_fp8:
            torch.float8_e4m3fn = "torch.float8_e4m3fn"
        elif hasattr(torch, "float8_e4m3fn"):
            delattr(torch, "float8_e4m3fn")
        return torch

    def _load(self, data=None, parameters=None, torch_obj=None, pipe=None):
        torch_obj = torch_obj or self._torch()
        pipe = pipe if pipe is not None else FakeLoadedPipeline()
        loaded_kwargs = []

        class Loader:
            @classmethod
            def from_pretrained(cls, root, **kwargs):
                loaded_kwargs.append(kwargs)
                return pipe

        diffusers = type("Diffusers", (), {"ZImagePipeline": Loader})()
        with mock.patch.dict(sys.modules, {"torch": torch_obj, "diffusers": diffusers}), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "has_cuda", return_value=True):
            loaded = images_worker._load_diffusion_pipeline("model", "text_to_image", data or {}, parameters or {})
        return loaded, loaded_kwargs[-1], torch_obj

    def test_bf16_and_fp8_dtype_resolution(self):
        torch_obj = self._torch(with_fp8=True)
        for alias in ("bf16", "bfloat16", "torch.bfloat16", None):
            data = {} if alias is None else {"precision": alias}
            self.assertEqual(images_worker.resolve_precision_name(data), "bf16")
            self.assertEqual(images_worker.precision_torch_dtype("bf16", torch_obj), "torch.bfloat16")
        for alias in ("fp8", "float8_e4m3fn", "torch.float8_e4m3fn"):
            self.assertEqual(images_worker.resolve_precision_name({"dtype": alias}), "fp8")
        _loaded, kwargs, _t = self._load({"precision": "fp8"}, torch_obj=torch_obj)
        self.assertEqual(kwargs["torch_dtype"], "torch.float8_e4m3fn")

    def test_fp8_falls_back_to_bf16_compute_when_torch_lacks_float8(self):
        torch_obj = self._torch(with_fp8=False)
        self.assertEqual(images_worker.resolve_precision_name({"precision": "fp8"}), "fp8")
        self.assertEqual(images_worker.precision_torch_dtype("fp8", torch_obj), "torch.bfloat16")
        _loaded, kwargs, _t = self._load({"precision": "float8_e4m3fn"}, torch_obj=torch_obj)
        self.assertEqual(kwargs["torch_dtype"], "torch.bfloat16")

    def test_fp32_fp16_and_unknown_dtypes_never_load_fp32(self):
        for requested in ("fp32", "float32", "torch.float32", "fp16", "float16", "float", "unknown"):
            for cuda_available in (True, False):
                torch_obj = self._torch()
                with self.subTest(requested=requested, cuda=cuda_available):
                    with mock.patch.object(images_worker, "has_cuda", return_value=cuda_available):
                        self.assertEqual(images_worker.resolve_precision_name({"precision": requested}), "bf16")
                    _loaded, kwargs, _t = self._load({"precision": requested}, torch_obj=torch_obj)
                    self.assertEqual(kwargs["torch_dtype"], "torch.bfloat16")
                    self.assertNotEqual(kwargs["torch_dtype"], torch_obj.float32)

    def test_offload_and_vae_options_applied_to_pipeline(self):
        pipe, _kwargs, _t = self._load({"offload": "model"})
        pipe.enable_model_cpu_offload.assert_called_once_with()
        pipe.enable_sequential_cpu_offload.assert_not_called()
        pipe.enable_vae_tiling.assert_called_once_with()
        pipe.enable_vae_slicing.assert_called_once_with()

        pipe, _kwargs, _t = self._load({"offload": "cpu_offload"})
        pipe.enable_model_cpu_offload.assert_called_once_with()

        pipe, _kwargs, _t = self._load({}, {"cpu_offload": True})
        pipe.enable_model_cpu_offload.assert_called_once_with()

        pipe, _kwargs, _t = self._load({"offload": "sequential_cpu_offload"})
        pipe.enable_sequential_cpu_offload.assert_called_once_with()
        pipe.enable_model_cpu_offload.assert_not_called()

        pipe, _kwargs, _t = self._load({"offload": "none"})
        pipe.enable_model_cpu_offload.assert_not_called()
        pipe.enable_sequential_cpu_offload.assert_not_called()
        pipe.enable_vae_tiling.assert_called_once_with()
        pipe.enable_vae_slicing.assert_called_once_with()

        pipe, _kwargs, _t = self._load({"offload": "model", "vae_tiling": False, "vae_slicing": False})
        pipe.enable_vae_tiling.assert_not_called()
        pipe.enable_vae_slicing.assert_not_called()

        bare_pipe = FakeLoadedPipeline(with_methods=False)
        loaded, _kwargs, _t = self._load({"offload": "sequential"}, pipe=bare_pipe)
        self.assertIs(loaded, bare_pipe)

    def test_offload_parameters_dict_honored_and_canvas_skips_staging_when_model_offload(self):
        pipe = FakeLoadedPipeline()
        self._load({}, {"offload": "sequential"}, pipe=pipe)
        pipe.enable_sequential_cpu_offload.assert_called_once_with()

        canvas_pipe = FakeLoadedPipeline()
        torch_mock = mock.Mock()
        generator = mock.Mock()
        generator.manual_seed.return_value = generator
        torch_mock.Generator.return_value = generator
        with mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_torch", return_value=True), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("m.safetensors")]), \
                mock.patch.object(images_worker, "_cached_diffusion_pipeline", return_value=canvas_pipe), \
                mock.patch.object(images_worker, "staged_pipeline", side_effect=AssertionError("staging must be skipped for model offload")), \
                mock.patch.object(images_worker, "emit_progress"), \
                mock.patch.dict(sys.modules, {"torch": torch_mock}):
            result = images_worker._canvas_model_generate("req", {"prompt": "hi", "offload": "model"}, {}, "model")
        self.assertIsNotNone(result)
        self.assertEqual(result[3]["offload"], "model")
        self.assertEqual(result[3]["precision"], "bf16")


class ImagesWorkerMemoryControlUnitTests(unittest.TestCase):
    def tearDown(self):
        images_worker.unload_pipelines()

    def test_gradient_checkpointing_unit_helper(self):
        denoiser = type("Denoiser", (), {"enable_gradient_checkpointing": mock.Mock()})()
        te = type("TextEncoder", (), {"enable_gradient_checkpointing": mock.Mock()})()
        network = type("PeftWrapper", (), {})()
        pipe = type("Pipe", (), {"text_encoder": te, "text_encoder_2": None})()
        names = images_worker._apply_training_gradient_checkpointing(pipe, network, denoiser, True)
        self.assertEqual(names, ["denoiser", "text_encoder"])
        denoiser.enable_gradient_checkpointing.assert_called_once_with()
        te.enable_gradient_checkpointing.assert_called_once_with()

        wrapper = type("Wrapper", (), {"enable_gradient_checkpointing": mock.Mock()})()
        bare_denoiser = object()
        pipe2 = type("Pipe", (), {})()
        self.assertEqual(
            images_worker._apply_training_gradient_checkpointing(pipe2, wrapper, bare_denoiser, True),
            ["denoiser_wrapper"],
        )
        wrapper.enable_gradient_checkpointing.assert_called_once_with()
        self.assertEqual(images_worker._apply_training_gradient_checkpointing(pipe, network, denoiser, False), [])

    def test_optimizer_selection_and_fallback_unit(self):
        torch = mock.Mock()
        torch_optim = mock.Mock(return_value="torch-adamw")
        torch.optim.AdamW = torch_optim
        params = [object()]
        with mock.patch.object(images_worker, "emit_progress") as progress:
            with mock.patch.dict(sys.modules, {"bitsandbytes": None, "bitsandbytes.optim": None}):
                optimizer, label = images_worker._create_training_optimizer({"optimizer": "adamw8bit"}, params, torch, "req")
        self.assertEqual(optimizer, "torch-adamw")
        self.assertEqual(label, "adamw")
        torch_optim.assert_called_once_with(params, lr=1.5e-4)
        self.assertTrue(any("bitsandbytes" in call.args[3] for call in progress.call_args_list if len(call.args) > 3))

        bnb_optim = type("Module", (), {"AdamW8bit": mock.Mock(return_value="bnb-8bit")})
        bnb_pkg = type("Pkg", (), {"optim": bnb_optim})
        with mock.patch.dict(sys.modules, {"bitsandbytes": bnb_pkg, "bitsandbytes.optim": bnb_optim}):
            optimizer, label = images_worker._create_training_optimizer({"optimizer": "adamw8bit", "learning_rate": 2e-4}, params, torch, "req")
        self.assertEqual(optimizer, "bnb-8bit")
        self.assertEqual(label, "adamw8bit")
        bnb_optim.AdamW8bit.assert_called_once_with(params, lr=2e-4)

        torch_optim.reset_mock()
        with mock.patch.dict(sys.modules, {"bitsandbytes": bnb_pkg, "bitsandbytes.optim": bnb_optim}):
            optimizer, label = images_worker._create_training_optimizer({"optimizer": "adamw"}, params, torch, "req")
        self.assertEqual((optimizer, label), ("torch-adamw", "adamw"))
        bnb_optim.AdamW8bit.assert_called_once()

    def test_latent_ram_cache_evicts_oldest_entries(self):
        cache = images_worker.LatentRamCache(budget_bytes=1000)
        a, b, c = (object() for _ in range(3))
        cache.add(a, 400)
        cache.add(b, 400)
        cache.add(c, 400)
        self.assertEqual(len(cache), 2)
        self.assertIs(cache[0], b)
        self.assertIs(cache[1], c)
        self.assertEqual(cache.total_bytes, 800)
        self.assertEqual(cache.evictions, 1)

        oversized = object()
        cache.add(oversized, 1500)
        self.assertEqual(len(cache), 1)
        self.assertIs(cache[0], oversized)
        self.assertEqual(cache.evictions, 3)

        zero_budget = images_worker.LatentRamCache(budget_bytes=0)
        zero_budget.add(a, 10)
        zero_budget.add(b, 10)
        self.assertEqual(len(zero_budget), 1)
        self.assertIs(zero_budget[0], b)

    def test_is_cuda_oom_detection(self):
        class FakeCudaOom(RuntimeError):
            pass

        fake_torch = type("Torch", (), {"cuda": type("Cuda", (), {"OutOfMemoryError": FakeCudaOom})})()
        self.assertTrue(images_worker._is_cuda_oom(FakeCudaOom("CUDA error"), fake_torch))
        self.assertTrue(images_worker._is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"), fake_torch))
        self.assertFalse(images_worker._is_cuda_oom(RuntimeError("unsupported dtype"), fake_torch))
        self.assertFalse(images_worker._is_cuda_oom(ValueError("out of memory string on wrong type"), fake_torch))

    def test_canvas_cuda_oom_becomes_retryable_worker_failure_and_empties_cache(self):
        fake_torch = mock.Mock()
        fake_torch.cuda.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
        fake_torch.Generator.return_value.manual_seed.return_value = object()
        pipe = FakeLoadedPipeline(fail_with=RuntimeError("CUDA out of memory: tried to allocate 4 GiB"))
        images_worker._PIPELINE_CACHE[("cached", "text_to_image", "bf16", "staged")] = object()

        with mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_torch", return_value=True), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("m.safetensors")]), \
                mock.patch.object(images_worker, "_cached_diffusion_pipeline", return_value=pipe), \
                mock.patch.object(images_worker, "_apply_loras", return_value=[]), \
                mock.patch.object(images_worker, "emit_progress"), \
                mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaises(images_worker.WorkerFailure) as raised:
                images_worker._canvas_model_generate("req", {"prompt": "hi", "offload": "model"}, {}, "model")
        self.assertEqual(raised.exception.code, "cuda_oom")
        self.assertTrue(raised.exception.retryable)
        self.assertEqual(images_worker._PIPELINE_CACHE, {})
        self.assertGreater(fake_torch.cuda.empty_cache.call_count, 0)


class LoraTrainingProgressAndMetadataTests(unittest.TestCase):
    def test_clamp_fraction_bounds_and_usage(self):
        self.assertGreater(0.2 + 0.8 * 6 / 6, 1.0)
        for steps in range(1, 65):
            self.assertEqual(images_worker._clamp_fraction(0.2 + 0.8 * steps / steps), 1.0)
        self.assertEqual(images_worker._clamp_fraction(-0.5), 0.0)
        self.assertEqual(images_worker._clamp_fraction(0.5), 0.5)
        source = inspect.getsource(images_worker._train_diffusion)
        self.assertIn("_clamp_fraction(0.2 + 0.8 * (step + 1) / steps)", source)
        self.assertIn("_clamp_fraction(0.2 * (index + 1) / len(paths))", source)

    def test_lora_identity_metadata(self):
        self.assertEqual(
            images_worker._lora_identity_metadata(
                {"lora_name": " Anna ", "lora_description": " Soft light "}, {}
            ),
            {
                "meais.lora.name": "Anna",
                "meais.lora.description": "Soft light",
                "meais.lora.notes": "Soft light",
            },
        )
        self.assertEqual(images_worker._lora_identity_metadata({}, {}), {})
        self.assertEqual(
            images_worker._lora_identity_metadata(
                {"lora_name": "   ", "lora_description": "\t\n "}, {}
            ),
            {},
        )
        self.assertEqual(
            images_worker._lora_identity_metadata(
                {"lora_name": "Anna", "lora_notes": " Notes "}, {}
            ),
            {
                "meais.lora.name": "Anna",
                "meais.lora.description": "Notes",
                "meais.lora.notes": "Notes",
            },
        )
        self.assertEqual(
            images_worker._lora_identity_metadata(
                {}, {"lora_name": " Bob ", "lora_description": " Warm tones "}
            ),
            {
                "meais.lora.name": "Bob",
                "meais.lora.description": "Warm tones",
                "meais.lora.notes": "Warm tones",
            },
        )
        self.assertEqual(
            images_worker._lora_identity_metadata(
                {}, {"lora_name": 123, "lora_notes": " data notes "}
            ),
            {
                "meais.lora.description": "data notes",
                "meais.lora.notes": "data notes",
            },
        )


class LoraTrainAndLoadCompatibilityTests(unittest.TestCase):
    def test_train_saves_transformer_keys_and_loads_via_generated_mdl_descriptor(self):
        class FakeTensor:
            dtype = "bfloat16"
            nbytes = 16
            shape = (1,)

            def permute(self, *_args):
                return self

            def unsqueeze(self, _dim):
                return self

            def detach(self):
                return self

            def cpu(self):
                return self

            def to(self, *_args, **_kwargs):
                return self

            def float(self):
                return self

            def __mul__(self, _other):
                return self

        def tensor():
            return FakeTensor()

        class FakeParam:
            dtype = "float32"
            requires_grad = True

            def __init__(self, requires_grad=True):
                self.requires_grad = requires_grad
                self.data = tensor()

            def requires_grad_(self, value):
                self.requires_grad = value
                return self

        class FakeNetwork:
            def __init__(self):
                self.params = [FakeParam(True), FakeParam(False)]

            def parameters(self):
                return list(self.params)

            def train(self):
                return self

            def __call__(self, *_args, **_kwargs):
                return (tensor(),)

        class Loss:
            def __truediv__(self, _other):
                return self

            def backward(self):
                return None

            def detach(self):
                return self

            def __float__(self):
                return 0.5

        class FakeTorch(types.ModuleType):
            bfloat16 = "bfloat16"
            float32 = "float32"

            def __init__(self):
                super().__init__("torch")
                self.cuda = types.SimpleNamespace(empty_cache=lambda: None)
                self.Generator = lambda **_kw: types.SimpleNamespace(manual_seed=lambda _s: object())
                self.from_numpy = lambda _arr: tensor()
                self.randn = lambda *_a, **_kw: tensor()
                self.randint = lambda *_a, **_kw: tensor()
                self.no_grad = lambda: _NullContext()

        class _NullContext:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

        class FakeParking:
            def __init__(self, *_a, **_kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def staging_info(self):
                return {"mode": "none", "memory": "pageable"}

            def stage(self, *_a):
                pass

            def offload(self, *_a):
                pass

            def prefetch(self, *_a):
                pass

            def pin_tensor(self, value, _name):
                return value

        network = FakeNetwork()
        vae = types.SimpleNamespace(
            config=types.SimpleNamespace(scaling_factor=1.0),
            parameters=lambda: [],
            eval=lambda: None,
            encode=lambda _pixels: types.SimpleNamespace(latent_dist=types.SimpleNamespace(sample=lambda: tensor())),
        )
        pipe = types.SimpleNamespace(
            transformer=network,
            unet=None,
            vae=vae,
            text_encoder=None,
            text_encoder_2=None,
            encode_prompt=lambda **_kwargs: (tensor(),),
            scheduler=types.SimpleNamespace(
                config=types.SimpleNamespace(num_train_timesteps=1000),
                add_noise=lambda latent, noise, timestep: (latent, noise, timestep),
            ),
        )

        saved = {}
        peft_state = {
            "base_model.model.blocks.0.attn.to_q.lora_A.weight": tensor(),
            "base_model.model.blocks.0.attn.to_q.lora_B.weight": tensor(),
        }

        def fake_save_file(state, path, metadata=None):
            saved["state"] = state
            saved["metadata"] = metadata
            Path(path).write_bytes(b"lora-bytes")

        loader = mock.Mock(side_effect=lambda *_a, **_kw: saved["state"])
        class FakeArray:
            def __truediv__(self, _other):
                return self

            def __sub__(self, _other):
                return self

        torch_mod = FakeTorch()
        torch_nn = types.ModuleType("torch.nn")
        torch_nn.__path__ = []
        torch_functional = types.ModuleType("torch.nn.functional")
        torch_functional.mse_loss = lambda *_a, **_kw: Loss()
        torch_nn.functional = torch_functional
        torch_nn.utils = types.SimpleNamespace(clip_grad_norm_=lambda *_a, **_kw: None)
        torch_mod.nn = torch_nn
        modules = {
            "torch": torch_mod,
            "torch.nn": torch_nn,
            "torch.nn.functional": torch_functional,
            "diffusers": types.SimpleNamespace(DiffusionPipeline=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: pipe)),
            "peft": types.SimpleNamespace(
                LoraConfig=lambda **_kw: object(),
                get_peft_model=lambda net, _cfg: net,
                get_peft_model_state_dict=lambda _net: peft_state,
                set_peft_model_state_dict=lambda *_a, **_kw: None,
            ),
            "PIL": types.SimpleNamespace(
                Image=types.SimpleNamespace(open=lambda _p: types.SimpleNamespace(convert=lambda _m: types.SimpleNamespace(width=512, height=512, resize=lambda *_a: object())), Resampling=types.SimpleNamespace(LANCZOS=1)),
                ImageOps=types.SimpleNamespace(fit=lambda image, *_a, **_kw: image),
            ),
            "numpy": types.SimpleNamespace(asarray=lambda *_a, **_kw: FakeArray(), float32="float32"),
            "safetensors": types.ModuleType("safetensors"),
            "safetensors.torch": types.SimpleNamespace(load_file=loader, save_file=fake_save_file),
        }
        load_pipe = types.SimpleNamespace(transformer=object(), load_lora_weights=mock.Mock(), set_adapters=mock.Mock())

        with tempfile.TemporaryDirectory() as tmp:
            lora_dir = Path(tmp) / "anna-lora"
            checkpoint = lora_dir / "weights.safetensors"
            from _meais_models import resolve_model_files as real_resolve

            def resolve_files(mid, suffixes=None):
                return [Path("base.safetensors")] if mid == "base-model" else real_resolve(mid, suffixes)

            with mock.patch.dict(sys.modules, modules), \
                    mock.patch.dict(os.environ, {"MEAIS_MODELS_DIR": str(tmp)}), \
                    mock.patch.object(images_worker, "ModelStaging", FakeParking), \
                    mock.patch.object(images_worker, "force_cpu", return_value=False), \
                    mock.patch.object(images_worker, "has_cuda", return_value=True), \
                    mock.patch.object(images_worker, "has_package", return_value=True), \
                    mock.patch.object(images_worker, "resolve_model_files", side_effect=resolve_files), \
                    mock.patch.object(images_worker, "_dataset_images", return_value=["image.png"]), \
                    mock.patch.object(images_worker, "text_encoder_names", return_value=[]), \
                    mock.patch.object(images_worker, "_create_training_optimizer", return_value=(types.SimpleNamespace(step=lambda: None, zero_grad=lambda **_kw: None), "adamw")), \
                    mock.patch.object(images_worker, "_conditioning_parameter", return_value="encoder_hidden_states"), \
                    mock.patch.object(images_worker, "emit_progress"):
                loss, _info = images_worker._train_diffusion(
                    "req", {"dataset": {}}, {"rank": 4, "gradient_checkpointing": False, "lora_name": "Anna"},
                    "base-model", 1, checkpoint, "new", None,
                )
                self.assertEqual(loss, 0.5)

                self.assertTrue(checkpoint.is_file())
                self.assertEqual(
                    set(saved["state"]),
                    {
                        "transformer.blocks.0.attn.to_q.lora_A.weight",
                        "transformer.blocks.0.attn.to_q.lora_B.weight",
                    },
                )
                descriptor = json.loads((lora_dir / "meais-model.json").read_text(encoding="utf-8"))
                self.assertEqual(descriptor["id"], "anna-lora")
                self.assertEqual(descriptor["name"], "Anna")
                self.assertEqual(descriptor["files"], [{"path": "weights.safetensors"}])

                names = images_worker._apply_loras(load_pipe, [{"model_id": "anna-lora", "strength": 0.8}])

        self.assertEqual(names, ["lora_0"])
        load_pipe.load_lora_weights.assert_called_once_with(saved["state"], adapter_name="lora_0")
        load_pipe.set_adapters.assert_called_once_with(["lora_0"], adapter_weights=[0.8])

    def test_apply_loras_normalizes_legacy_prefix_and_supports_direct_paths(self):
        for attribute, expected_prefix in (("transformer", "transformer."), ("unet", "unet.")):
            with self.subTest(attribute=attribute), tempfile.TemporaryDirectory() as tmp:
                weights_path = Path(tmp) / "legacy.safetensors"
                weights_path.write_bytes(b"weights")
                pipe = types.SimpleNamespace(load_lora_weights=mock.Mock(), set_adapters=mock.Mock())
                setattr(pipe, attribute, object())
                legacy_state = {
                    "base_model.model.attn.to_q.lora_A.weight": "a",
                    "base_model.model.attn.to_q.lora_B.weight": "b",
                }
                loader = mock.Mock(return_value=legacy_state)
                with mock.patch.dict(sys.modules, {"safetensors.torch": types.SimpleNamespace(load_file=loader)}):
                    names = images_worker._apply_loras(pipe, [{"path": str(weights_path), "strength": 0.5}])
                    self.assertEqual(names, ["lora_0"])
                    expected_state = {expected_prefix + "attn.to_q.lora_A.weight": "a", expected_prefix + "attn.to_q.lora_B.weight": "b"}
                    pipe.load_lora_weights.assert_called_once_with(expected_state, adapter_name="lora_0")
                    self.assertNotIn("base_model.model.", str(pipe.load_lora_weights.call_args))

                    pipe.load_lora_weights.reset_mock()
                    pipe.set_adapters.reset_mock()
                    images_worker._apply_loras(pipe, [{"model_id": str(weights_path), "strength": 0.5}])
                    pipe.load_lora_weights.assert_not_called()
                    images_worker._apply_loras(pipe, [{"model_id": str(weights_path), "strength": 0.8}])
                    pipe.load_lora_weights.assert_not_called()
                    pipe.set_adapters.assert_called_once_with(["lora_0"], adapter_weights=[0.8])

    def test_apply_loras_skips_reload_when_adapters_unchanged(self):
        class FakePipe:
            transformer = object()

            def __init__(self):
                self.loaded = set()
                self.events = []

            def load_lora_weights(self, state_dict, adapter_name=None, **_kwargs):
                if adapter_name in self.loaded:
                    raise ValueError(f"Adapter name {adapter_name} already in use in the model")
                self.loaded.add(adapter_name)
                self.events.append(("load", adapter_name))

            def unload_lora_weights(self):
                self.events.append(("unload",))
                self.loaded.clear()

            def set_adapters(self, names, adapter_weights=None):
                self.events.append(("set_adapters", list(names), list(adapter_weights)))

        with tempfile.TemporaryDirectory() as tmp:
            weights_path = Path(tmp) / "lora.safetensors"
            weights_path.write_bytes(b"weights")
            pipe = FakePipe()
            entries = [{"path": str(weights_path), "strength": 0.7}]
            with mock.patch.dict(sys.modules, {"safetensors.torch": types.SimpleNamespace(load_file=lambda *_a, **_kw: {"transformer.block.lora_A.weight": object()})}):
                self.assertEqual(images_worker._apply_loras(pipe, entries), ["lora_0"])
                pipe.events.clear()
                self.assertEqual(images_worker._apply_loras(pipe, entries), ["lora_0"])

        self.assertEqual(pipe.loaded, {"lora_0"})
        self.assertEqual(pipe.events, [])

    def test_apply_loras_empty_or_none_entries_unloads_stale_adapters(self):
        for empty in ([], None):
            with self.subTest(entries=empty), tempfile.TemporaryDirectory() as tmp:
                weights_path = Path(tmp) / "lora.safetensors"
                weights_path.write_bytes(b"weights")
                pipe = types.SimpleNamespace(
                    transformer=object(),
                    load_lora_weights=mock.Mock(),
                    unload_lora_weights=mock.Mock(),
                    set_adapters=mock.Mock(),
                )
                with mock.patch.dict(sys.modules, {"safetensors.torch": types.SimpleNamespace(load_file=lambda *_a, **_kw: {"transformer.block.lora_A.weight": object()})}):
                    self.assertEqual(images_worker._apply_loras(pipe, [{"path": str(weights_path)}]), ["lora_0"])
                    pipe.unload_lora_weights.reset_mock()
                    pipe.set_adapters.reset_mock()
                    self.assertEqual(images_worker._apply_loras(pipe, empty), [])
                pipe.unload_lora_weights.assert_called_once_with()
                pipe.set_adapters.assert_not_called()

    def test_apply_loras_ignores_unload_errors(self):
        def raise_unload():
            raise ValueError("no adapters loaded")

        with tempfile.TemporaryDirectory() as tmp:
            weights_path = Path(tmp) / "lora.safetensors"
            weights_path.write_bytes(b"weights")
            pipe = types.SimpleNamespace(
                transformer=object(),
                load_lora_weights=mock.Mock(),
                unload_lora_weights=raise_unload,
                set_adapters=mock.Mock(),
            )
            with mock.patch.dict(sys.modules, {"safetensors.torch": types.SimpleNamespace(load_file=lambda *_a, **_kw: {"transformer.block.lora_A.weight": object()})}):
                self.assertEqual(images_worker._apply_loras(pipe, [{"path": str(weights_path), "strength": 0.5}]), ["lora_0"])
            pipe.load_lora_weights.assert_called_once()
            pipe.set_adapters.assert_called_once_with(["lora_0"], adapter_weights=[0.5])

    def test_descriptor_is_not_written_or_overwritten_for_unrelated_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            shared = Path(tmp) / "shared"
            shared.mkdir()
            checkpoint = shared / "mine.safetensors"
            checkpoint.write_bytes(b"weights")
            (shared / "unrelated.bin").write_bytes(b"other")

            images_worker._write_lora_model_descriptor(checkpoint, {"meais.lora.name": "Mine"})
            self.assertFalse((shared / "meais-model.json").exists())

            unrelated_descriptor = shared / "meais-model.json"
            original = {"id": "base-model", "files": [{"path": "model.safetensors"}]}
            unrelated_descriptor.write_text(json.dumps(original), encoding="utf-8")
            checkpoint_dir = Path(tmp) / "dedicated"
            checkpoint_dir.mkdir()
            own_checkpoint = checkpoint_dir / "own.safetensors"
            own_checkpoint.write_bytes(b"weights")
            images_worker._write_lora_model_descriptor(own_checkpoint, {})
            self.assertEqual(json.loads((checkpoint_dir / "meais-model.json").read_text(encoding="utf-8"))["id"], "dedicated")
            self.assertEqual(json.loads(unrelated_descriptor.read_text(encoding="utf-8")), original)

            # Invalid parent folder names fall back to checkpoint.stem as the model id.
            invalid_parent = Path(tmp) / "bad folder!"
            invalid_parent.mkdir()
            stem_checkpoint = invalid_parent / "my_lora.safetensors"
            stem_checkpoint.write_bytes(b"weights")
            images_worker._write_lora_model_descriptor(stem_checkpoint, {})
            fallback = json.loads((invalid_parent / "meais-model.json").read_text(encoding="utf-8"))
            self.assertEqual(fallback["id"], "my_lora")
            self.assertEqual(fallback["name"], "my_lora")


if __name__ == "__main__":
    unittest.main()
