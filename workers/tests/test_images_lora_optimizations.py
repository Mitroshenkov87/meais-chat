import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import images_worker
from test_images_staging import (
    FakeArray,
    FakeImage,
    FakeParameter,
    FakePipeline,
    FakeTensor,
    FakeTorch,
    GIB,
)


class TaggedTensor(FakeTensor):
    def to(self, device=None, dtype=None, non_blocking=False, **kwargs):
        result = super().to(device, dtype, non_blocking, **kwargs)
        result.__class__ = TaggedTensor
        result.tag = getattr(self, "tag", None)
        return result

    def pin_memory(self):
        result = super().pin_memory()
        result.__class__ = TaggedTensor
        result.tag = getattr(self, "tag", None)
        return result


class LossProbe:
    def __init__(self, value, float_reads):
        self._value = value
        self._float_reads = float_reads

    def __truediv__(self, _other):
        return self

    def backward(self):
        return None

    def detach(self):
        return self

    def __float__(self):
        self._float_reads.append(self._value)
        return self._value


class TrainingHarness(unittest.TestCase):
    def run_fake_training(
        self,
        pipe,
        steps,
        dataset_count=1,
        config_extra=None,
        loss_values=None,
        float_reads=None,
        timeline=None,
        on_add=None,
    ):
        dataset_count = max(dataset_count, 1)
        loss_values = loss_values if loss_values is not None else [0.25] * steps
        loss_index = [0]

        def mse_loss(prediction, _noise):
            value = loss_values[min(loss_index[0], len(loss_values) - 1)]
            loss_index[0] += 1
            return LossProbe(value, float_reads if float_reads is not None else [])

        functional = types.SimpleNamespace(mse_loss=mse_loss)
        torch = FakeTorch(total=48 * GIB)
        torch.nn = types.SimpleNamespace(
            functional=functional,
            utils=types.SimpleNamespace(clip_grad_norm_=lambda *_args, **_kwargs: None),
        )

        def get_peft_model(network, _config):
            for parameter in network.parameters_list:
                parameter.requires_grad_(False)
            network.parameters_list.append(FakeParameter(dtype="bfloat16", requires_grad=True))
            return network

        added = []

        class RecordingCache(images_worker.LatentRamCache):
            def add(self, item, size_bytes):
                if timeline is not None:
                    tags = tuple(getattr(part, "tag", None) for part in item) if isinstance(item, tuple) else None
                    timeline.append(("cache_add", tags))
                added.append(item)
                if on_add is not None:
                    on_add(item)
                super().add(item, size_bytes)

        def fake_open(path):
            if timeline is not None:
                timeline.append(("open", str(path)))
            return FakeImage()

        modules = {
            "torch": torch,
            "torch.nn": types.SimpleNamespace(),
            "torch.nn.functional": functional,
            "diffusers": types.SimpleNamespace(
                DiffusionPipeline=type("Loader", (), {"from_pretrained": classmethod(lambda _cls, *_a, **_kw: pipe)})()
            ),
            "peft": types.SimpleNamespace(
                LoraConfig=lambda **_kw: object(),
                get_peft_model=get_peft_model,
                get_peft_model_state_dict=lambda network: {"adapter": network.parameters_list[-1].data},
                set_peft_model_state_dict=lambda *_a, **_kw: None,
            ),
            "PIL": types.SimpleNamespace(
                Image=types.SimpleNamespace(open=fake_open, Resampling=types.SimpleNamespace(LANCZOS=1)),
                ImageOps=types.SimpleNamespace(
                    fit=lambda image, size, method=None, centering=None: image.resize(size, method)
                ),
            ),
            "numpy": types.SimpleNamespace(asarray=lambda *_a, **_kw: FakeArray(), float32="float32"),
            "safetensors": types.SimpleNamespace(),
            "safetensors.torch": types.SimpleNamespace(load_file=lambda *_a, **_kw: {}, save_file=lambda *_a, **_kw: None),
        }
        paths = [f"image-{index}.png" for index in range(dataset_count)]
        config = {"rank": 4, "training_seed": 3, "optimizer": "adamw", "gradient_checkpointing": False}
        if config_extra:
            config.update(config_extra)
        progress = []
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        checkpoint = Path(tmp.name) / "output.safetensors"
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(images_worker, "LatentRamCache", RecordingCache), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "_dataset_images", return_value=paths), \
                mock.patch.object(images_worker, "emit_progress", side_effect=lambda *args: progress.append(args)):
            loss, info = images_worker._train_diffusion(
                "request", {"dataset": {}}, config, "model", steps, checkpoint, "new", None,
            )
        return loss, info, progress, added


class TwoPassStagingTests(TrainingHarness):
    def test_vae_and_encoders_staged_once_and_paired_in_order(self):
        pipe = FakePipeline()
        dataset_count = 4
        paths = [f"image-{index}.png" for index in range(dataset_count)]
        timeline = []
        vae_calls = [0]
        original_encode_prompt = pipe.encode_prompt

        def tracked_encode(pixels):
            index = vae_calls[0]
            vae_calls[0] += 1
            timeline.append(("vae_encode", paths[index], pipe.transformer.device))
            return types.SimpleNamespace(
                latent_dist=types.SimpleNamespace(
                    sample=lambda: _tagged(f"latent:{paths[index]}", shape=(1, 16, 8, 8))
                )
            )

        def tracked_prompt(prompt="", device=None, **_kwargs):
            timeline.append(("encode_prompt", prompt))
            embeds = original_encode_prompt(prompt=prompt, device=device)[0]
            tagged = TaggedTensor(shape=embeds.shape, dtype=embeds.dtype, device=embeds.device)
            tagged.tag = f"embed:{prompt}"
            return (tagged,)

        for name in ("vae", "text_encoder", "text_encoder_2", "transformer"):
            component = pipe.components[name]
            original_to = component.to

            def wrapped_to(device, non_blocking=False, _orig=original_to, _name=name):
                result = _orig(device, non_blocking)
                timeline.append(("move", _name, device))
                return result

            component.to = wrapped_to

        pipe.vae.encode = tracked_encode
        pipe.encode_prompt = tracked_prompt

        with mock.patch.object(
            images_worker,
            "_resolve_training_caption",
            side_effect=lambda path, trigger="": f"caption:{path}",
        ):
            loss, info, progress, added = self.run_fake_training(
                pipe, steps=2, dataset_count=dataset_count, timeline=timeline
            )

        self.assertEqual(loss, 0.25)
        tr_cuda = [i for i, e in enumerate(timeline) if e == ("move", "transformer", "cuda")]
        caching_timeline = timeline[:tr_cuda[0]]
        vae_moves = [e for e in caching_timeline if e[:2] == ("move", "vae")]
        te_moves = [e for e in caching_timeline if e[:2] == ("move", "text_encoder")]
        te2_moves = [e for e in caching_timeline if e[:2] == ("move", "text_encoder_2")]
        self.assertEqual(vae_moves, [("move", "vae", "cuda"), ("move", "vae", "cpu")])
        self.assertEqual(te_moves, [("move", "text_encoder", "cuda"), ("move", "text_encoder", "cpu")])
        self.assertEqual(te2_moves, [("move", "text_encoder_2", "cuda"), ("move", "text_encoder_2", "cpu")])
        self.assertEqual(pipe.transformer.to_calls, [("cuda", True), ("cpu", True)])

        vae_cuda = [i for i, e in enumerate(caching_timeline) if e == ("move", "vae", "cuda")]
        vae_cpu = [i for i, e in enumerate(caching_timeline) if e == ("move", "vae", "cpu")]
        te_cuda = [i for i, e in enumerate(caching_timeline) if e == ("move", "text_encoder", "cuda")]
        te_cpu = [i for i, e in enumerate(caching_timeline) if e == ("move", "text_encoder", "cpu")]
        vae_encodes = [i for i, e in enumerate(timeline) if e[0] == "vae_encode"]
        prompt_encodes = [i for i, e in enumerate(timeline) if e[0] == "encode_prompt"]
        cache_adds = [i for i, e in enumerate(timeline) if e[0] == "cache_add"]
        self.assertEqual(len(vae_cuda), 1)
        self.assertEqual(len(vae_cpu), 1)
        self.assertEqual(len(te_cuda), 1)
        self.assertEqual(len(te_cpu), 1)
        self.assertLess(max(vae_encodes), vae_cpu[0])
        self.assertLess(vae_cpu[0], te_cuda[0])
        self.assertLess(te_cuda[0], min(prompt_encodes))
        self.assertTrue(all(te_cuda[0] < i < te_cpu[0] for i in prompt_encodes))
        self.assertLess(max(te_cpu), min(tr_cuda))
        self.assertTrue(all(i < min(tr_cuda) for i in cache_adds))
        self.assertTrue(all(e[2] == "cpu" for e in timeline if e[0] == "vae_encode"))
        self.assertTrue(caching_progress_has_latents(progress))

        self.assertEqual(len(added), dataset_count)
        for index, (latent, embeds) in enumerate(added):
            self.assertEqual(latent.tag, f"latent:{paths[index]}")
            self.assertEqual(embeds.tag, f"embed:caption:{paths[index]}")

    def test_denoiser_not_prefetched_or_staged_during_caching_and_failure_cleans_up(self):
        pipe = FakePipeline()
        events = []
        original_vae_encode = pipe.vae.encode
        encode_calls = [0]

        def counted_encode(pixels):
            encode_calls[0] += 1
            if encode_calls[0] == 2:
                raise RuntimeError("second image failed")
            return original_vae_encode(pixels)

        pipe.vae.encode = counted_encode
        with mock.patch.object(
            images_worker, "_resolve_training_caption", side_effect=lambda path, trigger="": "cap"
        ):
            with self.assertRaises(images_worker.DomainError) as raised:
                self.run_fake_training(pipe, steps=1, dataset_count=3)
        self.assertIn("second image failed", str(raised.exception))
        self.assertEqual(encode_calls[0], 2)
        self.assertTrue(all(device == "cpu" for device in pipe.devices().values()))

        prefetch_calls = []
        pipe_ok = FakePipeline()
        real_stage_init = images_worker.ModelStaging

        class TrackingParking(real_stage_init):
            def prefetch(self, *names):
                prefetch_calls.extend(names)
                return super().prefetch(*names)

            def stage(self, *names):
                events.append(("stage",) + tuple(names))
                return super().stage(*names)

        with mock.patch.object(images_worker, "ModelStaging", TrackingParking):
            self.run_fake_training(pipe_ok, steps=1, dataset_count=3)
        stage_calls = [e for e in events if isinstance(e, tuple) and e[0] == "stage"]
        self.assertEqual(
            stage_calls,
            [
                ("stage", "vae"),
                ("stage", "text_encoder", "text_encoder_2"),
                ("stage", "transformer"),
            ],
        )
        self.assertEqual(prefetch_calls, [])


def _tagged(tag, shape=(1, 16, 8, 8)):
    tensor = TaggedTensor(shape=shape, dtype="bfloat16", device="cuda")
    tensor.tag = tag
    return tensor


def caching_progress_has_latents(progress):
    return any(args[2] == "caching_latents" and "latent" in args[3] for args in progress if len(args) > 3)


class BatchedLossProgressTests(TrainingHarness):
    def test_training_progress_emitted_on_required_steps_and_final_loss_preserved(self):
        steps = 25
        float_reads = []
        loss_values = [round(0.1 * (index + 1), 4) for index in range(steps)]
        _loss, _info, progress, _added = self.run_fake_training(
            FakePipeline(),
            steps=steps,
            config_extra={"checkpoint_every": 6},
            loss_values=loss_values,
            float_reads=float_reads,
        )
        training_steps = []
        for args in progress:
            if args[2] == "training":
                match = re.match(r"step (\d+)/\d+", args[3])
                training_steps.append(int(match.group(1)))
        expected = sorted({1, 10, 20, 25} | {6, 12, 18, 24})
        self.assertEqual(training_steps, expected)
        self.assertLess(len(training_steps), steps)
        self.assertEqual(len(float_reads), len(expected))

        final_step_run = [p for p in progress if p[2] == "training"][-1]
        self.assertIn(f"loss {loss_values[-1]:.5f}", final_step_run[3])

        last_loss, _, last_progress, _ = self.run_fake_training(
            FakePipeline(),
            steps=steps,
            config_extra={"checkpoint_every": 0},
            loss_values=loss_values,
        )
        self.assertEqual(last_loss, loss_values[-1])
        last_training_steps = [
            int(re.match(r"step (\d+)/\d+", args[3]).group(1))
            for args in last_progress
            if args[2] == "training"
        ]
        self.assertEqual(last_training_steps, [1, 10, 20, 25])
        self.assertEqual(last_progress[-1][2], "training")

    def test_cache_eviction_warning_logged_once_after_caching(self):
        pipe = FakePipeline()
        budget_mb = 0.0005
        with self.assertLogs("images_worker", level="WARNING") as captured:
            _loss, info, _progress, _added = self.run_fake_training(
                pipe,
                steps=2,
                dataset_count=6,
                config_extra={"latent_cache_budget_mb": budget_mb},
            )
        self.assertEqual(info["latent_cache_evictions"], 4)
        self.assertEqual(len(captured.output), 1)
        self.assertIn("evicted 4", captured.output[0])

        with self.assertNoLogs("images_worker", level="WARNING"):
            _loss, info, _progress, _added = self.run_fake_training(
                FakePipeline(), steps=1, dataset_count=1
            )
        self.assertEqual(info["latent_cache_evictions"], 0)


class TrainingResolutionTests(unittest.TestCase):
    def test_missing_report_explicit_and_invalid_resolutions(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(images_worker._resolve_training_resolution({}, {}), 768)
            self.assertEqual(
                images_worker._resolve_training_resolution({}, {"dataset_root": str(root)}),
                768,
            )
            (root / "dataset_report.json").write_text(
                json.dumps({"resolution": 1024}), encoding="utf-8"
            )
            for side in (512, 768, 1024):
                self.assertEqual(images_worker._resolve_training_resolution({"resolution": side}), side)
                self.assertEqual(
                    images_worker._resolve_training_resolution(
                        {"resolution": side}, {"dataset_root": str(root)}
                    ),
                    side,
                )
            self.assertEqual(
                images_worker._resolve_training_resolution({}, {"dataset_root": str(root)}),
                1024,
            )
            self.assertEqual(
                images_worker._resolve_training_resolution(
                    {}, {"dataset": {"root": str(root)}}
                ),
                1024,
            )
            for invalid_report in (640, "1024", True, None):
                (root / "dataset_report.json").write_text(
                    json.dumps({"resolution": invalid_report}), encoding="utf-8"
                )
                self.assertEqual(
                    images_worker._resolve_training_resolution({}, {"dataset_root": str(root)}),
                    768,
                )

        for bad in (0, 640, 2048, True, "768", 768.5):
            with self.subTest(bad=bad), self.assertRaises(images_worker.InvalidRequest):
                images_worker._resolve_training_resolution({"resolution": bad})

    def test_train_lora_resolves_dataset_report_when_config_omits_resolution(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dataset_report.json").write_text(
                json.dumps({"resolution": 1024}), encoding="utf-8"
            )
            checkpoint = root / "out.safetensors"
            with mock.patch.object(
                images_worker, "_train_diffusion", return_value=(0.25, {"resolution": 1024})
            ) as train, mock.patch.object(images_worker, "runtime_info", return_value={}):
                images_worker.train_lora(
                    "req",
                    {"config": {"dataset_root": str(root), "output_path": str(checkpoint), "steps": 1}},
                )
            self.assertEqual(train.call_args.args[2]["resolution"], 1024)


if __name__ == "__main__":
    unittest.main()
