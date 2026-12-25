import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import images_worker
from _meais_wire import DomainError, InvalidRequest
from test_images_staging import FakeArray, FakeImage, FakeParameter, FakePipeline, FakeTensor, FakeTorch


class LoraKeyNormalizationTests(unittest.TestCase):
    def test_all_supported_key_styles_are_normalized(self):
        state = {
            "base_model.model.layers.0.attention.to_q.lora_A.weight": "legacy",
            "diffusion_model.layers.1.attention.to_q.lora_A.weight": "diffusion",
            "layers.2.attention.to_q.lora_A.weight": "bare",
            "transformer.layers.3.attention.to_q.lora_A.weight": "transformer",
            "unet.layers.4.attention.to_q.lora_A.weight": "unet",
            "lora_unet_layers_5_attention_to_q.lora_A.weight": "kohya_unet",
            "lora_transformer_layers_6_attention_to_q.lora_A.weight": "kohya_transformer",
        }
        self.assertEqual(
            images_worker._denoiser_lora_state_dict(state, "transformer."),
            {
                "transformer.layers.0.attention.to_q.lora_A.weight": "legacy",
                "transformer.layers.1.attention.to_q.lora_A.weight": "diffusion",
                "transformer.layers.2.attention.to_q.lora_A.weight": "bare",
                "transformer.layers.3.attention.to_q.lora_A.weight": "transformer",
                "unet.layers.4.attention.to_q.lora_A.weight": "unet",
                "lora_unet_layers_5_attention_to_q.lora_A.weight": "kohya_unet",
                "lora_transformer_layers_6_attention_to_q.lora_A.weight": "kohya_transformer",
            },
        )

    def test_apply_loras_rejects_empty_and_nonmatching_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.safetensors"
            path.write_bytes(b"weights")
            pipe = types.SimpleNamespace(
                transformer=object(),
                load_lora_weights=mock.Mock(),
                set_adapters=mock.Mock(),
            )
            for state, message in (
                ({}, "contains no tensors"),
                ({"unet.layers.0.to_q.lora_A.weight": object()}, "no tensors compatible"),
            ):
                with self.subTest(state=state), mock.patch.dict(
                    sys.modules,
                    {"safetensors.torch": types.SimpleNamespace(load_file=lambda *_args, **_kwargs: state)},
                ):
                    with self.assertRaisesRegex(DomainError, message):
                        images_worker._apply_loras(pipe, [{"path": str(path)}])
            pipe.load_lora_weights.assert_not_called()

    def test_apply_loras_accepts_kohya_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kohya.safetensors"
            path.write_bytes(b"weights")
            state = {"lora_unet_layers_0_to_q.lora_down.weight": object()}
            pipe = types.SimpleNamespace(
                transformer=object(),
                load_lora_weights=mock.Mock(),
                set_adapters=mock.Mock(),
            )
            with mock.patch.dict(
                sys.modules,
                {"safetensors.torch": types.SimpleNamespace(load_file=lambda *_args, **_kwargs: state)},
            ):
                self.assertEqual(images_worker._apply_loras(pipe, [{"path": str(path)}]), ["lora_0"])
            pipe.load_lora_weights.assert_called_once_with(state, adapter_name="lora_0")


class LoraCheckpointRoundTripTests(unittest.TestCase):
    def test_saved_checkpoint_applies_nonzero_delta_with_prefix_enforcement(self):
        class Tensor:
            def __init__(self, value, device="cuda"):
                self.value = value
                self.device = device

            def detach(self):
                return Tensor(self.value, self.device)

            def cpu(self):
                return Tensor(self.value, "cpu")

        class PrefixEnforcingPipeline:
            def __init__(self):
                self.transformer = object()
                self.weight = 10.0
                self.applied_keys = []
                self.set_adapters = mock.Mock()

            def load_lora_weights(self, state_dict, adapter_name=None):
                self.applied_keys = [key for key in state_dict if key.startswith("transformer.")]
                for key in self.applied_keys:
                    self.weight += state_dict[key].value * 0.1

        saved = {}

        def save_file(state, path, metadata=None):
            saved["state"] = state
            saved["metadata"] = metadata
            Path(path).write_bytes(b"lora")

        modules = {
            "peft": types.SimpleNamespace(
                get_peft_model_state_dict=lambda _network: {
                    "base_model.model.layers.0.attention.to_q.lora_A.weight": Tensor(2.5),
                },
            ),
            "safetensors.torch": types.SimpleNamespace(
                save_file=save_file,
                load_file=lambda *_args, **_kwargs: saved["state"],
            ),
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, modules):
            checkpoint = Path(tmp) / "character.safetensors"
            images_worker._save_lora_checkpoint(
                object(),
                "transformer",
                types.SimpleNamespace(transformer=object()),
                checkpoint,
                {"meais.lora.rank": "16", "meais.lora.alpha": "16"},
            )
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(set(saved["state"]), {"transformer.layers.0.attention.to_q.lora_A.weight"})
            self.assertTrue(all(tensor.device == "cpu" for tensor in saved["state"].values()))

            pipe = PrefixEnforcingPipeline()
            before = pipe.weight
            images_worker._apply_loras(pipe, [{"path": str(checkpoint), "strength": 1.0}])

        self.assertEqual(pipe.applied_keys, ["transformer.layers.0.attention.to_q.lora_A.weight"])
        self.assertAlmostEqual(pipe.weight - before, 0.25)
        self.assertNotEqual(pipe.weight, before)


class LoraTargetAndPresetTests(unittest.TestCase):
    def test_target_modules_include_swiglu_and_attention_projections(self):
        class Network:
            def named_modules(self):
                return [
                    ("layers.0.attention.to_q", object()),
                    ("layers.0.attention.to_k", object()),
                    ("layers.0.attention.to_v", object()),
                    ("layers.0.attention.to_out.0", object()),
                    ("layers.0.feed_forward.w1", object()),
                    ("layers.0.feed_forward.w2", object()),
                    ("layers.0.feed_forward.w3", object()),
                    ("layers.0.norm", object()),
                ]

        resolved = images_worker._resolve_lora_target_modules({}, Network())
        self.assertEqual(
            resolved,
            ["to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3"],
        )
        self.assertEqual(
            images_worker._resolve_lora_target_modules({}, object()),
            list(images_worker.DEFAULT_ZIMAGE_LORA_TARGET_MODULES),
        )
        explicit = ["custom_projection"]
        self.assertIs(images_worker._resolve_lora_target_modules({"target_modules": explicit}, Network()), explicit)

    def test_train_lora_defaults_to_character_preset(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "character.safetensors"
            config = {
                "mode": "new",
                "base_model": {"model_id": "z-image-turbo-bf16-16gb"},
                "output_path": str(checkpoint),
            }
            with mock.patch.object(images_worker, "_train_diffusion", return_value=0.5) as train, \
                    mock.patch.object(images_worker, "runtime_info", return_value={}):
                output, artifacts = images_worker.train_lora("request", {"config": config})
            self.assertEqual(train.call_args.args[4], 1200)
            self.assertEqual(train.call_args.args[2]["checkpoint_every"], 300)
            self.assertNotIn("checkpoint_every", config)
            self.assertEqual(output["steps_completed"], 1200)
            self.assertEqual(output["checkpoints"], [str(checkpoint)])
            self.assertEqual(artifacts, [str(checkpoint)])

    def test_checkpoint_interval_defaults_and_validation(self):
        self.assertEqual(images_worker._resolve_checkpoint_every({}, {}, 1200), 300)
        self.assertEqual(images_worker._resolve_checkpoint_every({}, {}, 300), 0)
        self.assertEqual(images_worker._resolve_checkpoint_every({"checkpoint_every": 0}, {}, 1200), 0)
        self.assertEqual(images_worker._resolve_checkpoint_every({}, {"checkpoint_every": None}, 1200), 0)
        self.assertEqual(images_worker._resolve_checkpoint_every({}, {"checkpoint_every": 25}, 1200), 25)
        for value in (-1, 1.5, True, "300"):
            with self.subTest(value=value), self.assertRaises(InvalidRequest):
                images_worker._resolve_checkpoint_every({"checkpoint_every": value}, {}, 1200)


class PortraitCropTests(unittest.TestCase):
    def test_portrait_preserves_head_and_other_orientations_use_center(self):
        from PIL import Image, ImageDraw, ImageOps, ImageStat

        portrait = Image.new("RGB", (400, 800), "black")
        ImageDraw.Draw(portrait).rectangle((0, 0, 399, 266), fill="white")
        fitted = images_worker._fit_training_image(portrait, 400)
        centered = ImageOps.fit(portrait, (400, 400), centering=(0.5, 0.5))
        self.assertGreater(ImageStat.Stat(fitted).mean[0], ImageStat.Stat(centered).mean[0] + 40)

        with mock.patch("PIL.ImageOps.fit", wraps=ImageOps.fit) as fit:
            images_worker._fit_training_image(Image.new("RGB", (400, 400)), 400)
            images_worker._fit_training_image(Image.new("RGB", (800, 400)), 400)
            images_worker._fit_training_image(portrait, 400, crop_centering=[0.4, 0.6])
        self.assertEqual(fit.call_args_list[0].kwargs["centering"], (0.5, 0.5))
        self.assertEqual(fit.call_args_list[1].kwargs["centering"], (0.5, 0.5))
        self.assertEqual(fit.call_args_list[2].kwargs["centering"], (0.4, 0.6))


class TurboTimestepSamplingTests(unittest.TestCase):
    def test_turbo_shift_bounds_alias_and_schedule_distribution(self):
        class FixedRng:
            def __init__(self, schedule_index):
                self.schedule_index = schedule_index

            def randrange(self, count):
                self.assert_count = count
                return self.schedule_index

            def random(self):
                return 0.5

        self.assertEqual(images_worker._sample_timestep_index(FixedRng(0), 1000, "turbo_shift"), 999)
        self.assertEqual(images_worker._sample_timestep_index(FixedRng(7), 1000, "turbo_shift"), 124)
        for mode in ("turbo_shift", "z_image_turbo"):
            rng = random.Random(19)
            draws = [images_worker._sample_timestep_index(rng, 1000, mode) for _ in range(4000)]
            self.assertTrue(all(isinstance(value, int) and 0 <= value < 1000 for value in draws))
            bins = [0] * 8
            for value in draws:
                sigma = (value + 1) / 1000
                schedule_index = min(7, max(0, round((1.0 - sigma) / (1.0 - 1.0 / 8.0) * 7)))
                bins[schedule_index] += 1
            for count in bins:
                self.assertGreater(count / len(draws), 0.08)
                self.assertLess(count / len(draws), 0.17)
            self.assertEqual(images_worker._sample_timestep_index(random.Random(1), 1, mode), 0)
            self.assertTrue(all(0 <= value < 8 for value in (
                images_worker._sample_timestep_index(rng, 8, mode) for _ in range(100)
            )))

        first = [images_worker._sample_timestep_index(random.Random(7), 1000, "turbo_shift") for _ in range(20)]
        second = [images_worker._sample_timestep_index(random.Random(7), 1000, "z_image_turbo") for _ in range(20)]
        self.assertEqual(first, second)


class OrderingPipeline(FakePipeline):
    def __init__(self):
        super().__init__()
        self.adapter_events = []
        self.active_adapter = None

    def load_lora_weights(self, _state_dict, adapter_name=None, **_kwargs):
        self.adapter_events.append(f"load_{adapter_name}")
        self.active_adapter = adapter_name

    def fuse_lora(self, lora_scale=1.0):
        self.adapter_events.append(f"fuse_{self.active_adapter}")

    def unload_lora_weights(self):
        self.adapter_events.append(f"unload_{self.active_adapter}")
        self.active_adapter = None


class TrainingIntegrationTests(unittest.TestCase):
    def _run_training(self, pipe, steps, checkpoint, config_extra=None):
        torch = FakeTorch()
        functional = types.SimpleNamespace(
            mse_loss=lambda prediction, _noise: FakeTensor(dtype="float32", device=prediction.device),
        )
        torch.nn = types.SimpleNamespace(
            functional=functional,
            utils=types.SimpleNamespace(clip_grad_norm_=lambda *_args, **_kwargs: None),
        )
        saved = []
        lora_configs = []

        def get_peft_model(network, lora_config):
            if hasattr(pipe, "adapter_events"):
                pipe.adapter_events.append("get_peft_model")
            lora_configs.append(lora_config)
            for parameter in network.parameters_list:
                parameter.requires_grad_(False)
            network.parameters_list.append(FakeParameter(dtype="bfloat16", requires_grad=True))
            return network

        def save_file(state, path, metadata=None):
            saved.append((state, Path(path), metadata))
            Path(path).write_bytes(b"lora")

        modules = {
            "torch": torch,
            "torch.nn": types.SimpleNamespace(),
            "torch.nn.functional": functional,
            "diffusers": types.SimpleNamespace(
                DiffusionPipeline=type("Loader", (), {"from_pretrained": classmethod(lambda _cls, *_args, **_kwargs: pipe)}),
            ),
            "peft": types.SimpleNamespace(
                LoraConfig=lambda **kwargs: types.SimpleNamespace(**kwargs),
                get_peft_model=get_peft_model,
                get_peft_model_state_dict=lambda network: {
                    "base_model.model.layers.0.attention.to_q.lora_A.weight": network.parameters_list[-1].data,
                },
                set_peft_model_state_dict=lambda *_args, **_kwargs: None,
            ),
            "PIL": types.SimpleNamespace(
                Image=types.SimpleNamespace(
                    open=lambda _path: FakeImage(),
                    Resampling=types.SimpleNamespace(LANCZOS=1),
                ),
                ImageOps=types.SimpleNamespace(
                    fit=lambda image, size, method=None, centering=None: image.resize(size, method),
                ),
            ),
            "numpy": types.SimpleNamespace(asarray=lambda *_args, **_kwargs: FakeArray(), float32="float32"),
            "safetensors": types.SimpleNamespace(),
            "safetensors.torch": types.SimpleNamespace(
                load_file=lambda *_args, **_kwargs: {"transformer.base.lora_A.weight": FakeTensor()},
                save_file=save_file,
            ),
        }
        data = {"dataset": {"entries": [{"path": "image.png"}]}}
        config = {"rank": 4, "training_seed": 3, "optimizer": "adamw", "gradient_checkpointing": False}
        if config_extra:
            config.update(config_extra)
        progress = []
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(images_worker, "force_cpu", return_value=False), \
                mock.patch.object(images_worker, "has_cuda", return_value=True), \
                mock.patch.object(images_worker, "has_package", return_value=True), \
                mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(images_worker, "resolve_model_dir", return_value=Path("model")), \
                mock.patch.object(images_worker, "_dataset_images", return_value=["image.png"]), \
                mock.patch.object(images_worker, "emit_progress", side_effect=lambda *args: progress.append(args)):
            loss, info = images_worker._train_diffusion(
                "request", data, config, "model", steps, checkpoint, "new", None,
            )
        return loss, info, saved, lora_configs, progress

    def test_fusion_order_before_trainable_peft_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.safetensors"
            training = Path(tmp) / "training.safetensors"
            base.write_bytes(b"base")
            training.write_bytes(b"training")
            pipe = OrderingPipeline()
            _loss, info, saved, configs, _progress = self._run_training(
                pipe,
                1,
                Path(tmp) / "output.safetensors",
                {
                    "base_lora_path": str(base),
                    "base_lora_scale": 0.6,
                    "training_adapter_path": str(training),
                    "training_adapter_scale": 0.7,
                    "lora_alpha": 8,
                },
            )

        self.assertEqual(
            pipe.adapter_events,
            [
                "load_base_lora",
                "fuse_base_lora",
                "unload_base_lora",
                "load_training_adapter",
                "fuse_training_adapter",
                "unload_training_adapter",
                "get_peft_model",
            ],
        )
        self.assertEqual(info["base_lora_used"], str(base))
        self.assertEqual(info["base_lora_scale"], 0.6)
        self.assertEqual(info["training_adapter_used"], str(training))
        self.assertEqual(saved[-1][2]["meais.lora.base_lora"], base.name)
        self.assertEqual(saved[-1][2]["meais.lora.base_lora_scale"], "0.6")
        self.assertEqual(saved[-1][2]["meais.lora.rank"], "4")
        self.assertEqual(saved[-1][2]["meais.lora.alpha"], "8")
        self.assertEqual(configs[0].lora_alpha, 8)
        self.assertIn("w1", configs[0].target_modules)
        self.assertIn("w2", configs[0].target_modules)
        self.assertIn("w3", configs[0].target_modules)

    def test_intermediate_and_final_checkpoints_have_step_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "character.safetensors"
            descriptor_calls = []
            real_descriptor = images_worker._write_lora_model_descriptor

            def record_descriptor(path, metadata):
                descriptor_calls.append(Path(path).name)
                return real_descriptor(path, metadata)

            with mock.patch.object(images_worker, "_write_lora_model_descriptor", side_effect=record_descriptor):
                _loss, info, saved, _configs, progress = self._run_training(
                    FakePipeline(),
                    7,
                    checkpoint,
                    {"checkpoint_every": 3},
                )

            expected = [
                Path(tmp) / "character-step000003.safetensors",
                Path(tmp) / "character-step000006.safetensors",
                checkpoint,
            ]
            self.assertEqual([Path(path) for path in info["checkpoints"]], expected)
            self.assertEqual([path for _state, path, _metadata in saved], expected)
            self.assertEqual([metadata["meais.lora.training_steps"] for _state, _path, metadata in saved], ["3", "6", "7"])
            self.assertTrue(all(path.is_file() for path in expected))
            self.assertEqual(descriptor_calls, [path.name for path in expected])
            checkpoint_progress = [args for args in progress if args[2] == "checkpoint"]
            self.assertEqual(len(checkpoint_progress), 2)
            self.assertIn("step 3/7", checkpoint_progress[0][3])
            self.assertIn("step 6/7", checkpoint_progress[1][3])

    def test_train_lora_returns_all_checkpoint_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            final = Path(tmp) / "character.safetensors"
            checkpoints = [
                str(Path(tmp) / "character-step000003.safetensors"),
                str(Path(tmp) / "character-step000006.safetensors"),
                str(final),
            ]
            config = {
                "mode": "new",
                "steps": 7,
                "checkpoint_every": 3,
                "base_model": "z-image-turbo-bf16-16gb",
                "output_path": str(final),
            }
            with mock.patch.object(images_worker, "_train_diffusion", return_value=(0.25, {"checkpoints": checkpoints})), \
                    mock.patch.object(images_worker, "runtime_info", return_value={}):
                output, artifacts = images_worker.train_lora("request", config)
            self.assertEqual(output["checkpoints"], checkpoints)
            self.assertEqual(artifacts, checkpoints)
            self.assertEqual(output["checkpoint_path"], str(final))
            self.assertEqual(output["output_path"], str(final))


class CanvasLoraEntriesTests(unittest.TestCase):
    def test_lora_path_appended_with_scale_and_default_scale(self):
        self.assertEqual(
            images_worker._collect_canvas_lora_entries({"lora_path": "canvas.safetensors", "lora_scale": 0.7}),
            [{"path": "canvas.safetensors", "strength": 0.7}],
        )
        self.assertEqual(
            images_worker._collect_canvas_lora_entries({"lora_path": "canvas.safetensors"}),
            [{"path": "canvas.safetensors", "strength": 1.0}],
        )
        for value in ("", None, 123):
            with self.subTest(value=value):
                self.assertEqual(images_worker._collect_canvas_lora_entries({"lora_path": value}), [])

    def test_base_lora_prepended_and_combined_with_loras_and_lora_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.safetensors"
            base.write_bytes(b"base")
            loras = [{"path": "existing.safetensors", "strength": 0.8}]
            data = {
                "base_lora_path": str(base),
                "base_lora_scale": 0.5,
                "loras": loras,
                "lora_path": "canvas.safetensors",
                "lora_scale": 1.2,
            }
            self.assertEqual(
                images_worker._collect_canvas_lora_entries(data),
                [
                    {"path": str(base), "strength": 0.5},
                    {"path": "existing.safetensors", "strength": 0.8},
                    {"path": "canvas.safetensors", "strength": 1.2},
                ],
            )
            self.assertEqual(loras, [{"path": "existing.safetensors", "strength": 0.8}])

    def test_base_lora_default_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.safetensors"
            base.write_bytes(b"base")
            self.assertEqual(
                images_worker._collect_canvas_lora_entries({"base_lora_path": str(base)}),
                [{"path": str(base), "strength": 1.0}],
            )


class TrainingCaptionTests(unittest.TestCase):
    def test_existing_txt_takes_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "sample.png"
            image.write_bytes(b"png")
            image.with_suffix(".txt").write_text("  a caption  \n", encoding="utf-8")
            self.assertEqual(images_worker._resolve_training_caption(image, "tok"), "a caption")

    def test_empty_or_missing_txt_falls_back_to_trigger_word(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "sample.png"
            image.write_bytes(b"png")
            self.assertEqual(images_worker._resolve_training_caption(image, "tok"), "tok")
            image.with_suffix(".txt").write_text("   \n", encoding="utf-8")
            self.assertEqual(images_worker._resolve_training_caption(image, "tok"), "tok")

    def test_missing_txt_without_trigger_word_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "sample.png"
            image.write_bytes(b"png")
            self.assertEqual(images_worker._resolve_training_caption(image), "")
            self.assertEqual(images_worker._resolve_training_caption(image, ""), "")


class CanvasBaseLoraTests(unittest.TestCase):
    def test_base_lora_is_prepended_without_mutating_entries(self):
        class Pipe:
            def __call__(self, **_kwargs):
                return types.SimpleNamespace(images=[object()])

        torch = mock.Mock()
        torch.Generator.return_value.manual_seed.return_value = object()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.safetensors"
            base.write_bytes(b"base")
            existing = [{"path": "character.safetensors", "strength": 0.8}]
            data = {
                "base_lora_path": str(base),
                "base_lora_scale": 0.4,
                "loras": existing,
                "offload": "model",
            }
            with mock.patch.dict(sys.modules, {"torch": torch}), \
                    mock.patch.object(images_worker, "force_cpu", return_value=False), \
                    mock.patch.object(images_worker, "has_torch", return_value=True), \
                    mock.patch.object(images_worker, "has_cuda", return_value=True), \
                    mock.patch.object(images_worker, "has_package", return_value=True), \
                    mock.patch.object(images_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                    mock.patch.object(images_worker, "_cached_diffusion_pipeline", return_value=Pipe()), \
                    mock.patch.object(images_worker, "_apply_loras", return_value=["base", "character"]) as apply, \
                    mock.patch.object(images_worker, "emit_progress"), \
                    mock.patch.object(images_worker, "runtime_info", return_value={}):
                images_worker._canvas_model_generate("request", data, {}, "model")

        entries = apply.call_args.args[1]
        self.assertEqual(entries[0], {"path": str(base), "strength": 0.4})
        self.assertEqual(entries[1:], existing)
        self.assertEqual(existing, [{"path": "character.safetensors", "strength": 0.8}])


if __name__ == "__main__":
    unittest.main()
