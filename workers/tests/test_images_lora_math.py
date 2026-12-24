import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import images_worker


class ScaleEncodedLatentTests(unittest.TestCase):
    def test_applies_shift_and_scaling_factor(self):
        config = SimpleNamespace(shift_factor=0.1159, scaling_factor=1.0 / 0.3611)
        latent = 0.5
        expected = (latent - 0.1159) * config.scaling_factor
        self.assertAlmostEqual(images_worker._scale_encoded_latent(latent, config), expected)

    def test_shift_applied_before_scaling(self):
        config = SimpleNamespace(shift_factor=2.0, scaling_factor=3.0)
        self.assertEqual(images_worker._scale_encoded_latent(5.0, config), 9.0)

    def test_none_shift_only_scales(self):
        config = SimpleNamespace(shift_factor=None, scaling_factor=0.13025)
        self.assertAlmostEqual(images_worker._scale_encoded_latent(2.0, config), 2.0 * 0.13025)

    def test_missing_shift_only_scales(self):
        config = SimpleNamespace(scaling_factor=0.18215)
        self.assertAlmostEqual(images_worker._scale_encoded_latent(2.0, config), 2.0 * 0.18215)

    def test_missing_scaling_factor_defaults_to_one(self):
        self.assertAlmostEqual(images_worker._scale_encoded_latent(2.0, SimpleNamespace()), 2.0)
        self.assertAlmostEqual(
            images_worker._scale_encoded_latent(2.0, SimpleNamespace(shift_factor=0.5)), 1.5
        )

    def test_dict_config_supported(self):
        config = {"shift_factor": 0.1159, "scaling_factor": 2.0}
        self.assertAlmostEqual(images_worker._scale_encoded_latent(1.0, config), (1.0 - 0.1159) * 2.0)
        self.assertAlmostEqual(images_worker._scale_encoded_latent(1.0, {}), 1.0)


class TrainingNoisingZImageTests(unittest.TestCase):
    def test_z_image_noising_target_and_timestep(self):
        scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000, shift=3.0))
        index = 200
        linear_sigma = (index + 1) / 1000
        sigma = 3.0 * linear_sigma / (1.0 + 2.0 * linear_sigma)
        latent, noise = 3.0, -1.0
        noisy, target, model_timestep = images_worker._training_noising(
            scheduler, latent, noise, index, True
        )
        self.assertAlmostEqual(noisy, (1.0 - sigma) * latent + sigma * noise)
        self.assertAlmostEqual(target, latent - noise)
        self.assertAlmostEqual(model_timestep, 1.0 - sigma)

    def test_non_z_image_target_and_timestep(self):
        scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000, shift=1.0))
        index = 250
        noisy, target, model_timestep = images_worker._training_noising(
            scheduler, 2.0, 5.0, index, False
        )
        self.assertAlmostEqual(target, 5.0 - 2.0)
        self.assertAlmostEqual(model_timestep, (index + 1) / 1000 * 1000)


class SampleTimestepIndexTests(unittest.TestCase):
    def test_validates_count(self):
        for mode in ("uniform", "logit_normal"):
            for count in (0, -1, -10):
                with self.subTest(mode=mode, count=count):
                    with self.assertRaises(ValueError):
                        images_worker._sample_timestep_index(random.Random(0), count, mode)

    def test_uniform_mode_matches_randrange(self):
        rng = random.Random(42)
        expected_rng = random.Random(42)
        count = 1000
        draws = [images_worker._sample_timestep_index(rng, count, "uniform") for _ in range(500)]
        expected = [expected_rng.randrange(count) for _ in range(500)]
        self.assertEqual(draws, expected)
        self.assertTrue(all(0 <= value < count for value in draws))
        self.assertGreater(len(set(draws)), 100)
        self.assertEqual(images_worker._sample_timestep_index(random.Random(1), 1, "uniform"), 0)

    def test_logit_normal_bounds_and_extremes(self):
        rng = random.Random(7)
        count = 1000
        draws = [images_worker._sample_timestep_index(rng, count, "logit_normal") for _ in range(3000)]
        self.assertTrue(all(isinstance(value, int) and 0 <= value < count for value in draws))

        self.assertEqual(
            images_worker._sample_timestep_index(random.Random(0), count, "logit_normal", mean=1000.0, std=1.0),
            count - 1,
        )
        self.assertEqual(
            images_worker._sample_timestep_index(random.Random(0), count, "logit_normal", mean=-1000.0, std=1.0),
            0,
        )
        self.assertEqual(images_worker._sample_timestep_index(random.Random(0), 1, "logit_normal"), 0)

    def test_logit_normal_default_and_center_concentration(self):
        rng = random.Random(1234)
        count = 1000
        draws = [images_worker._sample_timestep_index(rng, count) for _ in range(6000)]
        self.assertTrue(all(0 <= value < count for value in draws))

        center_count = sum(1 for value in draws if count // 4 <= value < 3 * count // 4)
        center_fraction = center_count / len(draws)
        self.assertGreater(center_fraction, 0.65)

        mean_index = sum(draws) / len(draws)
        self.assertAlmostEqual(mean_index, count / 2, delta=20.0)


class LrScheduleFactorTests(unittest.TestCase):
    def test_single_step_returns_one(self):
        self.assertEqual(images_worker._lr_schedule_factor(0, 1, "cosine", 0.5, 0.2), 1.0)
        self.assertEqual(images_worker._lr_schedule_factor(0, 0, "cosine", 0.5, 0.2), 1.0)

    def test_constant_schedule_returns_one(self):
        for step in (0, 3, 10, 99):
            self.assertEqual(images_worker._lr_schedule_factor(step, 100, "constant", 0.2, 0.3), 1.0)

    def test_warmup_start_and_end(self):
        schedule = "cosine"
        warmup_ratio = 0.1
        total_steps = 100
        self.assertAlmostEqual(images_worker._lr_schedule_factor(0, total_steps, schedule, warmup_ratio, 0.0), 0.1)
        self.assertAlmostEqual(images_worker._lr_schedule_factor(4, total_steps, schedule, warmup_ratio, 0.0), 0.5)
        self.assertAlmostEqual(images_worker._lr_schedule_factor(9, total_steps, schedule, warmup_ratio, 0.0), 1.0)

        expected_first_cosine = 0.5 * (1.0 + math.cos(math.pi * (1 / 90)))
        self.assertAlmostEqual(
            images_worker._lr_schedule_factor(10, total_steps, schedule, warmup_ratio, 0.0),
            expected_first_cosine,
        )

        self.assertAlmostEqual(images_worker._lr_schedule_factor(0, 10, schedule, 1.0, 0.0), 0.1)
        self.assertAlmostEqual(images_worker._lr_schedule_factor(9, 10, schedule, 1.0, 0.0), 1.0)
        self.assertEqual(images_worker._lr_schedule_factor(0, total_steps, schedule, 0.001, 0.0), 1.0)

    def test_cosine_decay_to_min_lr_ratio(self):
        total_steps = 100
        min_lr_ratio = 0.2
        factors = [
            images_worker._lr_schedule_factor(step, total_steps, "cosine", 0.0, min_lr_ratio)
            for step in range(total_steps)
        ]
        self.assertGreater(factors[0], 0.999)
        self.assertLess(factors[0], 1.0)
        self.assertAlmostEqual(factors[-1], min_lr_ratio)
        for earlier, later in zip(factors, factors[1:]):
            self.assertGreaterEqual(earlier, later)

        self.assertAlmostEqual(
            images_worker._lr_schedule_factor(total_steps - 1, total_steps, "cosine", 0.0, 0.0), 0.0
        )

    def test_defaults_warmup_and_min_lr_ratio(self):
        self.assertAlmostEqual(images_worker._lr_schedule_factor(0, 100), 0.2)
        self.assertAlmostEqual(images_worker._lr_schedule_factor(4, 100), 1.0)
        self.assertAlmostEqual(images_worker._lr_schedule_factor(99, 100), 0.1)


class ResolveTrainingAdapterPathTests(unittest.TestCase):
    def test_none_and_empty_return_none(self):
        self.assertIsNone(images_worker._resolve_training_adapter_path({}, {}))
        self.assertIsNone(
            images_worker._resolve_training_adapter_path({"training_adapter_path": ""}, {"training_adapter": None})
        )

    def test_existing_safetensors_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter.safetensors"
            adapter.write_bytes(b"dummy")
            resolved = images_worker._resolve_training_adapter_path({"training_adapter_path": str(adapter)}, {})
            self.assertEqual(resolved, adapter)
            resolved_from_data = images_worker._resolve_training_adapter_path({}, {"training_adapter": str(adapter)})
            self.assertEqual(resolved_from_data, adapter)

    def test_missing_file_raises_domain_error(self):
        with mock.patch.object(images_worker, "resolve_model_files", return_value=[]):
            with self.assertRaises(images_worker.DomainError):
                images_worker._resolve_training_adapter_path({"training_adapter_path": "/nonexistent/adapter.safetensors"}, {})


class ApplyTrainingAdapterTests(unittest.TestCase):
    def test_load_fuse_unload_order(self):
        calls = []

        class FakePipe:
            transformer = object()

            def load_lora_weights(self, *args, **kwargs):
                calls.append(("load_lora_weights", args, kwargs))

            def fuse_lora(self, **kwargs):
                calls.append(("fuse_lora", kwargs))

            def unload_lora_weights(self):
                calls.append(("unload_lora_weights",))

        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter.safetensors"
            adapter.write_bytes(b"dummy")
            state = {"transformer.foo.lora_A.weight": "tensor"}
            result = images_worker._apply_training_adapter(
                FakePipe(), adapter, scale=0.75, load_file_fn=lambda path: state
            )

        self.assertEqual(result, str(adapter))
        self.assertEqual(
            calls,
            [
                ("load_lora_weights", (state,), {"adapter_name": "training_adapter"}),
                ("fuse_lora", {"lora_scale": 0.75}),
                ("unload_lora_weights",),
            ],
        )

    def test_prefix_remapping_fallback(self):
        calls = []

        class FakePipe:
            transformer = object()

            def load_lora_weights(self, state_dict, adapter_name=None):
                calls.append(dict(state_dict))
                if len(calls) == 1:
                    raise ValueError("unexpected keys")

            def fuse_lora(self, lora_scale=1.0):
                calls.append(("fuse", lora_scale))

            def unload_lora_weights(self):
                calls.append(("unload",))

        raw_state = {
            "diffusion_model.blocks.0.lora_A.weight": "a",
            "base_model.model.blocks.1.lora_B.weight": "b",
        }
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter.safetensors"
            adapter.write_bytes(b"dummy")
            images_worker._apply_training_adapter(FakePipe(), adapter, load_file_fn=lambda path: raw_state)

        self.assertEqual(calls[0], raw_state)
        self.assertEqual(
            calls[1],
            {
                "transformer.blocks.0.lora_A.weight": "a",
                "transformer.blocks.1.lora_B.weight": "b",
            },
        )
        self.assertEqual(calls[2:], [("fuse", 1.0), ("unload",)])


if __name__ == "__main__":
    unittest.main()
