import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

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


if __name__ == "__main__":
    unittest.main()
