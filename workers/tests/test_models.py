import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from workers._meais_models import resolve_model_dir


class ModelResolutionTests(unittest.TestCase):
    def test_variant_is_resolved_only_from_its_own_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            other = root / "z-image-turbo"
            other.mkdir()
            descriptor = {
                "id": "z-image-turbo-bf16-16gb",
                "files": [],
            }
            (other / "meais-model.json").write_text(json.dumps(descriptor), encoding="utf-8")
            with mock.patch.dict("os.environ", {"MEAIS_MODELS_DIR": directory}):
                self.assertIsNone(resolve_model_dir("z-image-turbo-bf16-16gb"))
                direct = root / "z-image-turbo-bf16-16gb"
                direct.mkdir()
                (direct / "meais-model.json").write_text(json.dumps(descriptor), encoding="utf-8")
                self.assertEqual(resolve_model_dir("z-image-turbo-bf16-16gb"), direct)


if __name__ == "__main__":
    unittest.main()
