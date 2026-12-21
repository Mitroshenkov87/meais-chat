import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import viewer_worker
from _meais_wire import DomainError, write_minimal_png


class ViewerWorkerMissingModelTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.input = self.root / "input.png"
        write_minimal_png(self.input, width=1, height=1)

    def tearDown(self):
        self.temporary.cleanup()

    def test_missing_enlarge_model_fails_without_an_output_file(self):
        output = self.root / "enlarged.png"
        with mock.patch.object(viewer_worker, "_model_runner", return_value=None):
            with self.assertRaisesRegex(DomainError, "missing-enlarge.*no output was written"):
                viewer_worker.enlarge("request", {
                    "input_path": str(self.input),
                    "output_path": str(output),
                    "model_id": "missing-enlarge",
                })
        self.assertFalse(output.exists())

    def test_missing_clarity_model_fails_without_an_output_file(self):
        for media_kind in ("image", "video"):
            for input_exists in (True, False):
                with self.subTest(media_kind=media_kind, input_exists=input_exists):
                    input_path = self.input if input_exists else self.root / f"missing-{media_kind}"
                    extension = "png" if media_kind == "image" else "mp4"
                    output = self.root / f"clarity-{media_kind}-{input_exists}.{extension}"
                    with mock.patch.object(viewer_worker, "_model_runner", return_value=None):
                        with self.assertRaisesRegex(DomainError, "missing-clarity.*no output was written"):
                            viewer_worker.clarity("request", {
                                "input_path": str(input_path),
                                "output_path": str(output),
                                "media_kind": media_kind,
                                "model_id": "missing-clarity",
                            })
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
