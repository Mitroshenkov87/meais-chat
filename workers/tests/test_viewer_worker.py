import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import viewer_worker
from _meais_wire import DomainError, write_minimal_png


class ViewerVideoEncoderTests(unittest.TestCase):
    def test_av1_is_the_default_and_prefers_working_nvenc(self):
        probe = mock.Mock(return_value=True)
        self.assertEqual(
            viewer_worker.select_video_encoder(
                available={"libx264", "av1_nvenc", "libsvtav1"}, probe=probe
            ),
            "av1_nvenc",
        )
        probe.assert_called_once_with("av1_nvenc")

    def test_av1_falls_back_when_nvenc_is_missing_or_fails_probe(self):
        for available, probe_result in (
            ({"libsvtav1"}, True),
            ({"av1_nvenc", "libsvtav1"}, False),
        ):
            with self.subTest(available=available, probe_result=probe_result):
                self.assertEqual(
                    viewer_worker.select_video_encoder(
                        "av1", available, mock.Mock(return_value=probe_result)
                    ),
                    "libsvtav1",
                )

    def test_hevc_is_explicit_and_has_a_clean_av1_fallback(self):
        self.assertEqual(
            viewer_worker.select_video_encoder(
                "hevc", {"hevc_nvenc", "libsvtav1"}, mock.Mock(return_value=True)
            ),
            "hevc_nvenc",
        )
        self.assertEqual(
            viewer_worker.select_video_encoder(
                "hevc", {"libsvtav1"}, mock.Mock(return_value=True)
            ),
            "libsvtav1",
        )
        with self.assertRaisesRegex(DomainError, "AV1 fallback"):
            viewer_worker.select_video_encoder("hevc", set(), mock.Mock(return_value=True))

    def test_encoder_arguments_never_use_software_h264(self):
        for codec in ("av1_nvenc", "libsvtav1", "hevc_nvenc"):
            args = viewer_worker._video_encoder_args(codec)
            self.assertIn(codec, args)
            self.assertNotIn("libx264", args)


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
