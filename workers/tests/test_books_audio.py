import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import books_worker


class BooksVoiceAudioTests(unittest.TestCase):
    def test_voice_dataset_accepts_flac_opus_and_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            voice = Path(directory)
            for extension in (".wav", ".flac", ".opus"):
                (voice / ("07-001" + extension)).write_bytes(b"encoded input")
                (voice / "07-001.txt").write_text("Actor transcript", encoding="utf-8")
                self.assertEqual(
                    books_worker._voice_dataset(voice),
                    [(voice / ("07-001" + extension), "Actor transcript")],
                )
                (voice / ("07-001" + extension)).unlink()
            (voice / "ref_sample.flac").write_bytes(b"encoded reference")
            self.assertEqual(books_worker._find_ref_sample(voice), voice / "ref_sample.flac")

    def test_compressed_reference_is_normalized_to_24_khz_stereo_wav(self):
        for extension in (".flac", ".opus"):
            with self.subTest(extension=extension), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                reference = root / ("actor" + extension)
                output = root / "normalized" / "actor.wav"
                reference.write_bytes(b"encoded input")
                output.parent.mkdir(parents=True)

                def decode(arguments, **kwargs):
                    with wave.open(arguments[-1], "wb") as writer:
                        writer.setnchannels(2)
                        writer.setsampwidth(2)
                        writer.setframerate(24_000)
                        writer.writeframes(np.zeros(48_000, dtype="<i2").tobytes())
                    return mock.Mock(returncode=0)

                with mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"), mock.patch(
                    "subprocess.run", side_effect=decode
                ) as run:
                    self.assertEqual(books_worker._normalize_ref_audio(reference, output.parent), output)
                with wave.open(str(output), "rb") as reader:
                    self.assertEqual(reader.getframerate(), 24_000)
                    self.assertEqual(reader.getnchannels(), 2)
                arguments = run.call_args.args[0]
                self.assertIn("-ar", arguments)
                self.assertEqual(arguments[arguments.index("-ar") + 1], "24000")
                self.assertIn("-ac", arguments)
                self.assertEqual(arguments[arguments.index("-ac") + 1], "2")

    def test_adapter_keeps_original_reference_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for extension in (".wav", ".flac", ".opus"):
                source = root / ("sample" + extension)
                source.write_bytes(b"voice data")
                stored = books_worker._store_voice_reference(source, root)
                self.assertEqual(stored.name, "ref_sample" + extension)
                self.assertEqual(stored.read_bytes(), b"voice data")
                source.unlink()


    def test_condition_synth_samples_removes_dc_fades_edges_and_pads_tail(self):
        sr = 24_000
        raw = np.full(sr // 2, 0.35, dtype=np.float32) + 0.25 * np.sin(
            np.linspace(0, 100, sr // 2, dtype=np.float32)
        )
        out = books_worker._condition_synth_samples(raw, sr)
        self.assertEqual(len(out), len(raw) + int(sr * 0.060))
        self.assertLess(abs(float(out[0])), 1e-4)
        self.assertLess(abs(float(out[len(raw) - 1])), 1e-4)
        self.assertTrue(np.allclose(out[len(raw):], 0.0))

    def test_adapter_reference_text_reads_training_meta(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "training_meta.json").write_text(
                '{"ref_sample_text": "Привет, мир!"}', encoding="utf-8"
            )
            self.assertEqual(books_worker._adapter_reference_text(root), "Привет, мир!")


if __name__ == "__main__":
    unittest.main()
