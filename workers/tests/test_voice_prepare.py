import array
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _meais_models
import books_worker


def _write_synthetic_tone(path, duration, period, tone_sec, codec_args):
    rate = 24000
    total_frames = int(duration * rate)
    period_frames = int(period * rate)
    tone_frames = int(tone_sec * rate)
    samples = array.array(
        "f",
        (
            0.35 * math.sin(2.0 * math.pi * 330.0 * i / rate) if (i % period_frames) < tone_frames else 0.0
            for i in range(total_frames)
        ),
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0",
            *codec_args, str(path),
        ],
        input=samples.tobytes(),
        check=True,
    )


def _ffprobe_stream(path):
    completed = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,sample_rate,channels",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(completed.stdout)["streams"]
    assert streams, f"no audio stream in {path}"
    return streams[0]


class VoicePrepareTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg and ffprobe required")
    def test_slicing_transcription_and_skip_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "long_source.mp3"
            _write_synthetic_tone(source, 42.0, 5.0, 3.5, ["-ac", "1", "-c:a", "libmp3lame"])
            output_dir = root / "dataset"
            calls = []

            def fake_asr(clip_path, asr_model="mirror-qwen3-asr-0.6b", language="ru"):
                calls.append((Path(clip_path).name, asr_model, language))
                return f"Расшифровка клипа {Path(clip_path).stem}"

            with mock.patch.object(books_worker, "emit_progress"), \
                    mock.patch.object(books_worker, "_transcribe_clip", side_effect=fake_asr):
                result, artifacts = books_worker.dispatch(
                    str(uuid.uuid4()),
                    "books.voice_prepare",
                    {
                        "input_path": str(source),
                        "output_dir": str(output_dir),
                        "min_sec": 4.0,
                        "max_sec": 12.0,
                        "target_minutes": 0.5,
                        "language": "ru",
                    },
                    {},
                )

            self.assertGreaterEqual(result["clips_count"], 1)
            self.assertEqual(result["clips_count"], result["transcribed_count"])
            self.assertEqual(result["skipped_count"], 0)
            self.assertEqual(result["transcribed_count"], len(calls))
            self.assertGreater(result["total_seconds"], 0.0)
            self.assertLess(result["total_seconds"], 42.0)
            self.assertTrue(Path(result["metadata_csv"]).is_file())
            self.assertTrue(artifacts)
            self.assertEqual(result["artifacts"], artifacts)
            self.assertEqual(list(output_dir.glob("*.wav")), [])

            for record in result["clips"]:
                clip_path = Path(record["audio"])
                self.assertEqual(clip_path.suffix, ".flac")
                self.assertTrue(clip_path.is_file())
                stream = _ffprobe_stream(clip_path)
                self.assertEqual(stream["codec_name"], "flac")
                self.assertEqual(int(stream["sample_rate"]), 24000)
                self.assertEqual(int(stream["channels"]), 1)
                sidecar = clip_path.with_suffix(".txt")
                self.assertTrue(sidecar.read_text(encoding="utf-8").strip())

            with open(result["metadata_csv"], "r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0], ["audio", "text", "duration_sec", "language"])
            self.assertEqual(len(rows) - 1, result["clips_count"])

            # Preserve existing clips and non-empty sidecars when force=False.
            first_txt = Path(result["clips"][0]["transcript"])
            first_txt.write_text("Сохранённый текст", encoding="utf-8")
            second_txt = Path(result["clips"][1]["transcript"]) if result["clips_count"] > 1 else None
            if second_txt is not None:
                second_txt.unlink()
            calls.clear()

            with mock.patch.object(books_worker, "emit_progress"), \
                    mock.patch.object(books_worker, "_transcribe_clip", side_effect=fake_asr) as mocked:
                preserved, _ = books_worker.voice_prepare(
                    str(uuid.uuid4()),
                    {
                        "input_path": str(source),
                        "output_dir": str(output_dir),
                        "min_sec": 4.0,
                        "max_sec": 12.0,
                        "target_minutes": 0.5,
                        "force": False,
                    },
                    {},
                )

            self.assertEqual(preserved["clips_count"], result["clips_count"])
            self.assertEqual(first_txt.read_text(encoding="utf-8"), "Сохранённый текст")
            self.assertGreaterEqual(preserved["skipped_count"], 1)
            self.assertEqual(preserved["transcribed_count"], 1 if second_txt is not None else 0)
            self.assertEqual(mocked.call_count, preserved["transcribed_count"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg and ffprobe required")
    def test_in_place_folder_preparation_slices_raw_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            _write_synthetic_tone(
                folder / "recording.mp3", 26.0, 5.0, 3.5,
                ["-ac", "1", "-c:a", "libmp3lame"],
            )
            with mock.patch.object(books_worker, "emit_progress"), \
                    mock.patch.object(books_worker, "_transcribe_clip", return_value="Текст фразы") as asr:
                result, _ = books_worker.voice_prepare(
                    str(uuid.uuid4()),
                    {
                        "input_path": str(folder),
                        "output_dir": str(folder),
                        "min_sec": 4.0,
                        "max_sec": 12.0,
                        "target_minutes": 1.0,
                    },
                    {},
                )
                self.assertGreaterEqual(result["clips_count"], 1)
                self.assertEqual(asr.call_count, result["clips_count"])
                # Second run without force preserves the generated clips in place.
                preserved, _ = books_worker.voice_prepare(
                    str(uuid.uuid4()),
                    {"input_path": str(folder), "output_dir": str(folder)},
                    {},
                )
                self.assertEqual(preserved["clips_count"], result["clips_count"])
                self.assertEqual(preserved["skipped_count"], result["clips_count"])
                self.assertEqual(asr.call_count, result["clips_count"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg and ffprobe required")
    def test_short_input_file_converted_directly_to_flac(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "short.opus"
            _write_synthetic_tone(source, 3.0, 5.0, 3.0, ["-ar", "24000", "-ac", "1", "-c:a", "libopus"])
            out = root / "out"
            with mock.patch.object(books_worker, "emit_progress"), \
                    mock.patch.object(books_worker, "_transcribe_clip", return_value="Короткая фраза"):
                result, _ = books_worker.voice_prepare(
                    str(uuid.uuid4()), {"input_path": str(source), "output_dir": str(out)}, {}
                )
            self.assertEqual(result["clips_count"], 1)
            clip = Path(result["clips"][0]["audio"])
            self.assertEqual(clip.suffix, ".flac")
            stream = _ffprobe_stream(clip)
            self.assertEqual(int(stream["sample_rate"]), 24000)
            self.assertEqual(int(stream["channels"]), 1)
            self.assertEqual(clip.with_suffix(".txt").read_text(encoding="utf-8"), "Короткая фраза")
            self.assertFalse(list(out.glob("*.wav")))

    def test_voice_prepare_with_mocked_ffmpeg_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.wav"
            source.write_bytes(b"fake audio")
            output_dir = root / "dataset"
            encoded = []
            durations = {source.resolve(): 25.0}

            def fake_encode(ffmpeg, src, start, duration, destination):
                encoded.append((src, start, duration, destination.name))
                durations[destination.resolve()] = duration
                destination.write_bytes(b"fLaC")

            def fake_probe(path):
                return durations[Path(path).resolve()]

            data = {
                "input_path": str(source),
                "output_dir": str(output_dir),
                "min_sec": 4.0,
                "max_sec": 10.0,
                "target_minutes": 1.0,
                "language": "ru",
            }

            with mock.patch.object(books_worker.shutil, "which", return_value="/usr/bin/ffmpeg"), \
                    mock.patch.object(books_worker, "_probe_duration_seconds", side_effect=fake_probe), \
                    mock.patch.object(books_worker, "_silence_cut_points", return_value=[7.5, 15.0]) as silence, \
                    mock.patch.object(books_worker, "_encode_voice_clip", side_effect=fake_encode) as encode, \
                    mock.patch.object(books_worker, "emit_progress"), \
                    mock.patch.object(
                        books_worker, "_transcribe_clip",
                        side_effect=lambda clip_path, asr_model="m", language="ru": f"Текст {Path(clip_path).stem}",
                    ) as asr:
                result, _ = books_worker.dispatch(
                    str(uuid.uuid4()), "books.voice_prepare", data, {}
                )

                self.assertEqual(result["clips_count"], 3)
                self.assertEqual(result["transcribed_count"], 3)
                self.assertEqual(result["skipped_count"], 0)
                silence.assert_called_once_with(source)
                self.assertEqual(encode.call_count, 3)
                self.assertEqual(
                    [(call[0], call[1], call[2]) for call in encoded],
                    [(source, 0.0, 7.5), (source, 7.5, 7.5), (source, 15.0, 10.0)],
                )
                self.assertEqual(asr.call_count, 3)
                self.assertEqual(result["total_seconds"], 25.0)

                for record in result["clips"]:
                    clip_path = Path(record["audio"])
                    self.assertEqual(clip_path.suffix, ".flac")
                    self.assertTrue(clip_path.is_file())
                    sidecar = clip_path.with_suffix(".txt")
                    self.assertEqual(sidecar.read_text(encoding="utf-8"), record["text"])

                with open(result["metadata_csv"], "r", encoding="utf-8", newline="") as handle:
                    rows = list(csv.reader(handle))
                self.assertEqual(rows[0], ["audio", "text", "duration_sec", "language"])
                self.assertEqual(rows[1:], [
                    ["clip_0001.flac", "Текст clip_0001", "7.500", "ru"],
                    ["clip_0002.flac", "Текст clip_0002", "7.500", "ru"],
                    ["clip_0003.flac", "Текст clip_0003", "10.000", "ru"],
                ])

                first_txt = Path(result["clips"][0]["transcript"])
                second_txt = Path(result["clips"][1]["transcript"])
                first_txt.write_text("Сохранённый текст", encoding="utf-8")
                second_txt.unlink()
                asr.reset_mock()

                preserved, _ = books_worker.voice_prepare(
                    str(uuid.uuid4()), {**data, "force": False}, {}
                )

                self.assertEqual(encode.call_count, 3)
                silence.assert_called_once_with(source)
                self.assertEqual(preserved["clips_count"], 3)
                self.assertEqual(preserved["skipped_count"], 2)
                self.assertEqual(preserved["transcribed_count"], 1)
                self.assertEqual(asr.call_count, 1)
                self.assertEqual(first_txt.read_text(encoding="utf-8"), "Сохранённый текст")
                self.assertEqual(second_txt.read_text(encoding="utf-8"), "Текст clip_0002")

                with open(preserved["metadata_csv"], "r", encoding="utf-8", newline="") as handle:
                    rows = list(csv.reader(handle))
                self.assertEqual([row[1] for row in rows[1:]], [
                    "Сохранённый текст", "Текст clip_0002", "Текст clip_0003",
                ])


class VoiceMdlManifestTests(unittest.TestCase):
    def test_voice_train_writes_valid_manifest_and_resolves(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_root = root / "models"
            adapter_dir = root / "training" / "voice-lora"
            adapter_dir.mkdir(parents=True)
            out_dir = root / "training-out"

            def fake_train(_request_id, _data, _model_id, _manifest):
                (adapter_dir / "adapter_model.safetensors").write_bytes(b"\x00\x01weights" * 100)
                (adapter_dir / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
                (adapter_dir / "sub").mkdir(exist_ok=True)
                (adapter_dir / "sub" / "extra.bin").write_bytes(b"extra")
                adapter_file = adapter_dir / "adapter_model.safetensors"
                return adapter_dir, adapter_file, [0.5, 0.2]

            with mock.patch.dict("os.environ", {"MEAIS_MODELS_DIR": str(models_root)}, clear=False), \
                    mock.patch.object(books_worker, "_train_voice_model", side_effect=fake_train):
                result, artifacts = books_worker.voice_train(
                    str(uuid.uuid4()),
                    {
                        "dataset": str(root),
                        "voice_id": "My Voice LoRA",
                        "output_dir": str(out_dir),
                        "base_model_id": "mirror-qwen3-tts-12hz-1.7b-base",
                    },
                    {},
                )
                model_dir = Path(result["mdl_model_dir"])
                manifest_path = Path(result["mdl_manifest_path"])
                self.assertEqual(model_dir.parent, models_root)
                self.assertTrue(manifest_path.is_file())
                self.assertIn(str(manifest_path), artifacts)

                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self.assertEqual(manifest["schema"], "meais-model/1")
                self.assertEqual(manifest["kind"], "lora")
                self.assertEqual(manifest["id"], model_dir.name)
                self.assertTrue(_meais_models.valid_model_id(manifest["id"]))
                self.assertEqual(set(manifest), {
                    "schema", "id", "name", "version", "description", "kind",
                    "license", "files", "tags", "metadata",
                })

                expected_files = {
                    path.relative_to(model_dir).as_posix(): path
                    for path in model_dir.rglob("*")
                    if path.is_file() and path.name != "meais-model.json"
                }
                self.assertEqual({item["path"] for item in manifest["files"]}, set(expected_files))
                for item in manifest["files"]:
                    file_path = expected_files[item["path"]]
                    self.assertEqual(item["size_bytes"], file_path.stat().st_size)
                    self.assertEqual(
                        item["sha256"], hashlib.sha256(file_path.read_bytes()).hexdigest()
                    )

                resolved = _meais_models.resolve_model_dir(manifest["id"])
                self.assertEqual(resolved, model_dir)
                files = _meais_models.resolve_model_files(manifest["id"])
                self.assertTrue(files)


if __name__ == "__main__":
    unittest.main()
