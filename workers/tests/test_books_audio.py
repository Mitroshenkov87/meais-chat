import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import books_worker
from _meais_wire import DomainError


class FakeSpeakerTensor:
    def __init__(self, name, device="cpu", dtype="bfloat16"):
        self.name = name
        self.device = device
        self.dtype = dtype
        self.ndim = 1

    def numel(self):
        return 4

    def to(self, device, dtype):
        self.device = device
        self.dtype = dtype
        return self


class CentroidCloneModel:
    def __init__(self):
        self.original_embedding = FakeSpeakerTensor("reference", device="cuda")
        self.prompt_item = types.SimpleNamespace(
            ref_code="reference-code",
            ref_spk_embedding=self.original_embedding,
            x_vector_only_mode=False,
            icl_mode=True,
            ref_text="Reference transcript",
        )
        self.generated_prompt = None

    def create_voice_clone_prompt(self, **_kwargs):
        return [self.prompt_item]

    def generate_voice_clone(self, **kwargs):
        self.generated_prompt = kwargs["voice_clone_prompt"]
        return [[0.1]], 24000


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

    def test_compressed_reference_is_normalized_to_24_khz_mono_wav(self):
        for extension in (".flac", ".opus"):
            with self.subTest(extension=extension), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                reference = root / ("actor" + extension)
                output = root / "normalized" / "actor.wav"
                reference.write_bytes(b"encoded input")
                output.parent.mkdir(parents=True)

                def decode(arguments, **kwargs):
                    with wave.open(arguments[-1], "wb") as writer:
                        writer.setnchannels(1)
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
                    self.assertEqual(reader.getnchannels(), 1)
                arguments = run.call_args.args[0]
                self.assertIn("-ar", arguments)
                self.assertEqual(arguments[arguments.index("-ar") + 1], "24000")
                self.assertIn("-ac", arguments)
                self.assertEqual(arguments[arguments.index("-ac") + 1], "1")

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


    def test_tts_token_cap_scales_with_text_and_respects_explicit_values(self):
        self.assertEqual(books_worker._tts_max_new_tokens(""), 144)
        self.assertEqual(books_worker._tts_max_new_tokens("x" * 100), 286)
        self.assertEqual(books_worker._tts_max_new_tokens("x" * 300), 786)
        self.assertLessEqual(books_worker._tts_max_new_tokens("x" * 300) / 12, 90)
        self.assertEqual(books_worker._tts_max_new_tokens("x" * 10_000), 2048)

        class RecordingTts:
            def __init__(self):
                self.kwargs = None

            def generate(self, **kwargs):
                self.kwargs = kwargs
                return np.zeros(100, dtype=np.float32), 24_000

        for data, expected in [({}, 286), ({"max_new_tokens": 512}, 512), ({"parameters": {"max_new_tokens": 4096}}, 2048)]:
            with self.subTest(data=data):
                model = RecordingTts()
                books_worker._generate_with_references(model, data, "x" * 100, "English", [])
                self.assertEqual(model.kwargs["max_new_tokens"], expected)

    def test_trailing_silence_trimmer_preserves_speech_and_short_tail(self):
        sr = 24_000
        speech = np.full(sr, 0.2, dtype=np.float32)
        for silence_seconds in (0.5, 1.5):
            with self.subTest(unchanged_seconds=silence_seconds):
                samples = np.concatenate([speech, np.zeros(int(sr * silence_seconds), dtype=np.float32)])
                trimmed = books_worker._trim_trailing_silence(samples, sr)
                self.assertEqual(len(trimmed), len(samples))

        samples = np.concatenate([speech, np.zeros(sr * 200, dtype=np.float32)])
        trimmed = books_worker._trim_trailing_silence(samples, sr)
        self.assertEqual(len(trimmed), sr + int(sr * 0.25))
        np.testing.assert_array_equal(trimmed[:sr], speech)
        self.assertTrue(np.all(trimmed[sr:] == 0.0))

        all_silence = books_worker._trim_trailing_silence(np.zeros(sr * 3, dtype=np.float32), sr)
        self.assertEqual(len(all_silence), int(sr * 0.25))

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
    def test_language_defaults_and_training_step_plan(self):
        self.assertEqual(
            books_worker._default_tts_model("ru"),
            "mirror-qwen3-tts-12hz-1.7b-ru-stress-cf",
        )
        self.assertEqual(
            books_worker._default_tts_model("en"),
            "mirror-qwen3-tts-12hz-1.7b-base",
        )
        self.assertNotIn("0.6b", books_worker._default_tts_model("ru"))
        self.assertEqual(books_worker._training_step_plan(30, 0, 2, 8), (4096, 512))
        self.assertEqual(books_worker._training_step_plan(30, 100, 2, 8), (100, 13))
        total, optimizer_steps = books_worker._training_step_plan(5000, 0, 2, 8)
        self.assertGreaterEqual(total, 5000)
        self.assertGreaterEqual(optimizer_steps, 512)

    def test_voice_centroid_selects_closest_reference_clip(self):
        rows = [(Path(f"clip-{index}.wav"), f"text {index}") for index in range(3)]
        embeddings = iter([
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.9, 0.1], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
        ])
        with mock.patch.object(books_worker, "read_audio_samples", return_value=(np.zeros(72000, dtype=np.float32), 24000)), \
                mock.patch.object(books_worker, "_voice_embedding", side_effect=lambda *_args: next(embeddings)):
            centroid, reference_index = books_worker._voice_centroid(object(), rows, "cpu", "float32")
        self.assertEqual(reference_index, 1)
        self.assertEqual(centroid.shape, (2,))

    def test_speaker_centroid_is_used_for_adapter_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ref_sample.wav").write_bytes(b"reference")
            (root / "speaker_centroid.safetensors").write_bytes(b"tensor")
            (root / "training_meta.json").write_text(
                '{"ref_sample_text":"Reference transcript"}', encoding="utf-8"
            )
            centroid = FakeSpeakerTensor("centroid")
            torch = types.ModuleType("torch")
            torch.isfinite = lambda _value: types.SimpleNamespace(all=lambda: True)
            safetensors = types.ModuleType("safetensors")
            safetensors_torch = types.ModuleType("safetensors.torch")
            safetensors_torch.load_file = mock.Mock(return_value={"speaker_embedding": centroid})
            model = CentroidCloneModel()
            with mock.patch.dict(sys.modules, {
                "torch": torch,
                "safetensors": safetensors,
                "safetensors.torch": safetensors_torch,
            }), mock.patch.object(books_worker, "resolve_model_dir", return_value=root), \
                    mock.patch.object(books_worker, "emit_progress"):
                result = books_worker._generate_with_references(
                    model,
                    {"language": "ru", "voice_model_id": "voice"},
                    "Текст",
                    "Russian",
                    [],
                    request_id="request",
                )

            self.assertEqual(result[1], 24000)
            item = model.generated_prompt[0]
            self.assertIs(item.ref_spk_embedding, centroid)
            self.assertEqual((centroid.device, centroid.dtype), ("cuda", "bfloat16"))
            self.assertIsNone(item.ref_code)
            self.assertTrue(item.x_vector_only_mode)
            self.assertFalse(item.icl_mode)
            self.assertIsNone(item.ref_text)

    def test_unreadable_speaker_centroid_falls_back_to_reference_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "ref_sample.wav").write_bytes(b"reference")
            (root / "speaker_centroid.safetensors").write_bytes(b"corrupt")
            (root / "training_meta.json").write_text(
                '{"ref_sample_text":"Reference transcript"}', encoding="utf-8"
            )
            torch = types.ModuleType("torch")
            safetensors = types.ModuleType("safetensors")
            safetensors_torch = types.ModuleType("safetensors.torch")
            safetensors_torch.load_file = mock.Mock(side_effect=ValueError("invalid tensor"))
            model = CentroidCloneModel()
            with mock.patch.dict(sys.modules, {
                "torch": torch,
                "safetensors": safetensors,
                "safetensors.torch": safetensors_torch,
            }), mock.patch.object(books_worker, "resolve_model_dir", return_value=root), \
                    mock.patch.object(books_worker, "emit_log") as log:
                books_worker._generate_with_references(
                    model,
                    {"language": "ru", "voice_model_id": "voice"},
                    "Текст",
                    "Russian",
                    [],
                    request_id="request",
                )

            item = model.generated_prompt[0]
            self.assertIs(item.ref_spk_embedding, model.original_embedding)
            self.assertEqual(item.ref_code, "reference-code")
            self.assertFalse(item.x_vector_only_mode)
            self.assertTrue(item.icl_mode)
            self.assertEqual(item.ref_text, "Reference transcript")
            self.assertIn("falling back to the reference clip", log.call_args.args[2])

    def test_voice_adapter_manifest_base_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "meais-model.json").write_text(
                '{"metadata":{"base_model":"mirror-qwen3-tts-12hz-1.7b-base"}}',
                encoding="utf-8",
            )
            with mock.patch.object(books_worker, "has_package", return_value=True), \
                    mock.patch.object(books_worker, "resolve_model_files", return_value=[root / "adapter.safetensors"]), \
                    mock.patch.object(books_worker, "resolve_model_dir", return_value=root):
                with self.assertRaisesRegex(DomainError, "voice LoRA/base model mismatch.*1.7b-base.*ru-stress-cf"):
                    books_worker._apply_voice_adapter(object(), {
                        "voice_model_id": "voice-a",
                        "model_id": "mirror-qwen3-tts-12hz-1.7b-ru-stress-cf",
                    })


if __name__ == "__main__":
    unittest.main()
