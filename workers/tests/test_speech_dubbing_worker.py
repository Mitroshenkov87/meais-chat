import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import books_worker
import dubbing_worker
from _meais_wire import DomainError, ModelMissing


class VoiceDesignModel:
    tts_model_type = "voice_design"

    def __init__(self):
        self.calls = []

    def generate_voice_clone(self, **_kwargs):
        raise AssertionError("cloning must not run for a voice-design model")

    def generate_voice_design(self, text, language, instruct):
        self.calls.append((text, language, instruct))
        return [[0.1, -0.1]], 24000


class BaseCloneModel:
    tts_model_type = "base"

    def __init__(self):
        self.prompt_calls = []
        self.clone_calls = []

    def create_voice_clone_prompt(self, **kwargs):
        self.prompt_calls.append(kwargs)
        return kwargs

    def generate_voice_clone(self, **kwargs):
        self.clone_calls.append(kwargs)
        return [[0.1, -0.1]], 24000

    def generate_voice_design(self, **_kwargs):
        raise AssertionError("base models must not use voice design")


class BooksTtsTests(unittest.TestCase):
    def test_voice_design_supplies_language_aware_narration(self):
        for language, expected in (("en", "English"), ("ru", "Russian")):
            model = VoiceDesignModel()
            with self.subTest(language=language):
                result = books_worker._generate_tts(model, {"language": language}, "Read this")
                self.assertEqual(result[1], 24000)
                self.assertEqual(model.calls[0][1], expected)
                self.assertIn("narrator", model.calls[0][2])

    def test_custom_voice_is_used_only_by_custom_voice_models(self):
        class Model:
            tts_model_type = "custom_voice"

            def generate_voice_design(self, **_kwargs):
                raise AssertionError("voice design must not be called")

            def get_supported_speakers(self):
                return ["Vivian", "Ryan"]

            def generate_custom_voice(self, text, language, speaker, instruct):
                return (text, language, speaker, instruct)

        result = books_worker._generate_tts(Model(), {"language": "en"}, "Hello")
        self.assertEqual(result[2], "Ryan")

    def test_base_model_without_reference_uses_voices_ru_sample_and_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "voices-ru"
            voice = root / "noa"
            voice.mkdir(parents=True)
            (voice / "ref_sample.wav").write_bytes(b"reference audio")
            (voice / "voice.json").write_text('{"ref_sample_text":"Reference transcript"}', encoding="utf-8")
            model = BaseCloneModel()
            with mock.patch.object(books_worker, "resolve_model_dir", side_effect=lambda model_id: root if model_id == "voices-ru" else None), \
                    mock.patch.object(books_worker, "emit_progress") as progress:
                result = books_worker._generate_tts(model, {"language": "ru"}, "Текст", request_id="request")
            prompt = model.prompt_calls[0]
            self.assertEqual(prompt["ref_audio"], str(voice / "ref_sample.wav"))
            self.assertEqual(prompt["ref_text"], "Reference transcript")
            self.assertFalse(prompt["x_vector_only_mode"])
            self.assertEqual(result[1], 24000)
            self.assertIn("voices-ru/noa", progress.call_args.args[3])

    def test_base_model_without_reference_text_uses_x_vector_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "voices-ru"
            voice = root / "noa"
            voice.mkdir(parents=True)
            (voice / "ref_sample.wav").write_bytes(b"reference audio")
            model = BaseCloneModel()
            with mock.patch.object(books_worker, "resolve_model_dir", return_value=root):
                books_worker._generate_tts(model, {"language": "en"}, "Text")
            self.assertTrue(model.prompt_calls[0]["x_vector_only_mode"])

    def test_base_model_without_voices_ru_has_a_clear_error(self):
        model = BaseCloneModel()
        with mock.patch.object(books_worker, "resolve_model_dir", return_value=None):
            with self.assertRaisesRegex(DomainError, "install voices-ru or supply a reference audio"):
                books_worker._generate_tts(model, {"language": "en"}, "Hello")
        self.assertFalse(model.clone_calls)

    def test_missing_books_tts_model_does_not_write_silence(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "speech.wav"
            with mock.patch.object(books_worker, "_load_tts", return_value=None):
                with self.assertRaisesRegex(DomainError, "no output was written"):
                    books_worker.synthesize(
                        "00000000-0000-0000-0000-000000000001",
                        {"text": "Hello", "output_path": str(output)},
                    )
            self.assertFalse(output.exists())

    def test_reference_audio_still_uses_voice_cloning(self):
        class Model:
            def __init__(self):
                self.clone_calls = []

            def create_voice_clone_prompt(self, **kwargs):
                return {"prompt": kwargs}

            def generate_voice_clone(self, **kwargs):
                self.clone_calls.append(kwargs)
                return [[0.2]], 24000

        model = Model()
        books_worker._generate_tts(
            model,
            {"language": "en", "reference_audio": ["reference.wav"], "reference_text": "Reference"},
            "Hello",
        )
        self.assertEqual(model.clone_calls[0]["voice_clone_prompt"]["prompt"]["ref_audio"], "reference.wav")

    def test_no_generation_api_has_a_clear_error(self):
        with self.assertRaisesRegex(DomainError, "no usable speech generation path"):
            books_worker._generate_tts(object(), {"language": "en"}, "Hello")


class BooksWorkerMissingModelTests(unittest.TestCase):
    def test_missing_ruaccent_fails_instead_of_returning_baseline_text(self):
        with mock.patch.object(books_worker, "_model_accentuate", return_value=None):
            with self.assertRaisesRegex(DomainError, "missing-ruaccent.*ruaccent package and model files"):
                books_worker.accentuate({"text": "Привет", "model_id": "missing-ruaccent"})

    def test_missing_voice_training_runtime_fails_without_a_dry_run_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "clip.wav").write_bytes(b"audio is not read before model loading")
            (dataset / "clip.txt").write_text("Transcript", encoding="utf-8")
            manifest = root / "voice-training.json"
            with mock.patch.object(books_worker, "force_cpu", return_value=False), \
                    mock.patch.object(books_worker, "has_torch", return_value=True), \
                    mock.patch.object(books_worker, "has_package", return_value=True), \
                    mock.patch.object(books_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                    mock.patch.object(books_worker, "_load_tts", return_value=None):
                with self.assertRaisesRegex(DomainError, "missing-voice-model.*torch, peft, qwen_tts.*no output was written"):
                    books_worker.voice_train("request", {
                        "dataset": str(dataset),
                        "model_id": "missing-voice-model",
                        "output_path": str(manifest),
                    })
            self.assertFalse(manifest.exists())


class DubbingWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        mock.patch.object(dubbing_worker, "emit_progress").start()
        mock.patch.object(dubbing_worker, "emit_log").start()

    def tearDown(self):
        mock.patch.stopall()
        self.temporary.cleanup()

    def tts_data(self):
        return {
            "segment": {
                "source_segment_id": "00000000-0000-0000-0000-000000000001",
                "speaker": "speaker-0",
                "start_ms": 0,
                "end_ms": 1000,
                "translated_text": "Hello",
            },
            "output_path": str(self.root / "speech.wav"),
            "target_language": "en",
        }

    def test_missing_tts_runtime_fails_without_a_baseline_file(self):
        with mock.patch.object(dubbing_worker, "_qwen_clone", return_value=None):
            with self.assertRaisesRegex(DomainError, "no output was written"):
                dubbing_worker.synthesize_tts("request", self.tts_data())
        self.assertFalse((self.root / "speech.wav").exists())

    def test_dubbing_without_reference_uses_voices_ru(self):
        model = BaseCloneModel()
        voices = self.root / "voices-ru"
        voice = voices / "noa"
        voice.mkdir(parents=True)
        (voice / "ref_sample.wav").write_bytes(b"reference audio")
        qwen = types.SimpleNamespace(Qwen3TTSModel=types.SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: model))
        torch = types.SimpleNamespace(bfloat16="bf16", float32="fp32")
        with mock.patch.dict(sys.modules, {"qwen_tts": qwen, "torch": torch}), \
                mock.patch.object(dubbing_worker, "force_cpu", return_value=False), \
                mock.patch.object(dubbing_worker, "has_torch", return_value=True), \
                mock.patch.object(dubbing_worker, "has_cuda", return_value=False), \
                mock.patch.object(dubbing_worker, "has_package", return_value=True), \
                mock.patch.object(dubbing_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(dubbing_worker, "resolve_model_dir", return_value=self.root), \
                mock.patch.object(books_worker, "emit_progress"), \
                mock.patch.object(books_worker, "resolve_model_dir", side_effect=lambda model_id: voices if model_id == "voices-ru" else None):
            samples, rate, _mode = dubbing_worker._qwen_clone("request", self.tts_data(), "model")
        self.assertEqual(samples, [0.1, -0.1])
        self.assertEqual(rate, 24000)
        self.assertEqual(model.prompt_calls[0]["ref_audio"], str(voice / "ref_sample.wav"))
        self.assertTrue(model.prompt_calls[0]["x_vector_only_mode"])

    def test_missing_asr_fails_instead_of_returning_speech_placeholder(self):
        with mock.patch.object(dubbing_worker, "_real_asr", return_value=None):
            with self.assertRaisesRegex(DomainError, "mirror-qwen3-asr-0.6b"):
                dubbing_worker.asr_diarize("request", {"vocals_path": str(self.root / "input.wav")})

    def test_missing_vad_does_not_return_baseline_success(self):
        with mock.patch.object(dubbing_worker, "_silero_vad", return_value=None):
            with self.assertRaisesRegex(DomainError, "no speech detection result"):
                dubbing_worker.vad("request", {"audio_path": "input.wav"})

    def test_qwen_asr_returns_real_text_and_offloads_model(self):
        class Inner:
            def __init__(self):
                self.devices = []

            def to(self, device):
                self.devices.append(device)

        class Model:
            def __init__(self):
                self.model = Inner()

            def transcribe(self, audio, language, return_time_stamps=False):
                self.audio = audio
                self.language = language
                self.return_time_stamps = return_time_stamps
                stamps = [
                    types.SimpleNamespace(text="A", start_time=0.1, end_time=0.2),
                    types.SimpleNamespace(text="real", start_time=0.2, end_time=0.3),
                    types.SimpleNamespace(text="transcript.", start_time=0.3, end_time=0.5),
                    types.SimpleNamespace(text="Another", start_time=1.0, end_time=1.1),
                    types.SimpleNamespace(text="sentence.", start_time=1.1, end_time=1.2),
                ]
                return [types.SimpleNamespace(text="A real transcript. Another sentence.", language="English", time_stamps=stamps)]

        model = Model()
        loader = types.SimpleNamespace(from_pretrained=mock.Mock(return_value=model))
        qwen = types.SimpleNamespace(Qwen3ASRModel=loader)
        torch = types.SimpleNamespace(bfloat16="bf16", float32="fp32", cuda=types.SimpleNamespace(empty_cache=lambda: None))

        def assign_speakers(_path, segments, _turns):
            for segment in segments:
                segment["speaker"] = "speaker-0"

        with mock.patch.dict(sys.modules, {"qwen_asr": qwen, "torch": torch}), \
                mock.patch.object(dubbing_worker, "force_cpu", return_value=False), \
                mock.patch.object(dubbing_worker, "has_torch", return_value=True), \
                mock.patch.object(dubbing_worker, "has_cuda", return_value=True), \
                mock.patch.object(dubbing_worker, "has_package", return_value=True), \
                mock.patch.object(dubbing_worker, "resolve_model_files", return_value=[Path("model.safetensors")]), \
                mock.patch.object(dubbing_worker, "resolve_model_dir", return_value=self.root), \
                mock.patch.object(dubbing_worker, "_duration_ms", return_value=1200), \
                mock.patch.object(dubbing_worker, "_speaker_turns", return_value=[]), \
                mock.patch.object(dubbing_worker, "_assign_speakers", side_effect=assign_speakers):
            raw, _words, info, _device, model_id, _used_diarization, _warnings = dubbing_worker._real_asr(
                "request", {"vocals_path": "input.wav", "source_language": "en"}, {}
            )
        self.assertEqual([segment["text"] for segment in raw], ["A real transcript.", "Another sentence."])
        self.assertEqual(raw[0]["start"], 0.1)
        self.assertEqual(raw[0]["end"], 0.5)
        self.assertEqual(raw[1]["start"], 1.0)
        self.assertEqual(raw[1]["end"], 1.2)
        self.assertEqual(len(raw[0]["words"]), 3)
        self.assertEqual(len(raw[1]["words"]), 2)
        self.assertEqual(info.language, "en")
        self.assertEqual(model_id, "mirror-qwen3-asr-0.6b")
        self.assertEqual(qwen.Qwen3ASRModel.from_pretrained.call_args.kwargs["dtype"], "bf16")
        self.assertEqual(qwen.Qwen3ASRModel.from_pretrained.call_args.kwargs["forced_aligner"], str(self.root))
        self.assertTrue(model.return_time_stamps)
        self.assertEqual(model.model.devices, ["cpu"])

    def test_unavailable_selected_separation_model_fails_without_outputs(self):
        vocals = self.root / "vocals.wav"
        accompaniment = self.root / "accompaniment.wav"
        with self.assertRaisesRegex(DomainError, "tiger-dnr.*no output was written"):
            dubbing_worker.stem_separate("request", {
                "model_id": "tiger-dnr",
                "input_audio": str(self.root / "source.wav"),
                "vocals_output": str(vocals),
                "accompaniment_output": str(accompaniment),
            })
        self.assertFalse(vocals.exists())
        self.assertFalse(accompaniment.exists())

    def test_no_separation_model_selected_passes_through_real_audio_without_accompaniment(self):
        source = self.root / "source.wav"
        with wave.open(str(source), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(b"\x01\x00\xff\xff" * 1600)
        vocals = self.root / "vocals.wav"
        accompaniment = self.root / "accompaniment.wav"
        with mock.patch.object(dubbing_worker, "emit_log") as log:
            output, artifacts = dubbing_worker.stem_separate("request", {
                "input_audio": str(source),
                "vocals_output": str(vocals),
                "accompaniment_output": str(accompaniment),
            })
        self.assertTrue(output["passthrough"])
        self.assertTrue(output["separation_fallback"])
        self.assertIn("TIGER-DnR separation unavailable", output["warning"])
        self.assertIn("look2hear", output["warning"])
        self.assertEqual(log.call_args.args[1], "warn")
        self.assertIn("original-audio passthrough", log.call_args.args[2])
        self.assertIsNone(output["accompaniment_path"])
        self.assertEqual(artifacts, [str(vocals)])
        self.assertFalse(accompaniment.exists())
        with wave.open(str(vocals), "rb") as audio:
            self.assertEqual(audio.getnframes(), 8820)
            self.assertNotEqual(set(audio.readframes(audio.getnframes())), {0})

    def test_generated_flac_uses_soundfile_and_legacy_wav_remains_supported(self):
        output = self.root / "speech.flac"
        soundfile = mock.Mock()
        soundfile.info.return_value = types.SimpleNamespace(frames=1200, samplerate=24000, channels=1)
        numpy = types.SimpleNamespace(
            float32="float32",
            asarray=lambda values, dtype: values,
            clip=lambda values, _minimum, _maximum: values,
        )
        with mock.patch.dict(sys.modules, {"numpy": numpy, "soundfile": soundfile}):
            info = dubbing_worker._write_audio_samples(output, [0.0, 0.25], 24000)
        write_call = soundfile.write.call_args
        self.assertIsNotNone(write_call)
        self.assertEqual(Path(write_call.args[0]).resolve(), output.resolve())
        self.assertEqual(write_call.args[1:], ([0.0, 0.25], 24000))
        self.assertEqual(write_call.kwargs, {"format": "FLAC", "subtype": "PCM_16"})
        soundfile.info.assert_called_once()
        self.assertEqual(
            Path(soundfile.info.call_args.args[0]).resolve(), output.resolve()
        )
        self.assertEqual(info["duration_ms"], 50)
        self.assertEqual(info["sample_rate"], 24000)

        legacy = self.root / "legacy.wav"
        legacy_info = dubbing_worker._write_audio_samples(legacy, [0.0, 0.25], 24000, )
        self.assertEqual(legacy_info["sample_rate"], 24000)
        with wave.open(str(legacy), "rb") as audio:
            self.assertEqual(audio.getnframes(), 2)

    def test_missing_soundfile_reports_dependency_without_writing_flac(self):
        output = self.root / "speech.flac"
        with mock.patch.dict(sys.modules, {"soundfile": None}):
            with self.assertRaises(ModelMissing):
                dubbing_worker._write_audio_samples(output, [0.0], 24000)
        self.assertFalse(output.exists())

    def test_opus_translation_uses_bf16_and_returns_model_to_cpu(self):
        class Input:
            def __init__(self, device="cpu"):
                self.device = device

            def to(self, device):
                return Input(device)

        class Tokenizer:
            @classmethod
            def from_pretrained(cls, _root, **_kwargs):
                return cls()

            def __call__(self, _texts, **_kwargs):
                return {"input_ids": Input()}

            def batch_decode(self, _generated, skip_special_tokens):
                self.skip_special_tokens = skip_special_tokens
                return ["Перевод"]

        class Model:
            load_kwargs = None

            def __init__(self):
                self.devices = []

            @classmethod
            def from_pretrained(cls, _root, **kwargs):
                cls.load_kwargs = kwargs
                cls.last = cls()
                return cls.last

            def eval(self):
                return self

            def to(self, device):
                self.devices.append(device)
                return self

            def generate(self, **_kwargs):
                return object()

        class InferenceMode:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        torch = types.SimpleNamespace(bfloat16="bf16", float32="fp32", inference_mode=InferenceMode, cuda=types.SimpleNamespace(empty_cache=lambda: None))
        transformers = types.SimpleNamespace(AutoTokenizer=Tokenizer, AutoModelForSeq2SeqLM=Model)
        with mock.patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                mock.patch.object(dubbing_worker, "has_torch", return_value=True), \
                mock.patch.object(dubbing_worker, "has_cuda", return_value=True), \
                mock.patch.object(dubbing_worker, "has_package", return_value=True), \
                mock.patch.object(dubbing_worker, "resolve_model_files", return_value=[Path("pytorch_model.bin")]), \
                mock.patch.object(dubbing_worker, "resolve_model_dir", return_value=self.root):
            output, _artifacts = dubbing_worker.translate("request", {
                "model_id": "mirror-opus-mt-en-ru",
                "source_language": "en",
                "target_language": "ru",
                "texts": ["Translation"],
            })
        self.assertEqual(output["translations"], ["Перевод"])
        self.assertEqual(Model.load_kwargs["dtype"], "bf16")
        self.assertEqual(Model.last.devices, ["cuda", "cpu"])
        self.assertEqual(output["model_id"], "mirror-opus-mt-en-ru")

    def test_opus_language_pair_selection_covers_bundled_models(self):
        self.assertEqual(dubbing_worker._opus_model_id("mirror-opus-mt-en-ru", "ru-RU", "en"), "mirror-opus-mt-ru-en")
        self.assertEqual(dubbing_worker._opus_model_id("mirror-opus-mt-en-ru", "en", "de"), "mirror-opus-mt-en-de")
        with self.assertRaisesRegex(DomainError, "fr-ru"):
            dubbing_worker._opus_model_id("mirror-opus-mt-en-ru", "fr", "ru")


class DubbingDurationAndDiarizationTests(unittest.TestCase):
    def test_flac_duration_via_ffmpeg(self):
        import shutil
        import subprocess

        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg is not available")
        with tempfile.TemporaryDirectory() as directory:
            flac_path = Path(directory) / "tone.flac"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                 "-i", "sine=frequency=440:duration=2", "-c:a", "flac", str(flac_path)],
                check=True,
            )
            duration = dubbing_worker._duration_ms(flac_path)
        self.assertNotEqual(duration, 500)
        self.assertAlmostEqual(duration, 2000, delta=50)

    def test_duration_ms_uses_soundfile_info_first(self):
        soundfile = types.SimpleNamespace(
            info=lambda _path: types.SimpleNamespace(frames=12345, samplerate=16000)
        )
        with mock.patch.dict(sys.modules, {"soundfile": soundfile}):
            self.assertEqual(
                dubbing_worker._duration_ms("nonexistent.flac"),
                round(12345 * 1000 / 16000),
            )

    def test_duration_ms_wav_and_missing_file_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "tone.wav"
            with wave.open(str(wav_path), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                audio.writeframes(b"\x00\x00" * 16000)
            self.assertEqual(dubbing_worker._duration_ms(wav_path), 1000)
            with mock.patch.dict(sys.modules, {"soundfile": None}):
                self.assertEqual(dubbing_worker._duration_ms(wav_path), 1000)
            self.assertEqual(dubbing_worker._duration_ms(Path(directory) / "missing.flac"), 500)

    def test_pyannote_runtime_error_falls_back_to_mfcc_without_aborting_asr(self):
        import numpy as np

        class WhisperModel:
            def __init__(self, *_args, **_kwargs):
                pass

            def transcribe(self, *_args, **_kwargs):
                segment = types.SimpleNamespace(
                    start=0.0, end=1.0, text="Real transcript", words=[]
                )
                return [segment], types.SimpleNamespace(language="en")

        pipeline = types.SimpleNamespace(
            from_pretrained=mock.Mock(
                side_effect=RuntimeError("pyannote-embedding checkpoint is incompatible")
            )
        )
        pyannote_audio = types.ModuleType("pyannote.audio")
        pyannote_audio.Pipeline = pipeline
        faster_whisper = types.ModuleType("faster_whisper")
        faster_whisper.WhisperModel = WhisperModel
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(sys.modules, {
                    "faster_whisper": faster_whisper,
                    "pyannote.audio": pyannote_audio,
                    "torch": types.ModuleType("torch"),
                }), \
                mock.patch.object(dubbing_worker, "force_cpu", return_value=False), \
                mock.patch.object(dubbing_worker, "has_torch", return_value=True), \
                mock.patch.object(dubbing_worker, "has_cuda", return_value=False), \
                mock.patch.object(dubbing_worker, "has_package", return_value=True), \
                mock.patch.object(dubbing_worker, "resolve_model_files", return_value=[Path("model.bin")]), \
                mock.patch.object(dubbing_worker, "resolve_model_dir", return_value=Path(directory)), \
                mock.patch.object(dubbing_worker, "read_audio_samples", return_value=(np.arange(16000) / 16000, 16000)), \
                mock.patch.object(dubbing_worker, "_duration_ms", return_value=1000), \
                mock.patch.object(dubbing_worker, "_attach_reference_clips"), \
                mock.patch.object(dubbing_worker, "emit_progress"), \
                mock.patch.object(dubbing_worker, "emit_log") as log:
            result = dubbing_worker.asr_diarize("request", {
                "vocals_path": str(Path(directory) / "vocals.wav"),
                "model_id": "faster-whisper-test",
                "source_language": "en",
            })

        self.assertEqual(result["segments"][0]["text"], "Real transcript")
        self.assertEqual(result["segments"][0]["speaker"], "speaker-0")
        self.assertEqual(result["diarization_runtime"], "mfcc_clustering")
        self.assertEqual(result["diarization_fallback"], "mfcc_clustering")
        self.assertIn("pyannote-embedding", result["warning"])
        self.assertIn("MFCC clustering", result["warning"])
        self.assertEqual(log.call_args.args[1], "warn")

    def test_secondary_model_id_resolution(self):
        self.assertEqual(
            dubbing_worker._secondary_model_id({}, {"_model_id": "mirror-qwen3-asr-0.6b"}, "diarization_model_id", "pyannote-speaker-diarization-community-1"),
            "pyannote-speaker-diarization-community-1",
        )
        self.assertEqual(
            dubbing_worker._secondary_model_id({"diarization_model_id": "pyannote-embedding"}, {"_model_id": "mirror-qwen3-asr-0.6b"}, "diarization_model_id", "default"),
            "pyannote-embedding",
        )
        self.assertEqual(
            dubbing_worker._secondary_model_id({}, {"diarization_model_id": "pyannote-embedding", "_model_id": "mirror-qwen3-asr-0.6b"}, "diarization_model_id", "default"),
            "pyannote-embedding",
        )

    def test_real_asr_and_asr_diarize_pass_default_diarization_id(self):
        import inspect

        source = inspect.getsource(dubbing_worker._real_asr)
        self.assertIn('_secondary_model_id(data, parameters, "diarization_model_id"', source)

        with tempfile.TemporaryDirectory() as directory:
            vocals = Path(directory) / "vocals.wav"
            vocals.write_bytes(b"audio")
            data = {"vocals_path": str(vocals), "source_language": "ru"}
            parameters = {"_model_id": "mirror-qwen3-asr-0.6b"}

            captured = {}

            def fake_qwen(_request_id, _data, asr_id, diar_id, aligner_id):
                captured["ids"] = (asr_id, diar_id, aligner_id)
                segment = {"start": 0.0, "end": 1.0, "text": "Привет", "words": []}
                return [segment], [], types.SimpleNamespace(language="ru"), "cpu", asr_id, False, []

            with mock.patch.object(dubbing_worker, "_qwen_asr", side_effect=fake_qwen):
                result = dubbing_worker.asr_diarize("request", data, parameters)
            self.assertEqual(captured["ids"], ("mirror-qwen3-asr-0.6b", "pyannote-speaker-diarization-community-1", "mirror-qwen3-forcedaligner-0.6b"))
            self.assertEqual(result["transcript"]["source_language"], "ru")

            override_data = {**data, "diarization_model_id": "pyannote-embedding"}
            with mock.patch.object(dubbing_worker, "_qwen_asr", side_effect=fake_qwen):
                dubbing_worker.asr_diarize("request", override_data, parameters)
            self.assertEqual(captured["ids"][1], "pyannote-embedding")

            with mock.patch.object(dubbing_worker, "_qwen_asr", side_effect=fake_qwen):
                dubbing_worker.asr_diarize("request", data, {**parameters, "diarization_model_id": "pyannote-embedding"})
            self.assertEqual(captured["ids"][1], "pyannote-embedding")

    def test_qwen_proportional_fallback_is_an_explicit_last_resort(self):
        result = types.SimpleNamespace(text="First sentence. Second sentence.", time_stamps=[])
        with mock.patch.object(dubbing_worker, "emit_progress") as progress:
            segments = dubbing_worker._qwen_segments(result, 4.0, "request")
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[-1]["end"], 4.0)
        self.assertIn("WARNING", progress.call_args.args[3])
        self.assertIn("last resort", progress.call_args.args[3])

    def test_sentence_segments_snap_only_to_nearby_pyannote_turn_edges(self):
        segments = [{"start": 1.05, "end": 1.95, "text": "Line"}]
        turns = [{"start": 1.0, "end": 2.0, "speaker": "a"}]
        dubbing_worker._snap_segments_to_turns(segments, turns)
        self.assertEqual((segments[0]["start"], segments[0]["end"]), (1.0, 2.0))
        segments = [{"start": 1.05, "end": 1.6, "text": "Line"}]
        dubbing_worker._snap_segments_to_turns(segments, turns)
        self.assertEqual((segments[0]["start"], segments[0]["end"]), (1.0, 1.6))

    def test_ruaccent_worker_default_uses_bundled_mirror(self):
        with mock.patch.object(books_worker, "request_model_id", return_value="mirror-ruaccent-accentuator") as model_id, \
                mock.patch.object(books_worker, "force_cpu", return_value=True):
            self.assertIsNone(books_worker._model_accentuate("Привет", {}, {}))
        self.assertEqual(model_id.call_args.kwargs["default"], "mirror-ruaccent-accentuator")

    def test_requirements_pin_torch_below_2_16(self):
        requirements = Path(__file__).resolve().parents[1] / "requirements-diffusers.txt"
        lines = [line.strip() for line in requirements.read_text(encoding="utf-8").splitlines()]
        self.assertIn("torch<2.16", lines)


if __name__ == "__main__":
    unittest.main()
