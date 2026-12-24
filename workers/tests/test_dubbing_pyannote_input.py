import json
import os
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dubbing_worker


class FakeTensor:
    def __init__(self, array):
        self.array = array
        self.shape = array.shape
        self.dtype_calls = []

    def to(self, dtype):
        self.dtype_calls.append(dtype)
        return self


def _fake_torch():
    module = types.ModuleType("torch")
    module.float32 = "torch.float32"
    module.device = lambda name: f"device:{name}"
    module.from_numpy = mock.Mock(side_effect=FakeTensor)
    return module


class PyannoteAudioInputTests(unittest.TestCase):
    def test_stereo_soundfile_input_returns_channels_first_tensor(self):
        audio_path = Path(tempfile.gettempdir()) / "audio.wav"
        data = np.arange(12, dtype=np.float32).reshape(6, 2)
        sf = types.ModuleType("soundfile")
        sf.read = mock.Mock(return_value=(data, 44100))
        torch = _fake_torch()

        with mock.patch.dict(sys.modules, {"torch": torch, "soundfile": sf}):
            payload = dubbing_worker._pyannote_audio_input(audio_path)

        self.assertEqual(set(payload), {"waveform", "sample_rate"})
        self.assertEqual(payload["sample_rate"], 44100)
        waveform = payload["waveform"]
        self.assertEqual(waveform.shape, (2, 6))
        self.assertEqual(waveform.array.dtype, np.float32)
        self.assertTrue(waveform.array.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(waveform.array, data.T)
        self.assertEqual(waveform.dtype_calls, [torch.float32])
        sf.read.assert_called_once_with(str(audio_path), dtype="float32", always_2d=True)

    def test_soundfile_failure_falls_back_to_mono_read_audio_samples(self):
        audio_path = str(Path(tempfile.gettempdir()) / "audio.unknown")
        sf = types.ModuleType("soundfile")
        sf.read = mock.Mock(side_effect=RuntimeError("unsupported format"))
        torch = _fake_torch()
        mono = np.array([0.1, -0.2, 0.3, 0.4], dtype=np.float32)

        with (
            mock.patch.dict(sys.modules, {"torch": torch, "soundfile": sf}),
            mock.patch.object(dubbing_worker, "read_audio_samples", return_value=(mono, 16000)) as reader,
        ):
            payload = dubbing_worker._pyannote_audio_input(audio_path)

        reader.assert_called_once_with(audio_path, 16000)
        self.assertEqual(payload["sample_rate"], 16000)
        waveform = payload["waveform"]
        self.assertEqual(waveform.shape, (1, 4))
        self.assertEqual(waveform.array.dtype, np.float32)
        self.assertTrue(waveform.array.flags["C_CONTIGUOUS"])

    def test_speaker_turns_passes_dict_payload_to_pyannote_pipeline(self):
        data = np.zeros((8, 2), dtype=np.float32)
        sf = types.ModuleType("soundfile")
        sf.read = mock.Mock(return_value=(data, 16000))
        torch = _fake_torch()

        turn = types.SimpleNamespace(start=0.0, end=1.25)
        annotation = types.SimpleNamespace(
            itertracks=lambda yield_label: [(turn, None, "SPK_00")]
        )
        pipeline = mock.Mock()
        pipeline.return_value = annotation
        pipeline_class = types.SimpleNamespace(from_pretrained=mock.Mock(return_value=pipeline))
        pyannote_audio = types.ModuleType("pyannote.audio")
        pyannote_audio.Pipeline = pipeline_class
        pyannote_pkg = types.ModuleType("pyannote")
        pyannote_pkg.audio = pyannote_audio

        modules = {"torch": torch, "soundfile": sf, "pyannote": pyannote_pkg, "pyannote.audio": pyannote_audio}
        with (
            mock.patch.dict(sys.modules, modules),
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(dubbing_worker, "force_cpu", return_value=False),
            mock.patch.object(dubbing_worker, "has_torch", return_value=True),
            mock.patch.object(dubbing_worker, "has_package", return_value=True),
            mock.patch.object(dubbing_worker, "resolve_model_files", return_value=[Path(tmp) / "model.bin"]),
            mock.patch.object(dubbing_worker, "resolve_model_dir", return_value=Path(tmp)),
        ):
            turns = dubbing_worker._speaker_turns(str(Path(tmp) / "audio.wav"), "diar-model", "cpu")

        self.assertEqual(turns, [{"start": 0.0, "end": 1.25, "speaker": "SPK_00"}])
        pipeline.assert_called_once()
        payload = pipeline.call_args.args[0]
        self.assertIsInstance(payload, dict)
        self.assertEqual(set(payload), {"waveform", "sample_rate"})
        self.assertEqual(payload["waveform"].shape, (2, 8))
        self.assertEqual(payload["sample_rate"], 16000)
        sf.read.assert_called_once()
        self.assertEqual(payload["waveform"].array.dtype, np.float32)

    def test_speaker_turns_unwraps_pyannote4_diarize_output(self):
        data = np.zeros((8, 1), dtype=np.float32)
        sf = types.ModuleType("soundfile")
        sf.read = mock.Mock(return_value=(data, 16000))
        torch = _fake_torch()

        turn = types.SimpleNamespace(start=0.5, end=2.75)
        annotation = types.SimpleNamespace(
            itertracks=lambda yield_label: [(turn, None, "SPEAKER_00")] if yield_label else []
        )
        diarize_output = types.SimpleNamespace(speaker_diarization=annotation)
        self.assertFalse(hasattr(diarize_output, "itertracks"))
        pipeline = mock.Mock(return_value=diarize_output)
        pipeline.to = mock.Mock()
        pipeline_class = types.SimpleNamespace(from_pretrained=mock.Mock(return_value=pipeline))
        pyannote_audio = types.ModuleType("pyannote.audio")
        pyannote_audio.Pipeline = pipeline_class
        pyannote_pkg = types.ModuleType("pyannote")
        pyannote_pkg.audio = pyannote_audio

        modules = {"torch": torch, "soundfile": sf, "pyannote": pyannote_pkg, "pyannote.audio": pyannote_audio}
        with (
            mock.patch.dict(sys.modules, modules),
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(dubbing_worker, "force_cpu", return_value=False),
            mock.patch.object(dubbing_worker, "has_torch", return_value=True),
            mock.patch.object(dubbing_worker, "has_package", return_value=True),
            mock.patch.object(dubbing_worker, "resolve_model_files", return_value=[Path(tmp) / "model.bin"]),
            mock.patch.object(dubbing_worker, "resolve_model_dir", return_value=Path(tmp)),
        ):
            (Path(tmp) / "config.yaml").write_text("pipeline: test", encoding="utf-8")
            turns = dubbing_worker._speaker_turns(str(Path(tmp) / "audio.wav"), "diar-model", "cuda:0")

        self.assertEqual(turns, [{"start": 0.5, "end": 2.75, "speaker": "SPEAKER_00"}])



    def test_empty_annotation_in_diarize_output_does_not_fall_back_to_wrapper(self):
        class EmptyAnnotation:
            def __bool__(self):
                return False
            def itertracks(self, yield_label=False):
                return iter([])

        class DiarizeOutput:
            def __init__(self):
                self.exclusive_speaker_diarization = EmptyAnnotation()
                self.speaker_diarization = EmptyAnnotation()

        class FakePipeline:
            def to(self, device):
                return self
            def __call__(self, audio_input):
                return DiarizeOutput()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "pyannote-speaker-diarization-community-1"
            root.mkdir()
            (root / "meais-model.json").write_text(json.dumps({"id": root.name, "files": [{"path": "config.yaml"}]}), encoding="utf-8")
            (root / "config.yaml").write_text("pipeline: {}\n", encoding="utf-8")
            audio = Path(tmp) / "silence.wav"
            with wave.open(str(audio), "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000); wf.writeframes(b"\x00\x00" * 1600)
            fake_pyannote = types.ModuleType("pyannote")
            fake_pyannote_audio = types.ModuleType("pyannote.audio")
            fake_pyannote_audio.Pipeline = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakePipeline())
            fake_torch = _fake_torch()
            with mock.patch.dict(os.environ, {"MEAIS_MODELS_DIR": tmp}, clear=False), \
                 mock.patch.dict(sys.modules, {"pyannote": fake_pyannote, "pyannote.audio": fake_pyannote_audio, "torch": fake_torch}), \
                 mock.patch.object(dubbing_worker, "force_cpu", return_value=False), \
                 mock.patch.object(dubbing_worker, "has_torch", return_value=True), \
                 mock.patch.object(dubbing_worker, "has_package", return_value=True):
                turns = dubbing_worker._speaker_turns(str(audio), root.name, "cpu")
                self.assertEqual(turns, [])


if __name__ == "__main__":
    unittest.main()
