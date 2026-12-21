import importlib.util
import json
import os
import re
import subprocess
import wave
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_PROVIDER_PRIORITY = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
)


def force_cpu():
    return os.environ.get("MEAIS_WORKER_FORCE_CPU") == "1"


def models_dir():
    configured = os.environ.get("MEAIS_MODELS_DIR")
    return Path(configured).expanduser() if configured else Path.home() / "models"


def valid_model_id(model_id):
    return isinstance(model_id, str) and _MODEL_ID.fullmatch(model_id) is not None


_MODEL_ALIASES = {
    "meais-gemma-4-12b-abliterated-q4_k_m": "t-lite-it-2.1",
    "meais-whisper-large-v3": "mirror-qwen3-asr-0.6b",
    "faster-whisper-large-v3": "mirror-qwen3-asr-0.6b",
    "meais-pyannote-diarization": "pyannote-speaker-diarization-community-1",
    "pyannote-community-1": "pyannote-speaker-diarization-community-1",
    "meais-xtts-v2": "mirror-qwen3-tts-12hz-1.7b-base",
    "qwen3-tts-1.7b-base": "mirror-qwen3-tts-12hz-1.7b-base",
}


def canonical_model_id(model_id):
    return _MODEL_ALIASES.get(model_id, model_id)


def request_model_id(data, parameters, *names, default=None):
    for container, keys in ((data, names), (parameters, ("_model_id", *names))):
        if not isinstance(container, dict):
            continue
        for name in keys:
            value = container.get(name)
            if isinstance(value, str) and value:
                return canonical_model_id(value)
    return canonical_model_id(default)


def _descriptor(root):
    path = root / "meais-model.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(value, dict) or not valid_model_id(value.get("id")):
        return None
    if not isinstance(value.get("files"), list):
        return None
    return value


def resolve_model_dir(model_id):
    if not valid_model_id(model_id):
        return None
    root = models_dir()
    direct = root / model_id
    descriptor = _descriptor(direct)
    if descriptor and descriptor["id"] == model_id:
        return direct
    return None


def resolve_model_files(model_id, suffixes=None):
    root = resolve_model_dir(model_id)
    if root is None:
        return []
    descriptor = _descriptor(root)
    accepted = tuple(item.lower() for item in suffixes) if suffixes else None
    resolved = []
    for item in descriptor["files"]:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            return []
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            return []
        path = root / relative
        if not path.is_file():
            digest = item.get("sha256")
            blob = models_dir() / "blobs" / digest if isinstance(digest, str) else None
            if blob is None or not blob.is_file():
                if item.get("required", True):
                    return []
                continue
            path = blob
        if accepted is None or path.name.lower().endswith(accepted):
            resolved.append(path)
    return resolved


def has_package(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def has_torch():
    return not force_cpu() and has_package("torch")


def has_cuda():
    if not has_torch():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except (ImportError, RuntimeError, OSError):
        return False


def has_onnxruntime():
    return not force_cpu() and has_package("onnxruntime")


def ort_providers():
    if not has_onnxruntime():
        return []
    import onnxruntime as ort

    installed = set(ort.get_available_providers())
    if has_cuda():
        ordered = [name for name in _PROVIDER_PRIORITY if name in installed]
    else:
        ordered = ["CPUExecutionProvider"] if "CPUExecutionProvider" in installed else []
    return ordered


def select_device():
    return "cuda" if has_cuda() else "cpu"


def runtime_info(runtime, provider=None, model_id=None):
    result = {"fallback_mode": runtime, "runtime": runtime, "provider": provider or select_device()}
    if model_id:
        result["model_id"] = model_id
    return result


def write_wav_samples(path, samples, sample_rate):
    import numpy as np

    values = np.asarray(samples, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not 1 <= values.shape[1] <= 2:
        raise ValueError("audio samples must be mono or stereo")
    values = np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=-1.0)
    pcm = (np.clip(values, -1.0, 1.0) * 32767.0).round().astype("<i2")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as audio:
        audio.setnchannels(values.shape[1])
        audio.setsampwidth(2)
        audio.setframerate(int(sample_rate))
        audio.writeframes(pcm.tobytes())
    return {
        "path": str(output),
        "duration_ms": round(values.shape[0] * 1000 / int(sample_rate)),
        "sample_rate": int(sample_rate),
        "channels": int(values.shape[1]),
    }


def resample_samples(samples, source_rate, target_rate):
    import numpy as np

    values = np.asarray(samples, dtype=np.float32)
    if source_rate == target_rate or not len(values):
        return values
    length = max(1, round(len(values) * target_rate / source_rate))
    old = np.linspace(0.0, 1.0, len(values), endpoint=False)
    new = np.linspace(0.0, 1.0, length, endpoint=False)
    if values.ndim == 1:
        return np.interp(new, old, values).astype(np.float32)
    return np.stack([np.interp(new, old, values[:, channel]) for channel in range(values.shape[1])], axis=1).astype(np.float32)


def read_wav_samples(path, target_rate=None):
    import numpy as np

    with wave.open(str(path), "rb") as audio:
        channels = audio.getnchannels()
        width = audio.getsampwidth()
        rate = audio.getframerate()
        raw = audio.readframes(audio.getnframes())
    if width == 2:
        values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 1:
        values = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 4:
        values = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported PCM sample width: {width}")
    values = values.reshape(-1, channels).mean(axis=1)
    if target_rate is not None and rate != target_rate:
        values = resample_samples(values, rate, target_rate)
        rate = target_rate
    return values, rate


def read_audio_samples(path, target_rate=16000):
    try:
        return read_wav_samples(path, target_rate)
    except (OSError, ValueError, wave.Error, EOFError):
        command = [
            "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
            "-ac", "1", "-ar", str(target_rate), "-f", "f32le", "-",
        ]
        import numpy as np

        completed = subprocess.run(command, check=True, capture_output=True)
        return np.frombuffer(completed.stdout, dtype="<f4").copy(), target_rate
