#!/usr/bin/env python3
import hashlib
import json
import math
import re
import time
import uuid
from pathlib import Path

from _meais_wire import InvalidRequest, check_cancelled, emit_progress, run_worker, write_pcm_wav


def _required_path(value, name):
    if not isinstance(value, str) or not value:
        raise InvalidRequest(f"{name} must be a nonempty path")
    return Path(value)


def _uuid_value(value, name, default=None):
    if value is None and default is not None:
        return default
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError, AttributeError) as error:
        raise InvalidRequest(f"{name} must be a UUID") from error


def synthesize(request_id, data):
    if not isinstance(data, dict):
        raise InvalidRequest("TTS input must be an object")
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise InvalidRequest("TTS text must not be empty")
    output_path = _required_path(data.get("output_path"), "output_path")
    sample_rate = data.get("sample_rate", 24000)
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise InvalidRequest("sample_rate must be a positive integer")
    speed = data.get("speed", 1.0)
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise InvalidRequest("speed must be a number")
    speed = float(speed)
    if not math.isfinite(speed) or not 0.25 <= speed <= 4.0:
        raise InvalidRequest("speed must be between 0.25 and 4.0")

    synthesis_id = _uuid_value(data.get("id"), "id", request_id)
    voice = data.get("voice_id", data.get("speaker"))
    voice_id = _uuid_value(voice, "voice_id") if voice is not None else None
    chapter_id = data.get("chapter_id")
    paragraph_id = data.get("paragraph_id")
    duration_sec = min(30.0, max(0.5, len(text.strip()) * 0.055 / speed))
    started = time.monotonic()
    emit_progress(request_id, 0.2, "synthesizing", "MEAIS CPU baseline")
    audio_info = write_pcm_wav(
        output_path, duration_sec=duration_sec, sample_rate=sample_rate, freq_hz=0.0
    )
    check_cancelled()
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    audio_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"meais-books:{synthesis_id}"))
    audio = {
        "id": audio_id,
        "path": str(output_path),
        "chapter_id": _uuid_value(chapter_id, "chapter_id") if chapter_id else None,
        "paragraph_id": _uuid_value(paragraph_id, "paragraph_id") if paragraph_id else None,
        "duration_ms": audio_info["duration_ms"],
        "sample_rate": sample_rate,
        "channels": 1,
        "voice_id": voice_id,
        "sha256": digest,
    }
    output = {
        "request_id": synthesis_id,
        "audio": audio,
        "worker_duration_ms": max(0, round((time.monotonic() - started) * 1000)),
        "duration_ms": audio_info["duration_ms"],
        "sample_rate": sample_rate,
        "output_path": str(output_path),
        "fallback_mode": "cpu_baseline",
    }
    return output, [str(output_path)]


def _accentuate_word(word):
    if "+" in word or "\u0301" in word:
        return word
    vowels = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
    positions = [index for index, character in enumerate(word) if character in vowels]
    if len(positions) == 1:
        position = positions[0]
        return word[:position] + "+" + word[position:]
    return word


def accentuate(data):
    text = data if isinstance(data, str) else data.get("text", "") if isinstance(data, dict) else ""
    if not isinstance(text, str) or not text.strip():
        raise InvalidRequest("accentuation text must not be empty")
    accentuated = re.sub(
        r"[^\W\d_]+(?:[+\u0301][^\W\d_]*)*",
        lambda match: _accentuate_word(match.group()),
        text,
    )
    return {
        "text": accentuated,
        "accentuated_text": accentuated,
        "fallback_mode": "cpu_baseline",
    }


def voice_train(data):
    if not isinstance(data, dict):
        raise InvalidRequest("voice training input must be an object")
    dataset = data.get("dataset", data.get("dataset_root", data.get("dataset_path")))
    output_path_value = data.get("output_path")
    output_dir_value = data.get("output_dir", data.get("output_directory"))
    manifest_path = None
    if output_path_value is not None:
        manifest_path = _required_path(output_path_value, "output_path")
    elif output_dir_value is not None:
        manifest_path = _required_path(output_dir_value, "output_dir") / "voice-training-manifest.json"

    manifest = {
        "schema": "meais-books-voice-train-v1",
        "dataset": dataset,
        "voice_id": data.get("voice_id", data.get("speaker")),
        "dry_run": True,
        "fallback_mode": "cpu_baseline",
    }
    artifacts = []
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        artifacts.append(str(manifest_path))
    output = {
        "status": "completed",
        "dry_run": True,
        "dataset": dataset,
        "manifest_path": str(manifest_path) if manifest_path else None,
        "output_path": str(manifest_path) if manifest_path else None,
        "fallback_mode": "cpu_baseline",
    }
    return output, artifacts


def dispatch(request_id, operation, data, _parameters):
    if operation == "qwen3_tts.synthesize":
        return synthesize(request_id, data)
    if operation == "books.accentuate":
        emit_progress(request_id, 0.5, "accentuating")
        return accentuate(data)
    if operation == "books.voice_train":
        emit_progress(request_id, 0.5, "preparing_manifest")
        return voice_train(data)
    raise InvalidRequest(f"unsupported operation: {operation}")


if __name__ == "__main__":
    raise SystemExit(run_worker(dispatch, "meais_books"))
