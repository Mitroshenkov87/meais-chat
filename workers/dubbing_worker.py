#!/usr/bin/env python3
import uuid
import wave
from pathlib import Path

from _meais_wire import InvalidRequest, emit_progress, run_worker, write_pcm_wav


def _path(value, name):
    if not isinstance(value, str) or not value:
        raise InvalidRequest(f"{name} must be a nonempty path")
    return Path(value)


def _duration_ms(path, default=500):
    try:
        with wave.open(str(path), "rb") as audio:
            rate = audio.getframerate()
            if rate > 0:
                return max(1, round(audio.getnframes() * 1000 / rate))
    except (OSError, EOFError, wave.Error):
        pass
    return default


def _object(data, name):
    if not isinstance(data, dict):
        raise InvalidRequest(f"{name} input must be an object")
    return data


def stem_separate(request_id, data):
    _object(data, "stem separation")
    vocals = _path(data.get("vocals_output"), "vocals_output")
    accompaniment = _path(data.get("accompaniment_output"), "accompaniment_output")
    if vocals == accompaniment:
        raise InvalidRequest("vocals and accompaniment outputs must differ")
    emit_progress(request_id, 0.25, "separating")
    write_pcm_wav(vocals, duration_sec=0.5, sample_rate=24000, freq_hz=220.0)
    emit_progress(request_id, 0.65, "separating")
    write_pcm_wav(accompaniment, duration_sec=0.5, sample_rate=24000, freq_hz=110.0)
    return {
        "vocals_path": str(vocals),
        "accompaniment_path": str(accompaniment),
        "fallback_mode": "cpu_baseline",
    }, [str(vocals), str(accompaniment)]


def asr_diarize(request_id, data):
    _object(data, "ASR diarization")
    vocals_path = _path(data.get("vocals_path"), "vocals_path")
    duration_ms = _duration_ms(vocals_path)
    segment_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"meais-dubbing:{vocals_path}"))
    speaker = "speaker-0"
    segment = {
        "id": segment_id,
        "speaker": speaker,
        "start_ms": 0,
        "end_ms": duration_ms,
        "text": "[speech]",
        "confidence": 0.5,
        "quality": {"speech_probability": 0.5, "signal_to_noise_db": 0.0},
        "reference_audio": None,
    }
    profile = {
        "id": speaker,
        "reference_clips": [],
        "total_speech_ms": duration_ms,
        "average_pitch_hz": None,
        "average_energy_db": None,
    }
    emit_progress(request_id, 0.7, "transcribing")
    transcript = {
        "source_language": data.get("source_language"),
        "speakers": [profile],
        "segments": [segment],
    }
    return {
        "transcript": transcript,
        "segments": [segment],
        "words": [],
        "speakers": [profile],
        "fallback_mode": "cpu_baseline",
    }


def synthesize_tts(request_id, data):
    _object(data, "TTS")
    translated = _object(data.get("segment"), "translated segment")
    output_path = _path(data.get("output_path"), "output_path")
    source_segment_id = translated.get("source_segment_id")
    speaker = translated.get("speaker")
    if not source_segment_id or not speaker:
        raise InvalidRequest("translated segment identity is required")
    sample_rate = data.get("sample_rate", 24000)
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise InvalidRequest("sample_rate must be a positive integer")
    target_duration = max(
        1,
        int(translated.get("end_ms", 500)) - int(translated.get("start_ms", 0)),
    )
    duration_sec = min(30.0, max(0.001, target_duration / 1000))
    emit_progress(request_id, 0.4, "synthesizing")
    info = write_pcm_wav(output_path, duration_sec=duration_sec, sample_rate=sample_rate)
    segment = {
        "source_segment_id": source_segment_id,
        "speaker": speaker,
        "audio_path": str(output_path),
        "natural_duration_ms": info["duration_ms"],
        "sample_rate": sample_rate,
        "channels": 1,
    }
    return {"segment": segment, "fallback_mode": "cpu_baseline"}, [str(output_path)]


def time_stretch_align(request_id, data):
    _object(data, "time alignment")
    translated = _object(data.get("translated"), "translated segment")
    output_path = _path(data.get("output_path"), "output_path")
    target_start = int(translated.get("start_ms", 0))
    target_end = int(translated.get("end_ms", target_start + 500))
    if target_end <= target_start:
        raise InvalidRequest("translated segment must have positive duration")
    time_fit = data.get("time_fit", {})
    minimum = float(time_fit.get("min_rate", 0.75))
    maximum = float(time_fit.get("max_rate", 1.25))
    stretch_rate = min(maximum, max(minimum, 1.0))
    duration_sec = min(30.0, (target_end - target_start) / 1000)
    emit_progress(request_id, 0.5, "aligning")
    info = write_pcm_wav(output_path, duration_sec=duration_sec, sample_rate=24000)
    segment = {
        "source_segment_id": translated.get("source_segment_id"),
        "speaker": translated.get("speaker"),
        "target_start_ms": target_start,
        "target_end_ms": target_end,
        "start_ms": target_start,
        "end_ms": target_start + info["duration_ms"],
        "audio_path": str(output_path),
        "stretch_rate": stretch_rate,
        "shift_ms": 0,
        "translated_text": translated.get("translated_text", ""),
    }
    if segment["end_ms"] <= segment["start_ms"]:
        segment["end_ms"] = target_end
    return {"segment": segment, "fallback_mode": "cpu_baseline"}, [str(output_path)]


def vad(request_id, data):
    _object(data, "VAD")
    path_value = data.get("audio_path") or data.get("input_audio") or data.get("vocals_path")
    audio_path = _path(path_value, "audio_path")
    duration_ms = _duration_ms(audio_path)
    emit_progress(request_id, 0.6, "detecting_speech")
    segments = [{"start_ms": 0, "end_ms": duration_ms, "confidence": 0.5}]
    return {
        "segments": segments,
        "speech_segments": segments,
        "fallback_mode": "cpu_baseline",
    }


def dispatch(request_id, operation, data, _parameters):
    if operation == "stem_separate":
        return stem_separate(request_id, data)
    if operation == "asr_diarize":
        return asr_diarize(request_id, data)
    if operation == "synthesize_tts":
        return synthesize_tts(request_id, data)
    if operation == "time_stretch_align":
        return time_stretch_align(request_id, data)
    if operation == "dubbing.vad":
        return vad(request_id, data)
    raise InvalidRequest(f"unsupported operation: {operation}")


if __name__ == "__main__":
    raise SystemExit(run_worker(dispatch, "meais_dubbing"))
