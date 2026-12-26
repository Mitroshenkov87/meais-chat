#!/usr/bin/env python3
import json
import re
import shutil
import subprocess
import tempfile
import types
import uuid
import wave
from pathlib import Path

from _meais_models import (
    canonical_model_id,
    force_cpu,
    has_cuda,
    has_onnxruntime,
    has_package,
    has_torch,
    ort_providers,
    read_audio_samples,
    request_model_id,
    resolve_model_dir,
    resolve_model_files,
    runtime_info,
)
from _meais_wire import Cancelled, DomainError, InvalidRequest, ModelMissing, check_cancelled, emit_log, emit_progress, run_worker_main


_QWEN_TTS_MODEL_CACHE = {}
_QWEN_CLONE_PROMPT_CACHE = {}
_OPUS_MT_MODEL_CACHE = {}


def _path(value, name):
    if not isinstance(value, str) or not value:
        raise InvalidRequest(f"{name} must be a nonempty path")
    return Path(value)


def _write_audio_samples(path, samples, sample_rate):
    """Write FLAC intermediates through soundfile, retaining legacy WAV support."""
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    check_cancelled()
    if path.suffix.lower() != ".flac":
        from _meais_models import write_wav_samples

        return write_wav_samples(path, samples, sample_rate)
    try:
        import numpy as np
        import soundfile as sf
    except ImportError as error:
        raise ModelMissing(
            "FLAC intermediates require the soundfile package; no output was written",
            details={"dependency": "soundfile", "error": str(error)},
        ) from error
    values = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    sf.write(str(path), values, int(sample_rate), format="FLAC", subtype="PCM_16")
    info = sf.info(str(path))
    return {
        "path": str(path),
        "duration_ms": round(info.frames / info.samplerate * 1000),
        "sample_rate": info.samplerate,
        "channels": info.channels,
    }


def _duration_ms(path, default=500):
    try:
        import soundfile as sf

        info = sf.info(str(path))
        if info.samplerate > 0 and info.frames > 0:
            return max(1, round(info.frames * 1000 / info.samplerate))
    except Exception:
        pass
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=30, check=False,
        )
        duration = float(result.stdout.strip())
        if duration > 0:
            return max(1, round(duration * 1000))
    except Exception:
        pass
    try:
        with wave.open(str(path), "rb") as audio:
            rate = audio.getframerate()
            if rate > 0:
                return max(1, round(audio.getnframes() * 1000 / rate))
    except Exception:
        pass
    return default


def _default_tts_model(language):
    from books_worker import _default_tts_model as default_model

    return default_model(language)


def _secondary_model_id(data, parameters, name, default):
    for container in (data, parameters):
        if isinstance(container, dict):
            value = container.get(name)
            if isinstance(value, str) and value:
                return canonical_model_id(value)
    return canonical_model_id(default)


def _object(data, name):
    if not isinstance(data, dict):
        raise InvalidRequest(f"{name} input must be an object")
    return data


def _tiger_separate(request_id, data, model_id):
    missing = []
    if force_cpu():
        missing.append("CPU-only mode")
    if not has_torch():
        missing.append("torch")
    if not has_package("look2hear"):
        missing.append("look2hear package")
    if not resolve_model_files(model_id, (".json", ".safetensors")):
        missing.append("model files")
    if missing:
        raise DomainError(
            f"stem separation model `{model_id}` cannot run ({', '.join(missing)}); no output was written"
        )
    try:
        import numpy as np
        import torch
        from look2hear.models import TIGERDNR
        from safetensors.torch import load_file

        root = resolve_model_dir(model_id)
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        model = TIGERDNR(**{key: value for key, value in config.items() if key in TIGERDNR.__init__.__code__.co_varnames})
        weights = resolve_model_files(model_id, (".safetensors",))[0]
        model.load_state_dict(load_file(str(weights)), strict=False)
        device = "cuda" if has_cuda() else "cpu"
        model.eval().to(device)
        samples, rate = read_audio_samples(data.get("input_audio"), 44100)
        speech = np.zeros_like(samples)
        background = np.zeros_like(samples)
        block_size = int(data.get("block_seconds", 30) * 44100)
        blocks = max(1, (len(samples) + block_size - 1) // block_size)
        with torch.inference_mode():
            for index, start in enumerate(range(0, len(samples), block_size)):
                check_cancelled()
                chunk = samples[start:start + block_size]
                tensor = torch.from_numpy(chunk[None, None, :]).to(device)
                dialogue, effects, music = model(tensor)
                vocal = dialogue.float().cpu().numpy().reshape(-1)[:len(chunk)]
                other = (effects + music).float().cpu().numpy().reshape(-1)[:len(chunk)]
                speech[start:start + len(vocal)] = vocal
                background[start:start + len(other)] = other
                emit_progress(request_id, (index + 1) / blocks, "separating", f"TIGER block {index + 1}/{blocks}")
        return speech, background, rate, runtime_info("tiger_dnr", device, model_id)
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"TIGER-DnR separation failed: {error}") from error


def stem_separate(request_id, data, parameters=None):
    parameters = parameters or {}
    _object(data, "stem separation")
    vocals = _path(data.get("vocals_output"), "vocals_output")
    accompaniment = _path(data.get("accompaniment_output"), "accompaniment_output")
    if vocals == accompaniment:
        raise InvalidRequest("vocals and accompaniment outputs must differ")
    model_id = request_model_id(data, parameters, "model_id", default="mirror-tiger-dnr")
    unavailable = (
        force_cpu()
        or not has_torch()
        or not has_package("look2hear")
        or not resolve_model_files(model_id, (".json", ".safetensors"))
    ) if model_id else True
    warning = None
    real = None
    if model_id and not unavailable:
        try:
            real = _tiger_separate(request_id, data, model_id)
        except DomainError as error:
            if model_id != "mirror-tiger-dnr":
                raise
            warning = f"TIGER-DnR separation failed ({error}); using original-audio passthrough"
    if real is None:
        if model_id and model_id != "mirror-tiger-dnr":
            raise DomainError(
                f"stem separation model `{model_id}` is unavailable; no output was written"
            )
        if warning is None:
            detail = f"model `{model_id}` or its look2hear runtime is unavailable" if model_id else "no separation model is configured"
            warning = f"TIGER-DnR separation unavailable: {detail}; using original-audio passthrough"
        emit_log(request_id, "warn", warning, target="dubbing.separation")
        emit_progress(request_id, 0.25, "separating", f"WARNING: {warning}; background will be preserved during mixing")
        samples, rate = read_audio_samples(data.get("input_audio"), 44100)
        _write_audio_samples(vocals, samples, rate)
        accompaniment.unlink(missing_ok=True)
        mode = runtime_info("original_audio_passthrough", "cpu") | {
            "passthrough": True,
            "separation_fallback": True,
            "warning": warning,
        }
        return {"vocals_path": str(vocals), "accompaniment_path": None, **mode}, [str(vocals)]
    speech, background, rate, mode = real
    _write_audio_samples(vocals, speech, rate)
    check_cancelled()
    _write_audio_samples(accompaniment, background, rate)
    return {"vocals_path": str(vocals), "accompaniment_path": str(accompaniment), "passthrough": False, "separation_fallback": False, **mode}, [str(vocals), str(accompaniment)]


def _pyannote_audio_input(path):
    import numpy as np
    import torch

    try:
        import soundfile as sf

        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        array = np.ascontiguousarray(np.asarray(data, dtype=np.float32).T)
    except Exception:
        samples, rate = read_audio_samples(path, 16000)
        array = np.ascontiguousarray(np.asarray(samples, dtype=np.float32).reshape(1, -1))
    tensor = torch.from_numpy(array).to(torch.float32)
    return {"waveform": tensor, "sample_rate": int(rate)}


def _speaker_turns(path, model_id, device, request_id=None, warning_messages=None):
    missing = []
    if force_cpu():
        missing.append("CPU-only mode")
    if not has_torch():
        missing.append("torch")
    if not has_package("pyannote.audio"):
        missing.append("pyannote.audio")
    if not resolve_model_files(model_id):
        missing.append(f"model `{model_id}`")
    if missing:
        warning = f"Speaker diarization unavailable ({', '.join(missing)}); falling back to MFCC clustering"
        if warning_messages is not None:
            warning_messages.append(warning)
        if request_id is not None:
            emit_log(request_id, "warn", warning, target="dubbing.diarization")
        return None
    try:
        import torch
        from pyannote.audio import Pipeline

        root = resolve_model_dir(model_id)
        config = root / "config.yaml"
        checkpoint = str(config if config.is_file() else root)
        pipeline = Pipeline.from_pretrained(checkpoint, token=False)
        if pipeline is None:
            raise RuntimeError("diarization pipeline did not load")
        pipeline.to(torch.device(device))
        result = pipeline(_pyannote_audio_input(path))
        annotation = getattr(result, "exclusive_speaker_diarization", None)
        if annotation is None:
            annotation = getattr(result, "speaker_diarization", None)
        if annotation is None:
            annotation = result
        return [
            {"start": turn.start, "end": turn.end, "speaker": str(label)}
            for turn, _, label in annotation.itertracks(yield_label=True)
        ]
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        warning = f"Speaker diarization failed ({error}); falling back to MFCC clustering"
        if warning_messages is not None:
            warning_messages.append(warning)
        if request_id is not None:
            emit_log(request_id, "warn", warning, target="dubbing.diarization")
        return None


def _mfcc_features(samples, rate, start, end):
    import numpy as np

    part = samples[int(start * rate):int(end * rate)]
    if len(part) < 16:
        return np.zeros(14, dtype=np.float32)
    spectrum = np.abs(np.fft.rfft(part * np.hanning(len(part)), n=2048)) + 1e-8
    log_spectrum = np.log(spectrum)
    cosine = np.cos(np.pi * np.arange(13)[:, None] * (np.arange(len(log_spectrum)) + 0.5) / len(log_spectrum))
    features = (cosine @ log_spectrum) / len(log_spectrum)
    energy = np.sqrt(np.mean(part * part))
    return np.concatenate([features, [energy]]).astype(np.float32)


def _snap_segments_to_turns(segments, turns, tolerance=0.3):
    if not turns:
        return
    for segment in segments:
        overlaps = []
        for turn in turns:
            overlap = max(0.0, min(segment["end"], turn["end"]) - max(segment["start"], turn["start"]))
            if overlap > 0:
                overlaps.append((overlap, turn))
        if not overlaps:
            continue
        turn = max(overlaps, key=lambda item: item[0])[1]
        if abs(segment["start"] - turn["start"]) <= tolerance:
            segment["start"] = turn["start"]
        if abs(segment["end"] - turn["end"]) <= tolerance:
            segment["end"] = turn["end"]


def _assign_speakers(path, segments, turns):
    import numpy as np

    if turns:
        for segment in segments:
            overlap = {}
            for turn in turns:
                amount = max(0.0, min(segment["end"], turn["end"]) - max(segment["start"], turn["start"]))
                label = turn["speaker"]
                overlap[label] = overlap.get(label, 0.0) + amount
            segment["speaker"] = max(overlap, key=overlap.get) if overlap and max(overlap.values()) > 0 else "speaker-0"
        return
    samples, rate = read_audio_samples(path, 16000)
    representatives = []
    for segment in segments:
        feature = _mfcc_features(samples, rate, segment["start"], segment["end"])
        best = -1
        best_similarity = 0.65
        for index, reference in enumerate(representatives):
            denominator = float(np.linalg.norm(feature) * np.linalg.norm(reference)) or 1.0
            similarity = float(np.dot(feature, reference) / denominator)
            if similarity > best_similarity:
                best, best_similarity = index, similarity
        if best < 0:
            representatives.append(feature)
            best = len(representatives) - 1
        segment["speaker"] = f"speaker-{best}"


def _timestamp_value(item, name, default=None):
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def _timestamp_words(result):
    timestamps = _timestamp_value(result, "time_stamps", None) or []
    words = []
    for item in timestamps:
        nested = (
            _timestamp_value(item, "words", None)
            or _timestamp_value(item, "word_timestamps", None)
            or []
        )
        candidates = nested or [item]
        for candidate in candidates:
            text = str(_timestamp_value(candidate, "text", _timestamp_value(candidate, "word", "")) or "").strip()
            try:
                start = float(_timestamp_value(candidate, "start_time", _timestamp_value(candidate, "start", 0.0)))
                end = float(_timestamp_value(candidate, "end_time", _timestamp_value(candidate, "end", start)))
            except (TypeError, ValueError):
                continue
            if text and end > start:
                words.append({"text": text, "start": start, "end": end})
    return words


def _sentence_from_words(words, duration):
    raw_texts = [word["text"] for word in words]
    text = "".join(raw_texts) if any(text[:1].isspace() for text in raw_texts) else " ".join(raw_texts)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?…。！？])", r"\1", text)
    return {
        "start": max(0.0, words[0]["start"]),
        "end": min(duration, words[-1]["end"]),
        "text": text,
        "words": [
            {
                "word": word["text"],
                "w": word["text"],
                "start": word["start"],
                "end": word["end"],
                "start_ms": round(word["start"] * 1000),
                "end_ms": round(word["end"] * 1000),
            }
            for word in words
        ],
    }


def _qwen_segments(result, duration, request_id=None):
    words = _timestamp_words(result)
    if words:
        segments = []
        current = []
        for index, word in enumerate(words):
            current.append(word)
            sentence_end = re.search(r"[.!?…。！？][\"'”’»)]*$", word["text"])
            next_word = words[index + 1] if index + 1 < len(words) else None
            long_pause = next_word is not None and next_word["start"] - word["end"] >= 0.8
            if sentence_end or long_pause or next_word is None:
                segment = _sentence_from_words(current, duration)
                if segment["text"] and segment["end"] > segment["start"]:
                    segments.append(segment)
                current = []
        if segments:
            return segments
    if request_id is not None:
        emit_progress(
            request_id, 0.7, "transcribing",
            "WARNING: forced-aligner word timestamps are unavailable; using proportional sentence timing as a last resort",
        )
    text = str(_timestamp_value(result, "text", "") or "").strip()
    parts = [part.strip() for part in re.split(r"(?:\r?\n)+|(?<=[.!?…。！？])\s+", text) if part.strip()]
    total = sum(len(part) for part in parts)
    if not total:
        return []
    segments = []
    cursor = 0.0
    for index, part in enumerate(parts):
        end = duration if index + 1 == len(parts) else cursor + duration * len(part) / total
        segments.append({"start": cursor, "end": end, "text": part, "words": []})
        cursor = end
    return segments


def _qwen_asr(request_id, data, asr_id, diar_id, forced_aligner_id):
    if force_cpu() or not has_torch() or not has_package("qwen_asr") or not resolve_model_files(asr_id):
        return None
    model = None
    try:
        import torch
        from qwen_asr import Qwen3ASRModel

        device = "cuda" if has_cuda() else "cpu"
        aligner_root = resolve_model_dir(forced_aligner_id) if forced_aligner_id and resolve_model_files(forced_aligner_id) else None
        load_kwargs = {}
        if aligner_root is not None:
            load_kwargs["forced_aligner"] = str(aligner_root)
        model = Qwen3ASRModel.from_pretrained(
            str(resolve_model_dir(asr_id)), device_map="cuda:0" if device == "cuda" else "cpu",
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            local_files_only=True, max_new_tokens=4096, **load_kwargs,
        )
        source = str(data.get("source_language") or "").lower()
        language = {"en": "English", "ru": "Russian", "de": "German"}.get(source) or None
        transcribe_kwargs = {"return_time_stamps": True} if aligner_root is not None else {}
        results = model.transcribe(audio=str(data["vocals_path"]), language=language, **transcribe_kwargs)
        check_cancelled()
        result = results[0] if results else None
        duration = _duration_ms(Path(data["vocals_path"])) / 1000
        raw = _qwen_segments(result, duration, request_id) if result is not None else []
        detected = str(getattr(result, "language", "") or data.get("source_language") or "").lower()
        detected = {"english": "en", "russian": "ru", "german": "de"}.get(detected, detected)
        inner = getattr(model, "model", model)
        if device == "cuda" and hasattr(inner, "to"):
            inner.to("cpu")
            torch.cuda.empty_cache()
        model = None
        diarization_warnings = []
        turns = _speaker_turns(
            data["vocals_path"], diar_id, device,
            request_id=request_id, warning_messages=diarization_warnings,
        )
        _snap_segments_to_turns(raw, turns)
        _assign_speakers(data["vocals_path"], raw, turns)
        emit_progress(request_id, 0.8, "transcribing", asr_id)
        return raw, [], types.SimpleNamespace(language=detected), device, asr_id, turns is not None, diarization_warnings
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"Qwen3-ASR inference failed: {error}") from error
    finally:
        if model is not None:
            inner = getattr(model, "model", model)
            if hasattr(inner, "to"):
                inner.to("cpu")


def _real_asr(request_id, data, parameters):
    asr_id = request_model_id(data, parameters, "asr_model_id", "model_id", default="mirror-qwen3-asr-0.6b")
    diar_id = _secondary_model_id(data, parameters, "diarization_model_id", "pyannote-speaker-diarization-community-1")
    forced_aligner_id = _secondary_model_id(data, parameters, "forced_aligner_model_id", "mirror-qwen3-forcedaligner-0.6b")
    if asr_id == "mirror-qwen3-asr-0.6b":
        return _qwen_asr(request_id, data, asr_id, diar_id, forced_aligner_id)
    if force_cpu() or not has_package("faster_whisper") or not resolve_model_files(asr_id):
        return None
    try:
        from faster_whisper import WhisperModel

        device = "cuda" if has_cuda() else "cpu"
        model = WhisperModel(str(resolve_model_dir(asr_id)), device=device, compute_type="float16" if device == "cuda" else "int8", local_files_only=True)
        language = data.get("source_language")
        stream, info = model.transcribe(
            str(data["vocals_path"]), language=language, beam_size=5, word_timestamps=True,
            vad_filter=True, condition_on_previous_text=True, temperature=(0.0, 0.2, 0.4),
        )
        segments = []
        words = []
        for item in stream:
            check_cancelled()
            segment_words = []
            for word in item.words or []:
                value = {"word": word.word, "w": word.word, "start": float(word.start), "end": float(word.end), "start_ms": round(word.start * 1000), "end_ms": round(word.end * 1000), "probability": float(getattr(word, "probability", 0.9))}
                segment_words.append(value)
                words.append(value)
            segments.append({
                "start": float(item.start), "end": float(item.end), "text": item.text.strip(),
                "words": segment_words, "avg_logprob": float(getattr(item, "avg_logprob", -0.2)),
            })
            emit_progress(request_id, min(0.8, float(item.end) / max(1.0, _duration_ms(Path(data["vocals_path"])) / 1000)), "transcribing")
        diarization_warnings = []
        turns = _speaker_turns(
            data["vocals_path"], diar_id, device,
            request_id=request_id, warning_messages=diarization_warnings,
        )
        _assign_speakers(data["vocals_path"], segments, turns)
        return segments, words, info, device, asr_id, turns is not None, diarization_warnings
    except DomainError:
        raise
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"ASR inference failed: {error}") from error


def _transcript_output(vocals_path, source_language, raw_segments, words, mode):
    segments = []
    totals = {}
    for index, raw in enumerate(raw_segments):
        start_ms = max(0, round(raw["start"] * 1000))
        end_ms = max(start_ms + 1, round(raw["end"] * 1000))
        text = raw["text"].strip()
        speaker = str(raw.get("speaker", "speaker-0"))
        confidence = max(0.0, min(1.0, float(raw.get("confidence", 0.9))))
        segment = {
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"meais-dubbing:{vocals_path}:{index}:{start_ms}:{text}")),
            "speaker": speaker, "start_ms": start_ms, "end_ms": end_ms, "text": text,
            "confidence": confidence, "quality": {"speech_probability": 1.0, "signal_to_noise_db": 20.0},
            "reference_audio": None,
        }
        segments.append(segment)
        totals[speaker] = totals.get(speaker, 0) + end_ms - start_ms
    profiles = [{"id": speaker, "reference_clips": [], "total_speech_ms": duration, "average_pitch_hz": None, "average_energy_db": None} for speaker, duration in totals.items()]
    transcript = {"source_language": source_language, "speakers": profiles, "segments": segments}
    return {"transcript": transcript, "segments": segments, "words": words, "speakers": profiles, **mode}


def asr_diarize(request_id, data, parameters=None):
    parameters = parameters or {}
    _object(data, "ASR diarization")
    vocals_path = _path(data.get("vocals_path"), "vocals_path")
    real = _real_asr(request_id, data, parameters)
    if real is not None:
        raw, words, info, device, model_id, used_pyannote, diarization_warnings = real
        raw = [segment for segment in raw if segment["text"].strip()]
        if not raw:
            raise DomainError("ASR returned no transcript segments")
        runtime = "qwen_asr" if model_id == "mirror-qwen3-asr-0.6b" else "faster_whisper"
        mode = runtime_info(runtime, device, model_id)
        mode["diarization_runtime"] = "pyannote" if used_pyannote else "mfcc_clustering"
        if diarization_warnings:
            mode["diarization_fallback"] = "mfcc_clustering"
            mode["warnings"] = diarization_warnings
            mode["warning"] = " ".join(diarization_warnings)
        output = _transcript_output(vocals_path, getattr(info, "language", data.get("source_language")), raw, words, mode)
        clips_dir = Path(data.get("work_dir") or (Path(vocals_path).parent / "reference-clips"))
        _attach_reference_clips(output["transcript"], vocals_path, clips_dir)
        return output
    asr_id = request_model_id(data, parameters, "asr_model_id", "model_id", default="mirror-qwen3-asr-0.6b")
    package = "qwen-asr" if asr_id == "mirror-qwen3-asr-0.6b" else "faster-whisper"
    raise DomainError(
        f"ASR cannot run: model `{asr_id}` or the {package} package is unavailable; no transcript was written"
    )


def _attach_reference_clips(transcript, vocals_path, clips_dir):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None or not Path(vocals_path).is_file():
        return
    clips_dir.mkdir(parents=True, exist_ok=True)
    by_speaker = {}
    for segment in transcript.get("segments", []):
        start_ms = int(segment.get("start_ms", 0))
        end_ms = int(segment.get("end_ms", start_ms))
        duration_ms = min(max(0, end_ms - start_ms), 15000)
        if duration_ms < 400:
            continue
        destination = clips_dir / f"{segment['id']}.flac"
        completed = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-ss", f"{start_ms / 1000.0:.3f}",
             "-i", str(vocals_path), "-t", f"{duration_ms / 1000.0:.3f}",
             "-vn", "-map", "0:a:0", "-ac", "1", "-ar", "24000", "-c:a", "flac", str(destination)],
            capture_output=True, text=True, check=False,
        )
        if completed.returncode != 0 or not destination.is_file():
            continue
        segment["reference_audio"] = str(destination)
        score = min(1.0, max(0.0, float(segment.get("confidence", 0.8))))
        entry = {
            "path": str(destination),
            "source_segment_id": segment["id"],
            "duration_ms": duration_ms,
            "quality_score": score,
        }
        by_speaker.setdefault(segment.get("speaker"), []).append((duration_ms, score, entry))
    for profile in transcript.get("speakers", []):
        candidates = by_speaker.get(profile.get("id"), [])
        candidates.sort(key=lambda item: (-int(item[0] >= 2000), -item[1], -item[0]))
        profile["reference_clips"] = [entry for _, _, entry in candidates[:4]]


def _qwen_clone_prompt(model, reference, reference_text, adapter_root, request_id):
    from books_worker import _create_voice_clone_prompt, _normalize_ref_audio

    reference = Path(reference).expanduser().resolve()
    stat = reference.stat()
    key = (
        id(model), str(reference), stat.st_mtime_ns, stat.st_size,
        reference_text, str(adapter_root) if adapter_root is not None else None,
    )
    if key not in _QWEN_CLONE_PROMPT_CACHE:
        with tempfile.TemporaryDirectory(prefix="meais-dub-ref-") as temporary:
            ref_path = _normalize_ref_audio(reference, Path(temporary))
            _QWEN_CLONE_PROMPT_CACHE[key] = _create_voice_clone_prompt(
                model, ref_path, reference_text,
                adapter_root=adapter_root, request_id=request_id,
            )
    return _QWEN_CLONE_PROMPT_CACHE[key]


def _qwen_clone(request_id, data, model_id):
    if force_cpu() or not has_torch() or not has_package("qwen_tts") or not resolve_model_files(model_id):
        return None
    try:
        import torch
        from qwen_tts import Qwen3TTSModel

        device = "cuda" if has_cuda() else "cpu"
        cache_key = (model_id, device)
        if cache_key not in _QWEN_TTS_MODEL_CACHE:
            _QWEN_TTS_MODEL_CACHE[cache_key] = Qwen3TTSModel.from_pretrained(
                str(resolve_model_dir(model_id)), device_map="cuda" if device == "cuda" else None,
                dtype=torch.bfloat16 if device == "cuda" else torch.float32, attn_implementation="sdpa",
            )
        model = _QWEN_TTS_MODEL_CACHE[cache_key]
        from books_worker import (
            _adapter_reference_text,
            _apply_voice_adapter,
            _create_voice_clone_prompt,
            _find_ref_sample,
            _generate_tts,
            _generated_samples,
        )

        parameters = data.get("parameters") if isinstance(data.get("parameters"), dict) else {}
        voice = data.get("voice") or parameters.get("voice")
        voice_model_id = (
            data.get("voice_model_id")
            or data.get("adapter_model_id")
            or parameters.get("voice_model_id")
            or parameters.get("adapter_model_id")
        )
        if not voice_model_id and isinstance(voice, str) and resolve_model_dir(voice):
            voice_model_id = voice
        reference_audio = data.get("reference_audio") or parameters.get("reference_audio")
        if isinstance(reference_audio, (list, tuple)):
            reference_audio = reference_audio[0] if reference_audio else None
        reference_text = str(data.get("reference_text") or parameters.get("reference_text") or "")
        reference_clip = data.get("reference_clip") or {}

        adapter_id = None
        adapter_root = None
        speaker_name = None
        if voice_model_id:
            adapter_id = _apply_voice_adapter(model, {"voice_model_id": voice_model_id, "model_id": model_id})
            adapter_root = resolve_model_dir(adapter_id)
        elif isinstance(voice, str) and voice.strip():
            speaker_name = voice.strip()

        reference = None
        if reference_audio:
            reference = Path(str(reference_audio)).expanduser()
            if not reference.is_file():
                raise DomainError(f"reference audio {reference} does not exist")
        elif adapter_id:
            sample = _find_ref_sample(adapter_root) if adapter_root is not None else None
            if sample is not None:
                reference = sample
                if not reference_text:
                    reference_text = _adapter_reference_text(adapter_root)
            elif reference_clip.get("path") and Path(reference_clip["path"]).is_file():
                reference = Path(reference_clip["path"])
        elif reference_clip.get("path") and Path(reference_clip["path"]).is_file():
            reference = Path(reference_clip["path"])

        text = data["segment"]["translated_text"]
        target_lang = str(data.get("target_language") or parameters.get("target_language") or "").lower()
        language = {"ru": "Russian", "en": "English", "de": "German"}.get(target_lang, target_lang or "Auto")
        check_cancelled()
        emit_progress(request_id, 0.5, "synthesizing", model_id)
        if reference:
            prompt = _qwen_clone_prompt(
                model, reference, reference_text, adapter_root, request_id,
            )
            waveforms, rate = model.generate_voice_clone(text=text, language=language, voice_clone_prompt=prompt)
            samples = waveforms[0]
        else:
            result = _generate_tts(
                model,
                {"language": language, "reference_audio": [], "speaker": speaker_name},
                text,
                request_id=request_id,
            )
            samples, rate = _generated_samples(result)
        info = runtime_info("qwen_tts", device, model_id)
        if adapter_id:
            info["voice_adapter_id"] = adapter_id
        return samples, int(rate), info
    except (Cancelled, InvalidRequest):
        raise
    except DomainError:
        raise
    except Exception as error:
        raise DomainError(f"voice-clone synthesis failed: {error}") from error


def synthesize_tts(request_id, data, parameters=None):
    parameters = parameters or {}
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
    model_id = request_model_id(data, parameters, "model_id", default=_default_tts_model(data.get("target_language")))
    real = _qwen_clone(request_id, data, model_id)
    if real is None:
        raise DomainError(
            f"dubbing TTS requires the installed model `{model_id}` and the qwen-tts package; no output was written"
        )
    else:
        samples, native_rate, mode = real
        from _meais_models import resample_samples

        info = _write_audio_samples(output_path, resample_samples(samples, native_rate, sample_rate), sample_rate)
    segment = {"source_segment_id": source_segment_id, "speaker": speaker, "audio_path": str(output_path), "natural_duration_ms": info["duration_ms"], "sample_rate": sample_rate, "channels": info["channels"]}
    return {"segment": segment, **mode}, [str(output_path)]


def _silero_vad(request_id, path, model_id):
    if force_cpu():
        return None
    onnx_files = resolve_model_files(model_id, (".onnx",))
    torch_files = resolve_model_files(model_id, (".jit", ".pt", ".pth"))
    if not onnx_files and not torch_files:
        return None
    try:
        import numpy as np

        samples, rate = read_audio_samples(path, 16000)
        window = 512
        probabilities = []
        if onnx_files and has_onnxruntime():
            import onnxruntime as ort

            session = ort.InferenceSession(str(onnx_files[0]), providers=ort_providers())
            names = [item.name for item in session.get_inputs()]
            state = np.zeros((2, 1, 128), dtype=np.float32)
            for start in range(0, len(samples), window):
                check_cancelled()
                chunk = np.zeros(window, dtype=np.float32)
                part = samples[start:start + window]
                chunk[:len(part)] = part
                feed = {names[0]: chunk[None, :]}
                if "state" in names:
                    feed["state"] = state
                if "sr" in names:
                    feed["sr"] = np.array(16000, dtype=np.int64)
                output = session.run(None, feed)
                probability = float(np.asarray(output[0]).reshape(-1)[0])
                if "state" in names and len(output) > 1:
                    state = output[1]
                probabilities.append(probability)
            provider = session.get_providers()[0]
            runtime = "onnxruntime"
        elif torch_files and has_torch():
            import torch

            model = torch.jit.load(str(torch_files[0]), map_location="cpu").eval()
            for start in range(0, len(samples), window):
                check_cancelled()
                chunk = np.zeros(window, dtype=np.float32)
                part = samples[start:start + window]
                chunk[:len(part)] = part
                with torch.inference_mode():
                    probabilities.append(float(model(torch.from_numpy(chunk), 16000).reshape(-1)[0]))
            provider = "cpu"
            runtime = "torch"
        else:
            return None
        threshold = 0.5
        regions = []
        active = None
        for index, probability in enumerate(probabilities + [0.0]):
            check_cancelled()
            if probability >= threshold and active is None:
                active = index * window
            elif probability < threshold and active is not None:
                regions.append({"start_ms": round(active * 1000 / 16000), "end_ms": round(index * window * 1000 / 16000), "confidence": float(probability)})
                active = None
        return regions, runtime_info(runtime, provider, model_id)
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"Silero VAD inference failed: {error}") from error


def vad(request_id, data, parameters=None):
    parameters = parameters or {}
    _object(data, "VAD")
    path_value = data.get("audio_path") or data.get("input_audio") or data.get("vocals_path")
    audio_path = _path(path_value, "audio_path")
    model_id = request_model_id(data, parameters, "model_id", default="silero-vad")
    real = _silero_vad(request_id, audio_path, model_id)
    if real is not None:
        segments, mode = real
        return {"segments": segments, "speech_segments": segments, **mode}
    raise DomainError(
        f"VAD model `{model_id}` or its runtime is unavailable; no speech detection result was produced"
    )


def _opus_model_id(configured, source_language, target_language):
    source = str(source_language or "").lower().split("-")[0]
    target = str(target_language or "").lower().split("-")[0]
    if not source:
        source = "ru" if target == "en" else "en"
    pair = f"{source}-{target}"
    if pair not in ("en-ru", "ru-en", "en-de", "de-en"):
        raise DomainError(f"Opus-MT translation does not have a bundled model for {pair}")
    return f"mirror-opus-mt-{pair}"


def translate(request_id, data, parameters=None):
    parameters = parameters or {}
    _object(data, "translation")
    texts = data.get("texts")
    if not isinstance(texts, list) or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise InvalidRequest("translation texts must be nonempty strings")
    configured = request_model_id(data, parameters, "model_id", default="mirror-opus-mt-en-ru")
    model_id = _opus_model_id(configured, data.get("source_language"), data.get("target_language"))
    if not resolve_model_files(model_id):
        raise DomainError(f"translation model `{model_id}` is not installed; no translation was produced")
    if not has_torch() or not has_package("transformers"):
        raise DomainError("Opus-MT translation requires the torch and transformers packages")
    model = None
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        device = "cuda" if has_cuda() else "cpu"
        cache_key = (model_id, device)
        if cache_key not in _OPUS_MT_MODEL_CACHE:
            root = str(resolve_model_dir(model_id))
            tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(
                root, local_files_only=True,
                dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            ).eval()
            model.to(device)
            _OPUS_MT_MODEL_CACHE[cache_key] = (tokenizer, model)
        tokenizer, model = _OPUS_MT_MODEL_CACHE[cache_key]
        translations = []
        for start in range(0, len(texts), 8):
            check_cancelled()
            batch = texts[start:start + 8]
            encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True)
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.inference_mode():
                generated = model.generate(**encoded, max_new_tokens=int(data.get("max_new_tokens", 256)))
            translations.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
            emit_progress(request_id, min(1.0, (start + len(batch)) / max(1, len(texts))), "translating", model_id)
        check_cancelled()
        if len(translations) != len(texts) or any(not text.strip() for text in translations):
            raise RuntimeError("translation model returned an empty or incomplete result")
        return {
            "translations": translations,
            "source_language": data.get("source_language"),
            "target_language": data.get("target_language"),
            **runtime_info("transformers_opus_mt", device, model_id),
        }, []
    except (Cancelled, InvalidRequest):
        raise
    except DomainError:
        raise
    except Exception as error:
        raise DomainError(f"Opus-MT translation failed: {error}") from error


def dispatch(request_id, operation, data, parameters):
    if operation == "books.accentuate":
        from books_worker import accentuate

        return accentuate(data, parameters)
    if operation == "stem_separate":
        return stem_separate(request_id, data, parameters)
    if operation == "asr_diarize":
        return asr_diarize(request_id, data, parameters)
    if operation == "synthesize_tts":
        return synthesize_tts(request_id, data, parameters)
    if operation == "translate":
        return translate(request_id, data, parameters)
    if operation == "dubbing.vad":
        return vad(request_id, data, parameters)
    raise InvalidRequest(f"unsupported operation: {operation}")


if __name__ == "__main__":
    run_worker_main(dispatch, "meais_dubbing")
