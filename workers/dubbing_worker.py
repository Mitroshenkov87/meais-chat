#!/usr/bin/env python3
import json
import uuid
import wave
from pathlib import Path

from _meais_models import (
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
    write_wav_samples,
)
from _meais_wire import Cancelled, DomainError, InvalidRequest, check_cancelled, emit_progress, run_worker, write_pcm_wav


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


def _tiger_separate(request_id, data, model_id):
    if force_cpu() or not has_torch() or not has_package("look2hear") or not resolve_model_files(model_id, (".json", ".safetensors")):
        return None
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
    model_id = request_model_id(data, parameters, "model_id", default="tiger-dnr")
    real = _tiger_separate(request_id, data, model_id)
    if real is None:
        emit_progress(request_id, 0.25, "separating")
        write_pcm_wav(vocals, duration_sec=0.5, sample_rate=24000, freq_hz=220.0)
        emit_progress(request_id, 0.65, "separating")
        write_pcm_wav(accompaniment, duration_sec=0.5, sample_rate=24000, freq_hz=110.0)
        mode = {"fallback_mode": "cpu_baseline"}
    else:
        speech, background, rate, mode = real
        write_wav_samples(vocals, speech, rate)
        check_cancelled()
        write_wav_samples(accompaniment, background, rate)
    return {"vocals_path": str(vocals), "accompaniment_path": str(accompaniment), **mode}, [str(vocals), str(accompaniment)]


def _speaker_turns(path, model_id, device):
    if force_cpu() or not has_torch() or not has_package("pyannote.audio") or not resolve_model_files(model_id):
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
        samples, rate = read_audio_samples(path, 16000)
        result = pipeline({"waveform": torch.from_numpy(samples)[None, :], "sample_rate": rate})
        annotation = getattr(result, "exclusive_speaker_diarization", None) or getattr(result, "speaker_diarization", None) or result
        return [
            {"start": turn.start, "end": turn.end, "speaker": str(label)}
            for turn, _, label in annotation.itertracks(yield_label=True)
        ]
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"speaker diarization failed: {error}") from error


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


def _real_asr(request_id, data, parameters):
    asr_id = request_model_id(data, parameters, "asr_model_id", "model_id", default="faster-whisper-large-v3")
    diar_id = request_model_id(data, parameters, "diarization_model_id", default="pyannote-community-1")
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
        turns = _speaker_turns(data["vocals_path"], diar_id, device)
        _assign_speakers(data["vocals_path"], segments, turns)
        return segments, words, info, device, asr_id, turns is not None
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
        text = raw["text"].strip() or "[speech]"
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
        raw, words, info, device, model_id, used_pyannote = real
        if not raw:
            raise DomainError("ASR returned no transcript segments")
        mode = runtime_info("faster_whisper", device, model_id)
        mode["diarization_runtime"] = "pyannote" if used_pyannote else "mfcc_clustering"
        return _transcript_output(vocals_path, getattr(info, "language", data.get("source_language")), raw, words, mode)
    duration_ms = _duration_ms(vocals_path)
    segment = {
        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"meais-dubbing:{vocals_path}")), "speaker": "speaker-0",
        "start_ms": 0, "end_ms": duration_ms, "text": "[speech]", "confidence": 0.5,
        "quality": {"speech_probability": 0.5, "signal_to_noise_db": 0.0}, "reference_audio": None,
    }
    profile = {"id": "speaker-0", "reference_clips": [], "total_speech_ms": duration_ms, "average_pitch_hz": None, "average_energy_db": None}
    emit_progress(request_id, 0.7, "transcribing")
    transcript = {"source_language": data.get("source_language"), "speakers": [profile], "segments": [segment]}
    return {"transcript": transcript, "segments": [segment], "words": [], "speakers": [profile], "fallback_mode": "cpu_baseline"}


def _qwen_clone(request_id, data, model_id):
    if force_cpu() or not has_torch() or not has_package("qwen_tts") or not resolve_model_files(model_id):
        return None
    try:
        import torch
        from qwen_tts import Qwen3TTSModel

        device = "cuda" if has_cuda() else "cpu"
        model = Qwen3TTSModel.from_pretrained(
            str(resolve_model_dir(model_id)), device_map="cuda" if device == "cuda" else None,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32, attn_implementation="sdpa",
        )
        reference = data["reference_clip"]["path"]
        text = data["segment"]["translated_text"]
        language = {"ru": "Russian", "en": "English"}.get(str(data.get("target_language", "")).lower(), "Auto")
        prompt = model.create_voice_clone_prompt(ref_audio=reference, ref_text=data.get("reference_text", ""), x_vector_only_mode=not bool(data.get("reference_text")))
        check_cancelled()
        emit_progress(request_id, 0.5, "synthesizing", model_id)
        waveforms, rate = model.generate_voice_clone(text=text, language=language, voice_clone_prompt=prompt)
        return waveforms[0], int(rate), runtime_info("qwen_tts", device, model_id)
    except (Cancelled, InvalidRequest):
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
    target_duration = max(1, int(translated.get("end_ms", 500)) - int(translated.get("start_ms", 0)))
    duration_sec = min(30.0, max(0.001, target_duration / 1000))
    model_id = request_model_id(data, parameters, "model_id", default="qwen3-tts-1.7b-base")
    real = _qwen_clone(request_id, data, model_id)
    if real is None:
        emit_progress(request_id, 0.4, "synthesizing")
        info = write_pcm_wav(output_path, duration_sec=duration_sec, sample_rate=sample_rate)
        mode = {"fallback_mode": "cpu_baseline"}
    else:
        samples, native_rate, mode = real
        from _meais_models import resample_samples

        info = write_wav_samples(output_path, resample_samples(samples, native_rate, sample_rate), sample_rate)
    segment = {"source_segment_id": source_segment_id, "speaker": speaker, "audio_path": str(output_path), "natural_duration_ms": info["duration_ms"], "sample_rate": sample_rate, "channels": info["channels"]}
    return {"segment": segment, **mode}, [str(output_path)]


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
        "source_segment_id": translated.get("source_segment_id"), "speaker": translated.get("speaker"),
        "target_start_ms": target_start, "target_end_ms": target_end, "start_ms": target_start,
        "end_ms": target_start + info["duration_ms"], "audio_path": str(output_path),
        "stretch_rate": stretch_rate, "shift_ms": 0, "translated_text": translated.get("translated_text", ""),
    }
    if segment["end_ms"] <= segment["start_ms"]:
        segment["end_ms"] = target_end
    return {"segment": segment, "fallback_mode": "cpu_baseline"}, [str(output_path)]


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
    duration_ms = _duration_ms(audio_path)
    emit_progress(request_id, 0.6, "detecting_speech")
    segments = [{"start_ms": 0, "end_ms": duration_ms, "confidence": 0.5}]
    return {"segments": segments, "speech_segments": segments, "fallback_mode": "cpu_baseline"}


def dispatch(request_id, operation, data, parameters):
    if operation == "stem_separate":
        return stem_separate(request_id, data, parameters)
    if operation == "asr_diarize":
        return asr_diarize(request_id, data, parameters)
    if operation == "synthesize_tts":
        return synthesize_tts(request_id, data, parameters)
    if operation == "time_stretch_align":
        return time_stretch_align(request_id, data)
    if operation == "dubbing.vad":
        return vad(request_id, data, parameters)
    raise InvalidRequest(f"unsupported operation: {operation}")


if __name__ == "__main__":
    raise SystemExit(run_worker(dispatch, "meais_dubbing"))
