#!/usr/bin/env python3
import csv
import hashlib
import inspect
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from _meais_models import (
    force_cpu,
    has_cuda,
    has_package,
    has_torch,
    models_dir,
    read_audio_samples,
    request_model_id,
    resolve_model_dir,
    resolve_model_files,
    resample_samples,
    runtime_info,
    valid_model_id,
    write_wav_samples,
)
from _meais_wire import Cancelled, DomainError, InvalidRequest, check_cancelled, emit_log, emit_progress, run_worker_main


VOICE_DATASET_SUFFIXES = (".flac", ".opus", ".wav")
TTS_CODEC_TOKENS_PER_SECOND = 12
TTS_SPEECH_CHARACTERS_PER_SECOND = 12
TTS_TOKEN_SAFETY_FACTOR = 2.5
TTS_TOKEN_ALLOWANCE = 36
TTS_MIN_NEW_TOKENS = 144  # 12 seconds at the 12 Hz codec rate.
TTS_ABSOLUTE_MAX_NEW_TOKENS = 2048

# The Rust worker pool keeps this process alive between chunks. Keep heavyweight
# inference objects at module scope so subsequent requests reuse them.
_TTS_MODEL_CACHE = {}
_TTS_ACTIVE_ADAPTERS = {}
_RUACCENT_ENGINE = None
_RUACCENT_KEY = None
_VOICE_PROMPT_CACHE = {}


def _tts_max_new_tokens(text):
    # At 12 codec tokens/s and roughly 12 spoken characters/s, the expected
    # token count is close to the character count. Allow for slower speech and
    # a short tail, but do not let a missed EOS turn into minutes of silence.
    estimated = math.ceil(
        len(text) / TTS_SPEECH_CHARACTERS_PER_SECOND
        * TTS_CODEC_TOKENS_PER_SECOND
        * TTS_TOKEN_SAFETY_FACTOR
        + TTS_TOKEN_ALLOWANCE
    )
    return min(TTS_ABSOLUTE_MAX_NEW_TOKENS, max(TTS_MIN_NEW_TOKENS, estimated))


def _trim_trailing_silence(samples, sample_rate, threshold_db=-50.0):
    import numpy as np

    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(samples) == 0:
        return samples
    maximum_silence = int(sample_rate * 1.5)
    non_silent = np.flatnonzero(np.abs(samples) > 10.0 ** (threshold_db / 20.0))
    last_sound = int(non_silent[-1]) + 1 if len(non_silent) else 0
    if len(samples) - last_sound <= maximum_silence:
        return samples
    # Preserve a natural short decay while removing runaway post-EOS silence.
    end = min(len(samples), last_sound + max(1, int(sample_rate * 0.25)))
    return samples[:end]


def _default_tts_model(language=None):
    language = str(language or "").lower().split("-")[0].split("_")[0]
    return "mirror-qwen3-tts-12hz-1.7b-ru-stress-cf" if language == "ru" else "mirror-qwen3-tts-12hz-1.7b-base"


def _find_ref_sample(root):
    return next(
        (root / f"ref_sample{suffix}" for suffix in VOICE_DATASET_SUFFIXES
         if (root / f"ref_sample{suffix}").is_file()),
        None,
    )


def _adapter_reference_text(root):
    if root is None:
        return ""
    for name in ("voice.json", "training_meta.json"):
        path = root / name
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8")).get("ref_sample_text", "")
        except (OSError, ValueError, AttributeError):
            value = ""
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _load_speaker_centroid(root, request_id=None):
    if root is None:
        return None
    path = Path(root) / "speaker_centroid.safetensors"
    if not path.is_file():
        return None
    try:
        import torch
        from safetensors.torch import load_file

        centroid = load_file(str(path), device="cpu").get("speaker_embedding")
        if centroid is None or centroid.ndim != 1 or centroid.numel() == 0:
            raise ValueError("missing or invalid speaker_embedding tensor")
        if not bool(torch.isfinite(centroid).all()):
            raise ValueError("speaker_embedding contains non-finite values")
        return centroid
    except Exception as error:
        warning = f"Could not read speaker centroid {path}; falling back to the reference clip: {error}"
        if request_id is not None:
            emit_log(request_id, "warn", warning, target="books.voice_clone")
        return None


def _create_voice_clone_prompt(model, reference, reference_text, adapter_root=None, request_id=None):
    prompt = model.create_voice_clone_prompt(
        ref_audio=str(reference), ref_text=reference_text,
        x_vector_only_mode=not bool(reference_text),
    )
    centroid = _load_speaker_centroid(adapter_root, request_id)
    if centroid is None:
        return prompt
    try:
        items = prompt if isinstance(prompt, list) else [prompt]
        embeddings = [
            centroid.to(
                device=item.ref_spk_embedding.device,
                dtype=item.ref_spk_embedding.dtype,
            )
            for item in items
        ]
        for item, embedding in zip(items, embeddings):
            item.ref_spk_embedding = embedding
            item.ref_code = None
            item.x_vector_only_mode = True
            item.icl_mode = False
            item.ref_text = None
        if request_id is not None:
            emit_progress(request_id, 0.4, "loading_voice", "speaker centroid")
    except Exception as error:
        warning = f"Could not apply speaker centroid; falling back to the reference clip: {error}"
        if request_id is not None:
            emit_log(request_id, "warn", warning, target="books.voice_clone")
    return prompt


def _condition_synth_samples(samples, sample_rate):
    import numpy as np

    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(samples) == 0:
        return samples
    samples = _trim_trailing_silence(samples, sample_rate)
    # Remove DC offset to prevent boundary clicks/pops.
    samples = samples - float(np.mean(samples))
    # Smooth raised-cosine fade-in (10 ms) and fade-out (25 ms) so speech never
    # ends abruptly ("valve-shut" cutoff) when joined with pauses.
    fade_in = min(int(sample_rate * 0.010), len(samples) // 4)
    fade_out = min(int(sample_rate * 0.025), len(samples) // 4)
    if fade_in > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in, dtype=np.float32)))
        samples[:fade_in] *= ramp_in
    if fade_out > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_out, dtype=np.float32)))
        samples[-fade_out:] *= ramp_out
    # Append a short 60 ms silent tail pad so trailing consonant decay is never clipped.
    tail_pad = np.zeros(max(1, int(sample_rate * 0.060)), dtype=np.float32)
    return np.concatenate([samples, tail_pad]).astype(np.float32)


def _normalize_ref_audio(path, directory):
    if path.suffix.lower() == ".wav":
        return path
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise DomainError("FLAC and Opus voice datasets require FFmpeg")
    output = directory / (path.stem + ".wav")
    result = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
         "-ar", "24000", "-c:a", "pcm_s16le", str(output)],
        capture_output=True, text=True, check=False,
    )
    if result.returncode or not output.is_file():
        raise DomainError(f"could not normalize voice sample {path}: {result.stderr.strip()}")
    return output


def _store_voice_reference(source, adapter_dir):
    suffix = source.suffix.lower()
    if suffix not in VOICE_DATASET_SUFFIXES:
        raise DomainError(f"unsupported voice reference format: {suffix}")
    destination = adapter_dir / f"ref_sample{suffix}"
    shutil.copy2(source, destination)
    return destination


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


def _load_tts(model_id, use_cache=True):
    device = "cuda" if has_cuda() else "cpu"
    cache_key = (model_id, device)
    if use_cache and cache_key in _TTS_MODEL_CACHE:
        return _TTS_MODEL_CACHE[cache_key]
    if force_cpu() or not has_torch() or not resolve_model_files(model_id):
        return None
    if not has_package("qwen_tts") and not has_package("transformers"):
        return None
    root = resolve_model_dir(model_id)
    try:
        import torch

        if has_package("qwen_tts"):
            from qwen_tts import Qwen3TTSModel

            model = Qwen3TTSModel.from_pretrained(
                str(root),
                device_map="cuda" if has_cuda() else None,
                dtype=torch.bfloat16 if has_cuda() else torch.float32,
                attn_implementation="sdpa",
            )
        else:
            from transformers import AutoModel

            model = AutoModel.from_pretrained(
                str(root), trust_remote_code=True, local_files_only=True,
                dtype=torch.bfloat16 if has_cuda() else torch.float32,
            )
            if has_cuda():
                model = model.cuda()
        if use_cache:
            _TTS_MODEL_CACHE[cache_key] = model
        return model
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"could not load TTS model `{model_id}`: {error}") from error


def _voice_base_model(root):
    if root is None:
        return ""
    for name in ("meais-model.json", "voice.json", "training_meta.json"):
        path = root / name
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if name == "meais-model.json":
                value = value.get("metadata", {}).get("base_model", "")
            else:
                value = value.get("base_model", value.get("base_model_id", ""))
        except (OSError, ValueError, AttributeError):
            value = ""
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _apply_voice_adapter(model, data):
    parameters = data.get("parameters") if isinstance(data.get("parameters"), dict) else {}
    adapter_id = (
        data.get("voice_model_id")
        or data.get("adapter_model_id")
        or parameters.get("voice_model_id")
        or parameters.get("adapter_model_id")
    )
    voice_id = data.get("voice_id", data.get("speaker"))
    if not adapter_id and isinstance(voice_id, str) and resolve_model_dir(voice_id):
        adapter_id = voice_id

    target = getattr(getattr(model, "model", model), "talker", model)
    model_key = id(model)
    active_id = _TTS_ACTIVE_ADAPTERS.get(model_key)
    loaded = set(getattr(target, "peft_config", {}) or {})
    if active_id is not None:
        loaded.add(active_id)
    if not adapter_id:
        # A no-voice request after an adapted request must run the base model,
        # not silently retain the previous voice.
        if active_id is not None or loaded:
            unload = getattr(target, "unload", None)
            if not callable(unload):
                raise DomainError("the active voice adapter cannot be detached from this TTS runtime")
            target = unload()
            model.model.talker = target
            _TTS_ACTIVE_ADAPTERS.pop(model_key, None)
        return None
    if active_id == adapter_id:
        return adapter_id
    if not has_package("peft"):
        raise DomainError("a voice adapter was supplied but PEFT is unavailable")
    files = resolve_model_files(adapter_id, (".safetensors", ".bin", ".json"))
    if not files:
        raise DomainError(f"voice adapter `{adapter_id}` is not present in the MDL store")
    adapter_root = resolve_model_dir(adapter_id)
    expected_base = _voice_base_model(adapter_root)
    selected_base = str(data.get("model_id") or data.get("base_model_id") or "")
    if expected_base and selected_base and expected_base != selected_base:
        raise DomainError(
            f"voice LoRA/base model mismatch: voice `{adapter_id}` requires `{expected_base}`, "
            f"but `{selected_base}` was selected"
        )
    try:
        from peft import PeftModel

        if adapter_id in loaded:
            target.set_adapter(adapter_id)
        elif loaded:
            target.load_adapter(str(adapter_root), adapter_name=adapter_id, is_trainable=False)
            target.set_adapter(adapter_id)
        else:
            target = PeftModel.from_pretrained(
                target, str(adapter_root), adapter_name=adapter_id, is_trainable=False,
            )
            model.model.talker = target
        _TTS_ACTIVE_ADAPTERS[model_key] = adapter_id
        return adapter_id
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"could not apply voice adapter `{adapter_id}`: {error}") from error


def _call_tts(method, kwargs):
    try:
        parameters = inspect.signature(method).parameters.values()
    except (TypeError, ValueError):
        return method(**kwargs)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return method(**kwargs)
    accepted = {parameter.name for parameter in parameters}
    return method(**{key: value for key, value in kwargs.items() if key in accepted})


def _custom_speaker(model, data):
    get_speakers = getattr(model, "get_supported_speakers", None)
    if not callable(get_speakers):
        return None
    speakers = list(get_speakers() or [])
    if not speakers:
        return None
    requested = data.get("speaker")
    if requested in speakers:
        return requested
    return next((speaker for speaker in ("Ryan", "Vivian") if speaker in speakers), speakers[0])


def _tts_model_type(model):
    for candidate in (model, getattr(model, "model", None)):
        if candidate is None:
            continue
        value = getattr(candidate, "tts_model_type", None)
        config = getattr(candidate, "config", None)
        if value is None and isinstance(config, dict):
            value = config.get("tts_model_type")
        if value is None:
            value = getattr(config, "tts_model_type", None)
        if isinstance(value, str) and value:
            return value.lower()
    return None


def _default_reference_voice(request_id=None):
    root = resolve_model_dir("voices-ru")
    if root is None:
        raise DomainError(
            "the base TTS model needs reference audio; install voices-ru or supply a reference audio file"
        )
    candidates = [root / "noa"] + [root / name for name in ("levi", "miriam", "natan", "rivka", "shimon")]
    voice = next((folder for folder in candidates if _find_ref_sample(folder) is not None), None)
    if voice is None:
        raise DomainError(
            "voices-ru has no voice folder with ref_sample FLAC/Opus/WAV; install voices-ru or supply a reference audio file"
        )
    reference_text = ""
    for name in ("voice.json", "training_meta.json"):
        path = voice / name
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8")).get("ref_sample_text", "")
        except (OSError, ValueError, AttributeError):
            value = ""
        if isinstance(value, str) and value.strip():
            reference_text = value.strip()
            break
    if request_id is not None:
        emit_progress(request_id, 0.4, "loading_voice", f"default reference voices-ru/{voice.name}")
    return _find_ref_sample(voice), reference_text, voice


def _cached_voice_clone_prompt(model, reference, reference_text, adapter_root=None, request_id=None):
    reference = Path(reference).expanduser().resolve()
    stat = reference.stat()
    cache_key = (
        id(model), str(reference), stat.st_mtime_ns, stat.st_size,
        reference_text, str(adapter_root) if adapter_root is not None else None,
    )
    if cache_key not in _VOICE_PROMPT_CACHE:
        with tempfile.TemporaryDirectory(prefix="meais-books-reference-") as temporary:
            normalized = _normalize_ref_audio(reference, Path(temporary))
            _VOICE_PROMPT_CACHE[cache_key] = _create_voice_clone_prompt(
                model, normalized, reference_text,
                adapter_root=adapter_root, request_id=request_id,
            )
    return _VOICE_PROMPT_CACHE[cache_key]


def _generate_without_reference(model, data, text, language, kwargs, request_id=None):
    model_type = _tts_model_type(model)
    if model_type == "base" and hasattr(model, "generate_voice_clone"):
        reference, reference_text, voice_root = _default_reference_voice(request_id)
        prompt = _cached_voice_clone_prompt(
            model, reference, reference_text,
            adapter_root=voice_root, request_id=request_id,
        )
        return model.generate_voice_clone(
            text=text, language=language, voice_clone_prompt=prompt, **kwargs
        )
    description = (
        "A neutral adult Russian audiobook narrator with clear diction, a steady pace, and natural expressive intonation."
        if language == "Russian" else
        "A neutral adult English audiobook narrator with clear diction, a steady pace, and natural expressive intonation."
    )
    attempts = []
    errors = []
    if model_type == "voice_design" and hasattr(model, "generate_voice_design"):
        attempts.append(("generate_voice_design", {
            "text": text, "language": language, "instruct": description, **kwargs,
        }))
    if model_type == "custom_voice" and hasattr(model, "generate_custom_voice"):
        speaker = _custom_speaker(model, data)
        if speaker is not None:
            attempts.append(("generate_custom_voice", {
                "text": text, "language": language, "speaker": speaker,
                "instruct": description, **kwargs,
            }))
    if hasattr(model, "generate"):
        attempts.append(("generate", {"text": text, "language": language, **kwargs}))
    for name, arguments in attempts:
        try:
            return _call_tts(getattr(model, name), arguments)
        except (Cancelled, InvalidRequest):
            raise
        except Exception as error:
            errors.append(f"{name}: {error}")
    detail = f"; {'; '.join(errors)}" if errors else ""
    raise DomainError(f"the loaded TTS model has no usable speech generation path without reference audio{detail}")


def _generate_tts(model, data, text, request_id=None):
    language = data.get("language", "Auto")
    language = {"ru": "Russian", "en": "English"}.get(str(language).lower(), language)
    references = data.get("reference_audio") or []
    if isinstance(references, (str, Path)):
        references = [references]
    return _generate_with_references(model, data, text, language, references, request_id)


def _generate_with_references(model, data, text, language, references, request_id=None):
    parameters = data.get("parameters") if isinstance(data.get("parameters"), dict) else {}
    ref_text = (
        data.get("reference_text")
        or data.get("ref_text")
        or parameters.get("reference_text")
        or parameters.get("ref_text")
    )
    kwargs = {}
    for key in ("temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens"):
        if key in data:
            kwargs[key] = data[key]
        elif key in data.get("parameters", {}):
            kwargs[key] = data["parameters"][key]
    if "max_new_tokens" not in kwargs:
        kwargs["max_new_tokens"] = _tts_max_new_tokens(text)
    else:
        kwargs["max_new_tokens"] = min(int(kwargs["max_new_tokens"]), TTS_ABSOLUTE_MAX_NEW_TOKENS)
    seed = data.get("seed")
    if seed is not None:
        import torch

        torch.manual_seed(int(seed))
        if has_cuda():
            torch.cuda.manual_seed_all(int(seed))
    if hasattr(model, "generate_voice_clone"):
        prompt = None
        if references:
            prompt = _cached_voice_clone_prompt(
                model, references[0], ref_text or "", request_id=request_id,
            )
        elif hasattr(model, "create_voice_clone_prompt") and data.get("voice_model_id"):
            adapter_root = resolve_model_dir(data["voice_model_id"])
            reference = _find_ref_sample(adapter_root)
            if reference is not None:
                resolved_ref_text = (ref_text or "").strip() or _adapter_reference_text(adapter_root)
                prompt = _cached_voice_clone_prompt(
                    model, reference, resolved_ref_text,
                    adapter_root=adapter_root, request_id=request_id,
                )
        if prompt is None and not references:
            return _generate_without_reference(model, data, text, language, kwargs, request_id)
        return model.generate_voice_clone(
            text=text, language=language, voice_clone_prompt=prompt, **kwargs
        ) if prompt is not None else model.generate_voice_clone(
            text=text, language=language, ref_audio=str(references[0]), ref_text=ref_text or "", **kwargs
        )
    return _generate_without_reference(model, data, text, language, kwargs, request_id)


def _generated_samples(result):
    if isinstance(result, tuple) and len(result) >= 2:
        return result[0][0] if isinstance(result[0], (list, tuple)) else result[0], int(result[1])
    if isinstance(result, dict):
        samples = result.get("audio", result.get("waveform", result.get("samples")))
        rate = result.get("sample_rate", 24000)
        return samples[0] if isinstance(samples, (list, tuple)) else samples, int(rate)
    if hasattr(result, "cpu"):
        result = result.detach().float().cpu().numpy()
    return result, 24000


def _write_synth_audio(output_path, samples, rate):
    if output_path.suffix.lower() != ".flac":
        return write_wav_samples(output_path, samples, rate)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise DomainError("FLAC narration intermediates require FFmpeg in the Python worker")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-f", "f32le", "-ar", str(rate),
         "-ac", "1", "-i", "pipe:0", "-c:a", "flac", str(output_path)],
        input=samples.astype("<f4").tobytes(), capture_output=True, check=False,
    )
    if result.returncode or not output_path.is_file():
        raise DomainError(f"could not encode FLAC narration: {result.stderr.decode(errors='replace').strip()}")
    return {"duration_ms": max(1, round(len(samples) * 1000 / rate)), "channels": 1, "sample_rate": rate}


def synthesize(request_id, data, parameters=None):
    parameters = parameters or {}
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
    started = time.monotonic()
    model_id = request_model_id(data, parameters, "model_id", "base_model_id", "tts_model_id", default=_default_tts_model(data.get("language")))
    model = _load_tts(model_id)
    if model is None:
        raise DomainError(
            f"TTS model `{model_id}` or its runtime is unavailable; no output was written"
        )
    else:
        emit_progress(request_id, 0.2, "loading_voice", model_id)
        adapter_id = _apply_voice_adapter(model, data)
        check_cancelled()
        emit_progress(request_id, 0.5, "synthesizing", model_id)
        try:
            result = _generate_tts(model, {**data, "voice_model_id": adapter_id or data.get("voice_model_id")}, text, request_id=request_id)
            samples, native_rate = _generated_samples(result)
            import numpy as np

            samples = np.asarray(samples, dtype=np.float32).reshape(-1)
            if speed != 1.0 and len(samples):
                length = max(1, round(len(samples) / speed))
                samples = np.interp(np.linspace(0, len(samples) - 1, length), np.arange(len(samples)), samples).astype(np.float32)
            samples = resample_samples(samples, native_rate, sample_rate)
            samples = _condition_synth_samples(samples, sample_rate)
            audio_info = _write_synth_audio(output_path, samples, sample_rate)
        except DomainError:
            raise
        except (Cancelled, InvalidRequest):
            raise
        except Exception as error:
            raise DomainError(f"TTS inference failed: {error}") from error
        mode = runtime_info("qwen_tts", "cuda" if has_cuda() else "cpu", model_id)
        if adapter_id:
            mode["voice_adapter_id"] = adapter_id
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
        "channels": audio_info["channels"],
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
        **mode,
    }
    return output, [str(output_path)]


def _model_accentuate(text, data, parameters):
    global _RUACCENT_ENGINE, _RUACCENT_KEY

    model_id = request_model_id(data if isinstance(data, dict) else {}, parameters, "model_id", default="mirror-ruaccent-accentuator")
    if force_cpu() or not has_package("ruaccent") or not resolve_model_files(model_id):
        return None
    try:
        device = "CUDA" if has_cuda() else "CPU"
        cache_key = (model_id, device)
        if _RUACCENT_ENGINE is None or _RUACCENT_KEY != cache_key:
            from ruaccent import RUAccent

            engine = RUAccent()
            engine.load(
                omograph_model_size="turbo2", use_dictionary=False,
                device=device, workdir=str(resolve_model_dir(model_id)),
            )
            _RUACCENT_ENGINE = engine
            _RUACCENT_KEY = cache_key
        engine = _RUACCENT_ENGINE
        acute = "\u0301"
        vowels = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
        marked = re.sub(f"([{vowels}]){acute}", r"+\1", text)
        processed = engine.process_all(marked)
        return re.sub(f"\\+([{vowels}])", lambda match: match.group(1) + acute, processed), model_id
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"RUAccent inference failed: {error}") from error


def accentuate(data, parameters=None):
    parameters = parameters or {}
    text = data if isinstance(data, str) else data.get("text", "") if isinstance(data, dict) else ""
    if not isinstance(text, str) or not text.strip():
        raise InvalidRequest("accentuation text must not be empty")
    model_result = _model_accentuate(text, data, parameters)
    if model_result is None:
        model_id = request_model_id(data if isinstance(data, dict) else {}, parameters, "model_id", default="mirror-ruaccent-accentuator")
        raise DomainError(
            f"RUAccent model `{model_id}` is unavailable: the ruaccent package and model files are required"
        )
    accentuated, model_id = model_result
    return {"text": accentuated, "accentuated_text": accentuated, **runtime_info("ruaccent", "cuda" if has_cuda() else "cpu", model_id)}


def _voice_dataset(root):
    rows = []
    for audio in sorted(
        path for suffix in VOICE_DATASET_SUFFIXES for path in root.rglob(f"*{suffix}")
    ):
        candidates = [audio.with_suffix(".txt"), audio.with_name(audio.name + ".txt")]
        transcript = next((path for path in candidates if path.is_file()), None)
        if transcript is not None and transcript.read_text(encoding="utf-8-sig").strip():
            rows.append((audio, transcript.read_text(encoding="utf-8-sig").strip()))
    return rows


def _voice_embedding(hf, samples, device, dtype):
    import torch
    from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

    with torch.no_grad():
        mel = mel_spectrogram(
            torch.from_numpy(samples).unsqueeze(0), n_fft=1024, num_mels=128,
            sampling_rate=24000, hop_size=256, win_size=1024, fmin=0, fmax=12000,
        ).transpose(1, 2)
        embedding = hf.speaker_encoder(mel.to(device=device, dtype=dtype))
    return embedding[0].float().cpu().numpy()


def _voice_centroid(hf, rows, device, dtype):
    import numpy as np

    embeddings = []
    embedding_indices = []
    for index, (audio_path, _text) in enumerate(rows[:64]):
        check_cancelled()
        samples, _rate = read_audio_samples(audio_path, 24000)
        if 3.0 <= len(samples) / 24000 <= 20.0:
            embeddings.append(_voice_embedding(hf, samples, device, dtype))
            embedding_indices.append(index)
    if not embeddings:
        samples, _rate = read_audio_samples(rows[0][0], 24000)
        embeddings.append(_voice_embedding(hf, samples, device, dtype))
        embedding_indices.append(0)
    values = np.stack(embeddings).astype(np.float64)
    norms = np.linalg.norm(values, axis=1)
    direction = (values / np.maximum(norms[:, None], 1e-9)).mean(axis=0)
    direction /= np.linalg.norm(direction) or 1.0
    centroid = direction * float(np.median(norms))
    reference_index = embedding_indices[int(np.argmin(np.linalg.norm(values - centroid[None, :], axis=1)))]
    return centroid.astype(np.float32), reference_index


def _teacher_forcing(sample, talker, config, device):
    import torch

    codec = sample["codec_ids"]
    text_ids = sample["text_ids"]
    token_type = text_ids.dtype
    special = torch.tensor([[config.tts_bos_token_id, config.tts_eos_token_id, config.tts_pad_token_id]], device=device, dtype=token_type)
    tts_bos, tts_eos, tts_pad = talker.text_projection(talker.get_text_embeddings()(special)).chunk(3, dim=1)
    role = talker.text_projection(talker.get_text_embeddings()(text_ids[:, :3]))
    talker_config = config.talker_config
    language_id = talker_config.codec_language_id.get(sample["language"]) if talker_config.codec_language_id else None
    prefill = [[talker_config.codec_think_id, talker_config.codec_think_bos_id, language_id, talker_config.codec_think_eos_id]] if language_id is not None else [[talker_config.codec_nothink_id, talker_config.codec_think_bos_id, talker_config.codec_think_eos_id]]
    embeddings = talker.get_input_embeddings()
    prefix = embeddings(torch.tensor(prefill, device=device, dtype=token_type))
    suffix = embeddings(torch.tensor([[talker_config.codec_pad_id, talker_config.codec_bos_id]], device=device, dtype=token_type))
    codec_embed = torch.cat([prefix, sample["speaker"].view(1, 1, -1).to(prefix.dtype), suffix], dim=1)
    count = codec_embed.shape[1]
    tts_prefix = torch.cat([tts_pad.expand(-1, count - 2, -1), tts_bos], dim=1)
    parts = [torch.cat([role, tts_prefix + codec_embed[:, :-1]], dim=1)]
    content = text_ids[:, 3:-5]
    content_embed = talker.text_projection(talker.get_text_embeddings()(content))
    pad_ids = torch.full((1, content.shape[1] + 1), talker_config.codec_pad_id, device=device, dtype=token_type)
    parts.append(torch.cat([content_embed, tts_eos], dim=1) + embeddings(pad_ids))
    parts.append(tts_pad + embeddings(torch.tensor([[talker_config.codec_bos_id]], device=device, dtype=token_type)))
    prefill_embeds = torch.cat(parts, dim=1)
    prefill_length = prefill_embeds.shape[1]
    groups = [embeddings(codec[:, :1])]
    for group in range(1, talker_config.num_code_groups):
        groups.append(talker.code_predictor.get_input_embeddings()[group - 1](codec[:, group:group + 1]))
    audio = (torch.cat(groups, dim=1).sum(dim=1) + tts_pad.squeeze(0)).unsqueeze(0)
    eos = tts_pad.squeeze(0) + embeddings(torch.tensor([[talker_config.codec_eos_token_id]], device=device, dtype=token_type)).squeeze(0)
    full = torch.cat([prefill_embeds, audio, eos.unsqueeze(0).to(audio.dtype)], dim=1)
    labels = torch.full((1, prefill_length + codec.shape[0] + 1), -100, device=device, dtype=torch.long)
    labels[0, prefill_length:prefill_length + codec.shape[0]] = codec[:, 0]
    labels[0, prefill_length + codec.shape[0]] = talker_config.codec_eos_token_id
    return full, labels, prefill_length


def _voice_loss(sample, hf, talker, device):
    import torch.nn.functional as F

    full, labels, prefill_length = _teacher_forcing(sample, talker, hf.config, device)
    hidden = talker.model(inputs_embeds=full, use_cache=False).last_hidden_state
    logits = talker.codec_head(hidden)
    primary = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), labels[:, 1:].reshape(-1), ignore_index=-100)
    codec = sample["codec_ids"]
    _hidden, secondary = talker.forward_sub_talker_finetune(codec, hidden[0, prefill_length - 1:prefill_length + codec.shape[0] - 1, :])
    return primary + 0.3 * secondary


def _train_voice_model(request_id, data, model_id, manifest_path):
    if force_cpu() or not has_torch() or not has_package("peft") or not has_package("qwen_tts") or not resolve_model_files(model_id):
        return None
    dataset = data.get("dataset", data.get("dataset_root", data.get("dataset_path")))
    if not dataset:
        raise DomainError("voice training requires a dataset directory")
    rows = _voice_dataset(Path(dataset).expanduser())
    if not rows:
        raise DomainError("voice training found no FLAC, Opus, or WAV clips with transcripts")
    with tempfile.TemporaryDirectory(prefix="meais-books-voice-train-") as temporary:
        rows = [(_normalize_ref_audio(path, Path(temporary)), text) for path, text in rows]
        return _train_voice_model_rows(request_id, data, model_id, manifest_path, rows)


def _training_step_plan(clip_count, max_steps, epochs, accumulation):
    accumulation = max(1, int(accumulation))
    max_steps = int(max_steps or 0)
    steps_per_epoch = max(1, (clip_count + accumulation - 1) // accumulation)
    optimizer_steps = max(512, steps_per_epoch * max(1, epochs)) if max_steps <= 0 else max(1, (max_steps + accumulation - 1) // accumulation)
    total = max_steps if max_steps > 0 else optimizer_steps * accumulation
    return total, optimizer_steps


def _train_voice_model_rows(request_id, data, model_id, manifest_path, rows):
    model = _load_tts(model_id, use_cache=False)
    if model is None:
        return None
    try:
        import random
        import torch
        from peft import LoraConfig, get_peft_model

        import numpy as np

        device = "cuda" if has_cuda() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        hf = model.model
        hf.to(device)
        for parameter in hf.parameters():
            parameter.requires_grad_(False)
        centroid, reference_index = _voice_centroid(hf, rows, device, dtype)
        reference_source = rows[reference_index][0]
        reference_text = rows[reference_index][1]
        speaker = torch.from_numpy(centroid).to(device=device, dtype=dtype).unsqueeze(0)
        samples = []
        for index, (audio_path, transcript) in enumerate(rows):
            check_cancelled()
            wav, _rate = read_audio_samples(audio_path, 24000)
            with torch.no_grad():
                codec = hf.speech_tokenizer.encode(wav, sr=24000).audio_codes[0].to(device)
                prompt = f"<|im_start|>assistant\n{transcript}<|im_end|>\n<|im_start|>assistant\n"
                ids = model.processor(text=prompt, return_tensors="pt", padding=True)["input_ids"]
            if ids.dim() == 1:
                ids = ids.unsqueeze(0)
            cyrillic = sum("\u0400" <= character <= "\u04ff" for character in transcript)
            letters = sum(character.isalpha() for character in transcript)
            language = "russian" if letters and cyrillic * 2 >= letters else "english"
            samples.append({"codec_ids": codec, "text_ids": ids.to(device), "speaker": speaker, "language": language})
            emit_progress(request_id, 0.05 * (index + 1) / len(rows), "preparing", f"encoded clip {index + 1}/{len(rows)}")
        rank = int(data.get("rank", 32))
        talker = get_peft_model(hf.talker, LoraConfig(
            r=rank, lora_alpha=int(data.get("alpha", 128)),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0.05, bias="none",
        ))
        hf.talker = talker
        base_talker = talker.base_model.model
        trainable = [parameter for parameter in talker.parameters() if parameter.requires_grad]
        for parameter in trainable:
            parameter.data = parameter.data.float()
        learning_rate = float(data.get("learning_rate", data.get("lr", 1e-5)))
        optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.01)
        epochs = int(data.get("epochs", 2))
        max_steps = int(data.get("steps", 0) or 0)
        accumulation = max(1, int(data.get("grad_accum", 8)) * int(data.get("batch_size", 1)))
        total, optimizer_steps = _training_step_plan(len(samples), max_steps, epochs, accumulation)
        warmup_steps = max(1, round(optimizer_steps * 0.05))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda step: min(1.0, (step + 1) / warmup_steps)
        )
        completed = 0
        optimizer_completed = 0
        losses = []
        loss_curve = []
        update_losses = []
        talker.train()
        epoch = 0
        stop = False
        while not stop:
            order = samples[:]
            random.Random(int(data.get("seed", 1234)) + epoch).shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            for batch_index, sample in enumerate(order, 1):
                check_cancelled()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    loss = _voice_loss(sample, hf, base_talker, device)
                (loss / accumulation).backward()
                completed += 1
                losses.append(float(loss.detach().cpu()))
                update_losses.append(losses[-1])
                if batch_index % accumulation == 0 or batch_index == len(order):
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_completed += 1
                    loss_curve.append(sum(update_losses) / len(update_losses))
                    update_losses.clear()
                emit_progress(request_id, 0.05 + 0.9 * completed / total, "training", f"voice clip {completed}/{total}; optimizer step {optimizer_completed}/{optimizer_steps}; loss {losses[-1]:.6f}")
                if completed >= total:
                    stop = True
                    break
            epoch += 1
        adapter_dir = Path(data.get("output_dir") or data.get("output_directory") or (manifest_path.parent / "voice-lora" if manifest_path else "voice-lora"))
        adapter_dir.mkdir(parents=True, exist_ok=True)
        talker.save_pretrained(str(adapter_dir), safe_serialization=True)
        from safetensors.numpy import save_file
        import shutil

        save_file({"speaker_embedding": centroid.astype(np.float32)}, str(adapter_dir / "speaker_centroid.safetensors"))
        _store_voice_reference(reference_source, adapter_dir)
        (adapter_dir / "training_meta.json").write_text(json.dumps({
            "ref_sample_text": reference_text,
            "base_model": model_id,
            "base_model_id": model_id,
            "steps": len(losses),
            "optimizer_steps": optimizer_completed,
            "learning_rate": learning_rate,
            "warmup_steps": warmup_steps,
            "rank": rank,
            "alpha": int(data.get("alpha", 128)),
            "loss_curve": loss_curve,
            "final_loss": losses[-1],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        adapter = adapter_dir / "adapter_model.safetensors"
        if not adapter.is_file():
            raise RuntimeError("PEFT did not save adapter_model.safetensors")
        return adapter_dir, adapter, losses
    except DomainError:
        raise
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"voice LoRA training failed: {error}") from error


VOICE_PREPARE_SUFFIXES = (".mp3", ".flac", ".m4a", ".ogg", ".opus", ".wav")
_QWEN_ASR_CACHE = {}


def _voice_prepare_param(data, parameters, *names, default=None):
    for container in (data, parameters):
        if not isinstance(container, dict):
            continue
        for name in names:
            value = container.get(name)
            if value is not None and value != "":
                return value
    return default


def _is_voice_prepare_audio(path):
    return path.suffix.lower() in VOICE_PREPARE_SUFFIXES


def _discover_voice_audio_files(raw_input, exclude_dir=None):
    roots = raw_input if isinstance(raw_input, (list, tuple)) else [raw_input]
    found = []
    seen = set()
    exclude = exclude_dir.resolve() if exclude_dir is not None else None
    for item in roots:
        if not isinstance(item, (str, Path)) or not str(item).strip():
            continue
        path = Path(item).expanduser()
        if path.is_file() and _is_voice_prepare_audio(path):
            candidates = [path]
        elif path.is_dir():
            dir_exclude = exclude if exclude is not None and exclude != path.resolve() else None
            candidates = sorted(
                candidate for candidate in path.rglob("*")
                if candidate.is_file()
                and _is_voice_prepare_audio(candidate)
                and re.fullmatch(r"clip_\d{4}\.flac", candidate.name, flags=re.IGNORECASE) is None
                and not any(part.startswith(".") for part in candidate.relative_to(path).parts[:-1])
            )
            if dir_exclude is not None:
                candidates = [candidate for candidate in candidates if not candidate.resolve().is_relative_to(dir_exclude)]
        else:
            raise InvalidRequest(f"input audio path does not exist or is unsupported: {path}")
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(candidate)
    return found


def _dataset_audio_clips(directory):
    if not directory.is_dir():
        return []
    return sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in VOICE_DATASET_SUFFIXES),
        key=lambda path: path.name.lower(),
    )


def _probe_duration_seconds(path):
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        completed = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, check=False,
        )
        if completed.returncode == 0:
            try:
                value = float(completed.stdout.strip())
                if math.isfinite(value) and value >= 0:
                    return value
            except ValueError:
                pass
    samples, rate = read_audio_samples(path, 24000)
    return len(samples) / float(rate or 24000)


def _silence_cut_points(source):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise DomainError("voice dataset preparation requires ffmpeg")
    completed = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostats", "-i", str(source),
         "-af", "silencedetect=noise=-35dB:d=0.3", "-f", "null", "-"],
        capture_output=True, text=True, check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "unknown ffmpeg error"
        raise DomainError(f"could not analyze silences in {source}: {detail}")
    points = []
    silence_start = None
    for line in completed.stderr.splitlines():
        start_match = re.search(r"silence_start:\s*([0-9.]+)", line)
        if start_match:
            silence_start = float(start_match.group(1))
            continue
        end_match = re.search(r"silence_end:\s*([0-9.]+)", line)
        if end_match and silence_start is not None:
            silence_end = float(end_match.group(1))
            if silence_end > silence_start:
                points.append((silence_start + silence_end) / 2.0)
            silence_start = None
    return sorted(points)


def _plan_voice_segments(duration, cut_points, min_sec, max_sec):
    if duration <= 0.05:
        return []
    if duration <= max_sec:
        return [(0.0, duration)]
    segments = []
    start = 0.0
    while duration - start > max_sec:
        low = start + min_sec
        high = start + max_sec
        candidates = [point for point in cut_points if low <= point <= high]
        cut = min(candidates, key=lambda point: abs(point - (start + (min_sec + max_sec) / 2.0))) if candidates else high
        if cut - start < min_sec * 0.5:
            break
        segments.append((start, cut - start))
        start = cut
    tail = duration - start
    if tail >= min_sec:
        segments.append((start, tail))
    elif tail > 0.2 and segments:
        prev_start, prev_duration = segments[-1]
        if prev_duration + tail <= max_sec:
            segments[-1] = (prev_start, prev_duration + tail)
    elif not segments and tail > 0:
        segments.append((start, tail))
    return segments


def _encode_voice_clip(ffmpeg, source, start, duration, destination):
    fade_in = min(0.03, duration / 4.0)
    fade_out = min(0.05, duration / 4.0)
    fade_out_start = max(0.0, duration - fade_out)
    audio_filter = (
        f"highpass=f=20,afade=t=in:st=0:d={fade_in:.3f},"
        f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}"
    )
    completed = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(source),
         "-t", f"{duration:.3f}", "-vn", "-map", "0:a:0", "-af", audio_filter,
         "-ar", "24000", "-ac", "1", "-c:a", "flac", str(destination)],
        capture_output=True, text=True, check=False,
    )
    if completed.returncode != 0 or not destination.is_file():
        raise DomainError(f"could not encode dataset clip {destination.name}: {completed.stderr.strip()}")


def _read_nonempty_sidecar(path):
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""
    return text


def _transcribe_clip(clip_path, asr_model="mirror-qwen3-asr-0.6b", language="ru"):
    cache_key = (asr_model, "cuda" if has_cuda() else "cpu")
    model = _QWEN_ASR_CACHE.get(cache_key)
    if model is None:
        model_root = resolve_model_dir(asr_model)
        if model_root is None:
            raise DomainError(f"ASR model `{asr_model}` is not installed in the model store")
        if force_cpu() or not has_torch() or not has_package("qwen_asr"):
            raise DomainError("voice auto-transcription requires torch and the qwen_asr package")
        try:
            import torch
            from qwen_asr import Qwen3ASRModel

            device = cache_key[1]
            model = Qwen3ASRModel.from_pretrained(
                str(model_root),
                device_map="cuda:0" if device == "cuda" else "cpu",
                dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                local_files_only=True,
                max_new_tokens=4096,
            )
        except (Cancelled, InvalidRequest):
            raise
        except Exception as error:
            raise DomainError(f"could not load ASR model `{asr_model}`: {error}") from error
        _QWEN_ASR_CACHE[cache_key] = model
    language_name = {
        "ru": "Russian", "en": "English", "de": "German", "fr": "French",
        "es": "Spanish", "it": "Italian", "pt": "Portuguese", "zh": "Chinese", "ja": "Japanese",
    }.get(str(language or "").strip().lower())
    try:
        results = model.transcribe(audio=str(clip_path), language=language_name)
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"speech recognition failed for {Path(clip_path).name}: {error}") from error
    result = results[0] if results else None
    if isinstance(result, dict):
        text = result.get("text", "")
    else:
        text = getattr(result, "text", "") if result is not None else ""
    if isinstance(text, list):
        text = " ".join(str(part) for part in text)
    return str(text or "").strip()


def voice_prepare(request_id, data, parameters=None):
    parameters = parameters or {}
    if not isinstance(data, dict):
        raise InvalidRequest("voice dataset preparation input must be an object")
    raw_input = _voice_prepare_param(data, parameters, "input_path", "input")
    if raw_input is None or raw_input == "" or raw_input == []:
        raise InvalidRequest("input_path is required for voice dataset preparation")
    output_value = _voice_prepare_param(data, parameters, "output_dir")
    if not isinstance(output_value, (str, Path)) or not str(output_value).strip():
        raise InvalidRequest("output_dir is required for voice dataset preparation")
    output_dir = Path(output_value).expanduser()
    language = str(_voice_prepare_param(data, parameters, "language", default="ru") or "ru")
    asr_model = str(_voice_prepare_param(data, parameters, "asr_model", default="mirror-qwen3-asr-0.6b"))
    try:
        min_sec = float(_voice_prepare_param(data, parameters, "min_sec", default=6.0))
        max_sec = float(_voice_prepare_param(data, parameters, "max_sec", default=15.0))
        target_minutes = float(_voice_prepare_param(data, parameters, "target_minutes", default=8.0))
    except (TypeError, ValueError) as error:
        raise InvalidRequest("min_sec, max_sec, and target_minutes must be numbers") from error
    if not (0 < min_sec <= max_sec) or not math.isfinite(min_sec) or not math.isfinite(max_sec):
        raise InvalidRequest("min_sec and max_sec must be positive and min_sec <= max_sec")
    if not math.isfinite(target_minutes) or target_minutes <= 0:
        raise InvalidRequest("target_minutes must be positive")
    force = bool(_voice_prepare_param(data, parameters, "force", default=False))

    sources = _discover_voice_audio_files(raw_input, exclude_dir=output_dir)
    if not sources:
        raise InvalidRequest("no supported audio files were found in input_path")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise DomainError("voice dataset preparation requires ffmpeg")
    output_dir.mkdir(parents=True, exist_ok=True)
    source_resolved = {path.resolve() for path in sources}
    existing = _dataset_audio_clips(output_dir)
    target_seconds = target_minutes * 60.0

    if existing and not force:
        emit_progress(request_id, 0.3, "slicing", f"preserving {len(existing)} existing dataset clips")
    else:
        for stale in existing:
            if stale.resolve() in source_resolved:
                continue
            stale.unlink(missing_ok=True)
            sidecar = stale.with_suffix(".txt")
            if sidecar.resolve() not in source_resolved:
                sidecar.unlink(missing_ok=True)
        collected = 0.0
        clip_index = 0
        total_sources = len(sources)
        reached_target = False
        for source_index, source in enumerate(sources):
            if reached_target:
                break
            check_cancelled()
            duration = _probe_duration_seconds(source)
            segments = _plan_voice_segments(duration, _silence_cut_points(source) if duration > max_sec else [], min_sec, max_sec)
            emit_progress(
                request_id, 0.05 + 0.3 * source_index / max(1, total_sources), "slicing",
                f"slicing {source.name} ({len(segments)} segments)",
            )
            for start, segment_duration in segments:
                if collected >= target_seconds and clip_index > 0:
                    reached_target = True
                    break
                clip_index += 1
                destination = output_dir / f"clip_{clip_index:04d}.flac"
                _encode_voice_clip(ffmpeg, source, start, segment_duration, destination)
                actual = _probe_duration_seconds(destination)
                collected += actual
                check_cancelled()
        emit_progress(request_id, 0.35, "slicing", f"prepared {clip_index} FLAC clips")

    clips = _dataset_audio_clips(output_dir)
    if not clips:
        raise DomainError("voice dataset preparation produced no clips")

    rows = []
    clip_records = []
    transcribed_count = 0
    skipped_count = 0
    total_seconds = 0.0
    for index, clip_path in enumerate(clips):
        check_cancelled()
        sidecar = clip_path.with_suffix(".txt")
        text = "" if force else _read_nonempty_sidecar(sidecar)
        if text:
            skipped_count += 1
        else:
            text = _transcribe_clip(clip_path, asr_model=asr_model, language=language)
            text = str(text or "").strip()
            sidecar.write_text(text, encoding="utf-8")
            transcribed_count += 1
        duration_sec = _probe_duration_seconds(clip_path)
        total_seconds += duration_sec
        rows.append([clip_path.name, text, f"{duration_sec:.3f}", language])
        clip_records.append({
            "audio": str(clip_path),
            "text": text,
            "duration_sec": round(duration_sec, 3),
            "transcript": str(sidecar),
            "language": language,
        })
        emit_progress(
            request_id, 0.35 + 0.62 * (index + 1) / len(clips), "transcribing",
            f"transcribed {index + 1}/{len(clips)} clips",
        )

    metadata_csv = output_dir / "metadata.csv"
    with metadata_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["audio", "text", "duration_sec", "language"])
        writer.writerows(rows)

    artifacts = [record["audio"] for record in clip_records]
    artifacts.extend(record["transcript"] for record in clip_records)
    artifacts.append(str(metadata_csv))
    output = {
        "output_dir": str(output_dir),
        "dataset_dir": str(output_dir),
        "clips_count": len(clip_records),
        "total_seconds": round(total_seconds, 3),
        "transcribed_count": transcribed_count,
        "skipped_count": skipped_count,
        "metadata_csv": str(metadata_csv),
        "clips": clip_records,
        "artifacts": artifacts,
    }
    return output, artifacts


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _mdl_safe_voice_id(value):
    candidate = str(value or "").strip()
    if valid_model_id(candidate):
        return candidate
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", candidate.lower()).strip("-._")
    if not slug or not slug[0].isascii() or not slug[0].isalnum():
        slug = f"voice-{slug}" if slug else "voice-lora"
    slug = slug[:120].strip("-._") or "voice-lora"
    return slug if valid_model_id(slug) else "voice-lora"


def _install_voice_lora_mdl(adapter_dir, voice_id, name, notes, base_model, models_root=None):
    adapter_dir = Path(adapter_dir)
    root = Path(models_root).expanduser() if models_root is not None else models_dir()
    model_id = _mdl_safe_voice_id(voice_id)
    target_dir = root / model_id
    target_dir.mkdir(parents=True, exist_ok=True)
    if adapter_dir.resolve() != target_dir.resolve():
        for source in sorted(adapter_dir.rglob("*")):
            if not source.is_file():
                continue
            relative = source.relative_to(adapter_dir)
            if relative.as_posix() == "meais-model.json" or ".git" in relative.parts:
                continue
            destination = target_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

    entries = []
    for path in sorted(target_dir.rglob("*"), key=lambda item: item.relative_to(target_dir).as_posix()):
        if not path.is_file():
            continue
        relative = path.relative_to(target_dir)
        if relative.as_posix() == "meais-model.json" or ".git" in relative.parts:
            continue
        entries.append({
            "path": relative.as_posix(),
            "sha256": _sha256_file(path),
            "size_bytes": path.stat().st_size,
            "required": True,
        })
    if not entries:
        raise DomainError(f"cannot register empty voice adapter directory: {target_dir}")

    description = str(notes or f"Custom voice LoRA adapter ({model_id})").strip()
    descriptor = {
        "schema": "meais-model/1",
        "id": model_id,
        "name": str(name or model_id).strip() or model_id,
        "version": "1.0.0",
        "description": description,
        "kind": "lora",
        "license": {"spdx": "Apache-2.0"},
        "files": entries,
        "tags": ["voice", "lora", "tts"],
        "metadata": {
            "family": "tts",
            "notes": str(notes or ""),
            "base_model": str(base_model or ""),
            "voice_id": model_id,
            "source_adapter_dir": str(adapter_dir),
        },
    }
    manifest_path = target_dir / "meais-model.json"
    manifest_path.write_text(json.dumps(descriptor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target_dir, manifest_path, model_id


def voice_train(request_id, data, parameters=None):
    parameters = parameters or {}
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
    model_id = request_model_id(data, parameters, "model_id", "base_model_id", default=_default_tts_model(data.get("language", "ru")))
    mdl_manifest_path = None
    real = _train_voice_model(request_id, data, model_id, manifest_path)
    if real is None:
        raise DomainError(
            f"voice training model `{model_id}` is unavailable: torch, peft, qwen_tts, and model files are required; "
            "no output was written"
        )
    else:
        adapter_dir, adapter, losses = real
        try:
            training_metadata = json.loads((adapter_dir / "training_meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            training_metadata = {}
        optimizer_steps = training_metadata.get("optimizer_steps")
        loss_curve = training_metadata.get("loss_curve", [])
        voice_label = data.get("voice_name") or data.get("voice_id") or data.get("speaker") or adapter_dir.name
        mdl_root = Path(data["models_dir"]).expanduser() if data.get("models_dir") else None
        mdl_dir, mdl_manifest_path, mdl_model_id = _install_voice_lora_mdl(
            adapter_dir,
            data.get("voice_id") or data.get("speaker") or voice_label,
            str(voice_label),
            data.get("notes") or data.get("description"),
            model_id,
            models_root=mdl_root,
        )
        manifest = {
            "schema": "meais-books-voice-train-v1", "dataset": dataset,
            "voice_id": data.get("voice_id", data.get("speaker")), "dry_run": False,
            "base_model_id": model_id, "adapter_path": str(adapter),
            "mdl_model_dir": str(mdl_dir), "mdl_manifest_path": str(mdl_manifest_path),
            "steps_completed": len(losses), "optimizer_steps": optimizer_steps,
            "loss_curve": loss_curve, "final_loss": losses[-1] if losses else None,
            **runtime_info("peft", "cuda" if has_cuda() else "cpu", model_id),
        }
        output = {
            "status": "completed", "dry_run": False, "dataset": dataset,
            "voice_id": mdl_model_id,
            "manifest_path": str(manifest_path) if manifest_path else None,
            "output_path": str(manifest_path) if manifest_path else None,
            "adapter_path": str(adapter), "adapter_dir": str(adapter_dir),
            "mdl_model_dir": str(mdl_dir), "mdl_manifest_path": str(mdl_manifest_path),
            "steps_completed": len(losses), "optimizer_steps": optimizer_steps,
            "loss_curve": loss_curve, "final_loss": losses[-1] if losses else None,
            **runtime_info("peft", "cuda" if has_cuda() else "cpu", model_id),
        }
        artifacts = [str(adapter)]
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        artifacts.append(str(manifest_path))
    if mdl_manifest_path is not None:
        artifacts.append(str(mdl_manifest_path))
    return output, artifacts


def dispatch(request_id, operation, data, parameters):
    if operation == "qwen3_tts.synthesize":
        return synthesize(request_id, data, parameters)
    if operation == "books.accentuate":
        emit_progress(request_id, 0.5, "accentuating")
        return accentuate(data, parameters)
    if operation == "books.voice_prepare":
        return voice_prepare(request_id, data, parameters)
    if operation == "books.voice_train":
        emit_progress(request_id, 0.5, "preparing_manifest")
        return voice_train(request_id, data, parameters)
    raise InvalidRequest(f"unsupported operation: {operation}")


if __name__ == "__main__":
    run_worker_main(dispatch, "meais_books")
