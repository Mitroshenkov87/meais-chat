#!/usr/bin/env python3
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
    read_audio_samples,
    request_model_id,
    resolve_model_dir,
    resolve_model_files,
    resample_samples,
    runtime_info,
    write_wav_samples,
)
from _meais_wire import Cancelled, DomainError, InvalidRequest, check_cancelled, emit_progress, run_worker_main


VOICE_DATASET_SUFFIXES = (".flac", ".opus", ".wav")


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


def _condition_synth_samples(samples, sample_rate):
    import numpy as np

    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(samples) == 0:
        return samples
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
        [ffmpeg, "-y", "-v", "error", "-i", str(path), "-vn", "-ac", "2",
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


def _load_tts(model_id):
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
        return model
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"could not load TTS model `{model_id}`: {error}") from error


def _apply_voice_adapter(model, data):
    adapter_id = data.get("voice_model_id") or data.get("adapter_model_id")
    voice_id = data.get("voice_id", data.get("speaker"))
    if not adapter_id and isinstance(voice_id, str) and resolve_model_dir(voice_id):
        adapter_id = voice_id
    if not adapter_id:
        return None
    if not has_package("peft"):
        raise DomainError("a voice adapter was supplied but PEFT is unavailable")
    files = resolve_model_files(adapter_id, (".safetensors", ".bin", ".json"))
    if not files:
        raise DomainError(f"voice adapter `{adapter_id}` is not present in the MDL store")
    try:
        from peft import PeftModel

        target = getattr(getattr(model, "model", model), "talker", model)
        adapted = PeftModel.from_pretrained(target, str(resolve_model_dir(adapter_id)), is_trainable=False)
        model.model.talker = adapted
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
    return _find_ref_sample(voice), reference_text


def _generate_without_reference(model, data, text, language, kwargs, request_id=None):
    model_type = _tts_model_type(model)
    if model_type == "base" and hasattr(model, "generate_voice_clone"):
        reference, reference_text = _default_reference_voice(request_id)
        with tempfile.TemporaryDirectory(prefix="meais-books-reference-") as temporary:
            reference = _normalize_ref_audio(reference, Path(temporary))
            prompt = model.create_voice_clone_prompt(
                ref_audio=str(reference), ref_text=reference_text,
                x_vector_only_mode=not bool(reference_text),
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
    with tempfile.TemporaryDirectory(prefix="meais-books-reference-") as temporary:
        references = [_normalize_ref_audio(Path(path), Path(temporary)) for path in references]
        return _generate_with_references(model, data, text, language, references, request_id)


def _generate_with_references(model, data, text, language, references, request_id=None):
    ref_text = data.get("reference_text") or data.get("ref_text")
    kwargs = {}
    for key in ("temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens"):
        if key in data:
            kwargs[key] = data[key]
        elif key in data.get("parameters", {}):
            kwargs[key] = data["parameters"][key]
    if "max_new_tokens" not in kwargs:
        kwargs["max_new_tokens"] = min(4096, max(1024, len(text) * 14))
    seed = data.get("seed")
    if seed is not None:
        import torch

        torch.manual_seed(int(seed))
        if has_cuda():
            torch.cuda.manual_seed_all(int(seed))
    if hasattr(model, "generate_voice_clone"):
        prompt = None
        if references:
            prompt = model.create_voice_clone_prompt(
                ref_audio=str(references[0]), ref_text=ref_text or "", x_vector_only_mode=not bool(ref_text)
            )
        elif hasattr(model, "create_voice_clone_prompt") and data.get("voice_model_id"):
            adapter_root = resolve_model_dir(data["voice_model_id"])
            reference = _find_ref_sample(adapter_root)
            if reference is not None:
                resolved_ref_text = (ref_text or "").strip() or _adapter_reference_text(adapter_root)
                with tempfile.TemporaryDirectory(prefix="meais-books-reference-") as temporary:
                    reference = _normalize_ref_audio(reference, Path(temporary))
                    prompt = model.create_voice_clone_prompt(
                        ref_audio=str(reference),
                        ref_text=resolved_ref_text,
                        x_vector_only_mode=not bool(resolved_ref_text),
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
    model_id = request_model_id(data, parameters, "model_id", "base_model_id", "tts_model_id", default="mirror-qwen3-tts-12hz-1.7b-base")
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
    model_id = request_model_id(data if isinstance(data, dict) else {}, parameters, "model_id", default="ruaccent-turbo2")
    if force_cpu() or not has_package("ruaccent") or not resolve_model_files(model_id):
        return None
    try:
        from ruaccent import RUAccent

        engine = RUAccent()
        engine.load(
            omograph_model_size="turbo2", use_dictionary=False,
            device="CUDA" if has_cuda() else "CPU", workdir=str(resolve_model_dir(model_id)),
        )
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
        model_id = request_model_id(data if isinstance(data, dict) else {}, parameters, "model_id", default="ruaccent-turbo2")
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
    for audio_path, _text in rows[:64]:
        check_cancelled()
        samples, _rate = read_audio_samples(audio_path, 24000)
        if 3.0 <= len(samples) / 24000 <= 20.0:
            embeddings.append(_voice_embedding(hf, samples, device, dtype))
    if not embeddings:
        samples, _rate = read_audio_samples(rows[0][0], 24000)
        embeddings.append(_voice_embedding(hf, samples, device, dtype))
    values = np.stack(embeddings).astype(np.float64)
    norms = np.linalg.norm(values, axis=1)
    direction = (values / np.maximum(norms[:, None], 1e-9)).mean(axis=0)
    direction /= np.linalg.norm(direction) or 1.0
    return (direction * float(np.median(norms))).astype(np.float32)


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
    reference_source = rows[0][0]
    with tempfile.TemporaryDirectory(prefix="meais-books-voice-train-") as temporary:
        rows = [(_normalize_ref_audio(path, Path(temporary)), text) for path, text in rows]
        return _train_voice_model_rows(request_id, data, model_id, manifest_path, rows, reference_source)


def _train_voice_model_rows(request_id, data, model_id, manifest_path, rows, reference_source):
    model = _load_tts(model_id)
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
        centroid = _voice_centroid(hf, rows, device, dtype)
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
        optimizer = torch.optim.AdamW(trainable, lr=float(data.get("learning_rate", data.get("lr", 2e-6))), weight_decay=0.01)
        epochs = int(data.get("epochs", 2))
        accumulation = max(1, int(data.get("grad_accum", 8)) * int(data.get("batch_size", 1)))
        total = max(1, epochs * len(samples))
        completed = 0
        losses = []
        talker.train()
        for epoch in range(epochs):
            order = samples[:]
            random.Random(int(data.get("seed", 1234)) + epoch).shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            for batch_index, sample in enumerate(order, 1):
                check_cancelled()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    loss = _voice_loss(sample, hf, base_talker, device)
                (loss / accumulation).backward()
                if batch_index % accumulation == 0 or batch_index == len(order):
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                completed += 1
                losses.append(float(loss.detach().cpu()))
                emit_progress(request_id, 0.05 + 0.9 * completed / total, "training", f"voice step {completed}/{total}; loss {losses[-1]:.6f}")
        adapter_dir = Path(data.get("output_dir") or data.get("output_directory") or (manifest_path.parent / "voice-lora" if manifest_path else "voice-lora"))
        adapter_dir.mkdir(parents=True, exist_ok=True)
        talker.save_pretrained(str(adapter_dir), safe_serialization=True)
        from safetensors.numpy import save_file
        import shutil

        save_file({"speaker_embedding": centroid.astype(np.float32)}, str(adapter_dir / "speaker_centroid.safetensors"))
        _store_voice_reference(reference_source, adapter_dir)
        (adapter_dir / "training_meta.json").write_text(json.dumps({"ref_sample_text": rows[0][1], "steps": len(losses), "final_loss": losses[-1]}, ensure_ascii=False, indent=2), encoding="utf-8")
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
    model_id = request_model_id(data, parameters, "model_id", "base_model_id", default="mirror-qwen3-tts-12hz-1.7b-base")
    real = _train_voice_model(request_id, data, model_id, manifest_path)
    if real is None:
        raise DomainError(
            f"voice training model `{model_id}` is unavailable: torch, peft, qwen_tts, and model files are required; "
            "no output was written"
        )
    else:
        adapter_dir, adapter, losses = real
        manifest = {
            "schema": "meais-books-voice-train-v1", "dataset": dataset,
            "voice_id": data.get("voice_id", data.get("speaker")), "dry_run": False,
            "base_model_id": model_id, "adapter_path": str(adapter),
            "steps_completed": len(losses), "final_loss": losses[-1] if losses else None,
            **runtime_info("peft", "cuda" if has_cuda() else "cpu", model_id),
        }
        output = {
            "status": "completed", "dry_run": False, "dataset": dataset,
            "manifest_path": str(manifest_path) if manifest_path else None,
            "output_path": str(manifest_path) if manifest_path else None,
            "adapter_path": str(adapter), "adapter_dir": str(adapter_dir),
            "steps_completed": len(losses), "final_loss": losses[-1] if losses else None,
            **runtime_info("peft", "cuda" if has_cuda() else "cpu", model_id),
        }
        artifacts = [str(adapter)]
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        artifacts.append(str(manifest_path))
    return output, artifacts


def dispatch(request_id, operation, data, parameters):
    if operation == "qwen3_tts.synthesize":
        return synthesize(request_id, data, parameters)
    if operation == "books.accentuate":
        emit_progress(request_id, 0.5, "accentuating")
        return accentuate(data, parameters)
    if operation == "books.voice_train":
        emit_progress(request_id, 0.5, "preparing_manifest")
        return voice_train(request_id, data, parameters)
    raise InvalidRequest(f"unsupported operation: {operation}")


if __name__ == "__main__":
    run_worker_main(dispatch, "meais_books")
