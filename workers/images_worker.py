#!/usr/bin/env python3
import contextlib
import gc
import hashlib
import inspect
import json
import logging
import math
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path

from _meais_stage import ModelStaging, denoiser_name, staged_pipeline, tensor_nbytes, text_encoder_names, total_vram_bytes
from _meais_models import (
    force_cpu,
    has_cuda,
    has_onnxruntime,
    has_package,
    has_torch,
    models_dir,
    request_model_id,
    resolve_model_dir,
    resolve_model_files,
    runtime_info,
    valid_model_id,
)
from _meais_wire import Cancelled, DomainError, GpuUnavailable, InvalidRequest, WorkerFailure, check_cancelled, emit_progress, run_worker_main


_PRECISION_ALIASES = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp8": "fp8",
    "float8": "fp8",
    "float8_e4m3fn": "fp8",
    "float8-e4m3fn": "fp8",
    "e4m3fn": "fp8",
}
FP8_WEIGHTS_FALLBACK_NOTE = "torch lacks float8_e4m3fn; using bfloat16 compute/weights dtype for fp8 preset"
OFFLOAD_MODES = ("none", "model", "sequential", "staged")
LOW_VRAM_MAX_MB = 8192
MID_VRAM_MAX_MB = 16384
HIGH_VRAM_DISABLE_VAE_MB = 24 * 1024
HIGH_RES_VAE_MIN_PX = 1024
DEFAULT_LATENT_CACHE_BUDGET_MB = 2048
DEFAULT_CHARACTER_LORA_STEPS = 1200
DEFAULT_CHECKPOINT_EVERY = 300
DEFAULT_ZIMAGE_LORA_TARGET_MODULES = (
    "to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3", "q_proj", "k_proj", "v_proj", "o_proj",
)


def _lookup_option(sources, *names, default=None):
    for source in sources:
        if isinstance(source, dict):
            for name in names:
                if name in source and source[name] is not None:
                    return source[name]
    return default


def _as_bool(value, default=True):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in ("0", "false", "no", "off", "disabled")
    return bool(value)


def resolve_precision_name(data=None, parameters=None):
    raw = _lookup_option((data, parameters), "precision", "dtype", default=None)
    text = "bf16" if raw is None else str(raw).strip().lower().replace("torch.", "")
    return _PRECISION_ALIASES.get(text, "bf16")


def precision_torch_dtype(precision_name, torch_module):
    if precision_name == "fp8":
        fp8_dtype = getattr(torch_module, "float8_e4m3fn", None)
        if fp8_dtype is not None:
            return fp8_dtype
    return torch_module.bfloat16


def detect_vram_mb():
    override = os.environ.get("MEAIS_IMAGE_VRAM_MB")
    if override is not None and override.strip():
        try:
            value = float(override.strip())
        except ValueError:
            return None
        if not math.isfinite(value) or value <= 0:
            return None
        return int(value)
    try:
        import torch

        if not bool(torch.cuda.is_available()):
            return None
        total = total_vram_bytes(torch)
        if total is None or total <= 0:
            return None
        return int(total) // (1024 * 1024)
    except Exception:
        return None


def _has_explicit_offload(data=None, parameters=None):
    return _lookup_option((data, parameters), "offload", "offload_mode", "cpu_offload", default=None) is not None


def _base_offload_mode(data=None, parameters=None):
    raw = _lookup_option((data, parameters), "offload", "offload_mode", default=None)
    if raw is None:
        cpu_offload = _lookup_option((data, parameters), "cpu_offload", default=None)
        if cpu_offload is True or (isinstance(cpu_offload, str) and cpu_offload.strip().lower() in ("true", "1", "yes", "on")):
            return "model"
        return "staged"
    if isinstance(raw, bool):
        return "model" if raw else "staged"
    text = str(raw).strip().lower().replace("-", "_")
    if text in ("none", "off", "no", "false", "0", "resident"):
        return "none"
    if text in ("model", "cpu_offload", "model_cpu_offload", "cpu", "true", "1", "on"):
        return "model"
    if text in ("sequential", "sequential_cpu_offload", "sequential_offload"):
        return "sequential"
    return "staged"


def resolve_offload_mode(data=None, parameters=None):
    mode = _base_offload_mode(data, parameters)
    if mode == "staged" and not _has_explicit_offload(data, parameters):
        vram_mb = detect_vram_mb()
        if vram_mb is not None and vram_mb <= LOW_VRAM_MAX_MB:
            return "sequential"
    return mode


def _default_vae_compression(vram_mb):
    return vram_mb is None or vram_mb < HIGH_VRAM_DISABLE_VAE_MB


def plan_low_vram(vram_mb, data=None, parameters=None, width=None, height=None):
    sources = (data, parameters)
    vae_default = _default_vae_compression(vram_mb)
    tiling = _as_bool(_lookup_option(sources, "vae_tiling", "enable_vae_tiling", default=vae_default), vae_default)
    slicing = _as_bool(_lookup_option(sources, "vae_slicing", "enable_vae_slicing", default=vae_default), vae_default)
    explicit_offload = _has_explicit_offload(data, parameters)
    try:
        size = max(int(width or 0), int(height or 0))
    except (TypeError, ValueError):
        size = 0
    if vram_mb is not None and vram_mb <= LOW_VRAM_MAX_MB:
        tier = "low"
    elif vram_mb is not None and vram_mb <= MID_VRAM_MAX_MB:
        tier = "medium"
    elif vram_mb is not None:
        tier = "high"
    else:
        tier = "unknown"
    auto_offload = tier == "low" and not explicit_offload
    offload_mode = "sequential" if auto_offload else _base_offload_mode(data, parameters)
    return {
        "tier": tier,
        "vram_mb": vram_mb,
        "offload_mode": offload_mode,
        "auto_offload": auto_offload,
        "explicit_offload": explicit_offload,
        "vae_tiling": tiling,
        "vae_slicing": slicing,
        "vae_high_res": tier == "medium" and size >= HIGH_RES_VAE_MIN_PX,
        "cleanup_cache": tier == "medium",
    }


def _call_hook(target, name):
    if target is None:
        return False
    try:
        method = getattr(target, name, None)
    except Exception:
        return False
    if not callable(method):
        return False
    try:
        method()
        return True
    except Exception:
        return False


def _apply_vae_hook(pipe, pipe_name, vae_name):
    if _call_hook(pipe, pipe_name):
        return True
    try:
        vae = getattr(pipe, "vae", None)
    except Exception:
        vae = None
    return _call_hook(vae, vae_name)


def _apply_vae_memory_options(pipe, data=None, parameters=None, vram_mb=None):
    vram_mb = detect_vram_mb() if vram_mb is None else vram_mb
    vae_plan = plan_low_vram(vram_mb, data, parameters)
    if vae_plan["vae_tiling"]:
        _apply_vae_hook(pipe, "enable_vae_tiling", "enable_tiling")
    if vae_plan["vae_slicing"]:
        _apply_vae_hook(pipe, "enable_vae_slicing", "enable_slicing")


def _apply_pipeline_options(pipe, data=None, parameters=None, offload_mode=None):
    offload_mode = offload_mode or resolve_offload_mode(data, parameters)
    if offload_mode == "model":
        _call_hook(pipe, "enable_model_cpu_offload")
    elif offload_mode == "sequential":
        if not _call_hook(pipe, "enable_sequential_cpu_offload"):
            _call_hook(pipe, "enable_model_cpu_offload")
    _apply_vae_memory_options(pipe, data, parameters)
    return offload_mode


def _cleanup_generation_cache(torch_module=None):
    try:
        gc.collect()
    except Exception:
        pass
    try:
        module = torch_module
        if module is None:
            import torch as module
        cuda = getattr(module, "cuda", None)
        empty_cache = getattr(cuda, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()
    except Exception:
        pass


def _is_cuda_oom(error, torch_module=None):
    oom_type = None
    if torch_module is not None:
        oom_type = getattr(getattr(torch_module, "cuda", None), "OutOfMemoryError", None) or getattr(torch_module, "OutOfMemoryError", None)
    if oom_type is None:
        try:
            import torch as imported_torch

            oom_type = getattr(getattr(imported_torch, "cuda", None), "OutOfMemoryError", None)
        except Exception:
            oom_type = None
    if oom_type is not None and isinstance(oom_type, type) and isinstance(error, oom_type):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def _recover_cuda_oom(torch_module=None):
    unload_pipelines()
    gc.collect()
    try:
        module = torch_module
        if module is None:
            import torch as imported_torch

            module = imported_torch
        module.cuda.empty_cache()
    except Exception:
        pass


def _raise_cuda_oom(context, error, torch_module=None):
    _recover_cuda_oom(torch_module)
    raise WorkerFailure(
        f"{context} ran out of CUDA memory: {error}",
        code="cuda_oom",
        retryable=True,
    ) from error


class LatentRamCache:
    def __init__(self, budget_bytes=DEFAULT_LATENT_CACHE_BUDGET_MB * 1024 * 1024, spill_to_disk=False):
        self.budget_bytes = max(0, int(budget_bytes))
        self.total_bytes = 0
        self.peak_bytes = 0
        self.evictions = 0
        self._entries = []
        self.spill_to_disk = bool(spill_to_disk)
        self._spill_tempdir = tempfile.TemporaryDirectory(prefix="meais-latent-cache-") if self.spill_to_disk else None

    def __len__(self):
        return len(self._entries)

    def __getitem__(self, index):
        tag, value, _size = self._entries[index]
        if tag == "disk":
            import torch

            try:
                return torch.load(value, map_location="cpu", weights_only=False)
            except TypeError:
                return torch.load(value, map_location="cpu")
        return value

    def add(self, item, size_bytes):
        size = max(0, int(size_bytes))
        if not self.spill_to_disk:
            while self._entries and self.total_bytes + size > self.budget_bytes:
                _tag, _old_item, old_size = self._entries.pop(0)
                self.total_bytes -= old_size
                self.evictions += 1
            self._entries.append(("ram", item, size))
        else:
            while self._entries and self.total_bytes + size > self.budget_bytes:
                ram_position = next(
                    (pos for pos, entry in enumerate(self._entries) if entry[0] == "ram"),
                    None,
                )
                if ram_position is None:
                    break
                _tag, old_item, old_size = self._entries[ram_position]
                import torch

                spill_path = os.path.join(self._spill_tempdir.name, f"latent-{ram_position}.pt")
                torch.save(old_item, spill_path)
                self._entries[ram_position] = ("disk", spill_path, old_size)
                self.total_bytes -= old_size
                self.evictions += 1
            self._entries.append(("ram", item, size))
        self.total_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.total_bytes)


def _tensor_tree_nbytes(value):
    if isinstance(value, (list, tuple)):
        return sum(_tensor_tree_nbytes(item) for item in value)
    return tensor_nbytes(value)


def _latent_cache_budget_bytes(config, data):
    raw = _lookup_option((config, data), "latent_cache_budget_mb", default=DEFAULT_LATENT_CACHE_BUDGET_MB)
    if isinstance(raw, bool):
        return DEFAULT_LATENT_CACHE_BUDGET_MB * 1024 * 1024
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_LATENT_CACHE_BUDGET_MB * 1024 * 1024
    if not math.isfinite(value) or value < 0:
        return DEFAULT_LATENT_CACHE_BUDGET_MB * 1024 * 1024
    return int(value * 1024 * 1024)


def _enable_gradient_checkpointing(module):
    enable = getattr(module, "enable_gradient_checkpointing", None)
    if not callable(enable):
        return False
    try:
        enable()
        return True
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def _apply_training_gradient_checkpointing(pipe, network, denoiser_module, enabled):
    if not enabled:
        return []
    targets = []
    denoiser_enabled = _enable_gradient_checkpointing(denoiser_module)
    targets.append(("denoiser", denoiser_module, denoiser_enabled))
    if not denoiser_enabled and network is not denoiser_module:
        targets.append(("denoiser_wrapper", network, _enable_gradient_checkpointing(network)))
    for name in ("text_encoder", "text_encoder_2"):
        component = getattr(pipe, name, None)
        if component is not None:
            targets.append((name, component, _enable_gradient_checkpointing(component)))
    enabled_names = []
    seen = set()
    for label, _module, ok in targets:
        if ok and label not in seen:
            seen.add(label)
            enabled_names.append(label)
    return enabled_names


def _create_training_optimizer(config, parameters, torch, request_id):
    learning_rate = float(config.get("learning_rate", 1.5e-4))
    name = str(config.get("optimizer", "adamw8bit")).strip().lower().replace("-", "")
    if name in ("adamw8bit", "adamw8bit32bit", "8bit"):
        try:
            from bitsandbytes.optim import AdamW8bit

            return AdamW8bit(parameters, lr=learning_rate), "adamw8bit"
        except Exception as error:
            emit_progress(
                request_id,
                0.05,
                "optimizer",
                f"bitsandbytes AdamW8bit unavailable ({error}); falling back to torch.optim.AdamW",
            )
            return torch.optim.AdamW(parameters, lr=learning_rate), "adamw"
    return torch.optim.AdamW(parameters, lr=learning_rate), "adamw"


def _path(value, name):
    if not isinstance(value, str) or not value:
        raise InvalidRequest(f"{name} must be a nonempty path")
    return Path(value)


def _output_path(data, parameters, job_id, real):
    value = data.get("output_path") or parameters.get("output_path")
    if value:
        return _path(value, "output_path").resolve()
    directory = data.get("output_directory") or data.get("output_dir") or parameters.get("output_directory") or parameters.get("output_dir") or "."
    extension = {"jpeg": "jpg", "jpg": "jpg", "webp": "webp", "png": "png", "avif": "avif"}.get(
        str(data.get("output_format") or parameters.get("output_format") or "webp").lower(), "webp"
    )
    return (_path(directory, "output_directory") / f"{job_id}.{extension}").resolve()


def _prepare_canvas_images(data, width, height):
    from PIL import Image, ImageDraw, ImageFilter

    source_value = data.get("source_image")
    source = Image.open(source_value).convert("RGB").resize((width, height), Image.Resampling.LANCZOS) if source_value else None
    mask = None
    if data.get("mask_image"):
        mask = Image.open(data["mask_image"]).convert("L").resize((width, height), Image.Resampling.LANCZOS)
    if data.get("mode") == "region_refine":
        region = data.get("region_refine") or {}
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).rectangle((
            int(region.get("x", 0)), int(region.get("y", 0)),
            int(region.get("x", 0)) + int(region.get("width", width)),
            int(region.get("y", 0)) + int(region.get("height", height)),
        ), fill=255)
        feather = int(region.get("feather_pixels", 16))
        if feather:
            mask = mask.filter(ImageFilter.GaussianBlur(feather / 2))
    if data.get("mode") == "outpaint" and source_value:
        target = data.get("outpaint_target_size") or {"width": width, "height": height}
        width, height = int(target["width"]), int(target["height"])
        original = Image.open(source_value).convert("RGB")
        mask = Image.new("L", (width, height), 255)
        x, y = (width - original.width) // 2, (height - original.height) // 2
        source = Image.new("RGB", (width, height), (0, 0, 0))
        source.paste(original, (x, y))
        mask.paste(0, (x, y, x + original.width, y + original.height))
    return source, mask, width, height


_PIPELINE_CACHE = {}
_PIPELINE_MODE_CACHE = {}
_PIPELINE_BASE_GROUPS = {}
_PIPELINE_CACHE_LOCK = threading.RLock()


def unload_pipelines():
    from _meais_stage import flush_pinned_pool

    with _PIPELINE_CACHE_LOCK:
        _PIPELINE_CACHE.clear()
        _PIPELINE_MODE_CACHE.clear()
        _PIPELINE_BASE_GROUPS.clear()
        _CAPTION_MODEL_CACHE.clear()
        _AGE_MODEL_CACHE.clear()
    flush_pinned_pool()
    gc.collect()
    if has_torch() and has_cuda():
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


def _mode_group(mode):
    if mode in ("inpaint", "region_refine", "outpaint"):
        return "inpaint"
    if mode in ("img2img", "restyle"):
        return "img2img"
    return "text_to_image"


def _pipeline_candidates(mode):
    group = _mode_group(mode)
    if group == "inpaint":
        return ["AutoPipelineForInpainting", "ZImagePipeline"]
    if group == "img2img":
        return ["AutoPipelineForImage2Image", "ZImagePipeline"]
    return ["ZImagePipeline", "AutoPipelineForText2Image"]


def _cached_diffusion_pipeline(model_id, mode, data, parameters=None):
    precision = resolve_precision_name(data, parameters)
    offload = resolve_offload_mode(data, parameters)
    base_key = (model_id, precision, offload)
    mode_key = (model_id, mode, precision, offload)
    group = _mode_group(mode)
    with _PIPELINE_CACHE_LOCK:
        check_cancelled()
        derived = _PIPELINE_MODE_CACHE.get(mode_key)
        if derived is not None:
            return derived
        base = _PIPELINE_CACHE.get(base_key)
        if base is None:
            if _PIPELINE_CACHE:
                unload_pipelines()
            check_cancelled()
            base = _load_diffusion_pipeline(model_id, mode, data, parameters)
            check_cancelled()
            _PIPELINE_CACHE[base_key] = base
            _PIPELINE_BASE_GROUPS[base_key] = group
            return base
        if _PIPELINE_BASE_GROUPS.get(base_key) == group:
            return base
        import diffusers

        for class_name in _pipeline_candidates(mode):
            cls = getattr(diffusers, class_name, None)
            if cls is None:
                continue
            try:
                if isinstance(base, cls):
                    _PIPELINE_MODE_CACHE[mode_key] = base
                    return base
            except TypeError:
                pass
            from_pipe = getattr(cls, "from_pipe", None)
            if not callable(from_pipe):
                continue
            check_cancelled()
            try:
                pipe = from_pipe(base)
            except (Cancelled, InvalidRequest):
                raise
            except Exception:
                continue
            _PIPELINE_MODE_CACHE[mode_key] = pipe
            return pipe
        fallback = _load_diffusion_pipeline(model_id, mode, data, parameters)
        _PIPELINE_MODE_CACHE[mode_key] = fallback
        return fallback


def _load_diffusion_pipeline(model_id, mode, data=None, parameters=None):
    import torch
    import diffusers

    root = str(resolve_model_dir(model_id))
    precision_name = resolve_precision_name(data, parameters)
    dtype = precision_torch_dtype(precision_name, torch)
    offload_mode = resolve_offload_mode(data, parameters)
    common = {"local_files_only": True, "torch_dtype": dtype}
    errors = []
    for class_name in _pipeline_candidates(mode):
        cls = getattr(diffusers, class_name, None)
        if cls is None:
            continue
        try:
            pipe = getattr(cls, "from_pretrained")(root, **common)
        except (Cancelled, InvalidRequest):
            raise
        except Exception as error:
            errors.append(f"{class_name}: {error}")
            continue
        _apply_pipeline_options(pipe, data, parameters, offload_mode=offload_mode)
        return pipe
    raise DomainError(f"could not load diffusion model `{model_id}`: {'; '.join(errors)}")


def _lora_denoiser_prefix(pipe):
    return "transformer." if getattr(pipe, "transformer", None) is not None else "unet."


def _denoiser_lora_state_dict(state_dict, denoiser_prefix):
    normalized = {}
    for key, value in state_dict.items():
        if key.startswith("base_model.model."):
            key = denoiser_prefix + key[len("base_model.model."):]
        elif key.startswith("diffusion_model."):
            key = denoiser_prefix + key[len("diffusion_model."):]
        elif not key.startswith(("transformer.", "unet.", "lora_unet_", "lora_transformer_")):
            key = denoiser_prefix + key
        normalized[key] = value
    return normalized


def _strip_denoiser_lora_prefix(key):
    for prefix in ("base_model.model.", "transformer.", "unet."):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def _explicit_training_adapter_value(config, data):
    return (
        config.get("training_adapter_path")
        or data.get("training_adapter_path")
        or config.get("training_adapter")
        or data.get("training_adapter")
    )


def _discover_training_adapter_path():
    root = models_dir()
    if not root.is_dir():
        return None
    prefixes = ("zimage_turbo_training_adapter", "zimage-turbo-training-adapter")
    direct = [
        path for path in root.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".safetensors"
        and path.name.lower().startswith(prefixes)
    ]
    if direct:
        return sorted(direct, key=lambda path: path.name)[0]
    for folder_name in ("zimage-turbo-training-adapter", "zimage_turbo_training_adapter"):
        folder = root / folder_name
        if folder.is_dir():
            files = sorted(
                (path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() == ".safetensors"),
                key=lambda path: str(path),
            )
            if files:
                return files[0]
    return None


def _resolve_training_adapter_path(config, data):
    value = _explicit_training_adapter_value(config, data)
    if not value:
        return _discover_training_adapter_path()
    candidate = Path(str(value)).expanduser()
    if candidate.is_file():
        return candidate
    files = resolve_model_files(str(value), (".safetensors", ".bin"))
    if files:
        return Path(files[0])
    raise DomainError(f"training adapter `{value}` not found")


def _resolve_base_lora_path(config, data):
    value = config.get("base_lora_path") or data.get("base_lora_path") or config.get("base_lora") or data.get("base_lora")
    if not value:
        return None
    candidate = Path(str(value)).expanduser()
    if candidate.is_file():
        return candidate
    files = resolve_model_files(str(value), (".safetensors", ".bin"))
    if files:
        return Path(files[0])
    raise DomainError(f"base LoRA `{value}` not found")


def _discover_compact_nsfw_base_lora_path():
    root = models_dir()
    search_dirs = [root / "loras", root]
    meais_home = os.environ.get("MEAIS_HOME")
    if meais_home:
        extra_loras = Path(meais_home).expanduser() / "models" / "loras"
        search_dirs.append(extra_loras)
    seen = set()
    for directory in search_dirs:
        key = str(directory)
        if key in seen:
            continue
        seen.add(key)
        folder = directory / "z-image-turbo-nsfw-base-lora"
        if folder.is_dir():
            preferred = folder / "lora-nsfw1.safetensors"
            if preferred.is_file():
                return preferred
            files = sorted(
                (path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() == ".safetensors"),
                key=lambda path: str(path),
            )
            if files:
                return files[0]
        direct = directory / "lora-nsfw1.safetensors"
        if direct.is_file():
            return direct
    return None


def _resolve_training_base_lora_path(config, data, mode=None):
    explicit = _resolve_base_lora_path(config, data)
    if explicit is not None:
        return explicit
    config = config if isinstance(config, dict) else {}
    data = data if isinstance(data, dict) else {}
    resolved_mode = mode if mode is not None else _lookup_option((config, data), "mode", default="new")
    if resolved_mode != "new":
        return None
    if not _as_bool(_lookup_option((config, data), "nsfw_enabled", default=None), False):
        return None
    if not _as_bool(_lookup_option((config, data), "use_base_lora", default=None), True):
        return None
    return _discover_compact_nsfw_base_lora_path()


def _apply_fused_lora(pipe, lora_path, scale=1.0, adapter_name="base_lora", load_file_fn=None):
    lora_path = Path(lora_path)
    if lora_path.suffix.lower() == ".safetensors":
        if load_file_fn is not None:
            state_dict = load_file_fn(str(lora_path))
        else:
            from safetensors.torch import load_file

            state_dict = load_file(str(lora_path), device="cpu")
        try:
            pipe.load_lora_weights(state_dict, adapter_name=adapter_name)
        except Exception:
            remapped = _denoiser_lora_state_dict(state_dict, _lora_denoiser_prefix(pipe))
            pipe.load_lora_weights(remapped, adapter_name=adapter_name)
    else:
        pipe.load_lora_weights(
            str(lora_path.parent),
            weight_name=lora_path.name,
            adapter_name=adapter_name,
            local_files_only=True,
        )
    pipe.fuse_lora(lora_scale=float(scale))
    pipe.unload_lora_weights()
    return str(lora_path)


def _apply_training_adapter(pipe, adapter_path, scale=1.0, load_file_fn=None):
    return _apply_fused_lora(
        pipe,
        adapter_path,
        scale=scale,
        adapter_name="training_adapter",
        load_file_fn=load_file_fn,
    )


def _apply_loras(pipe, entries):
    resolved = []
    for entry in entries or []:
        model_id = entry.get("model_id") if isinstance(entry, dict) else None
        path_value = entry.get("path") if isinstance(entry, dict) else None
        candidate = path_value or model_id
        direct_file = Path(str(candidate)).expanduser() if isinstance(candidate, str) and candidate else None
        if direct_file is None or not direct_file.is_file() or direct_file.suffix.lower() != ".safetensors":
            weights_files = resolve_model_files(model_id, (".safetensors", ".bin")) if model_id else []
            if not model_id or not weights_files:
                raise DomainError(f"LoRA model `{model_id}` is not present in the MDL store")
            direct_file = Path(weights_files[0])
        weight = float(entry.get("strength", 1.0)) if isinstance(entry, dict) else 1.0
        resolved.append((direct_file, weight))
    names = [f"lora_{index}" for index in range(len(resolved))]
    weights = [weight for _path, weight in resolved]
    paths_key = tuple(str(path) for path, _weight in resolved)
    signature = tuple(zip(paths_key, weights))
    previous = getattr(pipe, "_meais_lora_signature", None)
    if previous == signature:
        return names
    previous_paths = tuple(item[0] for item in previous) if previous is not None else None
    if previous_paths == paths_key:
        if names and hasattr(pipe, "set_adapters"):
            pipe.set_adapters(names, adapter_weights=weights)
        try:
            pipe._meais_lora_signature = signature
        except Exception:
            pass
        return names

    if previous_paths or resolved:
        if hasattr(pipe, "unload_lora_weights"):
            try:
                pipe.unload_lora_weights()
            except Exception:
                pass
    denoiser_prefix = _lora_denoiser_prefix(pipe)
    for index, (direct_file, _weight) in enumerate(resolved):
        adapter = names[index]
        if direct_file.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file

            state_dict = _denoiser_lora_state_dict(load_file(str(direct_file), device="cpu"), denoiser_prefix)
            if not state_dict:
                raise DomainError(f"LoRA `{direct_file}` contains no tensors")
            if not any(key.startswith((denoiser_prefix, "lora_unet_", "lora_transformer_")) for key in state_dict):
                raise DomainError(
                    f"LoRA `{direct_file}` has no tensors compatible with denoiser prefix `{denoiser_prefix}`"
                )
            pipe.load_lora_weights(state_dict, adapter_name=adapter)
        else:
            pipe.load_lora_weights(str(direct_file.parent), weight_name=direct_file.name, adapter_name=adapter, local_files_only=True)
        check_cancelled()
    if names and hasattr(pipe, "set_adapters"):
        pipe.set_adapters(names, adapter_weights=weights)
    try:
        pipe._meais_lora_signature = signature
    except Exception:
        pass
    return names


def _collect_canvas_lora_entries(data):
    lora_entries = list(data.get("loras") or [])
    base_lora_path = _resolve_base_lora_path({}, data)
    if base_lora_path is not None:
        lora_entries.insert(0, {"path": str(base_lora_path), "strength": float(data.get("base_lora_scale", 1.0))})
    lora_path = data.get("lora_path")
    if isinstance(lora_path, str) and lora_path:
        lora_entries.append({"path": lora_path, "strength": float(data.get("lora_scale", 1.0))})
    return lora_entries


def _canvas_model_generate(request_id, data, parameters, model_id):
    _enforce_nsfw_lora_policy(data, parameters)
    if force_cpu() or not has_torch() or not has_cuda() or not has_package("diffusers") or not resolve_model_files(model_id):
        return None
    torch = None
    try:
        import torch

        mode = data.get("mode", "text_to_image")
        precision_name = resolve_precision_name(data, parameters)
        width, height = int(data.get("width", 1024)), int(data.get("height", 1024))
        source, mask, width, height = _prepare_canvas_images(data, width, height)
        vram_plan = plan_low_vram(detect_vram_mb(), data, parameters, width, height)
        offload_mode = vram_plan["offload_mode"]
        pipe = _cached_diffusion_pipeline(model_id, mode, data, parameters)
        if vram_plan["tier"] == "low" or vram_plan["vae_high_res"]:
            _apply_vae_memory_options(pipe, data, parameters, vram_mb=vram_plan["vram_mb"])
        lora_entries = _collect_canvas_lora_entries(data)
        adapters = _apply_loras(pipe, lora_entries)
        sampler = data.get("sampler") or {}
        generator = torch.Generator(device="cuda").manual_seed(int(data.get("seed", 0)))
        strength = float(sampler.get("denoise_strength", 1.0))
        if mode == "restyle":
            strength = float(data.get("restyle_strength_percent", 65)) / 100.0
        elif mode == "region_refine":
            strength = float((data.get("region_refine") or {}).get("strength", strength))
        kwargs = {
            "prompt": data.get("prompt", ""), "negative_prompt": data.get("negative_prompt") or None,
            "width": width, "height": height, "num_inference_steps": int(sampler.get("steps", 8)),
            "guidance_scale": float(sampler.get("guidance_scale", 1.0)), "generator": generator,
        }
        if source is not None:
            kwargs["image"] = source
            kwargs["strength"] = strength
        if mask is not None:
            kwargs["mask_image"] = mask
        if hasattr(pipe, "scheduler") and sampler.get("scheduler"):
            scheduler_name = str(sampler["scheduler"])
            if scheduler_name != "simple" and hasattr(pipe.scheduler, "set_scheduler"):
                pipe.scheduler.set_scheduler(scheduler_name)

        def cancel_callback(*_args, **_kwargs):
            check_cancelled()
            return {}

        kwargs["callback_on_step_end"] = cancel_callback
        emit_progress(request_id, 0.15, "generating", model_id)
        if offload_mode in ("model", "sequential"):
            result = pipe(**kwargs)
            staging_info = {"mode": offload_mode, "memory": "cpu_offload", "reason": None, "disk_reloads": 0}
        else:
            with staged_pipeline(pipe, torch) as parking:
                staging_info = parking.staging_info()
                if staging_info["mode"] == "staged" or staging_info["memory"] == "pageable":
                    emit_progress(request_id, 0.15, "staging", json.dumps(staging_info, sort_keys=True))
                result = pipe(**kwargs)
                staging_info = parking.staging_info()
                if staging_info["memory"] == "pageable":
                    emit_progress(request_id, 0.15, "staging", json.dumps(staging_info, sort_keys=True))
        if vram_plan["cleanup_cache"]:
            _cleanup_generation_cache(torch)
        image = result.images[0]
        check_cancelled()
        return image, width, height, runtime_info("diffusers", "cuda", model_id) | {"loras": adapters, "staging": staging_info, "precision": precision_name, "offload": offload_mode}
    except WorkerFailure:
        raise
    except Exception as error:
        if _is_cuda_oom(error, torch):
            _raise_cuda_oom("canvas inference", error, torch)
        raise DomainError(f"canvas inference failed: {error}") from error


def _save_canvas(image, path, output_format):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    image_format = {"jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP", "png": "PNG", "avif": "AVIF"}.get(str(output_format or "webp").lower(), "WEBP")
    tmp_path = Path(str(path) + ".part")
    try:
        image.save(str(tmp_path), format=image_format)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def canvas_generate(request_id, data, parameters):
    if not isinstance(data, dict):
        raise InvalidRequest("Canvas input must be an object")
    _enforce_nsfw_lora_policy(data, parameters)
    job_id = str(data.get("id") or request_id)
    width = data.get("width", 64)
    height = data.get("height", 64)
    seed = data.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InvalidRequest("seed must be a nonnegative integer")
    model_id = request_model_id(data, parameters, "base_model_id", "model_id", default="z-image-turbo-bf16-16gb")
    real = _canvas_model_generate(request_id, data, parameters, model_id)
    output_path = _output_path(data, parameters, job_id, real is not None)
    if real is None:
        missing = []
        if force_cpu() or not has_cuda():
            missing.append("CUDA")
        if not has_torch():
            missing.append("torch")
        if not has_package("diffusers"):
            missing.append("diffusers")
        if not resolve_model_files(model_id):
            missing.append("model files")
        unavailable = ", ".join(missing) if missing else "CUDA, torch, diffusers, or model files"
        raise DomainError(
            f"canvas generation model `{model_id}` is unavailable: missing {unavailable}; "
            "canvas generation requires CUDA; no output was written"
        )
    image, width, height, mode = real
    output_path = _save_canvas(image, output_path, data.get("output_format", output_path.suffix.lstrip(".")))
    check_cancelled()
    return {
        "job_id": job_id, "output_path": str(output_path), "width": width, "height": height, "seed": seed, **mode,
    }, [str(output_path)]


_CAPTION_MODEL_CACHE = {}
_AGE_MODEL_CACHE = {}


def _caption_model(data, parameters):
    model_id = request_model_id(data, parameters, "model_id", default="qwen-vl-captioner")
    if force_cpu() or not has_torch() or not has_package("transformers") or not resolve_model_files(model_id):
        return None
    try:
        import torch
        from transformers import AutoProcessor

        root = str(resolve_model_dir(model_id))
        device = "cuda" if has_cuda() else "cpu"
        cache_key = (model_id, root, device)
        with _PIPELINE_CACHE_LOCK:
            cached = _CAPTION_MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached
        processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=True)
        errors = []
        model = None
        for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModel"):
            cls = getattr(__import__("transformers"), name, None)
            if cls is None:
                continue
            try:
                model = cls.from_pretrained(root, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16)
                break
            except (Cancelled, InvalidRequest):
                raise
            except Exception as error:
                errors.append(str(error))
        if model is None:
            raise RuntimeError("; ".join(errors))
        model = model.to(device).eval()
        loaded = (processor, model, device, model_id)
        with _PIPELINE_CACHE_LOCK:
            if _CAPTION_MODEL_CACHE and cache_key not in _CAPTION_MODEL_CACHE:
                _CAPTION_MODEL_CACHE.clear()
            _CAPTION_MODEL_CACHE[cache_key] = loaded
        return loaded
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"could not load caption model `{model_id}`: {error}") from error


def caption_generate(request_id, data, parameters=None):
    parameters = parameters or {}
    if not isinstance(data, dict):
        raise InvalidRequest("caption input must be an object")
    image_path = _path(data.get("image_path"), "image_path")
    instruction = data.get("instruction")
    loaded = _caption_model(data, parameters)
    if loaded is None:
        model_id = request_model_id(data, parameters, "model_id", default="qwen-vl-captioner")
        raise DomainError(
            f"caption model `{model_id}` is unavailable: torch, transformers, and model files are required"
        )
    processor, model, device, model_id = loaded
    try:
        from PIL import Image
        import torch

        image = Image.open(image_path).convert("RGB")
        prompt = instruction.strip() if isinstance(instruction, str) and instruction.strip() else "Describe this image in detail."
        if hasattr(processor, "apply_chat_template"):
            conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            inputs = processor(text=text, images=[image], return_tensors="pt").to(device)
        else:
            inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
        emit_progress(request_id, 0.4, "captioning", model_id)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=int(data.get("max_new_tokens", 128)))
        input_length = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
        caption = processor.batch_decode(generated[:, input_length:], skip_special_tokens=True)[0].strip()
        if not caption:
            raise RuntimeError("caption model returned empty text")
        return {"caption": caption, "tags": ["image", "model"], "image_path": str(image_path), **runtime_info("transformers", device, model_id)}
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"caption inference failed: {error}") from error


def _dataset_images(config, data):
    dataset = data.get("dataset") or {}
    entries = dataset.get("entries") if isinstance(dataset, dict) else None
    paths = [entry.get("path") for entry in entries or [] if isinstance(entry, dict)]
    if not paths:
        root_value = config.get("dataset_root") or data.get("dataset_root")
        if not root_value:
            return []
        root = Path(root_value)
        paths = [str(path) for path in sorted(root.rglob("*")) if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".avif")]
    return [path for path in paths if isinstance(path, str) and path]


_TRAINING_MODES = {"new", "continue", "correct", "make_censored", "make_uncensored"}
_OUTPUT_SLUGS = {"new": "new", "continue": "continued", "correct": "corrected", "make_censored": "censored", "make_uncensored": "uncensored"}
_SEXUAL_MIN_DATASET_IMAGES = 20


def _training_mode(config):
    mode = config.get("mode", "new")
    if mode not in _TRAINING_MODES:
        raise InvalidRequest(f"unsupported LoRA training mode: {mode}")
    return mode


def _base_model_family(model_id):
    family = str(model_id).strip().lower()
    suffixes = ("-bf16-16gb", "-bf16", "-fp16", "-fp8", "-int8", "-nf4", "-16gb")
    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            if family.endswith(suffix):
                family = family[:-len(suffix)]
                changed = True
                break
    return family


def _read_safetensors_header(path):
    try:
        with path.open("rb") as source:
            length_bytes = source.read(8)
            if len(length_bytes) != 8:
                raise ValueError("missing header length")
            header_length = int.from_bytes(length_bytes, "little")
            if not 0 < header_length <= 128 * 1024 * 1024:
                raise ValueError("invalid header length")
            header = json.loads(source.read(header_length))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        raise InvalidRequest(f"source LoRA is not a readable safetensors file: {error}") from error
    if not isinstance(header, dict):
        raise InvalidRequest("source LoRA safetensors header must be an object")
    metadata = header.get("__metadata__", {})
    tensors = {name: value for name, value in header.items() if name != "__metadata__"}
    if not isinstance(metadata, dict) or not tensors:
        raise InvalidRequest("source LoRA must contain tensors and string metadata")
    return metadata, tensors


def _lora_tensor_rank(name, tensor):
    shape = tensor.get("shape") if isinstance(tensor, dict) else None
    if not isinstance(shape, list) or not shape or any(isinstance(size, bool) or not isinstance(size, int) or size < 0 for size in shape):
        raise InvalidRequest(f"source LoRA tensor `{name}` has an invalid shape")
    if name.endswith((".lora_A.weight", ".lora_down.weight", ".lora.down.weight")):
        return shape[0]
    if name.endswith((".lora_B.weight", ".lora_up.weight", ".lora.up.weight")):
        return shape[-1]
    return None


def _source_lora_info(source):
    metadata, tensors = _read_safetensors_header(source)
    metadata_base = metadata.get("meais.lora.base")
    sidecar_path = Path(str(source) + ".lora.json")
    sidecar_base = None
    if sidecar_path.is_file():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            sidecar_base = sidecar.get("base_model_id") if isinstance(sidecar, dict) else None
        except (OSError, ValueError, TypeError) as error:
            raise InvalidRequest(f"could not read the source LoRA sidecar record: {error}") from error
    base = metadata_base or sidecar_base
    if not isinstance(base, str) or not base:
        raise InvalidRequest("source LoRA must identify its base model in safetensors metadata or a sidecar record")
    if metadata_base and sidecar_base and _base_model_family(metadata_base) != _base_model_family(sidecar_base):
        raise InvalidRequest("source LoRA metadata and sidecar record name different base model families")
    ranks = {rank for name, tensor in tensors.items() if (rank := _lora_tensor_rank(name, tensor)) is not None}
    if not ranks or 0 in ranks:
        raise InvalidRequest("source LoRA has no valid PEFT rank tensors")
    if len(ranks) != 1:
        raise InvalidRequest("source LoRA tensors have inconsistent ranks")
    rank = ranks.pop()
    metadata_rank = metadata.get("meais.lora.rank")
    if metadata_rank is not None and str(metadata_rank) != str(rank):
        raise InvalidRequest("source LoRA recorded rank does not match its tensors")
    return {"base_model_id": base, "rank": rank, "tensors": tensors}


def _validate_adapter_state(source_state, adapter_state):
    expected = {name: tuple(tensor.shape) for name, tensor in adapter_state.items()}
    actual = {name: tuple(tensor.shape) for name, tensor in source_state.items()}
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    mismatched = sorted(name for name in set(expected) & set(actual) if expected[name] != actual[name])
    if missing or unexpected or mismatched:
        details = []
        if missing:
            details.append(f"missing tensors: {', '.join(missing[:4])}")
        if unexpected:
            details.append(f"unexpected tensors: {', '.join(unexpected[:4])}")
        if mismatched:
            details.append(f"shape mismatches: {', '.join(mismatched[:4])}")
        raise DomainError(f"source LoRA does not match the initialized adapter ({'; '.join(details)})")


def _validate_training_request(config, data, model_id, checkpoint):
    mode = _training_mode(config)
    source = None
    if mode != "new":
        source = _path(config.get("source_lora"), "source_lora")
        if source.resolve() == checkpoint.resolve():
            raise InvalidRequest("output path must differ from the source LoRA")
        info = _source_lora_info(source)
        if _base_model_family(info["base_model_id"]) != _base_model_family(model_id):
            raise InvalidRequest(f"source LoRA base model family `{info['base_model_id']}` does not match `{model_id}`")
        if int(config.get("rank", 16)) != info["rank"]:
            raise InvalidRequest(f"source LoRA rank {info['rank']} does not match configured rank {config.get('rank', 16)}")
    if checkpoint.exists():
        raise InvalidRequest(f"output checkpoint already exists: {checkpoint}; choose a new output path")
    paths = _dataset_images(config, data)
    if mode == "make_uncensored" and not paths:
        raise InvalidRequest(f"{_OUTPUT_SLUGS[mode]} training requires a dataset containing images")
    sexual_context = mode == "make_uncensored" or config.get("adult_context") == "sexual"
    model_age = config.get("model_age")
    if sexual_context and (isinstance(model_age, bool) or not isinstance(model_age, int) or model_age < 18):
        raise InvalidRequest("NSFW LoRA requires Model age 18 or more")
    dataset_provided = bool(config.get("dataset_root") or data.get("dataset_root") or paths)
    if sexual_context and dataset_provided and len(paths) < _SEXUAL_MIN_DATASET_IMAGES:
        raise InvalidRequest(f"sexual / 18+ training requires at least {_SEXUAL_MIN_DATASET_IMAGES} dataset images; got {len(paths)}")
    if mode in ("correct", "make_censored", "make_uncensored"):
        missing = [path for path in paths if not Path(path).is_file()]
        if missing:
            raise InvalidRequest(f"training dataset image is missing: {missing[0]}")
    return mode, source


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _map_tensor_tree(value, function):
    if isinstance(value, list):
        return [_map_tensor_tree(item, function) for item in value]
    if isinstance(value, tuple):
        return tuple(_map_tensor_tree(item, function) for item in value)
    return function(value)


def _cache_training_tensors(staging, value, name):
    def cache(tensor):
        cpu = tensor.detach().to("cpu", non_blocking=True)
        return staging.pin_tensor(cpu, name)

    return _map_tensor_tree(value, cache)


def _conditioning_parameter(network):
    pending = [network]
    seen = set()
    while pending:
        candidate = pending.pop(0)
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        try:
            parameters = inspect.signature(candidate.forward).parameters
        except (AttributeError, TypeError, ValueError):
            parameters = {}
        if "cap_feats" in parameters:
            return "cap_feats"
        if "encoder_hidden_states" in parameters:
            return "encoder_hidden_states"
        pending.extend(getattr(candidate, name, None) for name in ("base_model", "model", "module"))
    return "encoder_hidden_states"


def _list_tensor_tree(value):
    if isinstance(value, (list, tuple)):
        return [_list_tensor_tree(item) for item in value]
    return value


def _training_noising(scheduler, latent, noise, timestep_index, z_image):
    if hasattr(scheduler, "add_noise"):
        return scheduler.add_noise(latent, noise, timestep_index), noise, timestep_index
    config = scheduler.config
    count = int(config.num_train_timesteps)
    index = int(timestep_index)
    if not 0 <= index < count:
        raise ValueError("flow-matching training schedule index is out of range")
    shift = getattr(config, "shift", None)
    if shift is None and hasattr(config, "get"):
        shift = config.get("shift", 1.0)
    shift = float(1.0 if shift is None else shift)
    linear_sigma = (index + 1) / count
    sigma = shift * linear_sigma / (1.0 + (shift - 1.0) * linear_sigma)
    timestep = sigma * count
    noisy = (1.0 - sigma) * latent + sigma * noise
    target = latent - noise if z_image else noise - latent
    model_timestep = (count - timestep) / count if z_image else timestep
    return noisy, target, model_timestep


def _scale_encoded_latent(latent, vae_config):
    getter = vae_config.get if isinstance(vae_config, dict) else lambda key, default=None: getattr(vae_config, key, default)
    shift = getter("shift_factor", None)
    scale = getter("scaling_factor", 1.0)
    if shift is not None:
        latent = latent - shift
    return latent * (1.0 if scale is None else scale)


def _sample_timestep_index(rng, count, mode="logit_normal", mean=0.0, std=1.0):
    if count < 1:
        raise ValueError("timestep count must be >= 1")
    normalized_mode = str(mode).strip().lower()
    if normalized_mode == "uniform":
        return rng.randrange(count)
    if normalized_mode in ("turbo_shift", "z_image_turbo"):
        schedule_index = rng.randrange(8)
        sigma = 1.0 - schedule_index / 8.0
        sigma += (rng.random() - 0.5) / 8.0
        sigma = min(1.0, max(0.0, sigma))
        return min(count - 1, max(0, int(round(sigma * count - 1))))
    z = rng.gauss(mean, std)
    u = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
    return min(count - 1, max(0, int(u * count)))


_sample_timestep = _sample_timestep_index
_sample_flow_timestep = _sample_timestep_index


def _lr_schedule_factor(step, total_steps, schedule="cosine", warmup_ratio=0.05, min_lr_ratio=0.1):
    if total_steps <= 1 or str(schedule).strip().lower() == "constant":
        return 1.0
    warmup_steps = min(total_steps, max(1, int(round(total_steps * warmup_ratio)))) if warmup_ratio > 0 else 0
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, max(0.0, (step - warmup_steps + 1) / max(1, total_steps - warmup_steps)))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


_lr_schedule_multiplier = _lr_schedule_factor
_lr_multiplier = _lr_schedule_factor
_learning_rate_factor = _lr_schedule_factor


def _clamp_fraction(value):
    return min(1.0, max(0.0, float(value)))


def _lora_identity_metadata(config, data):
    name = config.get("lora_name", data.get("lora_name"))
    notes = config.get("lora_description")
    if notes is None:
        notes = config.get("lora_notes")
    if notes is None:
        notes = data.get("lora_description", data.get("lora_notes"))
    metadata = {}
    if isinstance(name, str) and name.strip():
        metadata["meais.lora.name"] = name.strip()
    if isinstance(notes, str) and notes.strip():
        stripped = notes.strip()
        metadata["meais.lora.description"] = stripped
        metadata["meais.lora.notes"] = stripped
    return metadata


def _build_lora_descriptor(checkpoint, metadata, existing=None, extra_metadata=None):
    metadata = metadata if isinstance(metadata, dict) else {}
    existing = existing if isinstance(existing, dict) else {}
    model_id = checkpoint.parent.name if valid_model_id(checkpoint.parent.name) else checkpoint.stem
    rating = str(metadata.get("meais.lora.content_rating") or "sfw").strip().lower()
    if rating not in ("sfw", "nsfw"):
        rating = "sfw"
    old_tags = existing.get("tags") if isinstance(existing.get("tags"), list) else []
    tags = [tag for tag in old_tags if isinstance(tag, str) and tag.lower() not in ("sfw", "nsfw")]
    if rating not in tags:
        tags.append(rating)
    extra = {"content_rating": rating}
    if extra_metadata:
        extra.update(extra_metadata)
    descriptor = dict(existing)
    descriptor.update({
        "schema": "meais-model/1",
        "id": existing.get("id") or model_id,
        "name": metadata.get("meais.lora.name") or existing.get("name") or model_id,
        "version": existing.get("version") or "1",
        "kind": "lora",
        "license": existing.get("license") or {"spdx": "Apache-2.0"},
        "files": [{"path": checkpoint.name}],
        "tags": tags,
        "metadata": dict(existing.get("metadata") or {}, **extra),
    })
    return descriptor


def _write_descriptor_json(descriptor_path, descriptor):
    descriptor_path.write_text(json.dumps(descriptor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return descriptor_path


def _write_lora_model_descriptor(checkpoint, metadata, force=False):
    checkpoint = Path(checkpoint)
    metadata = metadata if isinstance(metadata, dict) else {}
    parent = checkpoint.parent
    descriptor_path = parent / "meais-model.json"
    existing = {}
    if descriptor_path.exists():
        try:
            loaded = json.loads(descriptor_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            if not force:
                return None
            loaded = None
        files = loaded.get("files") if isinstance(loaded, dict) else None
        listed = {item.get("path") for item in files if isinstance(item, dict)} if isinstance(files, list) else set()
        if listed == {checkpoint.name}:
            existing = loaded
        elif force:
            descriptor_path = parent / f"{checkpoint.name}.meais-model.json"
            try:
                loaded = json.loads(descriptor_path.read_text(encoding="utf-8")) if descriptor_path.exists() else None
            except (OSError, ValueError):
                loaded = None
            files = loaded.get("files") if isinstance(loaded, dict) else None
            listed = {item.get("path") for item in files if isinstance(item, dict)} if isinstance(files, list) else set()
            if isinstance(loaded, dict) and listed == {checkpoint.name}:
                existing = loaded
        else:
            return None
    elif not force:
        allowed = {checkpoint.name, f"{checkpoint.name}.lora.json"}
        try:
            if any(path.name not in allowed for path in parent.iterdir()):
                return None
        except OSError:
            return None
    return _write_descriptor_json(
        descriptor_path, _build_lora_descriptor(checkpoint, metadata, existing=existing)
    )


def _training_owns_directory_descriptor(descriptor_path, checkpoint):
    if not descriptor_path.exists():
        return True
    try:
        existing = json.loads(descriptor_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(existing, dict):
        return False
    files = existing.get("files")
    listed = {item.get("path") for item in files if isinstance(item, dict)} if isinstance(files, list) else set()
    if listed == {checkpoint.name}:
        return True
    nested = existing.get("metadata")
    return isinstance(nested, dict) and nested.get("training_checkpoint") is True


def _write_training_checkpoint_descriptors(checkpoint, metadata):
    if not checkpoint.is_file():
        return
    sidecar_path = checkpoint.parent / f"{checkpoint.name}.meais-model.json"
    existing_sidecar = {}
    if sidecar_path.exists():
        try:
            loaded = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = None
        files = loaded.get("files") if isinstance(loaded, dict) else None
        listed = {item.get("path") for item in files if isinstance(item, dict)} if isinstance(files, list) else set()
        if isinstance(loaded, dict) and listed and listed != {checkpoint.name}:
            write_sidecar = False
        else:
            write_sidecar = True
            if isinstance(loaded, dict) and listed == {checkpoint.name}:
                existing_sidecar = loaded
    else:
        write_sidecar = True
    if write_sidecar:
        _write_descriptor_json(
            sidecar_path,
            _build_lora_descriptor(checkpoint, metadata, existing=existing_sidecar),
        )
    main_path = checkpoint.parent / "meais-model.json"
    if _training_owns_directory_descriptor(main_path, checkpoint):
        _write_descriptor_json(
            main_path,
            _build_lora_descriptor(
                checkpoint, metadata, extra_metadata={"training_checkpoint": True}
            ),
        )


def _resolve_lora_target_modules(config, network):
    if config.get("target_modules") is not None:
        return config["target_modules"]
    named_modules = getattr(network, "named_modules", None)
    if not callable(named_modules):
        return list(DEFAULT_ZIMAGE_LORA_TARGET_MODULES)
    try:
        module_names = [name for name, _module in named_modules()]
    except Exception:
        return list(DEFAULT_ZIMAGE_LORA_TARGET_MODULES)
    resolved = []
    for target in DEFAULT_ZIMAGE_LORA_TARGET_MODULES:
        if "." in target:
            found = any(name == target or name.endswith("." + target) for name in module_names)
        else:
            found = any(name.rsplit(".", 1)[-1] == target for name in module_names)
        if found:
            resolved.append(target)
    return resolved or list(DEFAULT_ZIMAGE_LORA_TARGET_MODULES)


def _fit_training_image(image, side, crop_centering=None):
    from PIL import Image, ImageOps

    if isinstance(crop_centering, (tuple, list)) and len(crop_centering) == 2:
        centering = tuple(crop_centering)
    elif image.height > image.width:
        centering = (0.5, 0.25)
    else:
        centering = (0.5, 0.5)
    return ImageOps.fit(image, (side, side), method=Image.Resampling.LANCZOS, centering=centering)


def _dataset_prepared_resolution(config, data):
    dataset = data.get("dataset") if isinstance(data, dict) else None
    manifest_resolution = dataset.get("resolution") if isinstance(dataset, dict) else None
    if isinstance(manifest_resolution, int) and not isinstance(manifest_resolution, bool) and manifest_resolution in (512, 768, 1024):
        return manifest_resolution
    roots = []
    if isinstance(config, dict):
        roots.append(config.get("dataset_root"))
    if isinstance(data, dict):
        roots.append(data.get("dataset_root"))
        if isinstance(dataset, dict):
            roots.append(dataset.get("root"))
    for root in roots:
        if not root or not isinstance(root, (str, os.PathLike)):
            continue
        report_path = Path(root) / "dataset_report.json"
        try:
            if not report_path.is_file():
                continue
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        value = report.get("resolution") if isinstance(report, dict) else None
        if isinstance(value, int) and not isinstance(value, bool) and value in (512, 768, 1024):
            return value
    return None


def _resolve_training_resolution(config, data=None):
    data = data if isinstance(data, dict) else {}
    raw = _lookup_option((config, data), "resolution", default=None)
    if raw is not None:
        if isinstance(raw, bool) or not isinstance(raw, int) or raw not in (512, 768, 1024):
            raise InvalidRequest("resolution must be one of 512, 768, or 1024")
        return raw
    report_resolution = _dataset_prepared_resolution(config, data)
    return report_resolution if report_resolution is not None else 768


def _resolve_checkpoint_every(config, data, steps):
    if "checkpoint_every" in config:
        value = config["checkpoint_every"]
    elif "checkpoint_every" in data:
        value = data["checkpoint_every"]
    else:
        value = DEFAULT_CHECKPOINT_EVERY if steps > DEFAULT_CHECKPOINT_EVERY else 0
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InvalidRequest("checkpoint_every must be a positive integer, or 0 or None to disable checkpoints")
    return value


def _save_lora_checkpoint(network, denoiser, pipe, checkpoint_path, metadata):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    checkpoint_path = Path(checkpoint_path)
    prefix = f"{denoiser}." if denoiser in ("transformer", "unet") else _lora_denoiser_prefix(pipe)
    state = {
        key: value.detach().cpu()
        for key, value in _denoiser_lora_state_dict(get_peft_model_state_dict(network), prefix).items()
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(metadata or {})
    metadata.setdefault("meais.lora.content_rating", "sfw")
    save_file(state, str(checkpoint_path), metadata=metadata)
    _write_lora_model_descriptor(checkpoint_path, metadata)
    _write_training_checkpoint_descriptors(checkpoint_path, metadata)
    return checkpoint_path


def _resolve_training_caption(image_path, trigger_word=""):
    caption_path = Path(image_path).with_suffix(".txt")
    caption = caption_path.read_text(encoding="utf-8").strip() if caption_path.is_file() else ""
    if not caption and trigger_word:
        return trigger_word
    return caption


def _train_diffusion(request_id, data, config, model_id, steps, checkpoint, mode, source_lora):
    if force_cpu() or not has_cuda() or not has_package("diffusers") or not has_package("peft") or not resolve_model_files(model_id):
        raise GpuUnavailable(
            f"LoRA training model `{model_id}` is unavailable: GPU training requires CUDA, diffusers, peft, "
            "and the selected base model files; no output was written"
        )
    paths = _dataset_images(config, data)
    if not paths:
        raise DomainError("LoRA training found no dataset images")
    raw_trigger_word = config.get("trigger_word") or data.get("trigger_word")
    trigger_word = raw_trigger_word.strip() if isinstance(raw_trigger_word, str) else ""
    base_lora_path = _resolve_training_base_lora_path(config, data, mode=mode)
    content_rating = _resolve_training_content_rating(
        config, data, base_lora_path=base_lora_path, source_lora=source_lora, mode=mode
    )
    raw_base_lora_scale = _lookup_option((config, data), "base_lora_scale", default=1.0)
    base_lora_scale = float(1.0 if raw_base_lora_scale is None else raw_base_lora_scale)
    explicit_adapter = bool(_explicit_training_adapter_value(config, data))
    training_adapter_path = _resolve_training_adapter_path(config, data)
    training_adapter_auto = training_adapter_path is not None and not explicit_adapter
    training_adapter_scale = float(config.get("training_adapter_scale", data.get("training_adapter_scale", 1.0)))
    side = _resolve_training_resolution(config, data)
    checkpoint_every = _resolve_checkpoint_every(config, data, steps)
    cleanup_intermediates = _as_bool(_lookup_option((config, data), "cleanup_intermediates", default=False), False)
    checkpoint_scratch = None
    torch = None
    try:
        import random
        import numpy as np
        import torch
        import torch.nn.functional as F
        from diffusers import DiffusionPipeline
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
        from PIL import Image
        from safetensors.torch import load_file

        root = str(resolve_model_dir(model_id))
        pipe = DiffusionPipeline.from_pretrained(root, local_files_only=True, torch_dtype=torch.bfloat16)
        _apply_vae_memory_options(pipe, data, config)
        network = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        if network is None or not hasattr(pipe, "vae"):
            raise RuntimeError("the diffusion pipeline has no trainable denoiser and VAE")
        denoiser_module = network
        if base_lora_path is not None:
            _apply_fused_lora(pipe, base_lora_path, scale=base_lora_scale, adapter_name="base_lora")
            network = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
            denoiser_module = network
            emit_progress(request_id, 0.02, "loading_base_lora", f"fused base LoRA {base_lora_path.name} at scale {base_lora_scale}")
        if training_adapter_path is not None:
            if training_adapter_auto:
                emit_progress(request_id, 0.03, "loading_training_adapter", f"auto-attached training adapter {training_adapter_path.name}")
            _apply_training_adapter(pipe, training_adapter_path, scale=training_adapter_scale)
            network = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
            denoiser_module = network
            emit_progress(request_id, 0.03, "loading_training_adapter", f"fused training adapter {training_adapter_path.name} at scale {training_adapter_scale}")
        for component in (pipe.vae, getattr(pipe, "text_encoder", None), getattr(pipe, "text_encoder_2", None)):
            if component is not None:
                component.eval()
                for parameter in component.parameters():
                    parameter.requires_grad_(False)
        rank = int(config.get("rank", 16))
        lora_alpha = int(config.get("lora_alpha", rank))
        target_modules = _resolve_lora_target_modules(config, network)
        network = get_peft_model(network, LoraConfig(r=rank, lora_alpha=lora_alpha, target_modules=target_modules, bias="none"))
        for parameter in network.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.to(dtype=torch.float32)
        denoiser = denoiser_name(pipe)
        setattr(pipe, denoiser, network)
        if source_lora is not None:
            source_state = load_file(str(source_lora), device="cpu")
            adapter_state = get_peft_model_state_dict(network)
            if set(source_state) != set(adapter_state):
                by_bare = {_strip_denoiser_lora_prefix(key): key for key in adapter_state}
                source_state = {
                    (key if key in adapter_state else by_bare.get(_strip_denoiser_lora_prefix(key), key)): value
                    for key, value in source_state.items()
                }
            _validate_adapter_state(source_state, adapter_state)
            set_peft_model_state_dict(network, source_state, adapter_name="default")
            emit_progress(request_id, 0.05, "loading_source", f"loaded {len(source_state)} source LoRA tensors")
        metadata = {
            "meais.lora.base": model_id,
            "meais.lora.rank": str(rank),
            "meais.lora.alpha": str(lora_alpha),
            "meais.lora.training_mode": mode,
            "meais.lora.training_steps": str(steps),
            "meais.lora.content_rating": content_rating,
        }
        metadata.update(_lora_identity_metadata(config, data))
        if trigger_word:
            metadata["meais.lora.trigger_word"] = trigger_word
        if source_lora is not None:
            metadata["meais.lora.source_sha256"] = _file_sha256(source_lora)
        if base_lora_path is not None:
            metadata["meais.lora.base_lora"] = base_lora_path.name
            metadata["meais.lora.base_lora_scale"] = str(base_lora_scale)
        if training_adapter_path is not None:
            metadata["meais.lora.training_adapter"] = training_adapter_path.name
        saved_checkpoints = []
        network.train()
        trainable_parameters = [p for p in network.parameters() if p.requires_grad]
        optimizer, optimizer_label = _create_training_optimizer(config, trainable_parameters, torch, request_id)
        training_vram_mb = detect_vram_mb()
        gc_default = training_vram_mb is None or training_vram_mb <= MID_VRAM_MAX_MB
        gradient_checkpointing_targets = _apply_training_gradient_checkpointing(
            pipe,
            network,
            denoiser_module,
            _as_bool(_lookup_option((config, data), "gradient_checkpointing", default=None), gc_default),
        )
        scheduler = pipe.scheduler
        vae_dtype = next((parameter.dtype for parameter in pipe.vae.parameters()), torch.bfloat16)
        cached = LatentRamCache(_latent_cache_budget_bytes(config, data), spill_to_disk=True)
        with ModelStaging(pipe, torch, generation=False) as parking:
            staging_info = parking.staging_info()
            if staging_info["mode"] == "staged" or staging_info["memory"] == "pageable":
                emit_progress(request_id, 0.05, "staging", json.dumps(staging_info, sort_keys=True))
            encoders = text_encoder_names(pipe)
            deterministic_latents = _as_bool(
                _lookup_option((config, data), "deterministic_vae", "deterministic_latents", "vae_deterministic", default=True),
                True,
            )
            latents = []
            parking.stage("vae")
            try:
                for index, path in enumerate(paths):
                    check_cancelled()
                    image = Image.open(path).convert("RGB")
                    image = _fit_training_image(image, side, _lookup_option((config, data), "crop_centering"))
                    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
                    pixels = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to("cuda", dtype=vae_dtype, non_blocking=True)
                    with torch.no_grad():
                        latent_dist = pipe.vae.encode(pixels).latent_dist
                        mode_fn = getattr(latent_dist, "mode", None)
                        raw_latent = mode_fn() if deterministic_latents and callable(mode_fn) else latent_dist.sample()
                        latent = _scale_encoded_latent(raw_latent, pipe.vae.config)
                    latents.append(_cache_training_tensors(parking, latent, f"latent {index + 1}"))
                    fraction = _clamp_fraction(0.2 * (index + 1) / len(paths)) * 0.5
                    emit_progress(request_id, fraction, "caching_latents", f"latent {index + 1}/{len(paths)}")
            finally:
                parking.offload("vae")
            parking.stage(*encoders)
            try:
                for index, path in enumerate(paths):
                    check_cancelled()
                    caption = _resolve_training_caption(path, trigger_word)
                    with torch.no_grad():
                        prompt_kwargs = {"prompt": caption, "device": "cuda"}
                        try:
                            accepts_cfg = "do_classifier_free_guidance" in inspect.signature(pipe.encode_prompt).parameters
                        except (TypeError, ValueError):
                            accepts_cfg = False
                        if accepts_cfg:
                            prompt_kwargs["do_classifier_free_guidance"] = False
                        encoded = pipe.encode_prompt(**prompt_kwargs)
                        embeds = encoded[0] if isinstance(encoded, tuple) else encoded
                    embeds = _cache_training_tensors(parking, embeds, f"prompt embeddings {index + 1}")
                    latent = latents[index]
                    cached.add((latent, embeds), _tensor_tree_nbytes(latent) + _tensor_tree_nbytes(embeds))
                    emit_progress(
                        request_id,
                        _clamp_fraction(0.1 + 0.1 * (index + 1) / len(paths)),
                        "caching_latents",
                        f"embeddings {index + 1}/{len(paths)}",
                    )
            finally:
                parking.offload(*encoders)
            latents.clear()
            if cached.evictions > 0:
                logging.getLogger(__name__).warning(
                    "latent RAM cache budget (%d bytes) exceeded during caching: "
                    "spilled %d oldest entries to disk (%d samples total retained for training); "
                    "increase latent_cache_budget_mb to keep the full dataset in RAM",
                    cached.budget_bytes,
                    cached.evictions,
                    len(cached),
                )
            parking.offload()
            parking.stage(denoiser)
            input_dtype = next((parameter.dtype for parameter in network.parameters() if not parameter.requires_grad), torch.bfloat16)
            conditioning = _conditioning_parameter(network)
            generator = torch.Generator(device="cuda").manual_seed(int(config.get("training_seed", 0)))
            rng = random.Random(int(config.get("training_seed", 0)))
            final_loss = 0.0
            accumulation = max(1, int(config.get("grad_accum", 1)))
            max_grad_norm = float(config.get("max_grad_norm", 1.0))
            timestep_mode = _lookup_option((config, data), "timestep_sampling", "timestep_mode", default="logit_normal")
            timestep_mean = float(_lookup_option((config, data), "timestep_mean", "logit_normal_mean", default=0.0))
            timestep_std = float(_lookup_option((config, data), "timestep_std", "logit_normal_std", default=1.0))
            lr_schedule = _lookup_option((config, data), "lr_schedule", "lr_scheduler", default="cosine")
            warmup_ratio = float(_lookup_option((config, data), "warmup_ratio", "lr_warmup_ratio", default=0.05))
            min_lr_ratio = float(_lookup_option((config, data), "min_lr_ratio", "lr_min_ratio", default=0.1))
            param_groups = getattr(optimizer, "param_groups", None) or []
            base_lrs = [group.get("lr", float(config.get("learning_rate", 1.5e-4))) for group in param_groups]
            index_deck = []
            for step in range(steps):
                check_cancelled()
                if not index_deck:
                    index_deck = list(range(len(cached)))
                    rng.shuffle(index_deck)
                latent, embeds = cached[index_deck.pop()]
                latent = latent.to("cuda", dtype=input_dtype, non_blocking=True)
                embeds = _map_tensor_tree(embeds, lambda tensor: tensor.to("cuda", dtype=input_dtype, non_blocking=True))
                noise = torch.randn(latent.shape, generator=generator, device="cuda", dtype=latent.dtype)
                flow_matching = not hasattr(scheduler, "add_noise")
                if flow_matching:
                    timestep = _sample_timestep_index(
                        rng, int(scheduler.config.num_train_timesteps), timestep_mode, timestep_mean, timestep_std
                    )
                else:
                    timestep = torch.randint(0, scheduler.config.num_train_timesteps, (1,), generator=generator, device="cuda")
                noisy, target, model_timestep = _training_noising(
                    scheduler, latent, noise, timestep, conditioning == "cap_feats"
                )
                if flow_matching:
                    model_timestep = torch.full(
                        (latent.shape[0],), model_timestep, device="cuda", dtype=input_dtype
                    )
                if conditioning == "cap_feats":
                    model_latents = list(noisy.unsqueeze(2).unbind(dim=0))
                    model_embeds = _list_tensor_tree(embeds)
                    if not isinstance(model_embeds, list):
                        model_embeds = [model_embeds]
                    prediction = network(model_latents, model_timestep, cap_feats=model_embeds, return_dict=False)[0]
                    prediction = torch.stack(list(prediction), dim=0).squeeze(2)
                else:
                    prediction = network(noisy, model_timestep, encoder_hidden_states=embeds, return_dict=False)[0]
                loss = F.mse_loss(prediction.float(), target.float()) / accumulation
                loss.backward()
                if (step + 1) % accumulation == 0 or step + 1 == steps:
                    if max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(trainable_parameters, max_grad_norm)
                    lr_factor = _lr_schedule_factor(step, steps, lr_schedule, warmup_ratio, min_lr_ratio)
                    for group, base_lr in zip(param_groups, base_lrs):
                        group["lr"] = base_lr * lr_factor
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                is_checkpoint_step = checkpoint_every > 0 and (step + 1) % checkpoint_every == 0 and (step + 1) < steps
                if (step + 1) == 1 or (step + 1) % 10 == 0 or is_checkpoint_step or (step + 1) == steps:
                    final_loss = float(loss.detach()) * accumulation
                    emit_progress(request_id, _clamp_fraction(0.2 + 0.8 * (step + 1) / steps), "training", f"step {step + 1}/{steps}; loss {final_loss:.5f}")
                if is_checkpoint_step:
                    if cleanup_intermediates:
                        if checkpoint_scratch is None:
                            checkpoint_scratch = tempfile.mkdtemp(prefix="meais-lora-checkpoints-")
                        intermediate_path = Path(checkpoint_scratch) / f"{checkpoint.stem}-step{step + 1:06d}{checkpoint.suffix}"
                    else:
                        intermediate_path = checkpoint.with_name(f"{checkpoint.stem}-step{step + 1:06d}{checkpoint.suffix}")
                    intermediate_metadata = metadata | {"meais.lora.training_steps": str(step + 1)}
                    _save_lora_checkpoint(network, denoiser, pipe, intermediate_path, intermediate_metadata)
                    if not cleanup_intermediates:
                        saved_checkpoints.append(str(intermediate_path))
                    emit_progress(
                        request_id,
                        _clamp_fraction(0.2 + 0.8 * (step + 1) / steps),
                        "checkpoint",
                        f"saved intermediate checkpoint at step {step + 1}/{steps}: {intermediate_path.name}",
                    )
            _save_lora_checkpoint(network, denoiser, pipe, checkpoint, metadata)
            saved_checkpoints.append(str(checkpoint))
            staging_info = parking.staging_info()
        staging_info.update({
            "resolution": side,
            "optimizer": optimizer_label,
            "gradient_checkpointing": gradient_checkpointing_targets,
            "latent_cache_budget_bytes": cached.budget_bytes,
            "latent_cache_peak_bytes": cached.peak_bytes,
            "latent_cache_evictions": cached.evictions,
            "checkpoints": saved_checkpoints,
            "base_lora_used": str(base_lora_path) if base_lora_path is not None else None,
            "base_lora_scale": base_lora_scale if base_lora_path is not None else None,
            "training_adapter_used": str(training_adapter_path) if training_adapter_path is not None else None,
            "training_adapter_scale": training_adapter_scale if training_adapter_path is not None else None,
        })
        return final_loss, staging_info
    except WorkerFailure:
        raise
    except Exception as error:
        if _is_cuda_oom(error, torch):
            pipe = None
            network = None
            _raise_cuda_oom("diffusion LoRA training", error, torch)
        raise DomainError(f"diffusion LoRA training failed: {error}") from error
    finally:
        if checkpoint_scratch is not None:
            shutil.rmtree(checkpoint_scratch, ignore_errors=True)


def train_lora(request_id, data, parameters=None):
    parameters = parameters or {}
    if not isinstance(data, dict):
        raise InvalidRequest("training input must be an object")
    config = data.get("config", data)
    if not isinstance(config, dict):
        raise InvalidRequest("training config must be an object")
    mode = _training_mode(config)
    output_value = data.get("output_path") or config.get("output_path")
    if output_value:
        checkpoint = _path(output_value, "output_path")
    else:
        directory = config.get("output_directory") or data.get("output_directory") or "."
        seed = int(config.get("training_seed", 0)) & 0xFFFFFFFFFFFFFFFF
        checkpoint = _path(directory, "output_directory") / f"meais-lora-{_OUTPUT_SLUGS[mode]}-{seed:016x}.safetensors"
    steps = config.get("steps", data.get("steps", DEFAULT_CHARACTER_LORA_STEPS))
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise InvalidRequest("steps must be a positive integer")
    checkpoint_every = _resolve_checkpoint_every(config, data, steps)
    config = dict(config)
    config["resolution"] = _resolve_training_resolution(config, data)
    config["checkpoint_every"] = checkpoint_every
    base = config.get("base_model")
    base_id = base.get("model_id") if isinstance(base, dict) else base
    model_id = request_model_id(data, parameters, "model_id", default=base_id or "z-image-turbo-bf16-16gb")
    mode, source_lora = _validate_training_request(config, data, model_id, checkpoint)
    base_lora_path = _resolve_training_base_lora_path(config, data, mode=mode)
    if base_lora_path is not None:
        config["base_lora_path"] = str(base_lora_path)
        if config.get("base_lora_scale") is None:
            config["base_lora_scale"] = _lookup_option((data, config), "base_lora_scale", default=1.0)
    content_rating = _resolve_training_content_rating(
        config, data, base_lora_path=base_lora_path, source_lora=source_lora, mode=mode
    )
    config["content_rating"] = content_rating
    real_loss = _train_diffusion(request_id, data, config, model_id, steps, checkpoint, mode, source_lora)
    staging_info = None
    if isinstance(real_loss, tuple):
        real_loss, staging_info = real_loss
    if real_loss is None:
        raise GpuUnavailable(
            f"LoRA training model `{model_id}` is unavailable: GPU training requires CUDA, diffusers, peft, "
            "and the selected base model files; no output was written"
        )
    else:
        checkpoints = [str(checkpoint)]
        if staging_info is not None and staging_info.get("checkpoints"):
            checkpoints = list(staging_info["checkpoints"])
        output = {
            "checkpoints": checkpoints,
            "previews": [],
            "checkpoint_path": str(checkpoint),
            "output_path": str(checkpoint),
            "steps_completed": steps,
            "final_loss": real_loss,
            "training_mode": mode,
            "content_rating": content_rating,
            "source_lora": str(source_lora) if source_lora else None,
            **runtime_info("diffusers_peft", "cuda", model_id),
        }
        if staging_info is not None:
            output["staging"] = staging_info
    return output, list(output["checkpoints"])


def _age_providers(ort):
    installed = list(ort.get_available_providers())
    available = set(installed)
    priority = [name for name in ("TensorrtExecutionProvider", "CUDAExecutionProvider") if name in available]
    if "CPUExecutionProvider" in available:
        priority.append("CPUExecutionProvider")
    return priority or installed


def _age_model(data, parameters):
    model_id = request_model_id(data, parameters, "model_id", default="age-estimator")
    files = resolve_model_files(model_id, (".onnx",))
    if force_cpu() or not has_onnxruntime() or not files:
        return None
    try:
        import onnxruntime as ort

        providers = _age_providers(ort)
        model_path = str(files[0])
        cache_key = (model_path, tuple(providers), model_id)
        with _PIPELINE_CACHE_LOCK:
            cached = _AGE_MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached
        session = ort.InferenceSession(model_path, providers=providers)
        active_providers = session.get_providers() if callable(getattr(session, "get_providers", None)) else []
        provider = active_providers[0] if active_providers else (providers[0] if providers else "CPUExecutionProvider")
        loaded = (session, provider, model_id)
        with _PIPELINE_CACHE_LOCK:
            _AGE_MODEL_CACHE[cache_key] = loaded
        return loaded
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"could not load age estimator `{model_id}`: {error}") from error


def age_estimate(data, parameters=None):
    parameters = parameters or {}
    if not isinstance(data, dict):
        raise InvalidRequest("age estimation input must be an object")
    image_path = _path(data.get("image_path"), "image_path")
    loaded = _age_model(data, parameters)
    if loaded is None:
        model_id = request_model_id(data, parameters, "model_id", default="age-estimator")
        raise DomainError(
            f"age estimator model `{model_id}` is unavailable: an ONNX model file and onnxruntime are required"
        )
    session, provider, model_id = loaded
    try:
        import numpy as np
        from PIL import Image

        spec = session.get_inputs()[0]
        shape = spec.shape
        height = shape[-2] if isinstance(shape[-2], int) else 224
        width = shape[-1] if isinstance(shape[-1], int) else 224
        image = Image.open(image_path).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
        array = ((array - mean) / std).transpose(2, 0, 1)[None]
        result = np.asarray(session.run(None, {spec.name: array})[0]).reshape(-1)
        if len(result) == 1:
            estimated = float(result[0])
            confidence = 1.0
        else:
            probabilities = np.exp(result - result.max())
            probabilities /= probabilities.sum()
            estimated = float(np.dot(probabilities, np.arange(len(probabilities))))
            confidence = float(probabilities.max())
        if not math.isfinite(estimated) or estimated < 0:
            raise RuntimeError("age model returned an invalid estimate")
        return {"estimated_age": estimated, "confidence": confidence, **runtime_info("onnxruntime", provider, model_id)}
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"age estimation failed: {error}") from error


_CONTENT_RATINGS = ("auto", "sfw", "nsfw")
_MERGE_DTYPES = ("bf16", "fp16")
_KOHYA_PREFIXES = ("lora_unet_", "lora_transformer_")
_MERGE_A_SUFFIXES = (
    ".lora_A.weight", ".lora_down.weight", ".lora.down.weight",
    ".lora_A", ".lora_down", ".lora.down",
)
_MERGE_B_SUFFIXES = (
    ".lora_B.weight", ".lora_up.weight", ".lora.up.weight",
    ".lora_B", ".lora_up", ".lora.up",
)
_SINGLE_TOKEN_KOHYA_MODULES = ("to_q", "to_k", "to_v", "w1", "w2", "w3")


def _sidecar_marks_nsfw(record):
    if not isinstance(record, dict):
        return False
    rating = record.get("content_rating")
    if isinstance(rating, str) and rating.strip().lower() == "nsfw":
        return True
    nested = record.get("metadata")
    if isinstance(nested, dict):
        nested_rating = nested.get("content_rating")
        if isinstance(nested_rating, str) and nested_rating.strip().lower() == "nsfw":
            return True
    tags = record.get("tags")
    if isinstance(tags, list) and any(isinstance(tag, str) and tag.strip().lower() == "nsfw" for tag in tags):
        return True
    return False


def _safetensors_metadata_only(path):
    try:
        with Path(path).open("rb") as source:
            length_bytes = source.read(8)
            if len(length_bytes) != 8:
                return {}
            header_length = int.from_bytes(length_bytes, "little")
            if not 0 < header_length <= 128 * 1024 * 1024:
                return {}
            header = json.loads(source.read(header_length))
        metadata = header.get("__metadata__", {}) if isinstance(header, dict) else {}
        return metadata if isinstance(metadata, dict) else {}
    except Exception:
        return {}


def _matching_directory_descriptor(candidate):
    descriptor_path = candidate.parent / "meais-model.json"
    if not descriptor_path.is_file():
        return None
    try:
        record = json.loads(descriptor_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    files = record.get("files")
    listed = (
        {item.get("path") for item in files if isinstance(item, dict) and isinstance(item.get("path"), str)}
        if isinstance(files, list)
        else set()
    )
    if candidate.name in listed or candidate.name in {Path(name).name for name in listed}:
        return record
    try:
        has_other_loras = any(
            path.suffix.lower() == ".safetensors" and path.name != candidate.name
            for path in candidate.parent.iterdir()
        )
    except OSError:
        return None
    return None if has_other_loras else record


def _lora_is_nsfw(path):
    if not isinstance(path, (str, os.PathLike)) or not str(path):
        return False
    try:
        candidate = Path(path).expanduser()
    except (OSError, ValueError, TypeError):
        return False
    if candidate.is_file() and candidate.suffix.lower() == ".safetensors":
        safetensors_meta = _safetensors_metadata_only(candidate)
        for key in ("meais.lora.content_rating", "content_rating"):
            meta_rating = safetensors_meta.get(key)
            if isinstance(meta_rating, str) and meta_rating.strip().lower() == "nsfw":
                return True
    sidecars = (
        Path(str(candidate) + ".meais-model.json"),
        Path(str(candidate) + ".lora.json"),
        candidate.with_suffix(".meais-model.json"),
        candidate.with_suffix(".lora.json"),
    )
    for sidecar in sidecars:
        if not sidecar.is_file():
            continue
        try:
            record = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if _sidecar_marks_nsfw(record):
            return True
    directory_record = _matching_directory_descriptor(candidate)
    if directory_record is not None and _sidecar_marks_nsfw(directory_record):
        return True
    return re.search(r"(?<![a-z0-9])nsfw(?![a-z0-9])", candidate.name.lower()) is not None


_is_nsfw_lora = _lora_is_nsfw


def _validate_content_rating(value):
    if not isinstance(value, str) or value.strip().lower() not in _CONTENT_RATINGS:
        raise InvalidRequest(f"content_rating must be one of auto, sfw, nsfw; got {value!r}")
    return value.strip().lower()


def _resolve_training_content_rating(config, data, base_lora_path=None, source_lora=None, mode=None):
    config = config if isinstance(config, dict) else {}
    data = data if isinstance(data, dict) else {}
    rating = _validate_content_rating(_lookup_option((config, data), "content_rating", default="auto"))
    base_path = Path(base_lora_path).expanduser() if base_lora_path else None
    if base_path is None:
        raw_base = _lookup_option((config, data), "base_lora_path", "base_lora", default=None)
        if isinstance(raw_base, str) and raw_base:
            base_path = Path(raw_base).expanduser()
    base_is_nsfw = base_path is not None and _lora_reference_is_nsfw(base_path)
    raw_nsfw_enabled = _lookup_option((config, data), "nsfw_enabled", default=None)
    explicit_nsfw_off = raw_nsfw_enabled is False or (
        isinstance(raw_nsfw_enabled, str)
        and raw_nsfw_enabled.strip().lower() in ("false", "0", "no", "off", "disabled")
    )
    if base_is_nsfw and explicit_nsfw_off:
        raise DomainError("NSFW base LoRA requires NSFW mode, but nsfw_enabled is explicitly false")

    nsfw_enabled = _as_bool(raw_nsfw_enabled, False)
    raw_adult_context = _lookup_option((config, data), "adult_context", default="")
    adult_context_nsfw = isinstance(raw_adult_context, str) and raw_adult_context.strip().lower() not in (
        "", "general", "sfw", "none", "normal", "non_adult", "non-adult",
    )
    resolved_mode = mode if mode is not None else _lookup_option((config, data), "mode", default=None)
    raw_source = source_lora if source_lora is not None else _lookup_option(
        (config, data), "source_lora", default=None
    )
    source_is_nsfw = False
    if raw_source:
        try:
            source_is_nsfw = _lora_reference_is_nsfw(raw_source)
        except (OSError, ValueError, TypeError):
            source_is_nsfw = False

    is_nsfw = (
        rating == "nsfw"
        or nsfw_enabled
        or adult_context_nsfw
        or resolved_mode == "make_uncensored"
        or base_is_nsfw
        or source_is_nsfw
    )
    return "nsfw" if is_nsfw else "sfw"


def _model_descriptor_marks_nsfw(model_dir):
    descriptor_path = Path(model_dir) / "meais-model.json"
    if not descriptor_path.is_file():
        return False
    try:
        record = json.loads(descriptor_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return _sidecar_marks_nsfw(record)


def _resolved_store_lora_is_nsfw(files):
    for item in files or []:
        if _lora_is_nsfw(item) or _model_descriptor_marks_nsfw(Path(item).parent):
            return True
    return False


def _lora_reference_is_nsfw(value):
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return _lora_is_nsfw(candidate)
    try:
        resolved = resolve_model_files(value, (".safetensors", ".bin"))
    except Exception:
        resolved = []
    if resolved:
        return _resolved_store_lora_is_nsfw(resolved)
    return _lora_is_nsfw(candidate)


def _model_id_lora_is_nsfw(model_id):
    try:
        resolved = resolve_model_files(str(model_id), (".safetensors", ".bin"))
    except Exception:
        resolved = []
    if _resolved_store_lora_is_nsfw(resolved):
        return True
    if resolved:
        return False
    return re.search(r"(?<![a-z0-9])nsfw(?![a-z0-9])", str(model_id).lower()) is not None


def _enforce_nsfw_lora_policy(data, parameters):
    data = data if isinstance(data, dict) else {}
    parameters = parameters if isinstance(parameters, dict) else {}
    if _as_bool(_lookup_option((data, parameters), "nsfw_enabled", default=False), False):
        return
    path_candidates = []
    id_candidates = []
    for source in (data, parameters):
        for key in ("base_lora_path", "lora_path"):
            value = source.get(key)
            if isinstance(value, str) and value:
                path_candidates.append(value)
        entries = source.get("loras")
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, str) and entry:
                    path_candidates.append(entry)
                elif isinstance(entry, dict):
                    path_value = entry.get("path")
                    if isinstance(path_value, str) and path_value:
                        path_candidates.append(path_value)
                    model_id = entry.get("model_id")
                    if isinstance(model_id, str) and model_id:
                        id_candidates.append(model_id)
    for candidate in path_candidates:
        if _lora_reference_is_nsfw(candidate):
            raise DomainError(
                f"LoRA `{candidate}` is tagged nsfw and NSFW mode is off; "
                "set nsfw_enabled=true to use NSFW-tagged LoRAs"
            )
    for model_id in id_candidates:
        if _model_id_lora_is_nsfw(model_id):
            raise DomainError(
                f"LoRA model `{model_id}` is tagged nsfw and NSFW mode is off; "
                "set nsfw_enabled=true to use NSFW-tagged LoRAs"
            )


def _normalize_merge_module_stem(stem, original_key):
    if not stem:
        raise InvalidRequest(f"LoRA tensor `{original_key}` has an empty module name")
    if stem.startswith(_KOHYA_PREFIXES):
        remainder = ""
        for prefix in _KOHYA_PREFIXES:
            if stem.startswith(prefix):
                remainder = stem[len(prefix):]
                break
        if "." in remainder:
            return remainder
        if "_" not in remainder or remainder in _SINGLE_TOKEN_KOHYA_MODULES:
            return remainder
        raise InvalidRequest(
            f"kohya LoRA key `{original_key}` has an ambiguous underscore module path "
            f"(`{remainder}`); convert it to dot-separated PEFT keys before merging"
        )
    module = stem
    changed = True
    while changed:
        changed = False
        for prefix in ("base_model.model.", "base_model.", "diffusion_model.", "transformer.", "unet."):
            if module.startswith(prefix):
                module = module[len(prefix):]
                changed = True
                break
    if not module:
        raise InvalidRequest(f"LoRA tensor `{original_key}` has an empty module name")
    return module


def _normalize_merge_lora_key(key):
    if key.endswith(".alpha"):
        module = _normalize_merge_module_stem(key[:-len(".alpha")], key)
        return module, "alpha"
    for suffixes, role in ((_MERGE_A_SUFFIXES, "A"), (_MERGE_B_SUFFIXES, "B")):
        for suffix in suffixes:
            if key.endswith(suffix):
                module = _normalize_merge_module_stem(key[:-len(suffix)], key)
                return module, role
    return None


def _merge_alpha_scalar(tensor, key):
    import torch

    if not isinstance(tensor, torch.Tensor) or tensor.numel() != 1:
        raise InvalidRequest(f"LoRA alpha tensor `{key}` must be a scalar")
    value = float(tensor.detach().cpu().reshape(-1)[0].item())
    if not math.isfinite(value) or value <= 0:
        raise InvalidRequest(f"LoRA alpha tensor `{key}` must be a positive finite number")
    return value


def _merge_lora_options(data):
    if not isinstance(data, dict):
        raise InvalidRequest("merge_lora input must be an object")
    config = data.get("config") if isinstance(data.get("config"), dict) else data
    raw_loras = config.get("loras")
    if not isinstance(raw_loras, list) or len(raw_loras) < 2:
        raise InvalidRequest("merge_lora requires at least 2 input LoRAs in `loras`")
    loras = []
    for item in raw_loras:
        if isinstance(item, str):
            raw_path, raw_weight = item, 1.0
        elif isinstance(item, dict):
            raw_path = item.get("path")
            raw_weight = item.get("weight", 1.0)
            if raw_weight is None:
                raw_weight = 1.0
        else:
            raise InvalidRequest("each `loras` entry must be an object with `path` and optional `weight`")
        path = _path(raw_path, "lora path").expanduser()
        if not path.is_file():
            raise DomainError(f"input LoRA file does not exist: {path}")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)) or not math.isfinite(float(raw_weight)):
            raise InvalidRequest(f"LoRA weight must be a finite number; got {raw_weight!r}")
        loras.append((path, float(raw_weight)))
    output_value = config.get("output_path")
    output_path = _path(output_value, "output_path").expanduser()
    if output_path.exists():
        raise InvalidRequest(f"output LoRA already exists and will not be overwritten: {output_path}")
    rank = config.get("rank", 16)
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise InvalidRequest(f"rank must be a positive integer; got {rank!r}")
    alpha_raw = config.get("alpha", rank)
    if isinstance(alpha_raw, bool) or not isinstance(alpha_raw, (int, float)) or not math.isfinite(float(alpha_raw)) or alpha_raw <= 0:
        raise InvalidRequest(f"alpha must be a positive number; got {alpha_raw!r}")
    alpha = int(alpha_raw) if float(alpha_raw).is_integer() else float(alpha_raw)
    dtype_raw = config.get("dtype", "bf16")
    dtype_name = dtype_raw.strip().lower() if isinstance(dtype_raw, str) else ""
    if dtype_name not in _MERGE_DTYPES:
        raise InvalidRequest(f"dtype must be one of bf16, fp16; got {dtype_raw!r}")
    rating = _validate_content_rating(config.get("content_rating", "auto"))
    name = config.get("name")
    name = name.strip() if isinstance(name, str) and name.strip() else None
    return loras, output_path, rank, alpha, dtype_name, rating, name


def _merge_lora_input_index(path, weight, handle):
    keys = list(handle.keys())
    metadata = handle.metadata() or {}
    modules = {}
    alphas = {}
    for key in keys:
        parsed = _normalize_merge_lora_key(key)
        if parsed is None:
            continue
        module, role = parsed
        if role == "alpha":
            alphas[module] = _merge_alpha_scalar(handle.get_tensor(key), key)
        else:
            modules.setdefault(module, {})[role] = key
    if not modules:
        raise InvalidRequest(f"input LoRA `{path}` contains no supported LoRA A/B tensor pairs")
    global_alpha = None
    global_rank = None
    if metadata.get("meais.lora.alpha") is not None:
        try:
            global_alpha = float(metadata["meais.lora.alpha"])
            if metadata.get("meais.lora.rank") is not None:
                global_rank = float(metadata["meais.lora.rank"])
        except (TypeError, ValueError) as error:
            raise InvalidRequest(f"invalid global alpha metadata in `{path}`: {error}") from error
        if not math.isfinite(global_alpha) or global_alpha <= 0 or (global_rank is not None and global_rank <= 0):
            raise InvalidRequest(f"invalid global alpha metadata in `{path}`")

    index = {}
    for module, pair in modules.items():
        if "A" not in pair or "B" not in pair:
            raise InvalidRequest(f"LoRA module `{module}` in `{path}` is missing its lora_A or lora_B tensor")
        a_key, b_key = pair["A"], pair["B"]
        a_shape = tuple(int(dim) for dim in handle.get_slice(a_key).get_shape())
        b_shape = tuple(int(dim) for dim in handle.get_slice(b_key).get_shape())
        if len(a_shape) == 2 and len(b_shape) == 2:
            if a_shape[0] != b_shape[1]:
                raise InvalidRequest(f"rank mismatch for module `{module}` in `{path}`")
            conv_shape = None
        elif len(a_shape) == 4 and len(b_shape) == 4 and b_shape[2:] == (1, 1):
            if a_shape[0] != b_shape[1]:
                raise InvalidRequest(f"rank mismatch for module `{module}` in `{path}`")
            conv_shape = (b_shape[0], a_shape[1], a_shape[2], a_shape[3])
        else:
            raise InvalidRequest(
                f"unsupported LoRA tensor shapes for module `{module}` in `{path}`: "
                f"A={a_shape}, B={b_shape}"
            )
        r = int(a_shape[0])
        scale = weight
        if module in alphas:
            scale *= alphas[module] / float(r)
        elif global_alpha is not None:
            scale *= global_alpha / (global_rank if global_rank is not None else float(r))
        index[module] = (a_key, b_key, conv_shape, scale)
    return index, metadata.get("meais.lora.base")


def _merge_module_factors(factor_a, factor_b, conv_shape):
    if conv_shape is not None:
        return factor_b.reshape(conv_shape[0], factor_a.shape[0]), factor_a.reshape(factor_a.shape[0], -1)
    return factor_b, factor_a


def _merge_svd(delta_2d, torch):
    dtype = delta_2d.dtype
    device = delta_2d.device
    if device.type != "cpu":
        try:
            return torch.linalg.svd(delta_2d, full_matrices=False)
        except RuntimeError:
            pass
    u, s, vh = torch.linalg.svd(delta_2d.to(device="cpu", dtype=torch.float64), full_matrices=False)
    return (
        u.to(device=device, dtype=dtype),
        s.to(device=device, dtype=dtype),
        vh.to(device=device, dtype=dtype),
    )


def merge_lora(request_id, data, parameters=None):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    loras, output_path, target_rank, alpha_out, dtype_name, rating_request, name = _merge_lora_options(data)
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16}
    out_dtype = dtype_map[dtype_name]
    try:
        use_cuda = bool(torch.cuda.is_available())
    except Exception:
        use_cuda = False
    compute_device = "cuda" if use_cuda else "cpu"

    bases = []
    merged_from = []
    input_ratings = []
    indexes = []
    handles = []
    with contextlib.ExitStack() as stack:
        for path, weight in loras:
            handle = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            index, base_id = _merge_lora_input_index(path, weight, handle)
            handles.append(handle)
            bases.append(base_id)
            input_rating = "nsfw" if _lora_is_nsfw(path) else "sfw"
            input_ratings.append(input_rating)
            merged_from.append({"name": path.name, "weight": weight, "content_rating": input_rating})
            indexes.append(index)

        resolved_rating = ("nsfw" if "nsfw" in input_ratings else "sfw") if rating_request == "auto" else rating_request
        out_metadata = {
            "meais.lora.content_rating": resolved_rating,
            "meais.lora.rank": str(target_rank),
            "meais.lora.alpha": str(alpha_out),
            "meais.lora.merged_from": json.dumps(merged_from, ensure_ascii=False),
            "meais.lora.format": "peft-transformer",
        }
        if name:
            out_metadata["meais.lora.name"] = name
        if bases and all(base is not None and base == bases[0] for base in bases):
            out_metadata["meais.lora.base"] = str(bases[0])

        factor_divisor = math.sqrt(float(alpha_out) / float(target_rank))
        state_dict = {}
        all_modules = sorted(set().union(*(set(index) for index in indexes)))
        for module in all_modules:
            check_cancelled()
            delta_2d = None
            conv_shape = None
            for handle, index in zip(handles, indexes):
                entry = index.get(module)
                if entry is None:
                    continue
                a_key, b_key, module_conv_shape, scale = entry
                if conv_shape is None:
                    conv_shape = module_conv_shape
                elif conv_shape != module_conv_shape:
                    raise InvalidRequest(f"layer `{module}` has inconsistent convolution shapes across input LoRAs")
                a_tensor = handle.get_tensor(a_key).to(device=compute_device, dtype=out_dtype)
                b_tensor = handle.get_tensor(b_key).to(device=compute_device, dtype=out_dtype)
                factor_b, factor_a = _merge_module_factors(a_tensor, b_tensor, module_conv_shape)
                layer_delta = (factor_b @ factor_a) * scale
                del a_tensor, b_tensor, factor_a, factor_b
                if delta_2d is None:
                    delta_2d = layer_delta
                else:
                    delta_2d = delta_2d + layer_delta
                    del layer_delta
            if delta_2d is None:
                continue
            u, s, vh = _merge_svd(delta_2d, torch)
            del delta_2d
            k = min(target_rank, int(s.numel()))
            sqrt_s = torch.sqrt(s[:k].clamp_min(0))
            b_new = u[:, :k] * sqrt_s[None, :]
            a_new = sqrt_s[:, None] * vh[:k, :]
            del u, s, vh, sqrt_s
            if k < target_rank:
                b_new = torch.cat(
                    [b_new, torch.zeros((b_new.shape[0], target_rank - k), dtype=out_dtype, device=b_new.device)],
                    dim=1,
                )
                a_new = torch.cat(
                    [a_new, torch.zeros((target_rank - k, a_new.shape[1]), dtype=out_dtype, device=a_new.device)],
                    dim=0,
                )
            b_new = b_new / factor_divisor
            a_new = a_new / factor_divisor
            if conv_shape is not None:
                out_c, in_c, kh, kw = conv_shape
                b_new = b_new.reshape(out_c, target_rank, 1, 1)
                a_new = a_new.reshape(target_rank, in_c, kh, kw)
            prefix = f"transformer.{module}"
            state_dict[f"{prefix}.lora_A.weight"] = a_new.contiguous().to(device="cpu", dtype=out_dtype)
            state_dict[f"{prefix}.lora_B.weight"] = b_new.contiguous().to(device="cpu", dtype=out_dtype)
            del a_new, b_new

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        save_file(state_dict, str(output_path), metadata=out_metadata)
    except Exception as error:
        raise DomainError(f"could not write merged LoRA `{output_path}`: {error}") from error
    descriptor_path = _write_lora_model_descriptor(output_path, out_metadata, force=True)
    return {
        "output_path": str(output_path),
        "sidecar_path": str(descriptor_path),
        "rank": target_rank,
        "alpha": alpha_out,
        "dtype": dtype_name,
        "content_rating": resolved_rating,
        "base_model_id": out_metadata.get("meais.lora.base"),
        "merged_from": merged_from,
        "layers": len(all_modules),
    }


_DATASET_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_DATASET_CLOTHING_STATES = ("clothed", "unclothed", "partial", "unknown")
_DATASET_UNCLOTHED_HINTS = ("nude", "naked", "unclothed", "nsfw")
_DATASET_PARTIAL_HINTS = ("partial", "lingerie", "bikini", "underwear", "topless")
_DATASET_CLOTHED_HINTS = ("clothed", "dressed", "sfw", "shirt", "jacket", "coat")
_DATASET_SFW_FORBIDDEN = (
    "nude", "nudes", "naked", "nudity", "unclothed", "nsfw", "topless", "nipples", "nipple",
    "lingerie", "underwear", "bikini", "undressed", "erotic", "sexual", "sex", "porn", "explicit", "breasts", "breast",
)
_DATASET_SFW_FORBIDDEN_RE = re.compile(
    r"(?<![a-z])(" + "|".join(_DATASET_SFW_FORBIDDEN) + r")(?![a-z])", re.IGNORECASE
)


def _dataset_emit_progress(request_id, fraction, stage, message=None):
    try:
        emit_progress(request_id, fraction, stage, message)
    except Exception:
        pass


DEFAULT_DATASET_BLUR_THRESHOLD = 80.0


def _laplacian_variance(image):
    import numpy as np

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    laplacian = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(laplacian))


def _subject_sharpness_score(image):
    """Subject-aware sharpness score (Laplacian variance of subject-region patches).

    Portraits with a sharp face/upper body on a blurred bokeh background have low
    whole-frame Laplacian variance, so rejection must use the subject patches around
    the crop focus (0.5, 0.25). Images are downscaled to at most 1024px on the long
    side for resolution-stable scoring, split into a 4x4 grid of overlapping 40%
    patches (20% stride), weighted toward the center/upper-center subject anchor,
    and aggregated as the mean of the top 3 weighted patch scores.
    """
    import numpy as np
    from PIL import Image

    gray_image = image.convert("L")
    width, height = gray_image.size
    if max(width, height) > 1024:
        scale = 1024.0 / max(width, height)
        gray_image = gray_image.resize(
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            Image.Resampling.LANCZOS,
        )
    gray = np.asarray(gray_image, dtype=np.float32)
    height, width = gray.shape
    if height < 3 or width < 3:
        return 0.0
    patch_w = max(3, int(round(width * 0.4)))
    patch_h = max(3, int(round(height * 0.4)))
    patch_w = min(width, patch_w)
    patch_h = min(height, patch_h)
    weighted_scores = []
    for row in range(4):
        for col in range(4):
            x1 = min(width, int(round(col * 0.2 * width)) + patch_w)
            y1 = min(height, int(round(row * 0.2 * height)) + patch_h)
            x0 = max(0, x1 - patch_w)
            y0 = max(0, y1 - patch_h)
            cx = (x0 + x1) / (2.0 * width)
            cy = (y0 + y1) / (2.0 * height)
            distance = ((cx - 0.5) / 0.28) ** 2 + ((cy - 0.28) / 0.30) ** 2
            if distance <= 1.0:
                weight = 1.0
            elif distance <= 2.2:
                weight = 0.55
            else:
                weight = 0.25
            score = _laplacian_variance_patch(gray[y0:y1, x0:x1])
            weighted_scores.append(score * weight)
    weighted_scores.sort(reverse=True)
    top = weighted_scores[:3]
    return float(sum(top) / len(top))


def _laplacian_variance_patch(gray):
    import numpy as np

    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    laplacian = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(laplacian))


def _dhash64(image):
    import numpy as np
    from PIL import Image

    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, :-1] > pixels[:, 1:]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _hamming_distance(left, right):
    return (int(left) ^ int(right)).bit_count()


def _skin_tone_ratio(image):
    import numpy as np

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    max_channel = np.maximum(np.maximum(red, green), blue)
    min_channel = np.minimum(np.minimum(red, green), blue)
    rgb_skin = (
        (red > 95)
        & (green > 40)
        & (blue > 20)
        & ((max_channel - min_channel) > 15)
        & (np.abs(red - green) > 15)
        & (red > green)
        & (red > blue)
    )
    cb = 128.0 - 0.168736 * red - 0.331264 * green + 0.5 * blue
    cr = 128.0 + 0.5 * red - 0.418688 * green - 0.081312 * blue
    ycbcr_skin = (cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0)
    return float(np.mean(rgb_skin | ycbcr_skin))


def _heuristic_clothing_state(image):
    ratio = _skin_tone_ratio(image)
    if ratio >= 0.5:
        return "unclothed"
    if ratio >= 0.25:
        return "partial"
    if ratio < 0.12:
        return "clothed"
    return "unknown"


def _clothing_from_text(text):
    lowered = str(text or "").lower()
    for state, hints in (
        ("unclothed", _DATASET_UNCLOTHED_HINTS),
        ("partial", _DATASET_PARTIAL_HINTS),
        ("clothed", _DATASET_CLOTHED_HINTS),
    ):
        matched = []
        for hint in hints:
            if hint == "sfw":
                if re.search(r"(?<![a-z])sfw(?![a-z])", lowered):
                    matched.append(hint)
            elif hint in lowered:
                matched.append(hint)
        if matched:
            return state, matched
    return None, []


def _strip_sfw_forbidden(text):
    cleaned = _DATASET_SFW_FORBIDDEN_RE.sub(" ", str(text or ""))
    parts = []
    for part in cleaned.split(","):
        normalized = " ".join(part.split()).strip(" ,.-")
        if normalized and not _DATASET_SFW_FORBIDDEN_RE.search(normalized):
            parts.append(normalized)
    return ", ".join(parts)


def _read_source_sidecar(source_path):
    sidecar = Path(source_path).with_suffix(".txt")
    if not sidecar.is_file():
        return ""
    try:
        return sidecar.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _load_dataset_captioner(captioner_model_path):
    if not isinstance(captioner_model_path, str) or not captioner_model_path.strip():
        return None
    root = Path(captioner_model_path).expanduser()
    if not root.exists():
        return None
    try:
        import torch
        from transformers import AutoProcessor
    except Exception:
        return None
    try:
        root_str = str(root)
        processor = AutoProcessor.from_pretrained(root_str, local_files_only=True, trust_remote_code=True)
        model = None
        for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModel"):
            cls = getattr(__import__("transformers"), name, None)
            if cls is None:
                continue
            try:
                model = cls.from_pretrained(
                    root_str, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16
                )
                break
            except Exception:
                model = None
        if model is None:
            return None
        device = "cuda" if has_cuda() else "cpu"
        model = model.to(device).eval()
    except Exception:
        return None

    def describe(image):
        prompt = (
            "Describe this portrait for LoRA captioning as short comma-separated tags. "
            "Include clothing state (clothed, unclothed, or partial), clothing, pose, lighting, framing, and background."
        )
        if hasattr(processor, "apply_chat_template"):
            conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            inputs = processor(text=text, images=[image], return_tensors="pt")
        else:
            inputs = processor(text=prompt, images=image, return_tensors="pt")
        if hasattr(inputs, "to"):
            inputs = inputs.to(device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=64)
        input_length = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
        text = processor.batch_decode(generated[:, input_length:], skip_special_tokens=True)[0].strip()
        return {"caption": text} if text else None

    return describe


def _run_dataset_captioner(captioner, image):
    if captioner is None:
        return None
    try:
        result = captioner(image) if callable(captioner) else None
    except Exception:
        return None
    if isinstance(result, dict):
        text = result.get("caption") or result.get("text") or ""
        state = result.get("clothing_state")
        if state not in _DATASET_CLOTHING_STATES:
            state = None
        return text.strip() if isinstance(text, str) else "", state
    if isinstance(result, str) and result.strip():
        return result.strip(), None
    return None


def _load_optional_face_detector():
    try:
        import cv2
    except Exception:
        return None
    try:
        cascade_path = Path(getattr(cv2.data, "haarcascades", "")) / "haarcascade_frontalface_default.xml"
        if not cascade_path.is_file():
            return None
        cascade = cv2.CascadeClassifier(str(cascade_path))
        if cascade.empty():
            return None
    except Exception:
        return None

    def is_outlier(image):
        try:
            import numpy as np

            faces = cascade.detectMultiScale(
                np.asarray(image.convert("L")), scaleFactor=1.1, minNeighbors=5
            )
            return len(faces) == 0 or len(faces) > 4
        except Exception:
            return False

    return is_outlier


def _dataset_framing_and_lighting(image):
    import numpy as np

    width, height = image.size
    if height > width * 1.05:
        framing = "vertical framing"
    elif width > height * 1.05:
        framing = "wide framing"
    else:
        framing = "square framing"
    brightness = float(np.asarray(image.convert("L"), dtype=np.float32).mean())
    if brightness < 85.0:
        lighting = "low-key lighting"
    elif brightness > 170.0:
        lighting = "bright lighting"
    else:
        lighting = "soft natural lighting"
    return framing, lighting


def _build_dataset_caption(
    trigger_token, clothing_state, matched_tags, sidecar_text, vlm_caption, nsfw_enabled, image
):
    tags = [trigger_token]
    if nsfw_enabled:
        if clothing_state == "unclothed":
            tags.append("unclothed")
        elif clothing_state == "partial":
            clothing_tags = [t for t in matched_tags if t in ("lingerie", "bikini", "underwear", "topless")]
            tags.extend(clothing_tags or ["partial clothing"])
        elif clothing_state == "clothed":
            clothing_tags = [t for t in matched_tags if t in ("shirt", "jacket", "coat", "dressed", "clothed")]
            tags.extend(clothing_tags or ["clothed"])
        if vlm_caption:
            tags.extend(part.strip() for part in vlm_caption.split(",") if part.strip())
        elif sidecar_text:
            safe_parts = []
            for part in sidecar_text.split(","):
                state_hint, _ = _clothing_from_text(part)
                cleaned = " ".join(part.split()).strip(" ,.-")
                if cleaned and (state_hint is None or state_hint == clothing_state):
                    if trigger_token.lower() not in cleaned.lower():
                        safe_parts.append(cleaned)
            tags.extend(safe_parts[:4])
    else:
        cleaned_vlm = _strip_sfw_forbidden(vlm_caption or "")
        if cleaned_vlm:
            tags.extend(part.strip() for part in cleaned_vlm.split(",") if part.strip())
        if clothing_state == "clothed":
            clothing_tags = [t for t in matched_tags if t in ("shirt", "jacket", "coat", "dressed", "clothed")]
            tags.extend(clothing_tags or ["clothed"])
        if sidecar_text:
            cleaned_sidecar = _strip_sfw_forbidden(sidecar_text)
            tags.extend(part.strip() for part in cleaned_sidecar.split(",") if part.strip())

    framing, lighting = _dataset_framing_and_lighting(image)
    tags.extend(["portrait", framing, lighting])
    result = []
    seen = set()
    for tag in tags:
        cleaned = " ".join(str(tag).split()).strip(" ,.-")
        if not cleaned:
            continue
        if not nsfw_enabled and _DATASET_SFW_FORBIDDEN_RE.search(cleaned):
            continue
        key = cleaned.lower()
        if key == trigger_token.lower():
            continue
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return ", ".join([trigger_token, *result])


def _resolve_dataset_clothing(image, source_path, sidecar_text, vlm_caption, vlm_state):
    if vlm_state in ("clothed", "unclothed", "partial"):
        _, matched = _clothing_from_text(vlm_caption or "")
        return vlm_state, matched
    vlm_hint_state, vlm_matched = _clothing_from_text(vlm_caption or "")
    if vlm_hint_state is not None:
        return vlm_hint_state, vlm_matched
    state, matched = _clothing_from_text(sidecar_text)
    if state is None:
        state, matched = _clothing_from_text(source_path.stem)
    if state is None:
        state = _heuristic_clothing_state(image)
    return state, matched


def _unique_output_stem(source_path, output_dir, used_stems):
    base = source_path.stem or "image"
    candidate = base
    index = 2
    while candidate.lower() in used_stems or (output_dir / f"{candidate}.png").resolve() == source_path.resolve():
        candidate = f"{base}_{index}"
        index += 1
    used_stems.add(candidate.lower())
    return candidate


def prepare_dataset(request_id, data, parameters=None):
    """Filter and caption dataset images.

    Each item's `blur_score` is the subject-aware sharpness score from
    `_subject_sharpness_score` (not whole-frame Laplacian variance). A
    `blur_threshold <= 0` disables blur rejection entirely; `deduplicate: false`
    disables duplicate rejection (deduplication is enabled by default).
    """
    from PIL import Image, ImageOps

    if not isinstance(data, dict):
        raise InvalidRequest("prepare_dataset input must be an object")
    config = data.get("config", data)
    if not isinstance(config, dict):
        raise InvalidRequest("prepare_dataset config must be an object")

    input_dir = _path(config.get("input_dir"), "input_dir")
    output_dir = _path(config.get("output_dir"), "output_dir")
    if not input_dir.is_dir():
        raise DomainError(f"input_dir `{input_dir}` is not an existing directory")
    resolution = config.get("resolution", 768)
    if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution not in (512, 768, 1024):
        raise InvalidRequest("resolution must be one of 512, 768, or 1024")
    trigger_token = config.get("trigger_token", "sks_person")
    if not isinstance(trigger_token, str) or not trigger_token.strip():
        raise InvalidRequest("trigger_token must be a nonempty string")
    trigger_token = trigger_token.strip()
    nsfw_enabled = _as_bool(config.get("nsfw_enabled"), False)

    blur_threshold_raw = config.get("blur_threshold", DEFAULT_DATASET_BLUR_THRESHOLD)
    if isinstance(blur_threshold_raw, bool) or not isinstance(blur_threshold_raw, (int, float)):
        raise InvalidRequest("blur_threshold must be a number")
    blur_threshold = float(blur_threshold_raw)
    if not math.isfinite(blur_threshold):
        raise InvalidRequest("blur_threshold must be finite")
    deduplicate = _as_bool(_lookup_option((config, data), "deduplicate", default=True), True)

    dedup_threshold = config.get("dedup_threshold", 6)
    if isinstance(dedup_threshold, bool) or not isinstance(dedup_threshold, int) or dedup_threshold < 0:
        raise InvalidRequest("dedup_threshold must be a nonnegative integer")
    min_dimension = config.get("min_dimension", 384)
    if isinstance(min_dimension, bool) or not isinstance(min_dimension, int) or min_dimension <= 0:
        raise InvalidRequest("min_dimension must be a positive integer")

    captioner_path = config.get("captioner_model_path")
    captioner = _load_dataset_captioner(captioner_path)
    face_detector = _load_optional_face_detector()

    output_dir.mkdir(parents=True, exist_ok=True)
    sources = sorted(
        (
            path for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in _DATASET_EXTENSIONS
        ),
        key=lambda path: path.name,
    )
    sidecars = {path: _read_source_sidecar(path) for path in sources}

    rejected_breakdown = {"blurry": 0, "duplicate": 0, "low_res": 0, "corrupt": 0, "outlier_face": 0}
    clothing_breakdown = {state: 0 for state in _DATASET_CLOTHING_STATES}
    accepted_hashes = []
    used_stems = set()
    items = []
    artifacts = []

    _dataset_emit_progress(request_id, 0.02, "preparing_dataset", f"scanning {len(sources)} images")
    for index, source_path in enumerate(sources):
        check_cancelled()
        image = None
        blur_score = None
        reason = None
        try:
            with Image.open(source_path) as opened:
                opened.load()
                image = opened.convert("RGB")
        except Exception:
            reason = "corrupt"

        if reason is None and min(image.size) < min_dimension:
            reason = "low_res"
        if reason is None:
            try:
                blur_score = _subject_sharpness_score(image)
            except Exception:
                reason = "corrupt"
        if reason is None and blur_threshold > 0 and blur_score < blur_threshold:
            reason = "blurry"

        digest = None
        if reason is None and deduplicate:
            digest = _dhash64(image)
            if any(_hamming_distance(digest, accepted) <= dedup_threshold for accepted in accepted_hashes):
                reason = "duplicate"
        if reason is None and face_detector is not None:
            try:
                if face_detector(image):
                    reason = "outlier_face"
            except Exception:
                pass

        if reason is not None:
            rejected_breakdown[reason] += 1
            items.append({
                "source_path": str(source_path),
                "output_path": None,
                "caption_path": None,
                "caption": "",
                "status": "rejected",
                "reason": reason,
                "blur_score": blur_score,
                "clothing_state": "unknown",
            })
            continue

        vlm_result = _run_dataset_captioner(captioner, image)
        vlm_caption, vlm_state = vlm_result if vlm_result is not None else (None, None)
        clothing_state, matched_tags = _resolve_dataset_clothing(
            image, source_path, sidecars[source_path], vlm_caption, vlm_state
        )
        caption = _build_dataset_caption(
            trigger_token, clothing_state, matched_tags, sidecars[source_path],
            vlm_caption, nsfw_enabled, image,
        )
        stem = _unique_output_stem(source_path, output_dir, used_stems)
        target_image = output_dir / f"{stem}.png"
        target_caption = output_dir / f"{stem}.txt"
        fitted = ImageOps.fit(
            image, (resolution, resolution), method=Image.Resampling.LANCZOS, centering=(0.5, 0.25)
        )
        fitted.save(target_image, format="PNG")
        target_caption.write_text(caption, encoding="utf-8")

        if deduplicate and digest is not None:
            accepted_hashes.append(digest)
        clothing_breakdown[clothing_state] += 1
        items.append({
            "source_path": str(source_path),
            "output_path": str(target_image),
            "caption_path": str(target_caption),
            "caption": caption,
            "status": "accepted",
            "reason": None,
            "blur_score": blur_score,
            "clothing_state": clothing_state,
        })
        artifacts.extend([str(target_image), str(target_caption)])
        fraction = 0.05 + 0.9 * ((index + 1) / max(1, len(sources)))
        _dataset_emit_progress(request_id, fraction, "preparing_dataset", source_path.name)

    accepted_count = sum(clothing_breakdown.values())
    report = {
        "output_dir": str(output_dir),
        "report_path": str(output_dir / "dataset_report.json"),
        "total_scanned": len(sources),
        "accepted_count": accepted_count,
        "rejected_count": len(sources) - accepted_count,
        "rejected_breakdown": rejected_breakdown,
        "clothing_breakdown": clothing_breakdown,
        "resolution": resolution,
        "trigger_token": trigger_token,
        "nsfw_enabled": nsfw_enabled,
        "items": items,
    }
    report_path = Path(report["report_path"])
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    artifacts.append(str(report_path))
    return report, artifacts


def dispatch(request_id, operation, data, parameters):
    if operation == "forgecraft.canvas.generate":
        return canvas_generate(request_id, data, parameters)
    if operation == "forgecraft.caption.generate":
        return caption_generate(request_id, data, parameters)
    if operation == "forgecraft.forge.train_lora":
        return train_lora(request_id, data, parameters)
    if operation == "forgecraft.forge.merge_lora":
        return merge_lora(request_id, data, parameters)
    if operation == "forgecraft.forge.prepare_dataset":
        return prepare_dataset(request_id, data, parameters)
    if operation == "forgecraft.age_estimate":
        emit_progress(request_id, 0.5, "estimating")
        return age_estimate(data, parameters)
    raise InvalidRequest(f"unsupported operation: {operation}")


if __name__ == "__main__":
    run_worker_main(dispatch, "meais_images", unload_fn=unload_pipelines)
