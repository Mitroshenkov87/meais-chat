#!/usr/bin/env python3
import hashlib
import json
import math
from pathlib import Path

from _meais_models import (
    force_cpu,
    has_cuda,
    has_onnxruntime,
    has_package,
    has_torch,
    request_model_id,
    resolve_model_dir,
    resolve_model_files,
    runtime_info,
)
from _meais_wire import Cancelled, DomainError, InvalidRequest, check_cancelled, emit_progress, run_worker, write_minimal_png


def _path(value, name):
    if not isinstance(value, str) or not value:
        raise InvalidRequest(f"{name} must be a nonempty path")
    return Path(value)


def _output_path(data, parameters, job_id, real):
    value = data.get("output_path") or parameters.get("output_path")
    if value:
        return _path(value, "output_path")
    directory = data.get("output_directory") or data.get("output_dir") or parameters.get("output_directory") or parameters.get("output_dir") or "."
    extension = "png"
    if real:
        extension = {"jpeg": "jpg", "jpg": "jpg", "webp": "webp", "png": "png"}.get(str(data.get("output_format", "webp")).lower(), "webp")
    return _path(directory, "output_directory") / f"{job_id}.{extension}"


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


def _load_diffusion_pipeline(model_id, mode):
    import torch
    import diffusers

    root = str(resolve_model_dir(model_id))
    dtype = torch.bfloat16 if has_cuda() else torch.float32
    common = {"local_files_only": True, "torch_dtype": dtype}
    errors = []
    if mode in ("inpaint", "region_refine", "outpaint"):
        candidates = [("AutoPipelineForInpainting", "from_pretrained"), ("ZImagePipeline", "from_pretrained")]
    elif mode in ("img2img", "restyle"):
        candidates = [("AutoPipelineForImage2Image", "from_pretrained"), ("ZImagePipeline", "from_pretrained")]
    else:
        candidates = [("ZImagePipeline", "from_pretrained"), ("AutoPipelineForText2Image", "from_pretrained")]
    for class_name, method in candidates:
        cls = getattr(diffusers, class_name, None)
        if cls is None:
            continue
        try:
            pipe = getattr(cls, method)(root, **common)
            return pipe.to("cuda" if has_cuda() else "cpu")
        except (Cancelled, InvalidRequest):
            raise
        except Exception as error:
            errors.append(f"{class_name}: {error}")
    raise DomainError(f"could not load diffusion model `{model_id}`: {'; '.join(errors)}")


def _apply_loras(pipe, entries):
    names = []
    weights = []
    for index, entry in enumerate(entries or []):
        model_id = entry.get("model_id") if isinstance(entry, dict) else None
        if not model_id or not resolve_model_files(model_id, (".safetensors", ".bin")):
            raise DomainError(f"LoRA model `{model_id}` is not present in the MDL store")
        root = resolve_model_dir(model_id)
        weights_files = resolve_model_files(model_id, (".safetensors", ".bin"))
        adapter = f"lora_{index}"
        pipe.load_lora_weights(str(root), weight_name=weights_files[0].name, adapter_name=adapter, local_files_only=True)
        names.append(adapter)
        weights.append(float(entry.get("strength", 1.0)))
        check_cancelled()
    if names and hasattr(pipe, "set_adapters"):
        pipe.set_adapters(names, adapter_weights=weights)
    return names


def _canvas_model_generate(request_id, data, parameters, model_id):
    if force_cpu() or not has_torch() or not has_cuda() or not has_package("diffusers") or not resolve_model_files(model_id):
        return None
    try:
        import torch

        mode = data.get("mode", "text_to_image")
        width, height = int(data.get("width", 1024)), int(data.get("height", 1024))
        source, mask, width, height = _prepare_canvas_images(data, width, height)
        pipe = _load_diffusion_pipeline(model_id, mode)
        adapters = _apply_loras(pipe, data.get("loras"))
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

        kwargs["callback_on_step_end"] = cancel_callback
        emit_progress(request_id, 0.15, "generating", model_id)
        result = pipe(**kwargs)
        image = result.images[0]
        check_cancelled()
        return image, width, height, runtime_info("diffusers", "cuda", model_id) | {"loras": adapters}
    except DomainError:
        raise
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"canvas inference failed: {error}") from error


def _save_canvas(image, path, output_format):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(str(path), format={"jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP", "png": "PNG"}.get(str(output_format).lower(), "WEBP"))


def canvas_generate(request_id, data, parameters):
    if not isinstance(data, dict):
        raise InvalidRequest("Canvas input must be an object")
    job_id = str(data.get("id") or request_id)
    width = data.get("width", 64)
    height = data.get("height", 64)
    seed = data.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InvalidRequest("seed must be a nonnegative integer")
    model_id = request_model_id(data, parameters, "base_model_id", "model_id", default="z-image-turbo-fp8")
    real = _canvas_model_generate(request_id, data, parameters, model_id)
    output_path = _output_path(data, parameters, job_id, real is not None)
    if real is None:
        color_seed = hashlib.sha256(str(seed).encode("ascii")).digest()
        rgb = (11 + color_seed[0] % 32, 19 + color_seed[1] % 32, 38 + color_seed[2] % 32)
        emit_progress(request_id, 0.35, "generating", "MEAIS CPU baseline")
        write_minimal_png(output_path, width=width, height=height, rgb=rgb)
        mode = {"fallback_mode": "cpu_baseline"}
    else:
        image, width, height, mode = real
        _save_canvas(image, output_path, data.get("output_format", output_path.suffix.lstrip(".")))
    check_cancelled()
    return {
        "job_id": job_id, "output_path": str(output_path), "width": width, "height": height, "seed": seed, **mode,
    }, [str(output_path)]


def _caption_model(data, parameters):
    model_id = request_model_id(data, parameters, "model_id", default="qwen-vl-captioner")
    if force_cpu() or not has_torch() or not has_package("transformers") or not resolve_model_files(model_id):
        return None
    try:
        import torch
        from transformers import AutoProcessor

        root = str(resolve_model_dir(model_id))
        processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=True)
        errors = []
        model = None
        for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModel"):
            cls = getattr(__import__("transformers"), name, None)
            if cls is None:
                continue
            try:
                model = cls.from_pretrained(root, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16 if has_cuda() else torch.float32)
                break
            except (Cancelled, InvalidRequest):
                raise
            except Exception as error:
                errors.append(str(error))
        if model is None:
            raise RuntimeError("; ".join(errors))
        device = "cuda" if has_cuda() else "cpu"
        model = model.to(device).eval()
        return processor, model, device, model_id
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
        caption = f"{instruction.strip()}: {image_path.name}" if isinstance(instruction, str) and instruction.strip() else f"Baseline image caption for {image_path.name}"
        emit_progress(request_id, 0.6, "captioning")
        return {"caption": caption, "tags": ["image", "cpu_baseline"], "image_path": str(image_path), "fallback_mode": "cpu_baseline"}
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
        root = Path(config.get("dataset_root") or data.get("dataset_root") or ".")
        paths = [str(path) for path in sorted(root.rglob("*")) if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    return paths


def _train_diffusion(request_id, data, config, model_id, steps, checkpoint):
    if force_cpu() or not has_cuda() or not has_package("diffusers") or not has_package("peft") or not resolve_model_files(model_id):
        return None
    paths = _dataset_images(config, data)
    if not paths:
        raise DomainError("LoRA training found no dataset images")
    try:
        import random
        import numpy as np
        import torch
        import torch.nn.functional as F
        from diffusers import DiffusionPipeline
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        from PIL import Image
        from safetensors.torch import save_file

        root = str(resolve_model_dir(model_id))
        pipe = DiffusionPipeline.from_pretrained(root, local_files_only=True, torch_dtype=torch.float32).to("cuda")
        network = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        if network is None or not hasattr(pipe, "vae"):
            raise RuntimeError("the diffusion pipeline has no trainable denoiser and VAE")
        for component in (pipe.vae, getattr(pipe, "text_encoder", None)):
            if component is not None:
                component.eval()
                for parameter in component.parameters():
                    parameter.requires_grad_(False)
        rank = int(config.get("rank", 64))
        network = get_peft_model(network, LoraConfig(r=rank, lora_alpha=rank, target_modules=["to_q", "to_k", "to_v", "to_out.0", "q_proj", "k_proj", "v_proj", "o_proj"], bias="none"))
        network.train()
        optimizer = torch.optim.AdamW((p for p in network.parameters() if p.requires_grad), lr=float(config.get("learning_rate", 1e-4)))
        scheduler = pipe.scheduler
        vae_scale = getattr(pipe.vae.config, "scaling_factor", 1.0)
        cached = []
        for index, path in enumerate(paths):
            check_cancelled()
            image = Image.open(path).convert("RGB")
            side = int(config.get("resolution", 512))
            image = image.resize((side, side), Image.Resampling.LANCZOS)
            array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
            pixels = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to("cuda")
            with torch.no_grad():
                latent = pipe.vae.encode(pixels).latent_dist.sample() * vae_scale
                caption = Path(path).with_suffix(".txt").read_text(encoding="utf-8").strip() if Path(path).with_suffix(".txt").is_file() else ""
                encoded = pipe.encode_prompt(prompt=caption, device="cuda")
                embeds = encoded[0] if isinstance(encoded, tuple) else encoded
            cached.append((latent.detach(), embeds.detach() if hasattr(embeds, "detach") else embeds))
            emit_progress(request_id, 0.2 * (index + 1) / len(paths), "caching_latents", f"latent {index + 1}/{len(paths)}")
        generator = torch.Generator(device="cuda").manual_seed(int(config.get("training_seed", 0)))
        rng = random.Random(int(config.get("training_seed", 0)))
        final_loss = 0.0
        accumulation = max(1, int(config.get("grad_accum", 1)))
        for step in range(steps):
            check_cancelled()
            latent, embeds = cached[rng.randrange(len(cached))]
            noise = torch.randn(latent.shape, generator=generator, device="cuda", dtype=latent.dtype)
            timestep = torch.randint(0, scheduler.config.num_train_timesteps, (1,), generator=generator, device="cuda")
            noisy = scheduler.add_noise(latent, noise, timestep)
            prediction = network(noisy, timestep, encoder_hidden_states=embeds, return_dict=False)[0]
            loss = F.mse_loss(prediction.float(), noise.float()) / accumulation
            loss.backward()
            if (step + 1) % accumulation == 0 or step + 1 == steps:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            final_loss = float(loss.detach()) * accumulation
            emit_progress(request_id, 0.2 + 0.8 * (step + 1) / steps, "training", f"step {step + 1}/{steps}; loss {final_loss:.5f}")
        state = {key: value.detach().cpu() for key, value in get_peft_model_state_dict(network).items()}
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        save_file(state, str(checkpoint))
        return final_loss
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"diffusion LoRA training failed: {error}") from error


def train_lora(request_id, data, parameters=None):
    parameters = parameters or {}
    if not isinstance(data, dict):
        raise InvalidRequest("training input must be an object")
    config = data.get("config", data)
    if not isinstance(config, dict):
        raise InvalidRequest("training config must be an object")
    output_value = data.get("output_path") or config.get("output_path")
    if output_value:
        checkpoint = _path(output_value, "output_path")
    else:
        directory = config.get("output_directory") or data.get("output_directory") or "."
        checkpoint = _path(directory, "output_directory") / "meais-baseline-lora.safetensors"
    steps = config.get("steps", data.get("steps", 1))
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise InvalidRequest("steps must be a positive integer")
    base = config.get("base_model")
    base_id = base.get("model_id") if isinstance(base, dict) else base
    model_id = request_model_id(data, parameters, "model_id", default=base_id or "z-image-turbo-fp8")
    real_loss = _train_diffusion(request_id, data, config, model_id, steps, checkpoint)
    if real_loss is None:
        for numerator in range(5):
            check_cancelled()
            fraction = numerator / 4
            emit_progress(request_id, fraction, "training", f"baseline step {round(steps * fraction)}/{steps}")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_text(json.dumps({
            "schema": "meais-forge-lora-baseline-v1", "training_seed": config.get("training_seed", 0),
            "rank": config.get("rank", 0), "steps": steps, "fallback_mode": "cpu_baseline",
        }, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        output = {"checkpoints": [str(checkpoint)], "previews": [], "checkpoint_path": str(checkpoint), "output_path": str(checkpoint), "steps_completed": steps, "final_loss": 0.0, "fallback_mode": "cpu_baseline"}
    else:
        output = {"checkpoints": [str(checkpoint)], "previews": [], "checkpoint_path": str(checkpoint), "output_path": str(checkpoint), "steps_completed": steps, "final_loss": real_loss, **runtime_info("diffusers_peft", "cuda", model_id)}
    return output, [str(checkpoint)]


def _age_model(data, parameters):
    model_id = request_model_id(data, parameters, "model_id", default="age-estimator")
    files = resolve_model_files(model_id, (".onnx",))
    if force_cpu() or not has_onnxruntime() or not files:
        return None
    try:
        import onnxruntime as ort
        from _meais_models import ort_providers

        providers = ort_providers()
        session = ort.InferenceSession(str(files[0]), providers=providers)
        return session, providers[0], model_id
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
        digest = hashlib.sha256(str(image_path).encode("utf-8")).digest()
        return {"estimated_age": float(25 + digest[0] % 31), "confidence": round(0.5 + digest[1] / 2550, 3), "fallback_mode": "cpu_baseline"}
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


def dispatch(request_id, operation, data, parameters):
    if operation == "forgecraft.canvas.generate":
        return canvas_generate(request_id, data, parameters)
    if operation == "forgecraft.caption.generate":
        return caption_generate(request_id, data, parameters)
    if operation == "forgecraft.forge.train_lora":
        return train_lora(request_id, data, parameters)
    if operation == "forgecraft.age_estimate":
        emit_progress(request_id, 0.5, "estimating")
        return age_estimate(data, parameters)
    raise InvalidRequest(f"unsupported operation: {operation}")


if __name__ == "__main__":
    raise SystemExit(run_worker(dispatch, "meais_images"))
