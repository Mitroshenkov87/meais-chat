#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

from _meais_wire import (
    InvalidRequest,
    check_cancelled,
    emit_progress,
    run_worker,
    write_minimal_png,
)


def _path(value, name):
    if not isinstance(value, str) or not value:
        raise InvalidRequest(f"{name} must be a nonempty path")
    return Path(value)


def canvas_generate(request_id, data, parameters):
    if not isinstance(data, dict):
        raise InvalidRequest("Canvas input must be an object")
    output_value = data.get("output_path") or parameters.get("output_path")
    job_id = str(data.get("id") or request_id)
    if output_value:
        output_path = _path(output_value, "output_path")
    else:
        directory_value = (
            data.get("output_directory")
            or data.get("output_dir")
            or parameters.get("output_directory")
            or parameters.get("output_dir")
            or "."
        )
        output_path = _path(directory_value, "output_directory") / f"{job_id}.png"
    width = data.get("width", 64)
    height = data.get("height", 64)
    seed = data.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InvalidRequest("seed must be a nonnegative integer")
    color_seed = hashlib.sha256(str(seed).encode("ascii")).digest()
    rgb = (11 + color_seed[0] % 32, 19 + color_seed[1] % 32, 38 + color_seed[2] % 32)
    emit_progress(request_id, 0.35, "generating", "MEAIS CPU baseline")
    write_minimal_png(output_path, width=width, height=height, rgb=rgb)
    check_cancelled()
    return {
        "job_id": job_id,
        "output_path": str(output_path),
        "width": width,
        "height": height,
        "seed": seed,
        "fallback_mode": "cpu_baseline",
    }, [str(output_path)]


def caption_generate(request_id, data):
    if not isinstance(data, dict):
        raise InvalidRequest("caption input must be an object")
    image_path = _path(data.get("image_path"), "image_path")
    instruction = data.get("instruction")
    if isinstance(instruction, str) and instruction.strip():
        caption = f"{instruction.strip()}: {image_path.name}"
    else:
        caption = f"Baseline image caption for {image_path.name}"
    emit_progress(request_id, 0.6, "captioning")
    return {
        "caption": caption,
        "tags": ["image", "cpu_baseline"],
        "image_path": str(image_path),
        "fallback_mode": "cpu_baseline",
    }


def train_lora(request_id, data):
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
    for numerator in range(5):
        check_cancelled()
        fraction = numerator / 4
        completed = round(steps * fraction)
        emit_progress(
            request_id,
            fraction,
            "training",
            f"baseline step {completed}/{steps}",
        )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(
        json.dumps(
            {
                "schema": "meais-forge-lora-baseline-v1",
                "training_seed": config.get("training_seed", 0),
                "rank": config.get("rank", 0),
                "steps": steps,
                "fallback_mode": "cpu_baseline",
            },
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    output = {
        "checkpoints": [str(checkpoint)],
        "previews": [],
        "checkpoint_path": str(checkpoint),
        "output_path": str(checkpoint),
        "steps_completed": steps,
        "final_loss": 0.0,
        "fallback_mode": "cpu_baseline",
    }
    return output, [str(checkpoint)]


def age_estimate(data):
    if not isinstance(data, dict):
        raise InvalidRequest("age estimation input must be an object")
    image_path = _path(data.get("image_path"), "image_path")
    digest = hashlib.sha256(str(image_path).encode("utf-8")).digest()
    estimated_age = float(25 + digest[0] % 31)
    confidence = round(0.5 + digest[1] / 2550, 3)
    return {
        "estimated_age": estimated_age,
        "confidence": confidence,
        "fallback_mode": "cpu_baseline",
    }


def dispatch(request_id, operation, data, parameters):
    if operation == "forgecraft.canvas.generate":
        return canvas_generate(request_id, data, parameters)
    if operation == "forgecraft.caption.generate":
        return caption_generate(request_id, data)
    if operation == "forgecraft.forge.train_lora":
        return train_lora(request_id, data)
    if operation == "forgecraft.age_estimate":
        emit_progress(request_id, 0.5, "estimating")
        return age_estimate(data)
    raise InvalidRequest(f"unsupported operation: {operation}")


if __name__ == "__main__":
    raise SystemExit(run_worker(dispatch, "meais_images"))
