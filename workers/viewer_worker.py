#!/usr/bin/env python3
import json
import subprocess
from pathlib import Path

from _meais_models import (
    force_cpu,
    has_onnxruntime,
    has_package,
    has_torch,
    ort_providers,
    request_model_id,
    resolve_model_dir,
    resolve_model_files,
    runtime_info,
)
from _meais_wire import Cancelled, DomainError, InvalidRequest, check_cancelled, emit_progress, run_worker_main


def _path(value, name):
    if not isinstance(value, str) or not value:
        raise InvalidRequest(f"{name} must be a nonempty path")
    return Path(value)


def _model_runner(model_id, data, clarity=False):
    if force_cpu():
        return None
    onnx = resolve_model_files(model_id, (".onnx",))
    if onnx and has_onnxruntime():
        try:
            import numpy as np
            import onnxruntime as ort

            providers = ort_providers()
            session = ort.InferenceSession(str(onnx[0]), providers=providers)
            provider = session.get_providers()[0]
            spec = session.get_inputs()[0]
            static_channels = spec.shape[1] if len(spec.shape) > 1 and isinstance(spec.shape[1], int) else 3
            condition = "none"
            if clarity and static_channels == 4:
                root = resolve_model_dir(model_id)
                descriptor = json.loads((root / "meais-model.json").read_text(encoding="utf-8"))
                condition = str(descriptor.get("metadata", {}).get("condition", "sigma"))
            level = float(data.get("deblock_strength", 0.0) if condition == "deblock" else data.get("denoise_strength", 0.0))

            def run(batch):
                values = np.asarray(batch, dtype=np.float32)
                if values.ndim != 4:
                    raise ValueError("model input must be NCHW")
                if values.shape[1] == 3 and static_channels == 4:
                    noise = np.full((len(values), 1, values.shape[2], values.shape[3]), level, dtype=np.float32)
                    values = np.concatenate([values, noise], axis=1)
                dtype = np.float16 if "float16" in spec.type else np.float32
                outputs = session.run(None, {spec.name: np.ascontiguousarray(values.astype(dtype, copy=False))})
                if not outputs:
                    raise RuntimeError("ONNX model returned no outputs")
                return np.asarray(outputs[0], dtype=np.float32)

            return run, runtime_info("onnxruntime", provider, model_id)
        except (Cancelled, InvalidRequest):
            raise
        except Exception as error:
            raise DomainError(f"could not load ONNX model `{model_id}`: {error}") from error
    weights = resolve_model_files(model_id, (".pth", ".pt", ".safetensors"))
    if weights and has_torch() and has_package("spandrel"):
        try:
            import torch
            from spandrel import ModelLoader

            device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
            model = ModelLoader().load_from_file(str(weights[0])).eval().to(device)

            def run(batch):
                tensor = torch.from_numpy(batch).to(device)
                with torch.inference_mode():
                    result = model(tensor)
                return result.detach().float().cpu().numpy()

            return run, runtime_info("torch", device, model_id)
        except (Cancelled, InvalidRequest):
            raise
        except Exception as error:
            raise DomainError(f"could not load torch model `{model_id}`: {error}") from error
    return None


def _starts(length, tile, stride):
    if length <= tile:
        return [0]
    values = list(range(0, length - tile + 1, stride))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


def _feather(height, width, overlap, left, right, top, bottom):
    import numpy as np

    y = np.ones(height, dtype=np.float32)
    x = np.ones(width, dtype=np.float32)
    if overlap:
        ramp = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
        if top and overlap <= height:
            y[:overlap] *= ramp
        if bottom and overlap <= height:
            y[-overlap:] *= ramp[::-1]
        if left and overlap <= width:
            x[:overlap] *= ramp
        if right and overlap <= width:
            x[-overlap:] *= ramp[::-1]
    return y[:, None] * x[None, :]


def _tiled(image, infer, tile, overlap, request_id, progress_offset=0.0, progress_span=1.0):
    import numpy as np

    height, width, channels = image.shape
    tile = max(1, int(tile))
    overlap = max(0, min(int(overlap), tile // 2))
    stride = tile - overlap
    boxes = [(x, y, min(tile, width - x), min(tile, height - y)) for y in _starts(height, tile, stride) for x in _starts(width, tile, stride)]
    output = None
    cover = None
    native = None
    for index, (x, y, box_width, box_height) in enumerate(boxes):
        check_cancelled()
        crop = image[y:y + box_height, x:x + box_width]
        padded = np.pad(crop, ((0, tile - box_height), (0, tile - box_width), (0, 0)), mode="edge")
        batch = np.ascontiguousarray(padded.transpose(2, 0, 1)[None])
        produced = np.asarray(infer(batch), dtype=np.float32)
        if produced.ndim != 4 or produced.shape[0] != 1:
            raise RuntimeError(f"unexpected model output shape {produced.shape}")
        produced = produced[0].transpose(1, 2, 0)
        if produced.shape[2] != channels:
            raise RuntimeError("the model changed the image channel count")
        native_y = produced.shape[0] // tile
        native_x = produced.shape[1] // tile
        if native_y < 1 or native_y != native_x or produced.shape[0] != tile * native_y or produced.shape[1] != tile * native_x:
            raise RuntimeError("the model output is not an integer square scale of its input")
        if native is None:
            native = native_y
            output = np.zeros((height * native, width * native, channels), dtype=np.float32)
            cover = np.zeros((height * native, width * native, 1), dtype=np.float32)
        elif native != native_y:
            raise RuntimeError("the model changed scale between tiles")
        crop_h, crop_w = box_height * native, box_width * native
        produced = produced[:crop_h, :crop_w]
        if produced.max(initial=0.0) > 2.0:
            produced = produced / 255.0
        weight = _feather(crop_h, crop_w, overlap * native, x > 0, x + box_width < width, y > 0, y + box_height < height)
        output[y * native:y * native + crop_h, x * native:x * native + crop_w] += produced * weight[..., None]
        cover[y * native:y * native + crop_h, x * native:x * native + crop_w] += weight[..., None]
        emit_progress(request_id, progress_offset + progress_span * (index + 1) / len(boxes), "restoring", f"tile {index + 1}/{len(boxes)}")
    return np.clip(output / np.maximum(cover, 1e-6), 0.0, 1.0), native


def _save_image(array, path):
    import numpy as np
    from PIL import Image

    image = Image.fromarray((np.clip(array, 0.0, 1.0) * 255.0).round().astype(np.uint8), "RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    extension = path.suffix.lower()
    formats = {".png": "PNG", ".webp": "WEBP", ".avif": "AVIF", ".jpg": "JPEG", ".jpeg": "JPEG"}
    if extension not in formats:
        raise DomainError(f"unsupported output image extension: {extension}")
    image.save(str(path), format=formats[extension])


def _sharpen(array, strength):
    if strength <= 0:
        return array
    import numpy as np
    from PIL import Image, ImageFilter

    image = Image.fromarray((np.clip(array, 0, 1) * 255).round().astype(np.uint8), "RGB")
    image = image.filter(ImageFilter.UnsharpMask(radius=1.0, percent=round(min(1.0, strength) * 100), threshold=2))
    return np.asarray(image, dtype=np.float32) / 255.0


def _real_enlarge(request_id, data, model_id, factor):
    runner = _model_runner(model_id, data)
    if runner is None:
        return None
    try:
        import numpy as np
        from PIL import Image

        infer, mode = runner
        source = np.asarray(Image.open(data["input_path"]).convert("RGB"), dtype=np.float32) / 255.0
        tile = int(data.get("tile_size", 256))
        overlap = int(data.get("overlap", max(8, tile // 16)))
        current = source
        passes = 0
        while current.shape[1] < source.shape[1] * factor:
            check_cancelled()
            current, native = _tiled(current, infer, tile, overlap, request_id, passes / 2, 0.5)
            if native <= 1:
                raise RuntimeError("the selected enlarge model does not upscale")
            passes += 1
            if passes > 4:
                raise RuntimeError("the selected enlarge model cannot reach the requested scale")
        target = (source.shape[1] * factor, source.shape[0] * factor)
        image = Image.fromarray((current * 255).round().astype(np.uint8), "RGB")
        if image.size != target:
            image = image.resize(target, Image.Resampling.LANCZOS)
        _save_image(np.asarray(image, dtype=np.float32) / 255.0, Path(data["output_path"]))
        return image.width, image.height, mode | {"tile_size": tile, "overlap": overlap, "passes": passes}
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"enlarge inference failed: {error}") from error


def enlarge(request_id, data, parameters=None):
    parameters = parameters or {}
    if not isinstance(data, dict):
        raise InvalidRequest("Enlarge input must be an object")
    input_path = _path(data.get("input_path"), "input_path")
    output_path = _path(data.get("output_path"), "output_path")
    if input_path == output_path:
        raise InvalidRequest("input and output paths must differ")
    scale_value = data.get("scale", "4x")
    scale = {"4x": 4, "8x": 8, 4: 4, 8: 8}.get(scale_value)
    if scale is None:
        raise InvalidRequest("scale must be 4x or 8x")
    model_id = request_model_id(data, parameters, "model_id", default="meais-enlarge")
    real = _real_enlarge(request_id, data, model_id, scale)
    if real is not None:
        width, height, mode = real
        output = {"output_path": str(output_path), "width": width, "height": height, "duration_ms": None, "artifacts": [str(output_path)], **mode}
        return output, [str(output_path)]
    requirement = "an ONNX model file with onnxruntime, or torch weights with torch and the spandrel package, are required"
    forced_cpu = "the worker was forced to CPU; " if force_cpu() else ""
    raise DomainError(
        f"enlarge model `{model_id}` is unavailable: {forced_cpu}{requirement}; no output was written"
    )


def _validate_clarity(data, parameters):
    dynamic_range = str(data.get("dynamic_range", "sdr")).lower()
    if parameters.get("sdr_only", True) and dynamic_range != "sdr":
        raise InvalidRequest("Clarity accepts SDR sources only")
    if data.get("frame_interpolation") or parameters.get("frame_interpolation"):
        raise InvalidRequest("frame interpolation is outside the Clarity contract")
    if data.get("generative_detail") or parameters.get("generative_detail"):
        raise InvalidRequest("generative detail is outside the Clarity contract")
    for name in ("denoise_strength", "deblock_strength", "sharpen_strength"):
        value = float(data.get(name, 0.0))
        if not 0.0 <= value <= 1.0:
            raise InvalidRequest(f"{name} must be between zero and one")


def _restore_frames(request_id, frames, infer, data, tile=256, overlap=16):
    import numpy as np

    restored = []
    batch_size = max(1, int(data.get("batch_size", 1)))
    for start in range(0, len(frames), batch_size):
        check_cancelled()
        group = frames[start:start + batch_size]
        for index, frame in enumerate(group):
            result, _native = _tiled(frame, infer, tile, overlap, request_id, (start + index) / len(frames), 1.0 / len(frames))
            restored.append(_sharpen(result, float(data.get("sharpen_strength", 0.0))))
    return np.stack(restored) if restored else np.empty((0, 0, 0, 3), dtype=np.float32)


def _probe_video(path):
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate,duration", "-of", "json", str(path)]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    stream = json.loads(completed.stdout)["streams"][0]
    numerator, denominator = stream.get("r_frame_rate", "24/1").split("/", 1)
    fps = float(numerator) / float(denominator)
    return int(stream["width"]), int(stream["height"]), fps, float(stream.get("duration") or 0.0)


def _video_encoder_probe(encoder, ffmpeg="ffmpeg"):
    completed = subprocess.run(
        [
            ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=16x16:r=1",
            "-frames:v", "1", "-c:v", encoder, "-f", "null", "-",
        ],
        check=False,
        capture_output=True,
    )
    return completed.returncode == 0


def _available_video_encoders(ffmpeg="ffmpeg"):
    completed = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"], check=True, capture_output=True, text=True
    )
    return {
        columns[1].lower()
        for line in completed.stdout.splitlines()
        if len(columns := line.split()) > 1
    }


def select_video_encoder(codec="av1", available=None, probe=_video_encoder_probe):
    """Select a usable encoder, preferring AV1 hardware and falling back to SVT-AV1."""
    codec = str(codec).strip().lower()
    if codec not in ("av1", "hevc"):
        raise InvalidRequest("video_codec must be av1 or hevc")
    if available is None:
        available = _available_video_encoders()
    available = {str(name).strip().lower() for name in available}
    if codec == "hevc" and "hevc_nvenc" in available and probe("hevc_nvenc"):
        return "hevc_nvenc"
    if "av1_nvenc" in available and probe("av1_nvenc"):
        return "av1_nvenc"
    if "libsvtav1" in available:
        return "libsvtav1"
    requested = "hevc_nvenc or an AV1 fallback" if codec == "hevc" else "av1_nvenc or libsvtav1"
    raise DomainError(f"this ffmpeg cannot export the requested video; install {requested}")


def _video_encoder_args(encoder):
    if encoder in ("av1_nvenc", "hevc_nvenc"):
        return ["-c:v", encoder, "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "20"]
    if encoder == "libsvtav1":
        return ["-c:v", encoder, "-preset", "8", "-crf", "20"]
    raise DomainError(f"unsupported video encoder: {encoder}")


def _restore_video(request_id, data, infer, mode):
    import numpy as np

    source = Path(data["input_path"])
    destination = Path(data["output_path"])
    width, height, fps, duration = _probe_video(source)
    decoder = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(source), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoder_name = select_video_encoder(data.get("video_codec", "av1"))
    encoder_command = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(source), "-map", "0:v:0", "-map", "1:a:0?", *_video_encoder_args(encoder_name), "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", str(destination),
    ]
    encoder = subprocess.Popen(encoder_command, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_size = width * height * 3
    batch_size = max(1, int(data.get("batch_size", 1)))
    pending = []
    frame_count = 0
    try:
        while True:
            raw = decoder.stdout.read(frame_size)
            if not raw:
                break
            if len(raw) != frame_size:
                raise RuntimeError("ffmpeg returned a partial video frame")
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).astype(np.float32) / 255.0
            pending.append(frame)
            if len(pending) >= batch_size:
                restored = _restore_frames(request_id, np.stack(pending), infer, data, int(data.get("tile_size", 256)), int(data.get("overlap", 16)))
                for output in restored:
                    encoder.stdin.write((np.clip(output, 0, 1) * 255).round().astype(np.uint8).tobytes())
                frame_count += len(pending)
                pending = []
        if pending:
            restored = _restore_frames(request_id, np.stack(pending), infer, data, int(data.get("tile_size", 256)), int(data.get("overlap", 16)))
            for output in restored:
                encoder.stdin.write((np.clip(output, 0, 1) * 255).round().astype(np.uint8).tobytes())
            frame_count += len(pending)
        decoder.stdout.close()
        encoder.stdin.close()
        if decoder.wait() != 0 or encoder.wait() != 0:
            raise RuntimeError("ffmpeg video restoration pipeline failed")
        if frame_count == 0:
            raise RuntimeError("the source video contains no frames")
    except (Cancelled, InvalidRequest):
        raise
    except Exception:
        decoder.kill()
        encoder.kill()
        decoder.wait()
        encoder.wait()
        raise
    return width, height, round(frame_count * 1000 / fps) if fps else round(duration * 1000), mode | {"video_encoder": encoder_name}


def _real_clarity(request_id, data, model_id, media_kind):
    runner = _model_runner(model_id, data, clarity=True)
    if runner is None:
        return None
    infer, mode = runner
    try:
        if media_kind == "video":
            return _restore_video(request_id, data, infer, mode)
        import numpy as np
        from PIL import Image

        image = np.asarray(Image.open(data["input_path"]).convert("RGB"), dtype=np.float32) / 255.0
        restored = _restore_frames(request_id, image[None, ...], infer, data, int(data.get("tile_size", 256)), int(data.get("overlap", 16)))[0]
        _save_image(restored, Path(data["output_path"]))
        return restored.shape[1], restored.shape[0], None, mode
    except (Cancelled, InvalidRequest):
        raise
    except Exception as error:
        raise DomainError(f"Clarity restoration failed: {error}") from error


def clarity(request_id, data, parameters=None):
    parameters = parameters or {}
    if not isinstance(data, dict):
        raise InvalidRequest("Clarity input must be an object")
    input_path = _path(data.get("input_path"), "input_path")
    output_path = _path(data.get("output_path"), "output_path")
    if input_path == output_path:
        raise InvalidRequest("input and output paths must differ")
    media_kind = data.get("media_kind", "image")
    if media_kind not in ("image", "video"):
        raise InvalidRequest("media_kind must be image or video")
    _validate_clarity(data, parameters)
    model_id = request_model_id(data, parameters, "model_id", default="viewcraft-clarity")
    real = _real_clarity(request_id, data, model_id, media_kind)
    if real is not None:
        width, height, duration_ms, mode = real
        output = {"output_path": str(output_path), "width": width, "height": height, "duration_ms": duration_ms, "artifacts": [str(output_path)], **mode}
        return output, [str(output_path)]
    requirement = "an ONNX model file with onnxruntime, or torch weights with torch and the spandrel package, are required"
    forced_cpu = "the worker was forced to CPU; " if force_cpu() else ""
    raise DomainError(
        f"Clarity model `{model_id}` is unavailable: {forced_cpu}{requirement}; no output was written"
    )


def dispatch(request_id, operation, data, parameters):
    if operation == "viewcraft.enlarge":
        return enlarge(request_id, data, parameters)
    if operation == "viewcraft.clarity":
        return clarity(request_id, data, parameters)
    raise InvalidRequest(f"unsupported operation: {operation}")


if __name__ == "__main__":
    run_worker_main(dispatch, "meais_viewer")
