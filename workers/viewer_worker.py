#!/usr/bin/env python3
import shutil
import struct
from pathlib import Path

from _meais_wire import InvalidRequest, emit_progress, run_worker, write_minimal_png


def _path(value, name):
    if not isinstance(value, str) or not value:
        raise InvalidRequest(f"{name} must be a nonempty path")
    return Path(value)


def _png_dimensions(path):
    try:
        with path.open("rb") as source:
            header = source.read(24)
        if len(header) == 24 and header[:8] == b"\x89PNG\r\n\x1a\n":
            return struct.unpack(">II", header[16:24])
    except OSError:
        pass
    return None


def _write_image_output(input_path, output_path, width=64, height=64):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".png":
        write_minimal_png(output_path, width=width, height=height)
        return "png"
    if input_path.is_file() and input_path != output_path:
        shutil.copyfile(input_path, output_path)
        return "copied"
    write_minimal_png(output_path, width=width, height=height)
    return "png"


def enlarge(request_id, data):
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
    dimensions = _png_dimensions(input_path) or (64, 64)
    width, height = dimensions[0] * scale, dimensions[1] * scale
    emit_progress(request_id, 0.35, "enlarging", "MEAIS CPU baseline")
    kind = _write_image_output(input_path, output_path, width, height)
    if kind == "copied":
        copied_dimensions = _png_dimensions(output_path)
        if copied_dimensions:
            width, height = copied_dimensions
        else:
            width = height = None
    output = {
        "output_path": str(output_path),
        "width": width,
        "height": height,
        "duration_ms": None,
        "artifacts": [str(output_path)],
        "fallback_mode": "cpu_baseline",
    }
    return output, [str(output_path)]


def clarity(request_id, data):
    if not isinstance(data, dict):
        raise InvalidRequest("Clarity input must be an object")
    input_path = _path(data.get("input_path"), "input_path")
    output_path = _path(data.get("output_path"), "output_path")
    if input_path == output_path:
        raise InvalidRequest("input and output paths must differ")
    media_kind = data.get("media_kind", "image")
    if media_kind not in ("image", "video"):
        raise InvalidRequest("media_kind must be image or video")
    emit_progress(request_id, 0.4, "restoring", "MEAIS CPU baseline")
    if media_kind == "video":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if input_path.is_file():
            shutil.copyfile(input_path, output_path)
        else:
            output_path.write_bytes(b"MEAIS CPU baseline video placeholder\n")
        width = height = None
        duration_ms = 0
    else:
        dimensions = _png_dimensions(input_path) or (64, 64)
        _write_image_output(input_path, output_path, *dimensions)
        width, height = dimensions
        duration_ms = None
    output = {
        "output_path": str(output_path),
        "width": width,
        "height": height,
        "duration_ms": duration_ms,
        "artifacts": [str(output_path)],
        "fallback_mode": "cpu_baseline",
    }
    return output, [str(output_path)]


def dispatch(request_id, operation, data, _parameters):
    if operation == "viewcraft.enlarge":
        return enlarge(request_id, data)
    if operation == "viewcraft.clarity":
        return clarity(request_id, data)
    raise InvalidRequest(f"unsupported operation: {operation}")


if __name__ == "__main__":
    raise SystemExit(run_worker(dispatch, "meais_viewer"))
