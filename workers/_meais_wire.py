import ctypes
import datetime
import json
import math
import os
import queue
import signal
import struct
import sys
import threading
import time
import uuid
import wave
import zlib
from pathlib import Path

PROTOCOL = "meais-worker/1"
NIL_UUID = "00000000-0000-0000-0000-000000000000"

EXIT_OK = 0
EXIT_INVALID_REQUEST = 2
EXIT_MODEL_MISSING = 3
EXIT_GPU_UNAVAILABLE = 4
EXIT_CANCELLED = 5
EXIT_DOMAIN_ERROR = 10

_MESSAGE_TYPES = {"request", "progress", "log", "result", "error", "cancel"}
_ACTIVE_CANCEL = None
_WRITE_LOCK = threading.Lock()


class WorkerFailure(Exception):
    def __init__(
        self,
        message,
        code="domain_error",
        retryable=False,
        details=None,
        exit_code=EXIT_DOMAIN_ERROR,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = details
        self.exit_code = exit_code


class InvalidRequest(WorkerFailure):
    def __init__(self, message, details=None):
        super().__init__(message, "invalid_request", False, details, EXIT_INVALID_REQUEST)


class ModelMissing(WorkerFailure):
    def __init__(self, message, details=None):
        super().__init__(message, "model_missing", False, details, EXIT_MODEL_MISSING)


class GpuUnavailable(WorkerFailure):
    def __init__(self, message, details=None):
        super().__init__(message, "gpu_unavailable", True, details, EXIT_GPU_UNAVAILABLE)


class DomainError(WorkerFailure):
    def __init__(self, message, code="domain_error", retryable=False, details=None):
        super().__init__(message, code, retryable, details, EXIT_DOMAIN_ERROR)


class Cancelled(WorkerFailure):
    def __init__(self, message="request cancelled"):
        super().__init__(message, "cancelled", False, None, EXIT_CANCELLED)


class _CancelState:
    def __init__(self):
        self.event = threading.Event()
        self.reason = None
        self.lock = threading.Lock()

    def set(self, reason=None):
        with self.lock:
            if reason:
                self.reason = reason
            self.event.set()

    def message(self):
        with self.lock:
            return self.reason or "request cancelled"

    def reset(self):
        with self.lock:
            self.reason = None
            self.event.clear()


def configure_streams():
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        if stream is sys.stdin:
            reconfigure(encoding="utf-8", errors="strict")
        elif stream is sys.stdout:
            reconfigure(
                encoding="utf-8",
                errors="strict",
                newline="\n",
                line_buffering=True,
                write_through=True,
            )
        else:
            reconfigure(encoding="utf-8", errors="strict", newline="\n")


def _validate_timestamp(value):
    if not isinstance(value, str):
        raise ValueError("timestamp must be an ISO-8601 UTC string")
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("timestamp must be an ISO-8601 UTC string") from error
    if parsed.tzinfo is None or parsed.utcoffset() != datetime.timedelta(0):
        raise ValueError("timestamp must use UTC")


def _require_exact_keys(value, required, optional=()):
    keys = set(value)
    expected = set(required) | set(optional)
    if not set(required).issubset(keys) or not keys.issubset(expected):
        raise ValueError("envelope or payload fields do not match protocol v1")


def validate_envelope(envelope):
    if not isinstance(envelope, dict):
        raise ValueError("an envelope must be a JSON object")
    _require_exact_keys(
        envelope, ("protocol", "request_id", "timestamp", "type", "payload")
    )
    if envelope["protocol"] != PROTOCOL:
        raise ValueError("unsupported worker protocol")
    try:
        uuid.UUID(envelope["request_id"])
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError("request_id must be a UUID string") from error
    _validate_timestamp(envelope["timestamp"])
    message_type = envelope["type"]
    if message_type not in _MESSAGE_TYPES:
        raise ValueError("unsupported envelope type")
    payload = envelope["payload"]
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")

    if message_type == "request":
        _require_exact_keys(payload, ("operation", "input", "parameters"), ("model_id",))
        if not isinstance(payload["operation"], str) or not payload["operation"]:
            raise ValueError("operation must be a nonempty string")
        if "model_id" in payload and (
            not isinstance(payload["model_id"], str) or not payload["model_id"]
        ):
            raise ValueError("model_id must be a nonempty string")
        if not isinstance(payload["parameters"], dict):
            raise ValueError("request parameters must be a JSON object")
    elif message_type == "progress":
        _require_exact_keys(payload, ("fraction",), ("stage", "message"))
        fraction = payload["fraction"]
        if (
            isinstance(fraction, bool)
            or not isinstance(fraction, (int, float))
            or not math.isfinite(fraction)
            or not 0.0 <= fraction <= 1.0
        ):
            raise ValueError("progress fraction must be between zero and one")
        for key in ("stage", "message"):
            if key in payload and not isinstance(payload[key], str):
                raise ValueError(f"progress {key} must be a string")
    elif message_type == "log":
        _require_exact_keys(payload, ("level", "message"), ("target",))
        if payload["level"] not in ("trace", "debug", "info", "warn", "error"):
            raise ValueError("invalid log level")
        if not isinstance(payload["message"], str):
            raise ValueError("log message must be a string")
        if "target" in payload and not isinstance(payload["target"], str):
            raise ValueError("log target must be a string")
    elif message_type == "result":
        _require_exact_keys(payload, ("output", "artifacts"))
        if not isinstance(payload["artifacts"], list) or not all(
            isinstance(path, str) for path in payload["artifacts"]
        ):
            raise ValueError("result artifacts must be strings")
    elif message_type == "error":
        _require_exact_keys(payload, ("code", "message", "retryable"), ("details",))
        if not isinstance(payload["code"], str) or not payload["code"]:
            raise ValueError("error code must be a nonempty string")
        if not isinstance(payload["message"], str):
            raise ValueError("error message must be a string")
        if not isinstance(payload["retryable"], bool):
            raise ValueError("error retryable must be a boolean")
    else:
        _require_exact_keys(payload, (), ("reason",))
        if "reason" in payload and not isinstance(payload["reason"], str):
            raise ValueError("cancel reason must be a string")
    return envelope


def parse_envelope(line):
    if not isinstance(line, str):
        raise ValueError("an envelope must be UTF-8 text")
    if line.endswith("\n"):
        line = line[:-1]
        if line.endswith("\r"):
            line = line[:-1]
    if "\n" in line or "\r" in line:
        raise ValueError("an envelope must occupy exactly one JSON line")
    try:
        envelope = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON envelope: {error.msg}") from error
    return validate_envelope(envelope)


def _timestamp():
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _emit(request_id, message_type, payload):
    envelope = {
        "protocol": PROTOCOL,
        "request_id": str(uuid.UUID(str(request_id))),
        "timestamp": _timestamp(),
        "type": message_type,
        "payload": payload,
    }
    validate_envelope(envelope)
    line = json.dumps(
        envelope, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    with _WRITE_LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def emit_progress(request_id, fraction, stage=None, message=None):
    payload = {"fraction": float(fraction)}
    if stage is not None:
        payload["stage"] = stage
    if message is not None:
        payload["message"] = message
    _emit(request_id, "progress", payload)


def emit_log(request_id, level, message, target=None):
    payload = {"level": level, "message": message}
    if target is not None:
        payload["target"] = target
    _emit(request_id, "log", payload)


def emit_result(request_id, output, artifacts=None):
    paths = [] if artifacts is None else [os.fspath(path) for path in artifacts]
    _emit(request_id, "result", {"output": output, "artifacts": paths})


def emit_error(request_id, code, message, retryable=False, details=None):
    payload = {"code": code, "message": message, "retryable": retryable}
    if details is not None:
        payload["details"] = details
    _emit(request_id, "error", payload)


def cancel_requested():
    state = _ACTIVE_CANCEL
    return bool(state and state.event.is_set())


def check_cancelled():
    state = _ACTIVE_CANCEL
    if state and state.event.is_set():
        raise Cancelled(state.message())


# Polling with PeekNamedPipe instead of blocking in sys.stdin avoids a Windows
# loader-lock/pipe deadlock when C extensions (numpy/scipy/torch) are imported
# on the main thread while the stdin reader thread is pending on a read.
def _iter_windows_pipe_lines(fd, handle, kernel32, get_last_error, read=None, sleep=None):
    if read is None:
        read = os.read
    if sleep is None:
        sleep = time.sleep
    buffer = bytearray()
    while True:
        avail = ctypes.c_ulong(0)
        ok = kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None)
        if not ok:
            err = get_last_error()
            # ERROR_HANDLE_EOF, ERROR_BROKEN_PIPE, ERROR_PIPE_NOT_CONNECTED
            if err in (38, 109, 233):
                if buffer:
                    yield bytes(buffer).replace(b"\r\n", b"\n").decode("utf-8")
                return
            raise OSError(err, f"PeekNamedPipe failed with Win32 error {err}")
        if avail.value == 0:
            sleep(0.015)
            continue
        chunk = read(fd, min(avail.value, 65536))
        if not chunk:
            if buffer:
                yield bytes(buffer).replace(b"\r\n", b"\n").decode("utf-8")
            return
        buffer.extend(chunk)
        while True:
            newline = buffer.find(b"\n")
            if newline < 0:
                break
            raw = bytes(buffer[:newline])
            del buffer[: newline + 1]
            if raw.endswith(b"\r"):
                raw = raw[:-1]
            yield raw.decode("utf-8") + "\n"


def _iter_stdin_lines(stream):
    if sys.platform != "win32":
        yield from stream
        return
    import msvcrt

    try:
        fd = stream.fileno()
        handle = msvcrt.get_osfhandle(fd)
    except (AttributeError, OSError, ValueError):
        yield from stream
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetFileType.argtypes = [ctypes.c_void_p]
    kernel32.GetFileType.restype = ctypes.c_ulong
    kernel32.PeekNamedPipe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_ulong),
    ]
    kernel32.PeekNamedPipe.restype = ctypes.c_int
    if kernel32.GetFileType(handle) != 0x0003:
        yield from stream
        return
    yield from _iter_windows_pipe_lines(fd, handle, kernel32, ctypes.get_last_error)


def _stdin_reader(state, messages):
    try:
        for line in _iter_stdin_lines(sys.stdin):
            if not line.strip():
                continue
            try:
                envelope = parse_envelope(line)
            except ValueError:
                messages.put(("line", line, None))
                continue
            if envelope["type"] == "cancel":
                reason = envelope["payload"].get("reason")
                state.set(reason)
                messages.put(("cancel", envelope["request_id"], reason))
            else:
                messages.put(("line", line, None))
    except (UnicodeError, OSError) as error:
        messages.put(("reader_error", str(error), None))
    finally:
        messages.put(("eof", None, None))


def _idle_timeout_seconds():
    raw = os.environ.get("MEAIS_WORKER_IDLE_TIMEOUT_SECS")
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def run_worker(dispatch_fn, target_name, unload_fn=None):
    global _ACTIVE_CANCEL
    configure_streams()
    state = _CancelState()
    _ACTIVE_CANCEL = state
    messages = queue.Queue()
    interrupted = False

    def handle_signal(signum, _frame):
        nonlocal interrupted
        interrupted = True
        reason = f"received signal {signum}"
        state.set(reason)
        messages.put(("cancel", None, reason))

    previous_handlers = {}
    for signum in (signal.SIGTERM, signal.SIGINT):
        try:
            previous_handlers[signum] = signal.signal(signum, handle_signal)
        except (ValueError, OSError):
            pass

    reader = threading.Thread(
        target=_stdin_reader,
        args=(state, messages),
        name=f"{target_name}-stdin",
        daemon=True,
    )
    reader.start()
    current_request_id = NIL_UUID
    keep_alive = os.environ.get("MEAIS_WORKER_KEEP_ALIVE") == "1"
    idle_timeout = _idle_timeout_seconds() if keep_alive else None

    try:
        while True:
            if keep_alive and interrupted:
                return EXIT_CANCELLED
            try:
                if idle_timeout is not None:
                    kind, value, reason = messages.get(timeout=idle_timeout)
                else:
                    kind, value, reason = messages.get()
            except queue.Empty:
                if unload_fn is not None:
                    unload_fn()
                return EXIT_OK
            if kind == "eof":
                return EXIT_CANCELLED if state.event.is_set() else EXIT_OK
            if kind == "reader_error":
                emit_error(current_request_id, "invalid_request", value)
                return EXIT_INVALID_REQUEST
            if kind == "cancel":
                if keep_alive and value is not None and not interrupted:
                    state.reset()
                    if current_request_id == NIL_UUID:
                        continue
                request_id = current_request_id
                if request_id == NIL_UUID and value is not None:
                    request_id = value
                emit_error(request_id, "cancelled", reason or "request cancelled")
                return EXIT_CANCELLED
            try:
                envelope = parse_envelope(value)
                current_request_id = envelope["request_id"]
                if envelope["type"] != "request":
                    raise InvalidRequest("only request and cancel envelopes are accepted")
                check_cancelled()
                payload = envelope["payload"]
                if keep_alive and payload["operation"] in ("_unload", "unload"):
                    if unload_fn is not None:
                        unload_fn()
                    emit_result(current_request_id, {"unloaded": True}, [])
                    current_request_id = NIL_UUID
                    state.reset()
                    continue
                emit_progress(current_request_id, 0.0, "starting", target_name)
                parameters = dict(payload["parameters"])
                if payload.get("model_id") is not None:
                    parameters["_model_id"] = payload["model_id"]
                returned = dispatch_fn(
                    current_request_id,
                    payload["operation"],
                    payload["input"],
                    parameters,
                )
                if isinstance(returned, tuple) and len(returned) == 2:
                    output, artifacts = returned
                else:
                    output, artifacts = returned, []
                check_cancelled()
                emit_progress(current_request_id, 1.0, "completed")
                emit_result(current_request_id, output, artifacts)
                current_request_id = NIL_UUID
                if keep_alive:
                    state.reset()
                else:
                    return EXIT_OK
            except Cancelled as error:
                emit_error(current_request_id, error.code, error.message)
                current_request_id = NIL_UUID
                if not keep_alive or interrupted:
                    return EXIT_CANCELLED
                state.reset()
            except (ValueError, InvalidRequest) as error:
                emit_error(current_request_id, "invalid_request", str(error))
                current_request_id = NIL_UUID
                if not keep_alive:
                    return EXIT_INVALID_REQUEST
                state.reset()
            except WorkerFailure as error:
                emit_error(
                    current_request_id,
                    error.code,
                    error.message,
                    error.retryable,
                    error.details,
                )
                current_request_id = NIL_UUID
                if not keep_alive:
                    return error.exit_code
                state.reset()
            except Exception as error:
                emit_error(
                    current_request_id,
                    "domain_error",
                    str(error) or error.__class__.__name__,
                    details={"target": target_name},
                )
                current_request_id = NIL_UUID
                if not keep_alive:
                    return EXIT_DOMAIN_ERROR
                state.reset()
    finally:
        _ACTIVE_CANCEL = None
        for signum, previous in previous_handlers.items():
            try:
                signal.signal(signum, previous)
            except (ValueError, OSError):
                pass


def run_worker_main(dispatch_fn, target_name, unload_fn=None):
    code = run_worker(dispatch_fn, target_name, unload_fn=unload_fn)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def write_pcm_wav(path, duration_sec=0.5, sample_rate=24000, freq_hz=0.0):
    if not math.isfinite(duration_sec) or duration_sec < 0:
        raise ValueError("duration_sec must be finite and nonnegative")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if not math.isfinite(freq_hz) or freq_hz < 0:
        raise ValueError("freq_hz must be finite and nonnegative")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_count = round(duration_sec * sample_rate)
    amplitude = 0.2 * 32767
    with wave.open(str(output), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        offset = 0
        while offset < frame_count:
            check_cancelled()
            count = min(4096, frame_count - offset)
            if freq_hz == 0:
                frames = b"\x00\x00" * count
            else:
                samples = [
                    round(amplitude * math.sin(2 * math.pi * freq_hz * index / sample_rate))
                    for index in range(offset, offset + count)
                ]
                frames = struct.pack(f"<{count}h", *samples)
            audio.writeframesraw(frames)
            offset += count
    return {
        "path": str(output),
        "duration_ms": round(frame_count * 1000 / sample_rate),
        "sample_rate": sample_rate,
        "channels": 1,
    }


def write_minimal_png(path, width=64, height=64, rgb=(11, 19, 38)):
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError("width must be a positive integer")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError("height must be a positive integer")
    if len(rgb) != 3 or any(
        isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel <= 255
        for channel in rgb
    ):
        raise ValueError("rgb must contain three bytes")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)

    def chunk(kind, data):
        checksum = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    pixels = zlib.compress(row * height, level=9)
    content = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", pixels)
        + chunk(b"IEND", b"")
    )
    output.write_bytes(content)
    return str(output)
