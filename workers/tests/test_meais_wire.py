import ctypes
import datetime
import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
import types
import unittest
import uuid
from pathlib import Path
from unittest import mock

WORKERS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKERS_DIR))

import _meais_wire

WORKER_BOOTSTRAP = r"""
import os
import sys
import time

sys.path.insert(0, sys.argv[1])
from _meais_wire import InvalidRequest, ModelMissing, check_cancelled, run_worker_main

state = {"count": 0}
unload_log = os.environ.get("UNLOAD_LOG")
if unload_log and os.path.exists(unload_log):
    os.remove(unload_log)

def unload():
    if unload_log:
        with open(unload_log, "a", encoding="utf-8") as fh:
            fh.write("unloaded\n")

def dispatch(request_id, operation, data, parameters):
    if operation == "count":
        state["count"] += 1
        return {"count": state["count"], "pid": os.getpid()}
    if operation == "load":
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            check_cancelled()
            time.sleep(0.05)
        return {"loaded": True}
    if operation == "invalid":
        raise InvalidRequest("bad payload")
    if operation == "missing":
        raise ModelMissing("missing weights")
    if operation == "boom":
        raise RuntimeError("unexpected boom")
    return {"echo": data}

run_worker_main(dispatch, "wire_test", unload_fn=unload)
"""


def make_envelope(message_type, payload, request_id=None):
    return {
        "protocol": "meais-worker/1",
        "request_id": str(request_id or uuid.uuid4()),
        "timestamp": datetime.datetime.now(datetime.timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
        "type": message_type,
        "payload": payload,
    }


def request_envelope(operation, data=None, request_id=None):
    return make_envelope(
        "request",
        {"operation": operation, "input": data or {}, "parameters": {}},
        request_id=request_id,
    )


class WireWorkerProcess:
    def __init__(self, env_extra=None):
        env = dict(os.environ)
        env.pop("MEAIS_WORKER_KEEP_ALIVE", None)
        env.pop("MEAIS_WORKER_IDLE_TIMEOUT_SECS", None)
        if env_extra:
            env.update(env_extra)
        self.proc = subprocess.Popen(
            [sys.executable, "-c", WORKER_BOOTSTRAP, str(WORKERS_DIR)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.events = queue.Queue()
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()

    def _pump(self):
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self.events.put(json.loads(line))
            except json.JSONDecodeError:
                self.events.put({"non_json": line})

    def send(self, envelope):
        self.proc.stdin.write(json.dumps(envelope) + "\n")
        self.proc.stdin.flush()

    def recv_type(self, message_type, timeout=10.0):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"timed out waiting for {message_type}: {self.drain()}")
            event = self.events.get(timeout=remaining)
            if event.get("type") == message_type:
                return event

    def drain(self):
        drained = []
        while True:
            try:
                drained.append(self.events.get_nowait())
            except queue.Empty:
                return drained

    def close_stdin(self):
        self.proc.stdin.close()

    def cleanup(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if pipe is not None and not pipe.closed:
                pipe.close()


class MeaisWireKeepAliveTests(unittest.TestCase):
    def setUp(self):
        self.workers = []

    def tearDown(self):
        for worker in self.workers:
            worker.cleanup()

    def spawn(self, env_extra=None):
        worker = WireWorkerProcess(env_extra)
        self.workers.append(worker)
        return worker

    def test_keep_alive_handles_multiple_requests_in_one_process(self):
        worker = self.spawn({"MEAIS_WORKER_KEEP_ALIVE": "1"})
        for expected in (1, 2, 3):
            worker.send(request_envelope("count"))
            result = worker.recv_type("result")
            self.assertEqual(result["payload"]["output"]["count"], expected)
            self.assertEqual(result["payload"]["output"]["pid"], worker.proc.pid)
        self.assertIsNone(worker.proc.poll())
        worker.close_stdin()
        self.assertEqual(worker.proc.wait(timeout=10), 0)

    def test_keep_alive_unload_hook_and_builtin_operations(self):
        log_path = Path(self.id().replace(".", "_") + "_unload.log").resolve()
        if log_path.exists():
            log_path.unlink()
        try:
            worker = self.spawn(
                {"MEAIS_WORKER_KEEP_ALIVE": "1", "UNLOAD_LOG": str(log_path)}
            )
            for op in ("_unload", "unload"):
                worker.send(request_envelope(op))
                result = worker.recv_type("result")
                self.assertEqual(result["payload"]["output"], {"unloaded": True})

            worker.send(request_envelope("count"))
            result = worker.recv_type("result")
            self.assertEqual(result["payload"]["output"]["count"], 1)

            worker.close_stdin()
            self.assertEqual(worker.proc.wait(timeout=10), 0)
            self.assertEqual(log_path.read_text().splitlines(), ["unloaded", "unloaded"])
        finally:
            if log_path.exists():
                log_path.unlink()

    def test_keep_alive_idle_timeout_calls_unload_and_exits_ok(self):
        log_path = Path(self.id().replace(".", "_") + "_idle.log").resolve()
        try:
            worker = self.spawn(
                {
                    "MEAIS_WORKER_KEEP_ALIVE": "1",
                    "MEAIS_WORKER_IDLE_TIMEOUT_SECS": "0.4",
                    "UNLOAD_LOG": str(log_path),
                }
            )
            worker.send(request_envelope("count"))
            worker.recv_type("result")
            exit_code = worker.proc.wait(timeout=10)
            self.assertEqual(exit_code, 0)
            self.assertEqual(log_path.read_text().splitlines(), ["unloaded"])
        finally:
            if log_path.exists():
                log_path.unlink()

    def test_cancel_during_load_and_error_reset_between_keep_alive_requests(self):
        worker = self.spawn({"MEAIS_WORKER_KEEP_ALIVE": "1"})
        slow_id = uuid.uuid4()
        worker.send(request_envelope("load", request_id=slow_id))
        # Allow dispatch to enter model loading before cancelling.
        time.sleep(0.3)
        worker.send(
            make_envelope("cancel", {"reason": "user cancelled"}, request_id=slow_id)
        )
        cancel_error = worker.recv_type("error")
        self.assertEqual(cancel_error["request_id"], str(slow_id))
        self.assertEqual(cancel_error["payload"]["code"], "cancelled")
        self.assertIsNone(worker.proc.poll())

        worker.send(request_envelope("count"))
        result = worker.recv_type("result")
        self.assertEqual(result["payload"]["output"]["count"], 1)

        worker.send(request_envelope("invalid"))
        invalid_error = worker.recv_type("error")
        self.assertEqual(invalid_error["payload"]["code"], "invalid_request")
        self.assertIsNone(worker.proc.poll())

        worker.send(request_envelope("missing"))
        missing_error = worker.recv_type("error")
        self.assertEqual(missing_error["payload"]["code"], "model_missing")
        self.assertIsNone(worker.proc.poll())

        worker.send(request_envelope("count"))
        result = worker.recv_type("result")
        self.assertEqual(result["payload"]["output"]["count"], 2)

        worker.close_stdin()
        self.assertEqual(worker.proc.wait(timeout=10), 0)

    def test_keep_alive_eof_before_timeout_exits_ok(self):
        worker = self.spawn(
            {
                "MEAIS_WORKER_KEEP_ALIVE": "1",
                "MEAIS_WORKER_IDLE_TIMEOUT_SECS": "30",
            }
        )
        worker.send(request_envelope("count"))
        worker.recv_type("result")
        worker.close_stdin()
        self.assertEqual(worker.proc.wait(timeout=10), 0)

    def test_one_shot_mode_exits_after_one_request(self):
        worker = self.spawn()
        worker.send(request_envelope("count"))
        self.assertEqual(worker.proc.wait(timeout=10), 0)
        self.assertTrue(self._has_type(worker, "result"))

        invalid = self.spawn()
        invalid.send(request_envelope("invalid"))
        self.assertEqual(invalid.proc.wait(timeout=10), 2)
        self.assertTrue(self._has_type(invalid, "error"))

        missing = self.spawn()
        missing.send(request_envelope("missing"))
        self.assertEqual(missing.proc.wait(timeout=10), 3)
        self.assertTrue(self._has_type(missing, "error"))

        boom = self.spawn()
        boom.send(request_envelope("boom"))
        self.assertEqual(boom.proc.wait(timeout=10), 10)
        self.assertTrue(self._has_type(boom, "error"))

    @staticmethod
    def _has_type(worker, message_type):
        return bool(worker.recv_type(message_type, timeout=2.0))


class _FakeKernel32:
    def __init__(self, steps, file_type=0x0003):
        self._steps = list(steps)
        self._file_type = file_type
        self.peek_calls = 0
        self._last_error = 0

        def get_file_type(handle):
            return self._file_type

        def peek_named_pipe(handle, buf, size, read_ptr, avail_ptr, total_ptr):
            self.peek_calls += 1
            ok, value = self._steps.pop(0)
            if ok:
                ctypes.cast(
                    avail_ptr, ctypes.POINTER(ctypes.c_ulong)
                ).contents.value = value
            self._last_error = 0 if ok else value
            return ok

        self.GetFileType = get_file_type
        self.PeekNamedPipe = peek_named_pipe


class _FakeStream:
    def __init__(self, lines, fd=11):
        self._lines = lines
        self._fd = fd

    def fileno(self):
        return self._fd

    def __iter__(self):
        return iter(self._lines)


class StdinPipeReaderTests(unittest.TestCase):
    def _run_pipe(self, steps, chunks):
        kernel32 = _FakeKernel32(steps)
        chunks = list(chunks)
        sleeps = []

        def read(fd, n):
            self.assertLessEqual(n, 65536)
            chunk = chunks.pop(0)
            self.assertLessEqual(len(chunk), n)
            return chunk

        def get_last_error():
            return kernel32._last_error

        lines = list(
            _meais_wire._iter_windows_pipe_lines(
                7,
                1234,
                kernel32,
                get_last_error,
                read=read,
                sleep=sleeps.append,
            )
        )
        return lines, sleeps, kernel32

    def test_multi_chunk_utf8_crlf_and_trailing_line(self):
        text = "Привет, мир!\r\nВторая строка\nбез переноса"
        encoded = text.encode("utf-8")
        # Split inside the 2-byte Cyrillic sequences and across CRLF boundaries.
        cut1, cut2 = 5, len(encoded) - 4
        chunks = [encoded[:cut1], encoded[cut1:cut2], encoded[cut2:]]
        steps = [(1, len(c)) for c in chunks] + [(0, 109)]
        lines, _, _ = self._run_pipe(steps, chunks)
        self.assertEqual(lines, ["Привет, мир!\n", "Вторая строка\n", "без переноса"])

    def test_avail_zero_sleeps_until_bytes_arrive(self):
        payload = b"ready\n"
        steps = [(1, 0), (1, 0), (1, len(payload)), (0, 109)]
        lines, sleeps, _ = self._run_pipe(steps, [payload])
        self.assertEqual(lines, ["ready\n"])
        self.assertEqual(sleeps, [0.015, 0.015])

    def test_clean_eof_broken_pipe_without_trailing_line(self):
        steps = [(1, 4), (0, 109)]
        lines, _, _ = self._run_pipe(steps, [b"a\nbb"])
        self.assertEqual(lines, ["a\n", "bb"])

        lines_empty, _, _ = self._run_pipe([(0, 109)], [])
        self.assertEqual(lines_empty, [])

    def test_clean_eof_other_pipe_closed_codes(self):
        for err in (38, 233):
            lines, _, _ = self._run_pipe([(0, err)], [])
            self.assertEqual(lines, [])

    def test_os_read_empty_bytes_flushes_buffer_and_returns(self):
        steps = [(1, 5), (1, 4)]
        lines, _, _ = self._run_pipe(steps, [b"part", b""])
        self.assertEqual(lines, ["part"])

    def test_non_eof_error_raises_oserror(self):
        kernel32 = _FakeKernel32([(0, 5)])
        with self.assertRaises(OSError) as ctx:
            list(
                _meais_wire._iter_windows_pipe_lines(
                    7,
                    1234,
                    kernel32,
                    lambda: kernel32._last_error,
                    read=lambda fd, n: b"",
                    sleep=lambda s: None,
                )
            )
        self.assertIn("PeekNamedPipe failed with Win32 error 5", str(ctx.exception))

    def test_invalid_utf8_raises_unicode_error(self):
        with self.assertRaises(UnicodeError):
            self._run_pipe([(1, 3), (0, 109)], [b"\xff\xfe\n"])

    def test_non_pipe_handle_falls_back_to_stream_iteration(self):
        stream = _FakeStream(["alpha\n", "beta\n"])
        kernel32 = _FakeKernel32([], file_type=0x0001)
        fake_msvcrt = types.SimpleNamespace(get_osfhandle=lambda fd: 4321)
        with mock.patch.object(_meais_wire.sys, "platform", "win32"), mock.patch.dict(
            sys.modules, {"msvcrt": fake_msvcrt}
        ), mock.patch.object(ctypes, "WinDLL", return_value=kernel32, create=True):
            lines = list(_meais_wire._iter_stdin_lines(stream))
        self.assertEqual(lines, ["alpha\n", "beta\n"])
        self.assertEqual(kernel32.peek_calls, 0)

    def test_stream_without_fileno_falls_back_to_iteration(self):
        stream = io.StringIO("plain\n")
        fake_msvcrt = types.SimpleNamespace(get_osfhandle=lambda fd: 4321)
        with mock.patch.object(_meais_wire.sys, "platform", "win32"), mock.patch.dict(
            sys.modules, {"msvcrt": fake_msvcrt}
        ):
            self.assertEqual(list(_meais_wire._iter_stdin_lines(stream)), ["plain\n"])


if __name__ == "__main__":
    unittest.main()
