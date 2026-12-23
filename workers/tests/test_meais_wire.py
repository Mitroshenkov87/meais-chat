import datetime
import json
import os
import queue
import subprocess
import sys
import threading
import time
import unittest
import uuid
from pathlib import Path

WORKERS_DIR = Path(__file__).resolve().parents[1]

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


if __name__ == "__main__":
    unittest.main()
