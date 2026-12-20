"""Executable model of ADR-0004 ownership and failure. Not product code: M3 builds and measures the real writer."""
import json
import os
import queue
import threading
import time
from datetime import datetime, timezone

EXIT_TELEMETRY = 20


class TelemetryError(Exception):
    pass


class EventWriter:
    """One thread owns seq and the file. After any failed write it never writes again, because the tail may be torn."""

    def __init__(self, write, fsync, run_id, attempt, last_seq=0, deadline=10.0, capacity=1024):
        self._write, self._fsync, self._run, self._attempt, self._seq = write, fsync, run_id, attempt, last_seq
        self._deadline, self._queue = deadline, queue.Queue(capacity)
        self._error = self._busy_since = self._dropped = None
        threading.Thread(target=self._loop, daemon=True).start()

    def check(self):
        """Training calls this every step: raises if the writer failed or one write is stuck past the deadline."""
        busy = self._busy_since
        if self._error is not None:
            raise TelemetryError(str(self._error))
        if busy is not None and time.monotonic() - busy > self._deadline:
            raise TelemetryError("event write stalled")

    def metrics(self, payload):
        """Never blocks. When the queue is full the sample is dropped and counted."""
        self.check()
        try:
            self._queue.put_nowait(([("training.metrics", payload)], None, self._dropped))
            self._dropped = None
        except queue.Full:
            count, first = (self._dropped["count"], self._dropped["first_step"]) if self._dropped else (0, payload["step"])
            self._dropped = {"count": count + 1, "first_step": first, "last_step": payload["step"], "stream": "metrics"}

    def critical(self, *events):
        """Returns once the events are fsynced, or raises within the deadline."""
        end, written = time.monotonic() + self._deadline, threading.Event()
        dropped, self._dropped = self._dropped, None
        item = (list(events), written, dropped)
        while True:
            self.check()
            try:
                self._queue.put(item, timeout=0.02)
                break
            except queue.Full:
                if time.monotonic() > end:
                    raise TelemetryError("event queue stalled") from None
        while not written.wait(0.02):
            self.check()
            if time.monotonic() > end:
                raise TelemetryError("event write stalled")

    def _loop(self):
        try:
            while True:
                events, written, dropped = self._queue.get()
                self._busy_since = time.monotonic()
                if dropped:
                    events = [("telemetry.dropped", dropped), *events]
                data = b"".join(self._encode(*e) for e in events)
                while data:  # short writes are legal
                    data = data[self._write(data):]
                if written:
                    self._fsync()
                    written.set()
                self._busy_since = None
        except BaseException as e:  # any failure here must reach the training thread
            self._error = e

    def _encode(self, typ, payload):
        self._seq += 1
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        e = {"v": 1, "run_id": self._run, "attempt": self._attempt, "seq": self._seq, "ts": ts, "type": typ, "payload": payload}
        return json.dumps(e, allow_nan=False, separators=(",", ":")).encode() + b"\n"


def exit_failed(error, report, deadline=10.0):
    """Best-effort report, then exit 20. The timer covers a report that blocks on the same dead disk."""
    timer = threading.Timer(deadline, os._exit, (EXIT_TELEMETRY,))
    timer.daemon = True
    timer.start()
    try:
        report(str(error))
    finally:
        os._exit(EXIT_TELEMETRY)
