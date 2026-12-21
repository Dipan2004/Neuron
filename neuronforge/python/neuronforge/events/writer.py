"""Single-owner M0 event writer with bounded metric telemetry and critical durability."""
from __future__ import annotations

import copy
import json
import os
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from neuronforge.contracts import schema_errors
from neuronforge.events.recovery import EventLogCorrupt, repair_event_log


_CRITICAL_TYPES = {"checkpoint.saved", "resume.env_mismatch"}
_STOP = object()


class TelemetryError(RuntimeError):
    """The event writer failed, stalled, or could not complete a critical write."""

    error_code = "E_TELEMETRY_WRITE"


@dataclass
class _Item:
    events: list
    completed: threading.Event | None = None
    dropped: dict | None = None


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class EventWriter:
    """Append schema-valid events using one writer thread.

    ``metrics`` is non-blocking and can drop/coalesce metric reports under queue
    pressure. Critical event batches wait up to ``deadline`` and return only after
    ``fsync``. ``close`` drains accepted entries and emits any pending drop count.
    """

    def __init__(self, path, run_id, attempt, *, capacity=1024, deadline=10.0, flush_interval=0.25):
        if type(attempt) is not int or attempt < 1:
            raise ValueError("attempt must be a positive integer")
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if not isinstance(deadline, (int, float)) or deadline <= 0:
            raise ValueError("deadline must be positive")
        if not isinstance(flush_interval, (int, float)) or flush_interval <= 0:
            raise ValueError("flush_interval must be positive")
        self.path = Path(path)
        self.run_id, self.attempt = run_id, attempt
        self.deadline, self.flush_interval = float(deadline), float(flush_interval)
        try:
            recovered = repair_event_log(self.path, attempt)
        except OSError as exc:
            raise TelemetryError(f"cannot recover event log: {exc}") from exc
        if recovered["status"] == "corrupt":
            raise EventLogCorrupt(f"event log is corrupt ({recovered['error']}); refusing to append")
        if recovered.get("last_run_id") not in (None, run_id):
            raise EventLogCorrupt("event log run_id does not match this writer")
        if attempt < recovered["last_attempt"]:
            raise EventLogCorrupt("writer attempt regresses the event log attempt")
        self._seq = recovered["last_seq"]
        self._attempt_started = self._seq > 0 and recovered["last_attempt"] == attempt
        self._queue = queue.Queue(capacity)
        self._producer_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._dropped = None
        self._failure = None
        self._busy_since = None
        self._closing = False
        self._closed = False
        self._stop_enqueued = False
        try:
            self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o644)
        except OSError as exc:
            raise TelemetryError(f"cannot open event log: {exc}") from exc
        self._thread = threading.Thread(target=self._run, name=f"EventWriter-{run_id}", daemon=True)
        self._thread.start()

    @property
    def last_seq(self):
        return self._seq

    def _check(self):
        if self._failure is not None:
            raise TelemetryError(f"event writer failed: {self._failure}") from self._failure
        if self._busy_since is not None and time.monotonic() - self._busy_since > self.deadline:
            self._fail_stalled("event writer is stalled")
        if self._closing or self._closed:
            raise TelemetryError("event writer is closing or closed")

    def _fail_stalled(self, message):
        if self._failure is None:
            self._failure = TelemetryError(message)
        raise TelemetryError(f"event writer failed: {self._failure}") from self._failure

    def check(self):
        """Let a producer detect a failed or stuck writer at its step boundary."""
        self._check()

    def _validated_event(self, event_type, payload):
        if not isinstance(event_type, str) or not isinstance(payload, dict):
            raise TypeError("event must be (type: str, payload: dict)")
        safe_payload = copy.deepcopy(payload)
        probe = {"v": 1, "run_id": self.run_id, "attempt": self.attempt, "seq": 1,
                 "ts": "2026-01-01T00:00:00Z", "type": event_type, "payload": safe_payload}
        if errors := schema_errors("event", probe):
            raise ValueError(f"event schema: {errors[0][0] or '<root>'}: {errors[0][1]}")
        try:
            json.dumps(probe, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"event is not strict JSON: {exc}") from exc
        return event_type, safe_payload

    @staticmethod
    def _is_critical(event_type, payload):
        return (event_type.startswith("run.") or event_type.startswith("control.") or
                event_type in _CRITICAL_TYPES or
                (event_type == "training.metrics" and "val_loss" in payload))

    def emit(self, event_type, payload):
        """Queue one schema-valid event, synchronously when the contract marks it critical."""
        event = self._validated_event(event_type, payload)
        if self._is_critical(*event):
            self.critical(event)
            return True
        if event_type == "training.metrics":
            return self._enqueue_metric(event[1])
        self._enqueue_async([event])
        return True

    def metrics(self, payload):
        """Queue metrics without blocking; validation metrics carrying ``val_loss`` are critical."""
        return self.emit("training.metrics", payload)

    def _merge_dropped(self, payload):
        if self._dropped is None:
            self._dropped = {"count": 1, "first_step": payload["step"], "last_step": payload["step"], "stream": "metrics"}
        else:
            self._dropped["count"] += 1
            self._dropped["last_step"] = payload["step"]

    def _check_attempt_start(self, events):
        if not self._attempt_started and events[0][0] not in {"run.started", "run.failed"}:
            raise ValueError("the first event of an attempt must be run.started or preflight run.failed")

    def _enqueue_metric(self, payload):
        with self._producer_lock:
            self._check()
            dropped = copy.deepcopy(self._dropped)
            events = ([ ("telemetry.dropped", dropped) ] if dropped else []) + [("training.metrics", payload)]
            self._check_attempt_start(events[-1:])
            try:
                self._queue.put_nowait(_Item(events))
            except queue.Full:
                self._merge_dropped(payload)
                return False
            self._dropped = None
            return True

    def _put_until_deadline(self, item, end):
        while True:
            self._check()
            remaining = end - time.monotonic()
            if remaining <= 0:
                self._fail_stalled("event queue stalled")
            try:
                self._queue.put(item, timeout=min(0.025, remaining))
                return
            except queue.Full:
                pass

    def _enqueue_async(self, events):
        with self._producer_lock:
            self._check()
            self._check_attempt_start(events)
            dropped = copy.deepcopy(self._dropped)
            batch = ([ ("telemetry.dropped", dropped) ] if dropped else []) + events
            try:
                self._queue.put_nowait(_Item(batch))
            except queue.Full:
                raise TelemetryError("non-metric event queue is full") from None
            self._dropped = None
            if events[0][0] in {"run.started", "run.failed"}:
                self._attempt_started = True

    def critical(self, *events):
        """Append a critical event batch and return after its bytes are fsynced."""
        if not events:
            raise ValueError("critical requires at least one event")
        validated = [self._validated_event(event_type, payload) for event_type, payload in events]
        if not all(self._is_critical(event_type, payload) for event_type, payload in validated):
            raise ValueError("critical batch contains an event not marked critical by the M3 contract")
        completed = threading.Event()
        end = time.monotonic() + self.deadline
        with self._producer_lock:
            self._check()
            self._check_attempt_start(validated)
            dropped = copy.deepcopy(self._dropped)
            batch = ([ ("telemetry.dropped", dropped) ] if dropped else []) + validated
            self._put_until_deadline(_Item(batch, completed), end)
            self._dropped = None
            if validated[0][0] in {"run.started", "run.failed"}:
                self._attempt_started = True
        while not completed.wait(min(0.025, max(0, end - time.monotonic()))):
            if self._failure is not None:
                raise TelemetryError(f"event writer failed: {self._failure}") from self._failure
            if self._busy_since is not None and time.monotonic() - self._busy_since > self.deadline:
                self._fail_stalled("event writer is stalled")
            if time.monotonic() >= end:
                self._fail_stalled("event write stalled")

    def _encode(self, event_type, payload):
        self._seq += 1
        event = {"v": 1, "run_id": self.run_id, "attempt": self.attempt, "seq": self._seq,
                 "ts": _timestamp(), "type": event_type, "payload": payload}
        return (json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")

    def _write_all(self, data):
        view = memoryview(data)
        while view:
            written = os.write(self._fd, view)
            if written <= 0:
                raise OSError("event log write returned zero bytes")
            view = view[written:]

    def _run(self):
        try:
            while True:
                try:
                    item = self._queue.get(timeout=self.flush_interval)
                except queue.Empty:
                    continue  # os.write is unbuffered; accepted bytes already reached the OS.
                if item is _STOP:
                    os.fsync(self._fd)
                    return
                self._busy_since = time.monotonic()
                if item.dropped:
                    item.events.insert(0, ("telemetry.dropped", item.dropped))
                for event_type, payload in item.events:
                    if self._failure is not None:
                        raise self._failure
                    self._write_all(self._encode(event_type, payload))
                    if self._failure is not None:
                        raise self._failure
                if item.completed is not None:
                    os.fsync(self._fd)
                    item.completed.set()
                self._busy_since = None
        except BaseException as exc:
            self._failure = exc

    def flush(self):
        """Wait for all prior entries and fsync the log."""
        marker = threading.Event()
        end = time.monotonic() + self.deadline
        with self._producer_lock:
            self._check()
            dropped = copy.deepcopy(self._dropped)
            events = [("telemetry.dropped", dropped)] if dropped else []
            self._put_until_deadline(_Item(events, marker), end)
            self._dropped = None
        while not marker.wait(min(0.025, max(0, end - time.monotonic()))):
            if self._failure is not None:
                raise TelemetryError(f"event writer failed: {self._failure}") from self._failure
            if time.monotonic() >= end:
                self._fail_stalled("event flush stalled")

    def close(self):
        if not self._close_lock.acquire(timeout=self.deadline):
            raise TelemetryError("event writer shutdown stalled")
        try:
            return self._close_owned()
        finally:
            self._close_lock.release()

    def _close_owned(self):
        """Drain accepted events and stop the writer; never joins beyond the deadline."""
        if self._closed:
            return
        end = time.monotonic() + self.deadline
        with self._producer_lock:
            if self._closed:
                return
            if self._failure is not None:
                self._closed = True
                os.close(self._fd)
                raise TelemetryError(f"event writer failed: {self._failure}") from self._failure
            dropped = copy.deepcopy(self._dropped)
            if dropped:
                self._put_until_deadline(_Item([("telemetry.dropped", dropped)]), end)
                self._dropped = None
            self._closing = True
            # The queue is FIFO, so this is a drain barrier. A later close may
            # finish waiting for an already-enqueued sentinel, but never add one.
            if not self._stop_enqueued:
                while True:
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        self._fail_stalled("event writer shutdown stalled")
                    try:
                        self._queue.put(_STOP, timeout=min(0.025, remaining))
                        self._stop_enqueued = True
                        break
                    except queue.Full:
                        if self._failure is not None:
                            raise TelemetryError(f"event writer failed: {self._failure}") from self._failure
        remaining = max(0, end - time.monotonic())
        self._thread.join(remaining)
        if self._thread.is_alive():
            self._fail_stalled("event writer shutdown stalled")
        self._closed = True
        try:
            os.close(self._fd)
        except OSError:
            pass
        if self._failure is not None:
            raise TelemetryError(f"event writer failed: {self._failure}") from self._failure

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
