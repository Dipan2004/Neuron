"""M3-3 event-writer serialization, ordering, pressure, durability and failure tests."""
import json
import random
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from neuronforge.contracts import loads_strict, schema_errors
from neuronforge.events import EventLogCorrupt, EventWriter, TelemetryError

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "event-stream"
RUN_ID = "run_001"
SPEC_FP = "sha256:" + "9" * 64


def started(resumed=None):
    return {"spec_fingerprint": SPEC_FP, "resumed_from_step": resumed}


def completed(step=1):
    return {"step": step, "exit_code": 0, "final_checkpoint": None}


def metric(step, *, val_loss_missing=True):
    payload = {"step": step, "train_loss": 1.25, "lr": 0.001}
    if not val_loss_missing:
        payload["val_loss"] = 1.1
    return payload


def stats(step):
    return {"step": step, "layers": []}


def read_events(path):
    lines = path.read_bytes().splitlines()
    events = [loads_strict(line) for line in lines]
    assert all(schema_errors("event", event) == [] for event in events)
    return events


def test_jsonl_schema_sequence_timestamps_and_critical_metric_durability(tmp_path, monkeypatch):
    import neuronforge.events.writer as module

    path = tmp_path / "events.jsonl"
    fsyncs = []
    original_fsync = module.os.fsync
    monkeypatch.setattr(module.os, "fsync", lambda fd: (fsyncs.append(fd), original_fsync(fd))[1])
    writer = EventWriter(path, RUN_ID, 1)
    writer.critical(("run.started", started()))
    assert writer.metrics(metric(1)) is True
    writer.metrics(metric(2, val_loss_missing=False))
    assert fsyncs  # critical run.started and validation metric were fsynced before return
    writer.critical(("run.completed", completed(2)))
    writer.close()

    events = read_events(path)
    assert [event["seq"] for event in events] == [1, 2, 3, 4]
    assert [event["type"] for event in events] == ["run.started", "training.metrics", "training.metrics", "run.completed"]
    assert [event["attempt"] for event in events] == [1] * 4
    assert [event["run_id"] for event in events] == [RUN_ID] * 4
    for event in events:
        assert event["ts"].endswith("Z")
        datetime.fromisoformat(event["ts"].replace("Z", "+00:00"))


def test_writer_rejects_schema_errors_and_nonfinite_json_without_consuming_seq(tmp_path):
    path = tmp_path / "events.jsonl"
    writer = EventWriter(path, RUN_ID, 1)
    writer.critical(("run.started", started()))
    with pytest.raises(ValueError, match="event schema"):
        writer.metrics({"step": 2, "train_loss": 1.0})
    with pytest.raises(ValueError):
        writer.metrics({"step": 2, "train_loss": float("nan"), "lr": 0.1})
    writer.critical(("run.completed", completed()))
    writer.close()
    assert [e["seq"] for e in read_events(path)] == [1, 2]


def test_first_event_of_a_new_attempt_must_be_run_started_or_preflight_failure(tmp_path):
    writer = EventWriter(tmp_path / "events.jsonl", RUN_ID, 1)
    with pytest.raises(ValueError, match="first event"):
        writer.metrics(metric(1))
    writer.critical(("run.failed", {"step": 0, "exit_code": 2, "error_code": "E_CONFIG_INVALID",
                                    "message": "bad config", "cmd_id": None}))
    writer.close()
    assert [event["type"] for event in read_events(tmp_path / "events.jsonl")] == ["run.failed"]


def test_concurrent_producers_have_one_contiguous_sequence_owner(tmp_path):
    path = tmp_path / "events.jsonl"
    writer = EventWriter(path, RUN_ID, 1, capacity=256)
    writer.critical(("run.started", started()))
    errors = []

    def produce(offset):
        try:
            for index in range(25):
                writer.emit("training.stats", stats(offset + index))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=produce, args=(worker * 100,)) for worker in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)
    assert not errors and all(not thread.is_alive() for thread in threads)
    writer.close()
    events = read_events(path)
    assert len(events) == 201
    assert [event["seq"] for event in events] == list(range(1, 202))


def test_metric_queue_saturation_drops_and_reports_exact_count(tmp_path):
    path = tmp_path / "events.jsonl"
    writer = EventWriter(path, RUN_ID, 1, capacity=1, deadline=1)
    writer.critical(("run.started", started()))
    entered, release = threading.Event(), threading.Event()
    original = writer._write_all

    def blocked(data):
        entered.set()
        assert release.wait(2)
        original(data)

    writer._write_all = blocked
    writer.emit("training.stats", stats(0))
    assert entered.wait(1)
    assert writer.metrics(metric(1)) is True
    assert writer.metrics(metric(2)) is False
    assert writer.metrics(metric(3)) is False
    release.set()
    deadline = time.monotonic() + 1
    while writer._queue.qsize() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert writer.metrics(metric(4)) is True
    writer.close()
    events = read_events(path)
    dropped = [event for event in events if event["type"] == "telemetry.dropped"]
    assert len(dropped) == 1
    assert dropped[0]["payload"] == {"count": 2, "first_step": 2, "last_step": 3, "stream": "metrics"}


def test_critical_event_waits_for_queue_and_is_fsynced(tmp_path, monkeypatch):
    import neuronforge.events.writer as module

    path = tmp_path / "events.jsonl"
    fsync_calls = []
    real_fsync = module.os.fsync
    monkeypatch.setattr(module.os, "fsync", lambda fd: (fsync_calls.append(fd), real_fsync(fd))[1])
    writer = EventWriter(path, RUN_ID, 1, capacity=1, deadline=1)
    writer.critical(("run.started", started()))
    entered, release = threading.Event(), threading.Event()
    original = writer._write_all

    def blocked(data):
        entered.set()
        assert release.wait(2)
        original(data)

    writer._write_all = blocked
    writer.emit("training.stats", stats(1))
    assert entered.wait(1)
    writer.emit("training.stats", stats(2))  # fills bounded queue
    outcome = []
    critical_thread = threading.Thread(target=lambda: outcome.append(writer.critical(("run.completed", completed(3)))))
    critical_thread.start()
    time.sleep(0.03)
    assert critical_thread.is_alive()
    release.set()
    critical_thread.join(timeout=1)
    assert not critical_thread.is_alive() and outcome == [None]
    assert fsync_calls
    writer.close()
    assert [event["type"] for event in read_events(path)] == ["run.started", "training.stats", "training.stats", "run.completed"]


def test_validation_metrics_are_critical_and_survive_a_full_queue(tmp_path):
    path = tmp_path / "events.jsonl"
    writer = EventWriter(path, RUN_ID, 1, capacity=1, deadline=1)
    writer.critical(("run.started", started()))
    entered, release = threading.Event(), threading.Event()
    original = writer._write_all

    def blocked(data):
        entered.set()
        assert release.wait(2)
        original(data)

    writer._write_all = blocked
    writer.emit("training.stats", stats(1))
    assert entered.wait(1)
    writer.emit("training.stats", stats(2))
    result = []
    producer = threading.Thread(target=lambda: result.append(writer.metrics(metric(3, val_loss_missing=False))))
    producer.start()
    time.sleep(0.03)
    assert producer.is_alive()
    release.set()
    producer.join(timeout=1)
    assert not producer.is_alive() and result == [True]
    writer.close()
    events = read_events(path)
    assert [event["type"] for event in events] == ["run.started", "training.stats", "training.stats", "training.metrics"]
    assert events[-1]["payload"]["val_loss"] == 1.1


def test_short_os_writes_are_retried_until_whole_jsonl_line_is_written(tmp_path, monkeypatch):
    import neuronforge.events.writer as module

    path = tmp_path / "events.jsonl"
    writer = EventWriter(path, RUN_ID, 1)
    real_write = module.os.write
    calls = []

    def short_write(fd, data):
        calls.append(len(data))
        return real_write(fd, data[:7])

    monkeypatch.setattr(module.os, "write", short_write)
    writer.critical(("run.started", started()))
    writer.close()
    assert len(calls) > 2
    assert len(read_events(path)) == 1


def test_write_failure_propagates_and_writer_never_retries(tmp_path, monkeypatch):
    import neuronforge.events.writer as module

    writer = EventWriter(tmp_path / "events.jsonl", RUN_ID, 1, deadline=0.3)
    writer.critical(("run.started", started()))
    calls = []

    def fail_write(fd, data):
        calls.append(bytes(data))
        raise OSError("simulated disk full")

    monkeypatch.setattr(module.os, "write", fail_write)
    with pytest.raises(TelemetryError, match="simulated disk full"):
        writer.critical(("run.started", started()))
    with pytest.raises(TelemetryError):
        writer.metrics(metric(1))
    with pytest.raises(TelemetryError):
        writer.close()
    assert len(calls) == 1


def test_half_line_write_failure_is_recovered_as_a_torn_tail(tmp_path, monkeypatch):
    import neuronforge.events.writer as module
    from neuronforge.events.recovery import repair_event_log

    path = tmp_path / "events.jsonl"
    writer = EventWriter(path, RUN_ID, 1, deadline=0.3)
    original_write = module.os.write
    prefix = []

    def partial_then_fail(fd, data):
        prefix.append(bytes(data[:23]))
        original_write(fd, data[:23])
        raise OSError("simulated disk full after partial line")

    monkeypatch.setattr(module.os, "write", partial_then_fail)
    with pytest.raises(TelemetryError):
        writer.critical(("run.started", started()))
    with pytest.raises(TelemetryError):
        writer.close()
    monkeypatch.undo()
    repaired = repair_event_log(path, 2)
    assert repaired["status"] == "repaired"
    assert path.read_bytes() == b""
    assert (tmp_path / "events.torn-2.bin").read_bytes() == prefix[0]


def test_shutdown_drains_pending_metrics_and_drop_summary(tmp_path):
    path = tmp_path / "events.jsonl"
    writer = EventWriter(path, RUN_ID, 1, capacity=128)
    writer.critical(("run.started", started()))
    accepted = sum(writer.metrics(metric(step)) for step in range(50))
    writer.close()
    events = read_events(path)
    kept = sum(event["type"] == "training.metrics" for event in events)
    dropped = sum(event["payload"]["count"] for event in events if event["type"] == "telemetry.dropped")
    assert kept + dropped == 50
    assert kept == accepted


def test_reopening_appends_with_next_sequence_and_new_attempt(tmp_path):
    path = tmp_path / "events.jsonl"
    first = EventWriter(path, RUN_ID, 1)
    first.critical(("run.started", started()))
    first.close()
    second = EventWriter(path, RUN_ID, 2)
    second.critical(("run.started", started(1)))
    second.close()
    events = read_events(path)
    assert [(event["seq"], event["attempt"]) for event in events] == [(1, 1), (2, 2)]


def test_reopening_refuses_a_different_run_id_or_regressing_attempt(tmp_path):
    path = tmp_path / "events.jsonl"
    first = EventWriter(path, RUN_ID, 1)
    first.critical(("run.started", started()))
    first.close()
    second = EventWriter(path, RUN_ID, 2)
    second.critical(("run.started", started(1)))
    second.close()
    with pytest.raises(EventLogCorrupt, match="run_id"):
        EventWriter(path, "run_002", 3)
    with pytest.raises(EventLogCorrupt, match="regresses"):
        EventWriter(path, RUN_ID, 1)


def test_torn_final_line_is_preserved_truncated_then_appended(tmp_path):
    path = tmp_path / "events.jsonl"
    original = (FIXTURES / "torn_partial_json.jsonl").read_bytes()
    path.write_bytes(original)
    writer = EventWriter(path, RUN_ID, 2)
    writer.critical(("run.started", started(100)))
    writer.close()
    assert path.read_bytes().startswith(original[:original.rfind(b"\n") + 1])
    events = read_events(path)
    assert events[-1]["seq"] == 11
    assert (tmp_path / "events.torn-2.bin").read_bytes() == original[original.rfind(b"\n") + 1:]


def test_corrupt_terminated_log_is_unchanged_and_refused(tmp_path):
    path = tmp_path / "events.jsonl"
    original = (FIXTURES / "midfile_corruption.jsonl").read_bytes()
    path.write_bytes(original)
    with pytest.raises(EventLogCorrupt):
        EventWriter(path, RUN_ID, 2)
    assert path.read_bytes() == original
    assert not (tmp_path / "events.torn-2.bin").exists()


def test_event_writer_does_not_mutate_global_rng_states(tmp_path):
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state().clone()
    writer = EventWriter(tmp_path / "events.jsonl", RUN_ID, 1)
    writer.critical(("run.started", started()))
    writer.metrics(metric(1))
    writer.close()
    assert random.getstate() == python_state
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_state[0]
    np.testing.assert_array_equal(numpy_after[1], numpy_state[1])
    assert numpy_after[2:] == numpy_state[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_state)
