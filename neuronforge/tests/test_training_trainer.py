"""Focused M3-8 Trainer lifecycle and control integration tests."""
from __future__ import annotations

import json
import os
import random
import signal as os_signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch

from neuronforge.checkpoint import list as list_checkpoints, load_model, verify
from neuronforge.events import EventWriter, TelemetryError
from neuronforge.runs import RunLock, create_run
from neuronforge.training import InProcessControl, RunError, RunResult, TrainConfig, Trainer
from neuronforge.training import trainer as trainer_module
from neuronforge.training.runtime import RuntimeConfigError
from tests.test_training_runs import BASE_SPEC, make_dataset
from neuronforge.spec import compile_spec


SPEC_CONFIG = deepcopy(BASE_SPEC["config"])
SPEC_CONFIG["vocab_size"] = 257
TRAIN_SPEC = compile_spec(SPEC_CONFIG)


def make_run(tmp_path, *, steps=2, checkpoint_steps=1, checkpoint_minutes=0,
             eval_steps=1, grad_accum=2):
    project = tmp_path / "project"
    dataset = make_dataset(project, count=40)
    config = TrainConfig(
        dataset={"path": "datasets/tiny", "fingerprint": dataset.fingerprint}, seed=17,
        batch={"micro_batch_size": 1, "grad_accum_steps": grad_accum},
        length={"max_steps": steps},
        eval={"every_steps": eval_steps, "batches": 2},
        logging={"every_steps": 1},
        checkpoint={"every_steps": checkpoint_steps, "every_minutes": checkpoint_minutes, "keep_last": None},
        runtime={"device": "cpu", "dtype": "fp32", "num_threads": 1, "deterministic": True},
    )
    return create_run(project / "runs", spec=TRAIN_SPEC, dataset=dataset, config=config)


def read_events(run):
    path = run.path / "events.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def test_fresh_run_trains_validates_saves_once_per_due_step_and_returns_result(tmp_path):
    run = make_run(tmp_path, steps=2, checkpoint_steps=1, eval_steps=1, grad_accum=2)
    result = Trainer(run).fit()

    assert isinstance(result, RunResult)
    assert result.run_dir == run.path and result.run_id == run.run_id
    assert result.attempt == 1 and result.state == "COMPLETED" and result.step == 2
    assert result.final_checkpoint == run.path / "checkpoints" / "step_000002"
    assert result.last_metrics["tokens_seen"] == 2 * 2 * run.spec["dims"]["seq_len"]
    assert result.last_metrics["val_loss"] is not None
    assert [p.name for p in list_checkpoints(run)] == ["step_000001", "step_000002"]
    for path in list_checkpoints(run):
        verify(path, run=run)
    restored_model = load_model(result.final_checkpoint, runtime=trainer_module.Runtime(run.config))
    initial_model = trainer_module.build(run.spec)
    assert any(not torch.equal(left, right) for left, right in
               zip(restored_model.parameters(), initial_model.parameters()))

    events = read_events(run)
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
    assert events[0]["type"] == "run.started"
    assert [event["type"] for event in events].count("run.completed") == 1
    assert events[-1]["type"] == "run.completed"
    saved = [e for e in events if e["type"] == "checkpoint.saved"]
    assert len(saved) == 2
    assert [e["payload"]["step"] for e in saved] == [1, 2]
    assert saved[-1]["payload"]["reason"] == "final"
    metrics = [e["payload"] for e in events if e["type"] == "training.metrics"]
    assert [m["step"] for m in metrics] == [1, 2]
    assert all(m["val_loss"] is not None for m in metrics)
    assert metrics[-1]["tokens_seen"] == result.last_metrics["tokens_seen"]


def test_final_checkpoint_coalesces_periodic_trigger_at_same_step(tmp_path):
    run = make_run(tmp_path, steps=1, checkpoint_steps=1, eval_steps=0, grad_accum=1)
    result = Trainer(run).fit()
    events = read_events(run)
    checkpoints = [event for event in events if event["type"] == "checkpoint.saved"]
    assert result.step == 1
    assert len(checkpoints) == 1
    assert checkpoints[0]["payload"]["reason"] == "final"
    assert len(list_checkpoints(run)) == 1


def test_time_checkpoint_uses_injected_monotonic_clock(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=2, checkpoint_steps=0, checkpoint_minutes=0.5,
                   eval_steps=0, grad_accum=1)
    ticks = iter(range(0, 100_000, 60))
    monkeypatch.setattr(trainer_module, "_MONOTONIC", lambda: next(ticks))
    Trainer(run).fit()
    saved = [event["payload"] for event in read_events(run) if event["type"] == "checkpoint.saved"]
    assert [event["step"] for event in saved] == [1, 2]
    assert [event["reason"] for event in saved] == ["time", "final"]


def test_single_use_rejects_second_call_before_lock_or_writer(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    trainer = Trainer(run)
    trainer.fit()

    def forbidden(*args, **kwargs):
        raise AssertionError("writer must not be opened for second call")

    monkeypatch.setattr(trainer_module, "EventWriter", forbidden)
    with pytest.raises(RunError) as caught:
        trainer.fit()
    assert caught.value.error_code == "E_TRAINER_USED"


def test_process_guard_contention_fails_without_events_or_run_lock(tmp_path):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    trainer = Trainer(run)
    assert trainer_module._PROCESS_GUARD.acquire(blocking=False)
    try:
        with pytest.raises(RunError) as caught:
            trainer.fit()
        assert caught.value.error_code == "E_TRAINER_BUSY"
        assert not (run.path / "events.jsonl").exists()
        assert not (run.path / "run.lock").exists()
    finally:
        trainer_module._PROCESS_GUARD.release()


def test_run_lock_contention_does_not_open_event_writer(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    held = RunLock(run.path)
    held.acquire()
    monkeypatch.setattr(trainer_module, "EventWriter", lambda *a, **k: pytest.fail("writer opened"))
    try:
        with pytest.raises(Exception) as caught:
            Trainer(run).fit()
        assert getattr(caught.value, "error_code", None) == "E_RUN_LOCKED"
        assert not (run.path / "events.jsonl").exists()
    finally:
        held.release()


def test_runtime_and_all_caller_rng_states_restore_after_success(tmp_path):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    random.seed(110)
    np.random.seed(220)
    torch.default_generator.manual_seed(330)
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.default_generator.get_state().clone()
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()

    Trainer(run).fit()

    assert random.getstate() == py_state
    got_np = np.random.get_state()
    assert got_np[0] == np_state[0] and np.array_equal(got_np[1], np_state[1])
    assert got_np[2:] == np_state[2:]
    assert torch.equal(torch.default_generator.get_state(), torch_state)
    assert torch.get_num_threads() == old_threads
    assert torch.are_deterministic_algorithms_enabled() == old_deterministic


def test_preflight_failure_is_first_event_and_fresh_retry_state_is_preserved(tmp_path):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    invalid = type(run)(run.path, run.metadata, {**run.spec, "fingerprint": "sha256:" + "0" * 64},
                        run.config, run.dataset)
    with pytest.raises(Exception) as caught:
        Trainer(invalid).fit()
    assert getattr(caught.value, "run_id", None) == run.run_id
    events = read_events(run)
    assert [event["type"] for event in events] == ["run.failed"]
    assert events[0]["attempt"] == 1
    assert events[0]["payload"]["error_code"] == "E_SPEC_INVALID"
    # Preflight failure adds no run.started; a new single-use Trainer can retry the
    # corrected immutable RunDirectory on the next attempt.
    retried = Trainer(run).fit()
    assert retried.attempt == 2 and retried.state == "COMPLETED"
    assert [event["type"] for event in read_events(run) if event["attempt"] == 2][0] == "run.started"


@pytest.mark.parametrize("problem,expected_code", [
    ("missing", "E_DATASET_MISSING"),
    ("fingerprint", "E_DATASET_MISMATCH"),
])
def test_dataset_preflight_failures_emit_specific_run_failed(tmp_path, problem, expected_code):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)

    class DatasetView:
        def __init__(self, path, fingerprint):
            self.path = path
            self.fingerprint = fingerprint

    path = (run.dataset.path / "missing") if problem == "missing" else run.dataset.path
    fingerprint = "sha256:" + "f" * 64 if problem == "fingerprint" else run.dataset.fingerprint
    invalid = type(run)(run.path, run.metadata, run.spec, run.config, DatasetView(path, fingerprint))

    with pytest.raises(RunError) as caught:
        Trainer(invalid).fit()
    assert caught.value.error_code == expected_code
    events = read_events(run)
    assert len(events) == 1 and events[0]["type"] == "run.failed"
    assert events[0]["payload"]["error_code"] == expected_code
    assert events[0]["payload"]["exit_code"] == 2


def test_missing_dataset_from_path_constructor_is_deferred_to_preflight_attempt(tmp_path):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    trainer = Trainer(run.path, dataset_dir=tmp_path / "missing-dataset")

    with pytest.raises(RunError) as caught:
        trainer.fit()
    assert caught.value.error_code == "E_DATASET_MISSING"
    assert caught.value.run_id == run.run_id
    events = read_events(run)
    assert len(events) == 1
    assert events[0]["type"] == "run.failed"
    assert events[0]["payload"]["error_code"] == "E_DATASET_MISSING"


@pytest.mark.parametrize("message,expected_code", [
    ("invalid TrainConfig snapshot", "E_CONFIG_INVALID"),
    ("E_DATASET_TOO_SMALL: no full optimizer batch", "E_DATASET_TOO_SMALL"),
])
def test_train_config_preflight_errors_keep_specific_code_and_exit(tmp_path, monkeypatch,
                                                                  message, expected_code):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)

    def invalid_config(*_args, **_kwargs):
        raise trainer_module.TrainConfigError(message)

    monkeypatch.setattr(type(run.config), "validate_for", invalid_config)
    with pytest.raises(trainer_module.TrainConfigError):
        Trainer(run).fit()
    failed = [event for event in read_events(run) if event["type"] == "run.failed"]
    assert len(failed) == 1
    assert failed[0]["payload"]["error_code"] == expected_code
    assert failed[0]["payload"]["exit_code"] == 2


def test_checkpoint_event_is_emitted_once_after_publication(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    calls = []
    original = EventWriter.critical

    def record(self, *events):
        calls.extend(events)
        return original(self, *events)

    monkeypatch.setattr(EventWriter, "critical", record)
    result = Trainer(run).fit()
    saved = [e for e in calls if e[0] == "checkpoint.saved"]
    assert len(saved) == 1
    assert result.final_checkpoint is not None
    assert verify(result.final_checkpoint, run=run).manifest["step"] == 1


def test_event_writer_is_closed_and_run_lock_released_on_success(tmp_path):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    Trainer(run).fit()
    second = RunLock(run.path)
    second.acquire()
    second.release()
    # Event log can be reopened by a later attempt; lifecycle rejects freshness without
    # changing the log or retaining the lock.
    before = (run.path / "events.jsonl").read_bytes()
    with pytest.raises(RunError):
        Trainer(run).fit()
    assert (run.path / "events.jsonl").read_bytes() == before


def test_retention_failure_after_publication_keeps_checkpoint_event_and_fails_run(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    save_module = import_module("neuronforge.checkpoint.save")

    def fail_retention(*args, **kwargs):
        raise OSError("injected retention error")

    monkeypatch.setattr(save_module, "_retention", fail_retention)
    with pytest.raises(Exception) as caught:
        Trainer(run).fit()
    assert getattr(caught.value, "error_code", None) == "E_CHECKPOINT_WRITE"
    assert (run.path / "checkpoints" / "step_000001" / "manifest.json").is_file()
    events = read_events(run)
    assert [event["type"] for event in events].count("checkpoint.saved") == 1
    assert events[-1]["type"] == "run.failed"
    assert not any(event["type"] == "run.completed" for event in events)


def test_publication_failure_emits_no_successful_checkpoint_event(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    save_module = import_module("neuronforge.checkpoint.save")

    def fail_before_publication(*args, **kwargs):
        raise OSError("injected tensor serialization failure")

    monkeypatch.setattr(save_module, "_model_tensors", fail_before_publication)
    with pytest.raises(Exception):
        Trainer(run).fit()
    events = read_events(run)
    assert not any(event["type"] == "checkpoint.saved" for event in events)
    assert events[-1]["type"] == "run.failed"
    assert not (run.path / "checkpoints" / "step_000001" / "manifest.json").exists()


def test_event_failure_after_publication_keeps_checkpoint_and_does_not_complete(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    original = EventWriter.critical

    def fail_saved_event(self, *events):
        if events[0][0] == "checkpoint.saved":
            raise TelemetryError("injected checkpoint event failure")
        return original(self, *events)

    monkeypatch.setattr(EventWriter, "critical", fail_saved_event)
    with pytest.raises(TelemetryError):
        Trainer(run).fit()
    assert (run.path / "checkpoints" / "step_000001" / "manifest.json").is_file()
    events = read_events(run)
    assert not any(event["type"] == "checkpoint.saved" for event in events)
    assert events[-1]["type"] == "run.failed"
    assert events[-1]["payload"]["error_code"] == "E_TELEMETRY_WRITE"
    assert not any(event["type"] == "run.completed" for event in events)


def test_resume_reconciles_published_checkpoint_once_and_continues(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=3, checkpoint_steps=1, eval_steps=0, grad_accum=1)
    original_critical = EventWriter.critical
    failed_saved = False

    def fail_first_saved(self, *events):
        nonlocal failed_saved
        if events[0][0] == "checkpoint.saved" and not failed_saved:
            failed_saved = True
            raise TelemetryError("simulated crash after checkpoint publication")
        return original_critical(self, *events)

    monkeypatch.setattr(EventWriter, "critical", fail_first_saved)
    with pytest.raises(TelemetryError):
        Trainer(run).fit()
    checkpoint_one = run.path / "checkpoints" / "step_000001"
    assert verify(checkpoint_one, run=run).manifest["step"] == 1
    assert not any(event["type"] == "checkpoint.saved" for event in read_events(run))

    monkeypatch.setattr(EventWriter, "critical", original_critical)
    result = Trainer(run).resume()
    assert result.state == "COMPLETED" and result.step == 3
    events = read_events(run)
    resume_start = next(event for event in events if event["type"] == "run.started" and event["attempt"] == 2)
    assert resume_start["payload"]["resumed_from_step"] == 1
    recovered = [event for event in events if event["type"] == "checkpoint.saved" and
                 event["payload"].get("step") == 1]
    assert len(recovered) == 1 and recovered[0]["payload"]["reconciled"] is True
    assert recovered[0]["attempt"] == 2 and recovered[0]["seq"] > resume_start["seq"]
    assert [event["payload"]["step"] for event in events
            if event["type"] == "checkpoint.saved"] == [1, 2, 3]


def test_resume_after_final_checkpoint_before_completion_returns_completed(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    original_critical = EventWriter.critical
    failed = False

    def fail_terminal_once(self, *events):
        nonlocal failed
        if events[0][0] == "run.completed" and not failed:
            failed = True
            raise TelemetryError("simulated terminal write failure after final checkpoint")
        return original_critical(self, *events)

    monkeypatch.setattr(EventWriter, "critical", fail_terminal_once)
    with pytest.raises(TelemetryError):
        Trainer(run).fit()
    final_path = run.path / "checkpoints" / "step_000001"
    assert verify(final_path, run=run).manifest["step"] == 1
    monkeypatch.setattr(EventWriter, "critical", original_critical)

    result = Trainer(run).resume()

    assert result.state == "COMPLETED" and result.step == 1
    assert result.final_checkpoint == final_path
    events = read_events(run)
    assert events[-1]["type"] == "run.completed"
    assert len(list_checkpoints(run)) == 1


def test_reconciliation_is_idempotent_across_a_second_failed_attempt(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=3, checkpoint_steps=1, eval_steps=0, grad_accum=1)
    original_critical = EventWriter.critical
    raised = False

    def fail_saved_once(self, *events):
        nonlocal raised
        if events[0][0] == "checkpoint.saved" and not raised:
            raised = True
            raise TelemetryError("injected lost checkpoint event")
        return original_critical(self, *events)

    monkeypatch.setattr(EventWriter, "critical", fail_saved_once)
    with pytest.raises(TelemetryError):
        Trainer(run).fit()
    monkeypatch.setattr(EventWriter, "critical", original_critical)

    original_step = trainer_module.train_step

    def fail_after_reconciliation(*args, **kwargs):
        raise RuntimeError("injected failure after recovery events")

    monkeypatch.setattr(trainer_module, "train_step", fail_after_reconciliation)
    with pytest.raises(RuntimeError):
        Trainer(run).resume()
    monkeypatch.setattr(trainer_module, "train_step", original_step)
    second = Trainer(run).resume()
    assert second.state == "COMPLETED"
    reconciled = [event for event in read_events(run) if event["type"] == "checkpoint.saved" and
                  event["payload"].get("step") == 1]
    assert len(reconciled) == 1


def test_resume_rejects_corrupt_latest_without_falling_back(tmp_path):
    run = make_run(tmp_path, steps=3, checkpoint_steps=1, eval_steps=0, grad_accum=1)
    original_step = trainer_module.train_step
    calls = 0

    def fail_after_step_one(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("stop with two checkpoints available")
        return original_step(*args, **kwargs)

    trainer_module.train_step = fail_after_step_one
    try:
        with pytest.raises(RuntimeError):
            Trainer(run).fit()
    finally:
        trainer_module.train_step = original_step
    latest = run.path / "checkpoints" / "step_000002"
    assert latest.is_dir()
    (latest / "model.safetensors").write_bytes(b"corrupt")
    before = (run.path / "events.jsonl").read_bytes()
    with pytest.raises(Exception) as caught:
        Trainer(run).resume()
    assert getattr(caught.value, "error_code", None) == "E_CHECKPOINT_CORRUPT"
    assert str(latest) in str(caught.value)
    events = read_events(run)
    assert events[-1]["type"] == "run.failed"
    assert events[-1]["payload"]["error_code"] == "E_CHECKPOINT_CORRUPT"
    assert not any(event["type"] == "run.started" and event["attempt"] == 2 for event in events)
    assert before != (run.path / "events.jsonl").read_bytes()


def test_resume_without_candidate_is_caller_error_without_attempt_or_event(tmp_path):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    before = (run.path / "events.jsonl").read_bytes() if (run.path / "events.jsonl").exists() else None
    with pytest.raises(RunError) as caught:
        Trainer(run).resume()
    assert caught.value.error_code == "E_CHECKPOINT_NOT_FOUND"
    after = (run.path / "events.jsonl").read_bytes() if (run.path / "events.jsonl").exists() else None
    assert before == after is None


def test_resume_reports_environment_mismatch_after_run_started(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=2, checkpoint_steps=1, eval_steps=0, grad_accum=1)
    original_step = trainer_module.train_step
    calls = 0

    def fail_second_step(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("leave checkpoint for resume")
        return original_step(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "train_step", fail_second_step)
    with pytest.raises(RuntimeError):
        Trainer(run).fit()
    monkeypatch.setattr(trainer_module, "train_step", original_step)
    current_environment = trainer_module._runtime_environment
    monkeypatch.setattr(trainer_module, "_runtime_environment", lambda runtime: {
        **current_environment(runtime), "torch": "different-version",
    })
    Trainer(run).resume()
    events = read_events(run)
    start = next(event for event in events if event["type"] == "run.started" and event["attempt"] == 2)
    mismatch = next(event for event in events if event["type"] == "resume.env_mismatch")
    assert mismatch["seq"] > start["seq"]
    assert mismatch["payload"]["fields"] == [{"name": "torch", "saved": str(torch.__version__),
                                               "current": "different-version"}]


def test_interrupted_and_continuous_training_finish_with_identical_checkpoint_state(tmp_path, monkeypatch):
    continuous = make_run(tmp_path / "continuous", steps=3, checkpoint_steps=1,
                          eval_steps=0, grad_accum=1)
    resumed = make_run(tmp_path / "resumed", steps=3, checkpoint_steps=1,
                       eval_steps=0, grad_accum=1)
    Trainer(continuous).fit()

    original_step = trainer_module.train_step
    calls = 0

    def stop_after_checkpoint(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated process interruption after step-one checkpoint")
        return original_step(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "train_step", stop_after_checkpoint)
    with pytest.raises(RuntimeError):
        Trainer(resumed).fit()
    monkeypatch.setattr(trainer_module, "train_step", original_step)
    Trainer(resumed).resume()

    left = continuous.path / "checkpoints" / "step_000003"
    right = resumed.path / "checkpoints" / "step_000003"
    state_files = ["model.safetensors", "optimizer.safetensors", "optimizer.json", "scheduler.json",
                   "scaler.json", "rng.json", "dataloader.json", "spec.json", "train_config.json"]
    assert {name: (left / name).read_bytes() for name in state_files} == {
        name: (right / name).read_bytes() for name in state_files
    }
    resumed_saved = [event["payload"]["step"] for event in read_events(resumed)
                     if event["type"] == "checkpoint.saved"]
    assert resumed_saved == [1, 2, 3]


def test_stop_with_checkpoint_orders_ack_effect_and_completion(tmp_path):
    run = make_run(tmp_path, steps=2, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    control = InProcessControl()
    command_id = control.request_stop(checkpoint=True)

    result = Trainer(run, control=control).fit()

    assert result.state == "STOPPED" and result.step == 0
    assert result.final_checkpoint == run.path / "checkpoints" / "step_000000"
    events = read_events(run)
    kinds = [event["type"] for event in events]
    assert kinds == ["run.started", "control.ack", "run.stopping", "checkpoint.saved",
                     "run.stopped", "control.completed"]
    ack = events[1]["payload"]
    assert ack["cmd_id"] == command_id and ack["result"] == "applied"
    assert events[2]["payload"]["cmd_id"] == command_id
    assert events[4]["payload"]["cmd_id"] == command_id
    assert events[5]["payload"] == {"cmd_id": command_id, "outcome": "done"}
    assert len(list_checkpoints(run)) == 1


def test_stop_without_checkpoint_completes_without_optimizer_step(tmp_path):
    run = make_run(tmp_path, steps=2, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    control = InProcessControl()
    command_id = control.request_stop(checkpoint=False)

    result = Trainer(run, control=control).fit()

    assert result.state == "STOPPED" and result.step == 0
    assert result.final_checkpoint is None
    events = read_events(run)
    assert [event["type"] for event in events] == [
        "run.started", "control.ack", "run.stopping", "run.stopped", "control.completed"]
    assert events[-1]["payload"] == {"cmd_id": command_id, "outcome": "done"}
    assert not list_checkpoints(run)


def test_stop_requested_during_step_waits_until_boundary_and_starts_no_next_step(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=3, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    control = InProcessControl()
    original_step = trainer_module.train_step
    calls = []
    command_ids = []

    def request_after_completed_step(*args, **kwargs):
        result = original_step(*args, **kwargs)
        calls.append(result)
        if len(calls) == 1:
            command_ids.append(control.request_stop(checkpoint=False))
        return result

    monkeypatch.setattr(trainer_module, "train_step", request_after_completed_step)
    result = Trainer(run, control=control).fit()

    assert result.state == "STOPPED" and result.step == 1
    assert len(calls) == 1
    events = read_events(run)
    ack = next(event for event in events if event["type"] == "control.ack")
    assert ack["payload"]["cmd_id"] == command_ids[0]
    assert ack["payload"]["step"] == 1


def test_checkpoint_requests_coalesce_and_batch_saved_with_one_completion(tmp_path):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    control = InProcessControl()
    first = control.request_checkpoint()
    second = control.request_checkpoint()

    result = Trainer(run, control=control).fit()

    assert result.state == "COMPLETED"
    events = read_events(run)
    acks = [event for event in events if event["type"] == "control.ack"]
    applied_id = min(first, second)  # apply_batch orders commands by command id.
    noop_id = max(first, second)
    assert {ack["payload"]["cmd_id"]: ack["payload"]["result"] for ack in acks} == {
        applied_id: "applied", noop_id: "noop"}
    saved = [event for event in events if event["type"] == "checkpoint.saved"]
    completed = [event for event in events if event["type"] == "control.completed"]
    assert len(saved) == 2  # command checkpoint at step 0 and normal final step 1
    command_saved = next(event for event in saved if event["payload"]["step"] == 0)
    command_done = next(event for event in completed if event["payload"]["cmd_id"] == applied_id)
    assert command_saved["seq"] + 1 == command_done["seq"]
    assert not any(event["payload"]["cmd_id"] == noop_id for event in completed)


def test_stop_dominates_checkpoint_and_multiple_stops_merge(tmp_path):
    run = make_run(tmp_path, steps=2, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    control = InProcessControl()
    checkpoint_id = control.request_checkpoint()
    stop_without = control.request_stop(checkpoint=False)
    stop_with = control.request_stop(checkpoint=True)

    result = Trainer(run, control=control).fit()

    assert result.state == "STOPPED" and result.step == 0
    events = read_events(run)
    acks = {event["payload"]["cmd_id"]: event["payload"]
            for event in events if event["type"] == "control.ack"}
    assert acks[checkpoint_id]["result"] == "superseded"
    applied_stops = [cmd_id for cmd_id in (stop_without, stop_with) if acks[cmd_id]["result"] == "applied"]
    assert len(applied_stops) == 1
    assert len([event for event in events if event["type"] == "checkpoint.saved"]) == 1
    completions = [event["payload"] for event in events if event["type"] == "control.completed"]
    assert completions == [{"cmd_id": applied_stops[0], "outcome": "done"}]


def test_stop_observed_at_final_boundary_is_rejected_and_completion_wins(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    control = InProcessControl()
    original_evaluate = trainer_module.evaluate
    command_ids = []

    def request_stop_during_final_validation(*args, **kwargs):
        command_ids.append(control.request_stop(checkpoint=True))
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "evaluate", request_stop_during_final_validation)
    result = Trainer(run, control=control).fit()

    events = read_events(run)
    ack = next(event for event in events if event["type"] == "control.ack")
    assert result.state == "COMPLETED"
    assert ack["payload"]["cmd_id"] == command_ids[0]
    assert ack["payload"]["result"] == "rejected"
    assert not any(event["type"] in {"run.stopping", "run.stopped", "control.completed"}
                   for event in events)


def test_checkpoint_request_reuses_recent_verified_checkpoint(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=2, checkpoint_steps=1, eval_steps=1, grad_accum=1)
    control = InProcessControl()
    command_ids = []
    original_save = trainer_module.save_checkpoint

    def request_after_interval_save(*args, **kwargs):
        path = original_save(*args, **kwargs)
        if kwargs.get("step") == 1 and not command_ids:
            command_ids.append(control.request_checkpoint(max_age_steps=1))
        return path

    monkeypatch.setattr(trainer_module, "save_checkpoint", request_after_interval_save)
    Trainer(run, control=control).fit()
    events = read_events(run)
    saved_at_one = [event for event in events if event["type"] == "checkpoint.saved" and
                    event["payload"]["step"] == 1]
    ack = next(event["payload"] for event in events if event["type"] == "control.ack")
    assert len(saved_at_one) == 1
    assert ack["cmd_id"] == command_ids[0] and ack["result"] == "noop"
    assert ack["reason"] == "reuse_existing"
    assert not any(event["type"] == "control.completed" for event in events)


def test_final_boundary_rejects_observed_commands_before_completion(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    control = InProcessControl()
    original_evaluate = trainer_module.evaluate
    command_ids = []

    def request_during_final_evaluation(*args, **kwargs):
        command_ids.append(control.request_checkpoint())
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "evaluate", request_during_final_evaluation)
    result = Trainer(run, control=control).fit()

    events = read_events(run)
    ack = next(event for event in events if event["type"] == "control.ack")
    completed = next(event for event in events if event["type"] == "run.completed")
    assert result.state == "COMPLETED" and result.step == 1
    assert ack["payload"]["cmd_id"] == command_ids[0]
    assert ack["payload"]["result"] == "rejected"
    assert ack["seq"] < completed["seq"]
    assert not any(event["type"] == "control.completed" for event in events)
    assert len([event for event in events if event["type"] == "checkpoint.saved"]) == 1


def test_first_sigint_stops_and_restores_previous_handler(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=2, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    registered = []
    old_handler = object()

    monkeypatch.setattr(trainer_module.signal, "getsignal", lambda _sig: old_handler)
    monkeypatch.setattr(trainer_module.signal, "signal", lambda sig, handler: registered.append((sig, handler)))
    original_step = trainer_module.train_step
    delivered = False

    def interrupt_in_step(*args, **kwargs):
        nonlocal delivered
        if not delivered:
            delivered = True
            handler = next(handler for sig, handler in registered
                           if sig == trainer_module.signal.SIGINT and callable(handler))
            handler(trainer_module.signal.SIGINT, None)
        return original_step(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "train_step", interrupt_in_step)
    result = Trainer(run).fit()

    assert result.state == "STOPPED" and result.step == 1
    assert result.final_checkpoint is not None
    assert registered[0][0] == trainer_module.signal.SIGINT
    assert (trainer_module.signal.SIGINT, old_handler) in registered
    events = read_events(run)
    stopping = next(event for event in events if event["type"] == "run.stopping")
    saved = next(event for event in events if event["type"] == "checkpoint.saved")
    stopped = next(event for event in events if event["type"] == "run.stopped")
    assert stopping["seq"] < saved["seq"] < stopped["seq"]
    assert stopping["payload"]["cmd_id"] is None
    assert stopped["payload"]["cmd_id"] is None


def test_sigbreak_shares_graceful_stop_and_restores_independent_handlers(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=2, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    sigbreak = getattr(trainer_module.signal, "SIGBREAK", 21)
    monkeypatch.setattr(trainer_module.signal, "SIGBREAK", sigbreak, raising=False)
    previous = {trainer_module.signal.SIGINT: object(), sigbreak: object()}
    registrations = []
    monkeypatch.setattr(trainer_module.signal, "getsignal", lambda sig: previous[sig])
    monkeypatch.setattr(trainer_module.signal, "signal",
                        lambda sig, handler: registrations.append((sig, handler)))
    original_step = trainer_module.train_step
    delivered = False

    def deliver_break(*args, **kwargs):
        nonlocal delivered
        if not delivered:
            delivered = True
            handler = next(handler for sig, handler in registrations
                           if sig == sigbreak and callable(handler))
            handler(sigbreak, None)
        return original_step(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "train_step", deliver_break)
    result = Trainer(run).fit()

    assert result.state == "STOPPED" and result.step == 1
    assert result.final_checkpoint is not None
    for sig, prior in previous.items():
        assert (sig, prior) in registrations
    events = read_events(run)
    assert [event["type"] for event in events][-1] == "run.stopped"
    assert events[-1]["seq"] == len(events)


def test_sigbreak_first_and_second_signals_keep_shared_escalation(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=2, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    sigbreak = getattr(trainer_module.signal, "SIGBREAK", 21)
    monkeypatch.setattr(trainer_module.signal, "SIGBREAK", sigbreak, raising=False)
    previous = {trainer_module.signal.SIGINT: object(), sigbreak: object()}
    registrations = []
    monkeypatch.setattr(trainer_module.signal, "getsignal", lambda sig: previous[sig])
    monkeypatch.setattr(trainer_module.signal, "signal",
                        lambda sig, handler: registrations.append((sig, handler)))

    def interrupt_twice(*args, **kwargs):
        handler = next(handler for sig, handler in registrations
                       if sig == sigbreak and callable(handler))
        handler(sigbreak, None)
        handler(sigbreak, None)
        return trainer_module.train_step(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "train_step", interrupt_twice)
    with pytest.raises(KeyboardInterrupt):
        Trainer(run).fit()
    for sig, prior in previous.items():
        assert (sig, prior) in registrations
    assert not list_checkpoints(run)
    assert [event["type"] for event in read_events(run)] == ["run.started"]


def test_sigbreak_is_not_required_when_unavailable(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    monkeypatch.delattr(trainer_module.signal, "SIGBREAK", raising=False)
    registrations = []
    old_handler = object()
    monkeypatch.setattr(trainer_module.signal, "getsignal", lambda _sig: old_handler)
    monkeypatch.setattr(trainer_module.signal, "signal",
                        lambda sig, handler: registrations.append((sig, handler)))

    result = Trainer(run).fit()

    assert result.state == "COMPLETED"
    assert all(sig == trainer_module.signal.SIGINT for sig, _ in registrations)


@pytest.mark.parametrize("failure_stage", ["getsignal", "signal"])
def test_sigbreak_registration_failure_falls_back_to_sigint(tmp_path, monkeypatch, failure_stage):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    sigbreak = getattr(trainer_module.signal, "SIGBREAK", 21)
    monkeypatch.setattr(trainer_module.signal, "SIGBREAK", sigbreak, raising=False)
    previous = {trainer_module.signal.SIGINT: object(), sigbreak: object()}
    registrations = []

    def get_previous(sig):
        if sig == sigbreak and failure_stage == "getsignal":
            raise ValueError("SIGBREAK lookup unavailable")
        return previous[sig]

    def register(sig, handler):
        if sig == sigbreak and failure_stage == "signal":
            raise ValueError("SIGBREAK registration unavailable")
        registrations.append((sig, handler))

    monkeypatch.setattr(trainer_module.signal, "getsignal", get_previous)
    monkeypatch.setattr(trainer_module.signal, "signal", register)
    result = Trainer(run).fit()

    assert result.state == "COMPLETED"
    assert (trainer_module.signal.SIGINT, previous[trainer_module.signal.SIGINT]) in registrations
    assert not any(sig == sigbreak for sig, _ in registrations)


@pytest.mark.skipif(os.name != "nt" or not hasattr(os_signal, "CTRL_BREAK_EVENT"),
                    reason="real CTRL_BREAK_EVENT delivery requires Windows")
def test_windows_ctrl_break_stops_checkpoints_and_resumes_in_fresh_process(tmp_path):
    run = make_run(tmp_path, steps=3, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    ready = tmp_path / "child-ready"
    release = tmp_path / "child-release"
    result_file = tmp_path / "child-result.json"
    child_code = r'''\
import json, pathlib, sys, time
from neuronforge.training import Trainer
from neuronforge.training import trainer as trainer_module
run_path, ready_path, release_path, result_path = map(pathlib.Path, sys.argv[1:])
original = trainer_module.train_step
def gated_step(*args, **kwargs):
    if not ready_path.exists():
        ready_path.write_text("ready", encoding="utf-8")
        deadline = time.monotonic() + 30
        while not release_path.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("parent did not release synchronized training step")
            time.sleep(0.01)
    return original(*args, **kwargs)
trainer_module.train_step = gated_step
result = Trainer(run_path).fit()
result_path.write_text(json.dumps({"state": result.state, "step": result.step,
    "checkpoint": str(result.final_checkpoint)}), encoding="utf-8")
'''
    flags = subprocess.CREATE_NEW_PROCESS_GROUP
    process = subprocess.Popen(
        [sys.executable, "-c", child_code, str(run.path), str(ready), str(release), str(result_file)],
        cwd=Path(__file__).resolve().parents[1], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, creationflags=flags,
    )
    try:
        deadline = time.monotonic() + 30
        while not ready.exists():
            if process.poll() is not None:
                stdout, stderr = process.communicate()
                pytest.fail(f"Trainer subprocess exited before synchronization: {stdout}\n{stderr}")
            if time.monotonic() >= deadline:
                pytest.fail("Trainer subprocess did not reach the synchronized training boundary")
            time.sleep(0.02)
        try:
            process.send_signal(os_signal.CTRL_BREAK_EVENT)
        except OSError as exc:
            release.write_text("release", encoding="utf-8")
            process.terminate()
            process.communicate(timeout=10)
            pytest.skip(f"Windows runner could not deliver CTRL_BREAK_EVENT: {exc}")
        release.write_text("release", encoding="utf-8")
        stdout, stderr = process.communicate(timeout=60)
        assert process.returncode == 0, f"child exit={process.returncode}\n{stdout}\n{stderr}"
        child_result = json.loads(result_file.read_text("utf-8"))
        assert child_result["state"] == "STOPPED" and child_result["step"] == 1
        checkpoint_path = Path(child_result["checkpoint"])
        assert verify(checkpoint_path, run=run)
        events = read_events(run)
        stopping = next(event for event in events if event["type"] == "run.stopping")
        saved = next(event for event in events if event["type"] == "checkpoint.saved")
        stopped = next(event for event in events if event["type"] == "run.stopped")
        assert stopping["seq"] < saved["seq"] < stopped["seq"]
        assert events[-1] == stopped

        resume_file = tmp_path / "resume-result.json"
        resume_code = r'''\
import json, pathlib, sys
from neuronforge.training import Trainer
result = Trainer(pathlib.Path(sys.argv[1])).resume()
pathlib.Path(sys.argv[2]).write_text(json.dumps({"state": result.state,
    "step": result.step}), encoding="utf-8")
'''
        resumed = subprocess.run(
            [sys.executable, "-c", resume_code, str(run.path), str(resume_file)],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=60,
            check=False,
        )
        assert resumed.returncode == 0, f"fresh-process resume failed:\n{resumed.stdout}\n{resumed.stderr}"
        resumed_result = json.loads(resume_file.read_text("utf-8"))
        assert resumed_result == {"state": "COMPLETED", "step": 3}
    finally:
        if process.poll() is None:
            release.write_text("release", encoding="utf-8")
            process.terminate()
            process.wait(timeout=10)


@pytest.mark.parametrize("phase", ["validation", "checkpoint"])
def test_sigint_during_validation_or_checkpoint_stops_at_boundary(tmp_path, monkeypatch, phase):
    run = make_run(tmp_path, steps=2, checkpoint_steps=1, eval_steps=1, grad_accum=1)
    registered = []
    old_handler = object()
    monkeypatch.setattr(trainer_module.signal, "getsignal", lambda _sig: old_handler)
    monkeypatch.setattr(trainer_module.signal, "signal", lambda sig, handler: registered.append((sig, handler)))
    handler_delivered = False

    if phase == "validation":
        original = trainer_module.evaluate

        def trigger(*args, **kwargs):
            nonlocal handler_delivered
            value = original(*args, **kwargs)
            if not handler_delivered:
                handler_delivered = True
                registered[-1][1](trainer_module.signal.SIGINT, None)
            return value

        monkeypatch.setattr(trainer_module, "evaluate", trigger)
    else:
        original = trainer_module.save_checkpoint

        def trigger(*args, **kwargs):
            nonlocal handler_delivered
            path = original(*args, **kwargs)
            if kwargs.get("step") == 1 and not handler_delivered:
                handler_delivered = True
                registered[-1][1](trainer_module.signal.SIGINT, None)
            return path

        monkeypatch.setattr(trainer_module, "save_checkpoint", trigger)

    result = Trainer(run).fit()
    assert result.state == "STOPPED" and result.step == 1
    assert result.final_checkpoint == run.path / "checkpoints" / "step_000001"
    types = [event["type"] for event in read_events(run)]
    assert types.count("run.stopping") == types.count("run.stopped") == 1
    assert types.count("checkpoint.saved") == 1
    assert (trainer_module.signal.SIGINT, old_handler) in registered


def test_non_main_thread_does_not_install_sigint_handler(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    monkeypatch.setattr(trainer_module.signal, "signal",
                        lambda *_args: pytest.fail("signal handler installation attempted in worker thread"))
    outcome = []

    thread = trainer_module.threading.Thread(target=lambda: outcome.append(Trainer(run).fit()))
    thread.start()
    thread.join(30)
    assert not thread.is_alive()
    assert len(outcome) == 1 and outcome[0].state == "COMPLETED"


def test_two_trainers_on_distinct_runs_are_serialized_process_wide(tmp_path, monkeypatch):
    first_run = make_run(tmp_path / "first", steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    second_run = make_run(tmp_path / "second", steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    entered_step = threading.Event()
    continue_step = threading.Event()
    original_step = trainer_module.train_step
    result = []

    def hold_step(*args, **kwargs):
        entered_step.set()
        assert continue_step.wait(10)
        return original_step(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "train_step", hold_step)
    thread = threading.Thread(target=lambda: result.append(Trainer(first_run).fit()))
    thread.start()
    try:
        assert entered_step.wait(10)
        with pytest.raises(RunError) as caught:
            Trainer(second_run).fit()
        assert caught.value.error_code == "E_TRAINER_BUSY"
        assert not (second_run.path / "events.jsonl").exists()
    finally:
        continue_step.set()
        thread.join(30)
    assert not thread.is_alive()
    assert len(result) == 1 and result[0].state == "COMPLETED"


def test_second_sigint_raises_keyboard_interrupt_without_checkpoint(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=2, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    registered = []
    old_handler = object()
    monkeypatch.setattr(trainer_module.signal, "getsignal", lambda _sig: old_handler)
    monkeypatch.setattr(trainer_module.signal, "signal", lambda sig, handler: registered.append((sig, handler)))
    original_step = trainer_module.train_step

    def interrupt_twice(*args, **kwargs):
        handler = next(handler for sig, handler in registered
                       if sig == trainer_module.signal.SIGINT and callable(handler))
        handler(trainer_module.signal.SIGINT, None)
        handler(trainer_module.signal.SIGINT, None)
        return original_step(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "train_step", interrupt_twice)
    with pytest.raises(KeyboardInterrupt):
        Trainer(run).fit()
    assert (trainer_module.signal.SIGINT, old_handler) in registered
    assert not list_checkpoints(run)
    assert [event["type"] for event in read_events(run)] == ["run.started"]


def test_checkpoint_command_publication_failure_emits_failed_completion(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    control = InProcessControl()
    command_id = control.request_checkpoint()
    save_module = import_module("neuronforge.checkpoint.save")

    def fail_publication(*args, **kwargs):
        raise OSError("injected checkpoint publication failure")

    monkeypatch.setattr(save_module, "_model_tensors", fail_publication)
    with pytest.raises(Exception) as caught:
        Trainer(run, control=control).fit()
    assert getattr(caught.value, "error_code", None) == "E_CHECKPOINT_WRITE"
    events = read_events(run)
    assert [event["type"] for event in events] == [
        "run.started", "control.ack", "run.failed", "control.completed"]
    assert events[2]["payload"]["cmd_id"] == command_id
    assert events[2]["payload"]["error_code"] == "E_CHECKPOINT_WRITE"
    assert events[3]["payload"] == {"cmd_id": command_id, "outcome": "failed"}
    assert not list_checkpoints(run)


def test_checkpoint_command_retention_failure_preserves_proof_then_fails(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    control = InProcessControl()
    command_id = control.request_checkpoint()
    save_module = import_module("neuronforge.checkpoint.save")

    def fail_retention(*args, **kwargs):
        raise OSError("injected retention failure")

    monkeypatch.setattr(save_module, "_retention", fail_retention)
    with pytest.raises(Exception):
        Trainer(run, control=control).fit()
    events = read_events(run)
    assert [event["type"] for event in events] == [
        "run.started", "control.ack", "checkpoint.saved", "run.failed", "control.completed"]
    assert events[2]["payload"]["step"] == 0
    assert events[3]["payload"]["cmd_id"] == command_id
    assert events[4]["payload"] == {"cmd_id": command_id, "outcome": "failed"}
    assert verify(run.path / "checkpoints" / "step_000000", run=run)


def test_oom_failure_has_stable_classification_and_restores_caller_state(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    random.seed(301)
    np.random.seed(302)
    torch.default_generator.manual_seed(303)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.default_generator.get_state().clone()
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()

    def oom(*args, **kwargs):
        raise MemoryError("allocation failed")

    monkeypatch.setattr(trainer_module, "train_step", oom)
    with pytest.raises(MemoryError):
        Trainer(run).fit()
    failed = [event for event in read_events(run) if event["type"] == "run.failed"][-1]
    assert failed["payload"]["error_code"] == "E_OUT_OF_MEMORY"
    assert "micro-batch" in failed["payload"]["message"]
    assert random.getstate() == python_state
    restored_numpy = np.random.get_state()
    assert restored_numpy[0] == numpy_state[0] and np.array_equal(restored_numpy[1], numpy_state[1])
    assert restored_numpy[2:] == numpy_state[2:]
    assert torch.equal(torch.default_generator.get_state(), torch_state)
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    assert trainer_module._PROCESS_GUARD.acquire(blocking=False)
    trainer_module._PROCESS_GUARD.release()
    lock = RunLock(run.path)
    lock.acquire()
    lock.release()


def test_unrelated_failure_closes_applied_stop_as_abandoned(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=2, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    control = InProcessControl()
    command_id = control.request_stop(checkpoint=False)
    original_critical = EventWriter.critical

    def fail_stopped_event(self, *events):
        if events[0][0] == "run.stopped":
            raise TelemetryError("injected terminal append failure")
        return original_critical(self, *events)

    monkeypatch.setattr(EventWriter, "critical", fail_stopped_event)
    with pytest.raises(TelemetryError):
        Trainer(run, control=control).fit()
    events = read_events(run)
    assert events[-2]["type"] == "run.failed"
    assert events[-2]["payload"]["cmd_id"] is None
    assert events[-1]["type"] == "control.completed"
    assert events[-1]["payload"] == {"cmd_id": command_id, "outcome": "abandoned"}


def test_terminal_event_write_failure_does_not_return_success_or_append_after_terminal(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    original_critical = EventWriter.critical

    def fail_completion(self, *events):
        if events[0][0] == "run.completed":
            raise TelemetryError("injected completion write failure")
        return original_critical(self, *events)

    monkeypatch.setattr(EventWriter, "critical", fail_completion)
    with pytest.raises(TelemetryError):
        Trainer(run).fit()
    events = read_events(run)
    assert events[-1]["type"] == "run.failed"
    assert events[-1]["payload"]["error_code"] == "E_TELEMETRY_WRITE"
    assert not any(event["type"] == "run.completed" for event in events)


def test_checkpoint_command_batch_failure_after_durable_write_does_not_duplicate_completion(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    control = InProcessControl()
    command_id = control.request_checkpoint()
    original_critical = EventWriter.critical

    def raise_after_checkpoint_batch(self, *events):
        result = original_critical(self, *events)
        if events[0][0] == "checkpoint.saved" and any(event[0] == "control.completed" for event in events):
            raise TelemetryError("failure reported after durable checkpoint command batch")
        return result

    monkeypatch.setattr(EventWriter, "critical", raise_after_checkpoint_batch)
    with pytest.raises(TelemetryError):
        Trainer(run, control=control).fit()
    events = read_events(run)
    assert sum(event["type"] == "control.completed" and event["payload"]["cmd_id"] == command_id
               for event in events) == 1
    assert events[-1]["type"] == "run.failed"
    assert not any(event["type"] == "run.completed" for event in events)


def test_event_writer_close_failure_preserves_training_error_and_releases_guards(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    original_close = EventWriter.close
    original_error = RuntimeError("primary training error")

    def fail_step(*args, **kwargs):
        raise original_error

    def close_then_fail(self):
        original_close(self)
        raise OSError("secondary close error")

    monkeypatch.setattr(trainer_module, "train_step", fail_step)
    monkeypatch.setattr(EventWriter, "close", close_then_fail)
    with pytest.raises(RuntimeError) as caught:
        Trainer(run).fit()
    assert caught.value is original_error
    assert any("EventWriter close" in note for note in getattr(caught.value, "__notes__", []))
    assert trainer_module._PROCESS_GUARD.acquire(blocking=False)
    trainer_module._PROCESS_GUARD.release()
    lock = RunLock(run.path)
    lock.acquire()
    lock.release()


def test_event_writer_close_failure_after_terminal_does_not_return_result(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    original_close = EventWriter.close

    def close_then_fail(self):
        original_close(self)
        raise TelemetryError("injected shutdown failure")

    monkeypatch.setattr(EventWriter, "close", close_then_fail)
    with pytest.raises(TelemetryError, match="shutdown failure"):
        Trainer(run).fit()
    events = read_events(run)
    assert events[-1]["type"] == "run.completed"
    assert not any(event["type"] == "run.failed" for event in events)
    assert trainer_module._PROCESS_GUARD.acquire(blocking=False)
    trainer_module._PROCESS_GUARD.release()


def test_failure_event_write_does_not_replace_original_training_exception(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    primary = RuntimeError("original optimizer exception")
    original_critical = EventWriter.critical

    def fail_step(*args, **kwargs):
        raise primary

    def fail_failure_event(self, *events):
        if events[0][0] == "run.failed":
            raise TelemetryError("injected failure-event append error")
        return original_critical(self, *events)

    monkeypatch.setattr(trainer_module, "train_step", fail_step)
    monkeypatch.setattr(EventWriter, "critical", fail_failure_event)
    with pytest.raises(RuntimeError) as caught:
        Trainer(run).fit()
    assert caught.value is primary
    assert any("run.failed reporting" in note for note in getattr(primary, "__notes__", []))
    assert trainer_module._PROCESS_GUARD.acquire(blocking=False)
    trainer_module._PROCESS_GUARD.release()


def test_runlock_release_failure_does_not_return_runresult_or_append_after_terminal(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    original_release = RunLock.release

    def release_then_fail(self):
        original_release(self)
        raise OSError("injected unlock failure")

    monkeypatch.setattr(RunLock, "release", release_then_fail)
    with pytest.raises(OSError, match="unlock failure"):
        Trainer(run).fit()
    events = read_events(run)
    assert events[-1]["type"] == "run.completed"
    assert not any(event["type"] == "run.failed" for event in events)
    assert trainer_module._PROCESS_GUARD.acquire(blocking=False)
    trainer_module._PROCESS_GUARD.release()


def test_runtime_constructor_failure_releases_process_guard(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)

    def fail_runtime(*args, **kwargs):
        raise RuntimeConfigError("injected runtime setup failure")

    monkeypatch.setattr(trainer_module, "Runtime", fail_runtime)
    with pytest.raises(RuntimeConfigError):
        Trainer(run).fit()
    assert trainer_module._PROCESS_GUARD.acquire(blocking=False)
    trainer_module._PROCESS_GUARD.release()
    assert not (run.path / "run.lock").exists()


def test_runtime_guard_entry_failure_releases_process_guard_without_run_lock(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)

    class BrokenGuard:
        def __enter__(self):
            raise RuntimeError("injected runtime guard entry failure")

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(trainer_module.Runtime, "guard", lambda _self: BrokenGuard())
    with pytest.raises(RuntimeError, match="guard entry"):
        Trainer(run).fit()
    assert trainer_module._PROCESS_GUARD.acquire(blocking=False)
    trainer_module._PROCESS_GUARD.release()
    assert not (run.path / "events.jsonl").exists()


def test_runtime_guard_exit_failure_preserves_primary_and_adds_cleanup_note(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    original_guard = trainer_module.Runtime.guard
    primary = ValueError("primary step failure")

    @contextmanager
    def guard_then_fail(self):
        with original_guard(self):
            try:
                yield
            finally:
                raise OSError("secondary runtime restoration failure")

    def fail_step(*args, **kwargs):
        raise primary

    monkeypatch.setattr(trainer_module.Runtime, "guard", guard_then_fail)
    monkeypatch.setattr(trainer_module, "train_step", fail_step)
    with pytest.raises(ValueError) as caught:
        Trainer(run).fit()
    assert caught.value is primary
    assert any("runtime/lifecycle cleanup" in note for note in getattr(primary, "__notes__", []))
    assert trainer_module._PROCESS_GUARD.acquire(blocking=False)
    trainer_module._PROCESS_GUARD.release()


def test_runtime_guard_exit_failure_does_not_return_success(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    original_guard = trainer_module.Runtime.guard

    @contextmanager
    def guard_then_fail(self):
        with original_guard(self):
            yield
        raise OSError("runtime settings restoration failed")

    monkeypatch.setattr(trainer_module.Runtime, "guard", guard_then_fail)
    with pytest.raises(OSError, match="restoration failed"):
        Trainer(run).fit()
    events = read_events(run)
    assert events[-1]["type"] == "run.completed"
    assert trainer_module._PROCESS_GUARD.acquire(blocking=False)
    trainer_module._PROCESS_GUARD.release()


def test_event_writer_constructor_failure_releases_run_and_process_locks(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)

    def fail_writer(*args, **kwargs):
        raise TelemetryError("injected writer construction failure")

    monkeypatch.setattr(trainer_module, "EventWriter", fail_writer)
    with pytest.raises(TelemetryError):
        Trainer(run).fit()
    lock = RunLock(run.path)
    lock.acquire()
    lock.release()
    assert trainer_module._PROCESS_GUARD.acquire(blocking=False)
    trainer_module._PROCESS_GUARD.release()


@pytest.mark.parametrize("where", ["loss", "gradient norm"])
def test_nonfinite_training_failures_report_and_never_checkpoint(tmp_path, monkeypatch, where):
    run = make_run(tmp_path, steps=1, checkpoint_steps=1, eval_steps=0, grad_accum=1)

    def nonfinite(*args, **kwargs):
        raise trainer_module.NonFiniteStepError(where)

    monkeypatch.setattr(trainer_module, "train_step", nonfinite)
    with pytest.raises(trainer_module.NonFiniteStepError):
        Trainer(run).fit()
    events = read_events(run)
    assert [event["type"] for event in events][-2:] == ["training.metrics", "run.failed"]
    assert events[-2]["payload"]["nonfinite"] is True
    assert events[-1]["payload"]["error_code"] == "E_NONFINITE"
    assert not list_checkpoints(run)


def test_validation_exception_fails_without_checkpoint_or_completion(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=1, eval_steps=1, grad_accum=1)

    def fail_evaluation(*args, **kwargs):
        raise ArithmeticError("injected evaluation failure")

    monkeypatch.setattr(trainer_module, "evaluate", fail_evaluation)
    with pytest.raises(ArithmeticError, match="evaluation failure"):
        Trainer(run).fit()
    events = read_events(run)
    assert events[-1]["type"] == "run.failed"
    assert events[-1]["payload"]["error_code"] == "E_TRAINING"
    assert not list_checkpoints(run)
    assert not any(event["type"] == "run.completed" for event in events)


def test_nonfinite_validation_loss_emits_null_metric_then_fails(tmp_path, monkeypatch):
    run = make_run(tmp_path, steps=1, checkpoint_steps=1, eval_steps=1, grad_accum=1)
    monkeypatch.setattr(trainer_module, "evaluate", lambda *_args, **_kwargs: float("nan"))
    with pytest.raises(trainer_module.NonFiniteStepError):
        Trainer(run).fit()
    events = read_events(run)
    metrics = [event for event in events if event["type"] == "training.metrics"]
    assert metrics[-1]["payload"]["nonfinite"] is True
    assert metrics[-1]["payload"]["val_loss"] is None
    assert events[-1]["type"] == "run.failed"
    assert events[-1]["payload"]["error_code"] == "E_NONFINITE"
    assert not list_checkpoints(run)


@pytest.mark.parametrize("component,expected_code", [
    ("model", "E_SPEC_INVALID"),
    ("optimizer", "E_TRAINING"),
    ("sampler", "E_DATASET_TOO_SMALL"),
])
def test_component_setup_failures_are_reported_before_run_started(tmp_path, monkeypatch,
                                                                   component, expected_code):
    run = make_run(tmp_path, steps=1, checkpoint_steps=0, eval_steps=0, grad_accum=1)
    if component == "model":
        original_build = trainer_module.build
        calls = 0

        def fail_owned_model(spec):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise trainer_module.SpecError("injected owned model construction failure")
            return original_build(spec)

        monkeypatch.setattr(trainer_module, "build", fail_owned_model)
    elif component == "optimizer":
        monkeypatch.setattr(trainer_module, "build_optimizer",
                            lambda *_args: (_ for _ in ()).throw(RuntimeError("injected optimizer failure")))
    else:
        monkeypatch.setattr(trainer_module, "WindowSampler",
                            lambda *_args: (_ for _ in ()).throw(
                                trainer_module.SamplerError("E_DATASET_TOO_SMALL", "injected sampler failure")))
    with pytest.raises(Exception):
        Trainer(run).fit()
    events = read_events(run)
    assert events[0]["type"] == "run.failed"
    assert events[0]["payload"]["error_code"] == expected_code
    assert not any(event["type"] == "run.started" for event in events)
    assert not list_checkpoints(run)

