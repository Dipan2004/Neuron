"""In-process Trainer orchestration for fresh M3 training runs."""
from __future__ import annotations

import math
import os
import platform
import signal
import threading
import time
import traceback
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path

from neuronforge.checkpoint import (CheckpointError, cleanup_orphans, list as list_checkpoints,
                                    load as load_checkpoint, save as save_checkpoint, verify)
from neuronforge.contracts import loads_strict, schema_errors
from neuronforge.events import EventWriter, recover_command_journal, repair_event_log
from neuronforge.model import build, check
from neuronforge.runs import RunDirectory, RunLock, open_run
from neuronforge.training.config import TrainConfig, TrainConfigError
from neuronforge.training.control import apply_batch
from neuronforge.training.errors import RunError, RunValidationError
from neuronforge.training.optim import LRSchedule, build_optimizer
from neuronforge.training.runtime import Runtime
from neuronforge.training.sampler import SamplerError, WindowSampler, iter_validation_batches
from neuronforge.training.step import NonFiniteStepError, evaluate, train_step
from neuronforge.spec import SpecError


_PROCESS_GUARD = threading.Lock()
_MONOTONIC = time.monotonic


def _runtime_environment(runtime):
    import torch

    return {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "platform": platform.platform(), "machine": platform.machine(),
        "device": str(runtime.device), "dtype": runtime.config["dtype"],
        "num_threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


@dataclass(frozen=True)
class RunResult:
    run_dir: Path
    run_id: str
    attempt: int
    state: str
    step: int
    final_checkpoint: Path | None
    last_metrics: dict | None
    warnings: tuple[str, ...]


class _CheckpointEventCapture:
    """The M3-7 save interface emits through this adapter before retention."""

    def __init__(self):
        self.events = []

    def emit(self, event_type, payload):
        if event_type != "checkpoint.saved":
            raise RuntimeError(f"checkpoint.save emitted unexpected event {event_type!r}")
        self.events.append((event_type, dict(payload)))
        return True


def _event_history(path):
    if not path.exists():
        return []
    events = []
    try:
        for line in path.read_bytes().splitlines():
            event = loads_strict(line.decode("utf-8"))
            if schema_errors("event", event):
                raise ValueError("event does not satisfy event.v1")
            events.append(event)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise RunError(f"repaired event log contains invalid event data: {exc}",
                       error_code="E_EVENT_LOG_CORRUPT", exit_code=21) from exc
    return events


def _next_attempt(path):
    if not path.exists():
        return 1
    from neuronforge.events.recovery import recover_event_bytes
    result = recover_event_bytes(path.read_bytes())
    return max(1, result["last_attempt"] + 1)


def _error_code(exc):
    if isinstance(exc, MemoryError):
        return "E_OUT_OF_MEMORY"
    if isinstance(exc, RuntimeError) and any(
            marker in str(exc).lower() for marker in
            ("out of memory", "can't allocate memory", "cannot allocate memory",
             "defaultcpuallocator: not enough memory", "not enough memory")):
        return "E_OUT_OF_MEMORY"
    if isinstance(exc, TrainConfigError):
        if "E_DATASET_TOO_SMALL" in str(exc):
            return "E_DATASET_TOO_SMALL"
        if "E_DATASET_TOO_LARGE" in str(exc):
            return "E_DATASET_TOO_LARGE"
        return "E_CONFIG_INVALID"
    if isinstance(exc, SpecError):
        return "E_SPEC_INVALID"
    if isinstance(exc, SamplerError):
        return exc.code
    return getattr(exc, "error_code", "E_TRAINING")


def _add_secondary(primary, label, secondary):
    """Keep a cleanup/reporting failure visible without replacing the primary error."""
    detail = f"secondary {label} failure: {type(secondary).__name__}: {secondary}"
    add_note = getattr(primary, "add_note", None)
    if add_note is not None:
        add_note(detail)
    else:  # pragma: no cover - supported Python versions provide add_note
        notes = list(getattr(primary, "secondary_errors", ()))
        notes.append(detail)
        try:
            primary.secondary_errors = tuple(notes)
        except Exception:
            pass


def _exit_code(exc):
    if hasattr(exc, "exit_code"):
        return exc.exit_code
    code = _error_code(exc)
    if code == "E_EVENT_LOG_CORRUPT":
        return 21
    if code == "E_TELEMETRY_WRITE":
        return 20
    if code == "E_RUN_LOCKED":
        return 40
    if code in {"E_CHECKPOINT_NOT_RESUMABLE", "E_CHECKPOINT_UNSUPPORTED", "E_CHECKPOINT_MISMATCH",
                "E_CHECKPOINT_CORRUPT", "E_CHECKPOINT_WRITE"}:
        return 30
    if code in {"E_RUN_NOT_FRESH", "E_RUN_COMPLETED", "E_CHECKPOINT_NOT_FOUND", "E_CONFIG_INVALID",
                "E_SPEC_INVALID", "E_SPEC_MISMATCH", "E_CONFIG_MISMATCH", "E_DATASET_MISMATCH",
                "E_DATASET_MISSING", "E_DATASET_TOO_SMALL", "E_DATASET_TOO_LARGE"}:
        return 2
    return 1


class Trainer:
    """Run one in-process CPU/FP32 training lifecycle."""

    def __init__(self, run, control=None, dataset_dir=None):
        self._deferred_preflight_error = None
        if hasattr(run, "metadata") and hasattr(run, "config"):
            self.run = run
        else:
            try:
                self.run = open_run(run, dataset_dir=dataset_dir)
            except RunValidationError as exc:
                if exc.error_code not in {"E_DATASET_MISSING", "E_DATASET_MISMATCH",
                                          "E_DATASET_TOO_SMALL", "E_DATASET_TOO_LARGE"}:
                    raise
                run_path = Path(run)
                metadata = loads_strict((run_path / "metadata.json").read_bytes().decode("utf-8"))
                spec = loads_strict((run_path / "spec.json").read_bytes().decode("utf-8"))
                document = loads_strict((run_path / "train_config.json").read_bytes().decode("utf-8"))
                config = TrainConfig(
                    dataset=document["dataset"], seed=document["seed"], batch=document["batch"],
                    length=document["length"], optimizer=document["optimizer"],
                    scheduler=document["scheduler"], grad_clip=document["grad_clip"],
                    eval=document["eval"], logging=document["logging"],
                    checkpoint=document["checkpoint"], runtime=document["runtime"],
                )
                self.run = RunDirectory(run_path.resolve(), metadata, spec, config, None)
                self._deferred_preflight_error = exc
        self.control = control
        self.dataset_dir = dataset_dir
        self._single_use_lock = threading.Lock()
        self._used = False

    def fit(self) -> RunResult:
        return self._lifecycle(resume=False)

    def resume(self) -> RunResult:
        return self._lifecycle(resume=True)

    def _lifecycle(self, *, resume: bool) -> RunResult:
        with self._single_use_lock:
            if self._used:
                error = RunError("Trainer instances are single-use", error_code="E_TRAINER_USED")
                self._attach_identity(error, Path(self.run.path), self.run.run_id)
                raise error
            self._used = True
        if not _PROCESS_GUARD.acquire(blocking=False):
            error = RunError("another Trainer lifecycle is active in this process", error_code="E_TRAINER_BUSY")
            self._attach_identity(error, Path(self.run.path), self.run.run_id)
            raise error

        run = self.run
        run_dir = Path(run.path)
        run_id = run.run_id
        runtime = None
        lock = None
        writer = None
        attempt = None
        step = 0
        final_checkpoint = None
        last_metrics = None
        warnings = []
        failure = None
        terminal_written = False
        open_command_ids = []
        primary_error = None
        lock_acquired = False
        signal_previous = {}
        signal_installed = []
        try:
            runtime = Runtime(run.config)
            lock = RunLock(run_dir)
            with runtime.guard():
                try:
                    lock.acquire()
                    lock_acquired = True
                    event_path = run_dir / "events.jsonl"
                    previous = repair_event_log(event_path, _next_attempt(event_path))
                    if previous["status"] == "corrupt":
                        raise RunError(f"event log is corrupt ({previous['error']})",
                                       error_code="E_EVENT_LOG_CORRUPT", exit_code=21)
                    events = _event_history(event_path)
                    if any(event["type"] == "run.completed" for event in events):
                        raise RunError("completed runs cannot be trained again", error_code="E_RUN_COMPLETED")
                    if not resume and any(event["type"] == "run.started" for event in events):
                        raise RunError("fit() requires a fresh run", error_code="E_RUN_NOT_FRESH")
                    preflight_codes = {"E_CONFIG_INVALID", "E_SPEC_INVALID", "E_SPEC_MISMATCH", "E_CONFIG_MISMATCH",
                                       "E_DATASET_MISMATCH", "E_DATASET_MISSING", "E_DATASET_TOO_SMALL",
                                       "E_DATASET_TOO_LARGE", "E_CHECKPOINT_NOT_RESUMABLE",
                                       "E_CHECKPOINT_UNSUPPORTED", "E_CHECKPOINT_MISMATCH", "E_CHECKPOINT_CORRUPT"}
                    if not resume and any(event["type"] != "run.failed" or
                                          event["payload"].get("error_code") not in preflight_codes
                                          for event in events):
                        raise RunError("run history contains events other than preflight failures",
                                       error_code="E_RUN_NOT_FRESH")
                    if self._deferred_preflight_error is not None:
                        if resume and not list_checkpoints(run):
                            raise RunError("resume requires a complete checkpoint candidate",
                                           error_code="E_CHECKPOINT_NOT_FOUND")
                        raise _PreflightError(self._deferred_preflight_error)
                    cleanup_orphans(run)
                    candidates = list_checkpoints(run)
                    if resume and not candidates:
                        raise RunError("resume requires a complete checkpoint candidate",
                                       error_code="E_CHECKPOINT_NOT_FOUND")
                    latest_candidate = candidates[-1] if candidates else None
                    verified = []
                    for candidate in candidates:
                        try:
                            verified.append(verify(candidate, run=run))
                        except CheckpointError as exc:
                            if resume and candidate == latest_candidate:
                                contextual = CheckpointError(
                                    f"latest checkpoint candidate {candidate} is invalid: {exc}",
                                    error_code=exc.error_code)
                                raise _PreflightError(contextual) from exc
                            if not resume:
                                raise _PreflightError(exc) from exc
                    if not resume and verified:
                        raise RunError("fit() requires a fresh run without a complete checkpoint",
                                       error_code="E_RUN_NOT_FRESH")
                    if resume:
                        try:
                            latest_info = verify(latest_candidate, run=run)
                        except CheckpointError as exc:
                            contextual = CheckpointError(
                                f"latest checkpoint candidate {latest_candidate} is invalid: {exc}",
                                error_code=exc.error_code)
                            raise _PreflightError(contextual) from exc
                    else:
                        latest_info = None
                    attempt = previous["last_attempt"] + 1
                    checkpoint_steps = [info.manifest["step"] for info in verified]
                    if latest_info is not None and latest_info.manifest["step"] not in checkpoint_steps:
                        checkpoint_steps.append(latest_info.manifest["step"])
                    completions, _ = recover_command_journal(events, [], checkpoint_steps)

                    # RunDirectory has already checked snapshots and M2 metadata; repeat
                    # cross-field validation while the run lock is held before attempt start.
                    try:
                        dataset_path = Path(run.dataset.path)
                        if not dataset_path.is_dir():
                            raise RunError(f"dataset is missing at {dataset_path}",
                                           error_code="E_DATASET_MISSING", exit_code=2)
                        if run.dataset.fingerprint != run.config.to_dict()["dataset"]["fingerprint"]:
                            raise RunError(
                                f"dataset fingerprint mismatch: config has "
                                f"{run.config.to_dict()['dataset']['fingerprint']}, "
                                f"dataset has {run.dataset.fingerprint}",
                                error_code="E_DATASET_MISMATCH", exit_code=2)
                        run.config.validate_for(run.spec, run.dataset)
                        model_vocab = run.spec["config"]["vocab_size"]
                        dataset_vocab = run.dataset.manifest["tokenizer"]["vocab_size"]
                        if model_vocab < dataset_vocab:
                            raise TrainConfigError(
                                f"ModelSpec vocab_size {model_vocab} is smaller than dataset vocab_size {dataset_vocab}")
                        preflight_model = build(run.spec)
                        check(preflight_model, run.spec)
                    except Exception as exc:
                        raise _PreflightError(exc) from exc

                    writer = EventWriter(event_path, run_id, attempt)
                    runtime.apply_settings()
                    # Rebuild the owned training instance after preflight and runtime
                    # setup, as required by the lifecycle order. M1 construction is
                    # RNG-isolated; fresh run seeding still follows this initialization.
                    model = build(run.spec)
                    optimizer = build_optimizer(model, run.config)
                    config = run.config.to_dict()
                    sequence_length = run.spec["dims"]["seq_len"]
                    sampler = WindowSampler(run.dataset, sequence_length, config["seed"],
                                            config["batch"]["micro_batch_size"],
                                            config["batch"]["grad_accum_steps"])
                    if resume:
                        # M3-7 load captures a rollback snapshot before applying the
                        # checkpoint RNG. Establish a valid private stream first; load
                        # then replaces it with the exact checkpoint state.
                        runtime.seed_fresh(config["seed"])
                        loaded = load_checkpoint(run, latest_candidate, model=model, optimizer=optimizer,
                                                 sampler=sampler, runtime=runtime)
                        step = loaded.step
                        tokens_seen = loaded.tokens_seen
                        final_checkpoint = loaded.path if step == config["length"]["max_steps"] else None
                        for event in reversed(events):
                            if event["type"] == "training.metrics" and event["payload"].get("step") == step:
                                last_metrics = dict(event["payload"])
                                break
                    else:
                        tokens_seen = 0
                        runtime.seed_fresh(config["seed"])
                    schedule = LRSchedule(run.config)
                    writer.critical(("run.started", {
                        "spec_fingerprint": run.spec["fingerprint"],
                        "resumed_from_step": step if resume else None,
                        "worker_pid": os.getpid(), "device": str(runtime.device),
                    }))
                    if resume:
                        saved_environment = latest_info.manifest["environment"]
                        current_environment = _runtime_environment(runtime)
                        mismatch = [
                            {"name": key, "saved": saved_environment.get(key), "current": current_environment[key]}
                            for key in current_environment
                            if saved_environment.get(key) != current_environment[key]
                        ]
                        if mismatch:
                            writer.critical(("resume.env_mismatch", {"fields": mismatch}))
                    # Reconcile only fully verified checkpoint manifests. The latest
                    # candidate was verified above; invalid older candidates are omitted.
                    durable_checkpoint_events = {
                        (event["run_id"], event["payload"].get("path"), event["payload"].get("step"),
                         event["payload"].get("manifest_sha256"))
                        for event in events if event["type"] == "checkpoint.saved"
                    }
                    reconciliation = []
                    for info in verified:
                        payload = {
                            "step": info.manifest["step"],
                            "path": f"checkpoints/{info.path.name}",
                            "manifest_sha256": __import__("hashlib").sha256(
                                (info.path / "manifest.json").read_bytes()).hexdigest(),
                            "reconciled": True,
                        }
                        identity = (run_id, payload["path"], payload["step"], payload["manifest_sha256"])
                        if identity not in durable_checkpoint_events:
                            reconciliation.append(("checkpoint.saved", payload))
                    # The latest candidate is present in `verified` unless only an older
                    # candidate was enumerated; add it by manifest identity if needed.
                    if latest_info is not None and all(info.path != latest_info.path for info in verified):
                        payload = {
                            "step": latest_info.manifest["step"],
                            "path": f"checkpoints/{latest_info.path.name}",
                            "manifest_sha256": __import__("hashlib").sha256(
                                (latest_info.path / "manifest.json").read_bytes()).hexdigest(),
                            "reconciled": True,
                        }
                        identity = (run_id, payload["path"], payload["step"], payload["manifest_sha256"])
                        if identity not in durable_checkpoint_events:
                            reconciliation.append(("checkpoint.saved", payload))
                    for event in reconciliation:
                        writer.critical(event)
                    for payload in completions:
                        writer.emit("control.completed", payload)

                    max_steps = config["length"]["max_steps"]
                    micro_batch = config["batch"]["micro_batch_size"]
                    accum = config["batch"]["grad_accum_steps"]
                    token_step = micro_batch * accum * sequence_length
                    log_every = config["logging"]["every_steps"]
                    eval_cfg = config["eval"]
                    checkpoint_cfg = config["checkpoint"]
                    now = _MONOTONIC
                    last_checkpoint_time = now()
                    metric_tokens = 0
                    metric_seconds = 0.0
                    lr_used = schedule(0)
                    final_validated = False

                    control_state = {
                        "state": "RUNNING", "attempt": attempt, "step": step,
                        "latest_checkpoint_step": max(
                            (info.manifest["step"] for info in verified), default=None),
                        "seen": [event["payload"]["cmd_id"] for event in events
                                 if event["type"] == "control.ack"],
                        "ctl_seq": max((event["payload"]["ctl_seq"] for event in events
                                        if event["type"] == "control.ack"), default=0),
                    }
                    checkpoint_by_step = {
                        info.manifest["step"]: info.path for info in verified
                    }
                    if latest_info is not None:
                        checkpoint_by_step[latest_info.manifest["step"]] = latest_info.path
                    interrupted = False

                    def restore_signal_handlers():
                        # Keep the registrations independent: Windows has both SIGINT
                        # and SIGBREAK, and each may have a different previous handler.
                        for installed_signal in tuple(signal_installed):
                            signal.signal(installed_signal, signal_previous[installed_signal])
                            signal_installed.remove(installed_signal)

                    def install_signal_handlers():
                        if threading.current_thread() is not threading.main_thread():
                            return
                        count = [0]

                        def handle_interrupt(_signum, _frame):
                            nonlocal interrupted
                            count[0] += 1
                            if count[0] == 1:
                                interrupted = True
                                return
                            restore_signal_handlers()
                            raise KeyboardInterrupt

                        supported_signals = [signal.SIGINT]
                        sigbreak = getattr(signal, "SIGBREAK", None)
                        if sigbreak is not None:
                            supported_signals.append(sigbreak)
                        for interrupt_signal in supported_signals:
                            try:
                                previous_handler = signal.getsignal(interrupt_signal)
                            except (OSError, ValueError):
                                if interrupt_signal == signal.SIGINT:
                                    raise
                                continue
                            signal_previous[interrupt_signal] = previous_handler
                            try:
                                signal.signal(interrupt_signal, handle_interrupt)
                            except (OSError, ValueError):
                                # Keep the existing SIGINT-only lifecycle if a platform
                                # exposes SIGBREAK but refuses its registration.
                                signal_previous.pop(interrupt_signal, None)
                                if interrupt_signal == signal.SIGINT:
                                    raise
                                continue
                            signal_installed.append(interrupt_signal)

                    def save_at_boundary(reason, command_id=None, *, complete_command=True):
                        nonlocal final_checkpoint, last_checkpoint_time, terminal_written
                        existing = checkpoint_by_step.get(step)
                        if existing is not None:
                            # Existing exact-step state is only reusable after full verification.
                            verify(existing, run=run)
                            final_checkpoint = existing
                            control_state["latest_checkpoint_step"] = step
                            return existing, None
                        capture = _CheckpointEventCapture()
                        try:
                            path = save_checkpoint(
                                run, model, optimizer, sampler, runtime, attempt=attempt, step=step,
                                tokens_seen=tokens_seen, event_writer=capture, reason=reason)
                        except BaseException as exc:
                            # save() can fail in retention after publishing the manifest.
                            # Preserve that proof before recording command failure.
                            if capture.events:
                                writer.critical(*capture.events)
                            if command_id is not None:
                                writer.critical(
                                    ("run.failed", {"step": step, "error_code": _error_code(exc),
                                                     "exit_code": _exit_code(exc),
                                                     "message": str(exc)[:4096], "cmd_id": command_id}),
                                    ("control.completed", {"cmd_id": command_id, "outcome": "failed"}),
                                )
                                terminal_written = True
                                if command_id in open_command_ids:
                                    open_command_ids.remove(command_id)
                                try:
                                    setattr(exc, "_trainer_control_reported", True)
                                except Exception:
                                    pass
                            raise
                        if capture.events:
                            if command_id is None:
                                self._publish_captured(writer, capture)
                            elif complete_command:
                                writer.critical(*capture.events,
                                                ("control.completed", {"cmd_id": command_id, "outcome": "done"}))
                                if command_id in open_command_ids:
                                    open_command_ids.remove(command_id)
                            else:
                                self._publish_captured(writer, capture)
                        checkpoint_by_step[step] = path
                        control_state["latest_checkpoint_step"] = step
                        final_checkpoint = path
                        last_checkpoint_time = now()
                        return path, capture.events[0] if capture.events else None

                    def apply_controls(*, terminal=False, interval_due=False, time_due=False):
                        """Apply one drained batch at a complete optimizer-step boundary."""
                        nonlocal final_checkpoint, stop_checkpoint, terminal_written
                        commands = self.control.drain() if self.control is not None else []
                        if interrupted and not terminal and not commands:
                            stop_checkpoint = True
                            writer.critical(("run.stopping", {"step": step, "cmd_id": None}))
                            save_at_boundary("stop")
                            writer.critical(("run.stopped", {
                                "step": step, "exit_code": 0,
                                "final_checkpoint": (f"checkpoints/{final_checkpoint.name}"
                                                     if final_checkpoint else None),
                                "cmd_id": None,
                            }))
                            terminal_written = True
                            return True
                        control_state["step"] = step
                        if terminal:
                            control_state["state"] = "COMPLETED"
                        effects, acks = apply_batch(
                            control_state, commands,
                            datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))
                        if acks:
                            writer.critical(*( ("control.ack", ack) for ack in acks ))
                            open_command_ids.extend(
                                ack["cmd_id"] for ack in acks if ack["result"] == "applied" and
                                ack["cmd_id"] not in open_command_ids)
                        if terminal:
                            return False

                        if effects and effects[0]["effect"] == "stop":
                            command_id = next((ack["cmd_id"] for ack in acks
                                               if ack["result"] == "applied" and ack["command"] == "stop"), None)
                            stop_checkpoint = bool(effects[0]["checkpoint"])
                            writer.critical(("run.stopping", {"step": step, "cmd_id": command_id}))
                            if stop_checkpoint:
                                save_at_boundary("stop", command_id=command_id, complete_command=False)
                            elif interval_due or time_due:
                                save_at_boundary("interval" if interval_due else "time")
                            # If the stop command required a checkpoint, its durable
                            # completion follows run.stopped as specified by ADR-0003.
                            writer.critical(
                                ("run.stopped", {"step": step, "exit_code": 0,
                                                 "final_checkpoint": (f"checkpoints/{final_checkpoint.name}"
                                                                      if final_checkpoint else None),
                                                 "cmd_id": command_id}),
                                *(([("control.completed", {"cmd_id": command_id, "outcome": "done"})]
                                   if command_id is not None else [])),
                            )
                            terminal_written = True
                            if command_id in open_command_ids:
                                open_command_ids.remove(command_id)
                            return True

                        command_effect = next((effect for effect in effects
                                               if effect["effect"] == "checkpoint"), None)
                        if command_effect is not None:
                            command_id = next((ack["cmd_id"] for ack in acks
                                               if ack["result"] == "applied" and
                                               ack["command"] == "checkpoint_now"), None)
                            save_at_boundary("command", command_id=command_id)
                        elif interval_due or time_due:
                            reason = "interval" if interval_due else "time"
                            save_at_boundary(reason)
                        if interrupted:
                            return apply_controls()
                        return False

                    stop_checkpoint = False
                    install_signal_handlers()
                    # Commands submitted before the first optimizer step are handled at
                    # the first permitted boundary, after run.started and recovery.
                    if step >= max_steps:
                        result_state = "COMPLETED"
                        apply_controls(terminal=True)
                    elif apply_controls(interval_due=False, time_due=False):
                        result_state = "STOPPED"
                    else:
                        result_state = "COMPLETED"
                    for completed_step in (() if result_state == "STOPPED" else range(step + 1, max_steps + 1)):
                        if apply_controls():
                            result_state = "STOPPED"
                            break
                        step_start = now()
                        lr_used = schedule(completed_step - 1)
                        result = train_step(model, optimizer, sampler.next_step(),
                                            learning_rate=lr_used,
                                            max_norm=config["grad_clip"]["max_norm"])
                        metric_seconds += max(0.0, now() - step_start)
                        step = completed_step
                        tokens_seen = step * token_step
                        metric_tokens += token_step
                        evaluate_now = eval_cfg["every_steps"] > 0 and step % eval_cfg["every_steps"] == 0
                        final = step == max_steps
                        val_loss = None
                        if evaluate_now or final:
                            val_loss = evaluate(model, iter_validation_batches(
                                run.dataset, sequence_length, micro_batch, eval_cfg["batches"]))
                            if not math.isfinite(val_loss):
                                raise NonFiniteStepError("validation loss", loss=val_loss)
                            if final:
                                final_validated = True
                        if step % log_every == 0 or evaluate_now or final:
                            elapsed = max(metric_seconds, 1e-12)
                            last_metrics = {
                                "step": step, "epoch": sampler.epoch, "train_loss": result.loss,
                                "lr": result.learning_rate, "grad_norm": result.grad_norm,
                                "tokens_per_s": metric_tokens / elapsed, "tokens_seen": tokens_seen,
                                "nonfinite": False,
                            }
                            if evaluate_now or final:
                                last_metrics["val_loss"] = val_loss
                            writer.metrics(dict(last_metrics))
                            metric_tokens, metric_seconds = 0, 0.0

                        elapsed_minutes = (now() - last_checkpoint_time) / 60.0
                        interval_due = checkpoint_cfg["every_steps"] > 0 and step % checkpoint_cfg["every_steps"] == 0
                        time_due = checkpoint_cfg["every_minutes"] > 0 and elapsed_minutes >= checkpoint_cfg["every_minutes"]
                        control_state["step"] = step
                        if final:
                            apply_controls(terminal=True)
                        elif apply_controls(interval_due=interval_due, time_due=time_due):
                            result_state = "STOPPED"
                            break
                    restore_signal_handlers()
                    if step == max_steps and not final_validated:
                        val_loss = evaluate(model, iter_validation_batches(
                            run.dataset, sequence_length, micro_batch, eval_cfg["batches"]))
                        if not math.isfinite(val_loss):
                            raise NonFiniteStepError("validation loss", loss=val_loss)
                        if last_metrics is not None:
                            last_metrics = dict(last_metrics)
                            last_metrics["val_loss"] = val_loss
                    if result_state == "STOPPED":
                        writer.flush()
                    else:
                        # Final save is coalesced with any periodic trigger at this step.
                        if step == max_steps and step not in checkpoint_by_step:
                            save_at_boundary("final")
                        writer.critical(("run.completed", {"step": step, "exit_code": 0,
                                                             "final_checkpoint": (f"checkpoints/{final_checkpoint.name}"
                                                                                  if final_checkpoint else None)}))
                        terminal_written = True
                    writer.flush()
                except _PreflightError as exc:
                    attempt = attempt or _next_attempt(run_dir / "events.jsonl")
                    writer = EventWriter(run_dir / "events.jsonl", run_id, attempt)
                    failure = exc.error
                    try:
                        self._emit_failure(writer, exc.error, 0)
                        terminal_written = True
                    except BaseException as report_error:
                        _add_secondary(exc.error, "run.failed reporting", report_error)
                    raise exc.error
                except BaseException as exc:
                    failure = exc
                    if writer is not None and not isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        if isinstance(exc, NonFiniteStepError):
                            payload = {
                                "step": step, "epoch": sampler.epoch if "sampler" in locals() else 0,
                                "train_loss": None, "lr": lr_used if "lr_used" in locals() else 0.0,
                                "grad_norm": None, "tokens_per_s": 0.0,
                                "tokens_seen": step * config["batch"]["micro_batch_size"] *
                                config["batch"]["grad_accum_steps"] * run.spec["dims"]["seq_len"]
                                if "config" in locals() else 0,
                                "nonfinite": True,
                            }
                            if exc.where == "validation loss":
                                payload["val_loss"] = None
                            try:
                                writer.metrics(payload)
                            except BaseException as metrics_error:
                                _add_secondary(exc, "non-finite metrics reporting", metrics_error)
                        if not terminal_written and not getattr(exc, "_trainer_control_reported", False):
                            # A critical call may have raised after the terminal bytes
                            # reached disk. Never append a record after a durable terminal.
                            try:
                                durable_history = _event_history(run_dir / "events.jsonl")
                                terminal_written = any(
                                    event["attempt"] == attempt and event["type"] in
                                    {"run.completed", "run.stopped", "run.failed"}
                                    for event in durable_history)
                                if not terminal_written:
                                    closed = {event["payload"]["cmd_id"] for event in durable_history
                                              if event["type"] == "control.completed"}
                                    open_ids = set(open_command_ids)
                                    open_ids.update(
                                        event["payload"]["cmd_id"] for event in durable_history
                                        if event["type"] == "control.ack" and
                                        event["attempt"] == attempt and
                                        event["payload"]["result"] == "applied" and
                                        event["payload"]["cmd_id"] not in closed)
                                    open_ids.difference_update(closed)
                                    # A complete checkpoint proves checkpoint_now even
                                    # when its completion batch was not fully durable.
                                    for event in durable_history:
                                        if (event["type"] == "control.ack" and
                                                event["attempt"] == attempt and
                                                event["payload"]["command"] == "checkpoint_now" and
                                                event["payload"]["cmd_id"] in open_ids):
                                            for candidate in list_checkpoints(run):
                                                try:
                                                    info = verify(candidate, run=run)
                                                except CheckpointError:
                                                    continue
                                                if info.manifest["step"] == event["payload"]["step"]:
                                                    open_ids.discard(event["payload"]["cmd_id"])
                                                    break
                                    open_command_ids[:] = sorted(open_ids)
                            except BaseException as history_error:
                                _add_secondary(exc, "terminal-history inspection", history_error)
                            if not terminal_written:
                                failed_event = ("run.failed", self._failure_payload(exc, step))
                                completions = [("control.completed", {"cmd_id": cmd_id,
                                                "outcome": "abandoned"}) for cmd_id in open_command_ids]
                                try:
                                    writer.critical(failed_event, *completions)
                                    terminal_written = True
                                except BaseException as report_error:
                                    _add_secondary(exc, "run.failed reporting", report_error)
                    raise
                finally:
                    cleanup_errors = []
                    if signal_installed:
                        try:
                            restore_signal_handlers()
                        except BaseException as cleanup_error:
                            cleanup_errors.append(("signal restoration", cleanup_error))
                    if writer is not None:
                        try:
                            writer.close()
                        except BaseException as cleanup_error:
                            cleanup_errors.append(("EventWriter close", cleanup_error))
                    if cleanup_errors:
                        if failure is not None:
                            for label, cleanup_error in cleanup_errors:
                                _add_secondary(failure, label, cleanup_error)
                        else:
                            primary_cleanup = cleanup_errors[0][1]
                            for label, cleanup_error in cleanup_errors[1:]:
                                _add_secondary(primary_cleanup, label, cleanup_error)
                            raise primary_cleanup
                return RunResult(run_dir, run_id, attempt, result_state, step, final_checkpoint,
                                 last_metrics, tuple(warnings))
        except BaseException as exc:
            if failure is not None and exc is not failure:
                _add_secondary(failure, "runtime/lifecycle cleanup", exc)
                primary_error = failure
            else:
                primary_error = exc
            self._attach_identity(primary_error, run_dir, run_id)
            if primary_error is exc:
                raise
            raise primary_error from exc
        finally:
            release_errors = []
            if lock_acquired and lock is not None:
                try:
                    lock.release()
                except BaseException as cleanup_error:
                    release_errors.append(("RunLock release", cleanup_error))
            try:
                _PROCESS_GUARD.release()
            except BaseException as cleanup_error:
                release_errors.append(("process Trainer guard release", cleanup_error))
            if release_errors:
                if primary_error is not None:
                    for label, cleanup_error in release_errors:
                        _add_secondary(primary_error, label, cleanup_error)
                else:
                    primary_cleanup = release_errors[0][1]
                    for label, cleanup_error in release_errors[1:]:
                        _add_secondary(primary_cleanup, label, cleanup_error)
                    self._attach_identity(primary_cleanup, run_dir, run_id)
                    raise primary_cleanup

    @staticmethod
    def _publish_captured(writer, capture, *, suppress=False):
        if not capture.events:
            return
        try:
            writer.critical(*capture.events)
        except Exception:
            if not suppress:
                raise

    @staticmethod
    def _emit_failure(writer, exc, step):
        writer.critical(("run.failed", Trainer._failure_payload(exc, step)))

    @staticmethod
    def _failure_payload(exc, step, cmd_id=None):
        message = str(exc)[:4096]
        payload = {"step": step, "exit_code": _exit_code(exc), "error_code": _error_code(exc),
                   "message": message, "cmd_id": cmd_id}
        trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        if trace:
            payload["traceback"] = trace[-65536:]
        if _error_code(exc) == "E_OUT_OF_MEMORY":
            payload["message"] = (message + " Try reducing the micro-batch size.")[:4096]
        return payload

    @staticmethod
    def _attach_identity(exc, run_dir, run_id):
        try:
            exc.run_dir = run_dir
            exc.run_id = run_id
        except Exception:
            pass


class _PreflightError(Exception):
    def __init__(self, error):
        self.error = error
        super().__init__(str(error))
