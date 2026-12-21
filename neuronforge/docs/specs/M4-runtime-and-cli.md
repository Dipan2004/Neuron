# NEURON M4 — Local Runtime and CLI Specification

**Version:** 1.0  
**Date:** 21 December 2026  
**Status:** Proposed — M4-0 only authorized initially  
**Verification target:** Windows first; Linux and macOS remain unverified.

## 1. Objective

M4 introduces a dependable local runtime and CLI for launching, observing, controlling, stopping, and restarting real CPU training jobs.

A training worker must be able to continue after the CLI process exits. The architecture must also allow the future M5 Rust core to supervise Python workers without importing PyTorch or replacing the worker implementation.

M4 builds on M0–M3. It does not replace their functionality.

## 2. Architectural principles

1. **Worker ownership:** The worker is the only writer of lifecycle events, heartbeat, checkpoints, run lock, and processed-command files.
2. **Autonomous execution:** The launcher starts the worker; it does not own the worker's lifetime.
3. **Read-only observers:** Status and inspection commands never repair event logs, write heartbeat, acquire run locks, or modify checkpoints.
4. **Run-directory source of truth:** No server or SQLite database is required.
5. **Event-proven effects:** A command request is not proof that an effect occurred. Existing M0/M3 acknowledgement and completion semantics remain authoritative.
6. **Contract preservation:** Existing M0 schemas and ADRs, M1 model interfaces, M2 dataset formats, and M3 training/checkpoint contracts remain protected.
7. **No silent compensation:** If a pre-check disagrees with the Trainer, report the disagreement. Never silently switch between `fit()` and `resume()`.
8. **Platform honesty:** Windows-only verification must be labelled as such.

## 3. Scope

### Included

- Python worker entry point.
- Foreground and detached process launching.
- Process identity verification.
- Event-derived heartbeat.
- Read-only run status and `next_action` derivation.
- `run-status.v1` and `project.v1` schemas.
- File-backed control transport using existing M0 `control-command.v1`.
- Additive Trainer pause/resume integration.
- CLI commands: `init`, `doctor`, `train`, `run list`, `run status`, `run start`, `run stop`, `run pause`, `run resume`, `run checkpoint`, and `run logs`.
- Verified force termination.
- Human-readable and JSON output.

### Excluded

- Rust daemon, API, WebSockets, SQLite, or Studio.
- Python web server.
- GPU, CUDA, AMP, distributed, or multi-host training.
- Data preparation, evaluation, export, import, and delete commands.
- Automatic restart or retry.
- New event types or a replacement control state machine.
- Progress hook unless explicitly approved after M4-0.

## 4. Fresh-run and resume rules

`next_action` is a pure, read-only pre-check. The Trainer remains authoritative.

Inputs:
- Valid event-log prefix.
- Manifest-complete checkpoint inventory.
- Worker liveness.

| Run history | State | Next action |
|---|---|---|
| Empty event log, no checkpoint | CREATED | `fit` |
| Only preflight failures, no `run.started`, no checkpoint | FAILED | `fit`, subject to M4-0 verification |
| Worker died before lifecycle event | Existing state | Same action as existing history |
| `run.started`, no checkpoint, worker dead | CRASHED | None |
| `run.started` and `run.failed`, no checkpoint | FAILED | None |
| Graceful stop without checkpoint | STOPPED | None |
| Graceful stop with valid checkpoint | STOPPED | `resume` |
| Valid checkpoint, worker dead, no terminal event | CRASHED | `resume` |
| Valid checkpoint, latest attempt failed | FAILED | `resume` |
| Corrupt newest checkpoint | State from event history | Trainer must reject; no fallback |
| Only temporary or manifest-less checkpoints | State from event history | Treat as no checkpoint |
| `run.completed` | COMPLETED | None |
| Worker alive | Event-derived state | None |
| Corrupt event log | LOST | None |
| Torn final event record only | Valid-prefix state | Same action as valid prefix |
| Checkpoint without `run.started` | Unclassified | None |

A run with `run.started` but no valid checkpoint cannot be silently restarted with `fit()`. The user must create a new run.

### Conformance testing

Test two separate contracts:

1. Status derivation must return the correct `state`, `next_action`, and `blocked_reason`.
2. The real Trainer must accept permitted operations and reject operations violating its own preconditions.

Do not require the Trainer to emit errors for conditions owned by the inspector, such as another process being alive or a corrupt event log detected before Trainer invocation.

Any disagreement between the pre-check and Trainer is a conformance failure.

## 5. Trainer integration

Only two additive changes are authorized.

### T-A — Control interface

If the current Trainer requires a concrete control class, allow the smallest structural interface change needed to accept FileControl.

Preserve existing method names and signatures. Do not introduce unrelated abstractions.

### T-B — Pause/resume

Pause and resume effects must use the existing state machine.

- Acknowledgement must be durable before the effect.
- Pause takes effect at the optimizer-step boundary.
- `run.paused` and `control.completed` follow existing ADR-0003 ordering.
- While paused, there must be no forward pass, sampler advance, RNG draw, optimizer call, evaluation, or time-triggered checkpoint.
- Resume records `run.resumed` and completion in the required order.
- Stop while paused follows the normal stop path.
- `checkpoint_now` while paused follows existing checkpoint proof rules.

FileControl must not independently decide command acceptance or effects.

### No-control compatibility

M3 behaviour without control must remain unchanged.

Before and after T-A/T-B, compare six scenarios:

1. Fresh complete training.
2. `checkpoint_now`.
3. Stop and resume.
4. Training failure.
5. SIGINT stop.
6. Dropout with gradient accumulation.

Compare all nine checkpoint state files byte-for-byte, event records after normalizing only approved nondeterministic fields, and checkpoint manifests excluding only `created_at`.

An idle FileControl must produce Tier 0-equivalent results to no control.

The full M0–M3 suite must pass.

### Pause/resume Tier 0 gate

Use a tiny dropout-enabled model, micro-batch 2, accumulation 2, AdamW, warmup-cosine schedule, clipping, CPU FP32, one thread, deterministic mode, and a 12-step run with an epoch boundary at step 8.

Pause at steps 1, 3, 4, 7, 8, and 11. Resume after at least three paused polls.

Required:
- Step-6 and final checkpoint files byte-identical to uninterrupted reference.
- Identical metrics.
- No training activity while paused.
- Unchanged caller RNG state.
- Valid event ordering and lifecycle grammar.

Additional tests cover checkpointing while paused, stopping while paused, repeated pause/resume, and time-based checkpoint intervals.

## 6. Process identity

Use `psutil>=5.9` as a core dependency, imported lazily and encapsulated in `neuronforge.runs.probe`.

Required operations:
- `self_identity()`
- `identity(pid, expected_start_time, ...)`
- `terminate(pid)` only after verification.

M3 imports and training must remain usable without importing psutil.

Identity results:

| Observation | Result |
|---|---|
| Process exists, is not zombie, and start time matches | ALIVE |
| Process absent, zombie, or start time differs | DEAD |
| Access denied, OS error, missing psutil, invalid identity, remote host | UNKNOWN |

UNKNOWN derives LOST and never permits force termination.

PID alone is never sufficient. Force-stop must verify PID, start time, command line, worker module, and exact run directory immediately before termination.

## 7. Heartbeat and event inspection

Heartbeat is derived from events. No progress hook or final heartbeat write is required.

### Ownership proof

The worker heartbeat thread remains inactive until it observes a complete, valid `run.started` event with:

- Matching run ID.
- Expected attempt.
- Sequence greater than the sequence observed at worker startup.
- `worker_pid` equal to the current process PID.
- Membership in the newest valid attempt.

M4-0 must verify that the existing M3 event contains the correct PID. If not, stop and request a design ruling.

### Heartbeat behaviour

After ownership proof:
- Poll the event log approximately every 0.5 seconds.
- Write heartbeat at least every 2 seconds.
- Update on lifecycle state changes.
- Never write a final heartbeat after Trainer completion.

Use the existing M0 heartbeat schema unchanged.

### Event-tail integrity

A bounded tail scan may be used for normal reads, but it cannot by itself prove historical integrity.

The reader must:
- Ignore an incomplete final line without repairing it.
- Validate complete records and sequence continuity.
- Establish a trustworthy starting boundary.
- Fall back to full scanning whenever the bounded region cannot prove the valid prefix.
- Detect mid-file corruption, gaps, duplicate sequence numbers, and invalid records.

Observers never repair `events.jsonl`.

### Liveness

- Heartbeat age over 6 seconds: advisory `not_responding`.
- Running without metrics for over 600 seconds: advisory `no_progress`.
- New attempt without heartbeat during a 10-second grace period: `identity_pending`.
- None of these flags independently authorizes termination.

Observers must never acquire `run.lock`. No lock probing is permitted.

M4 does not derive STARTING during the lock-held, pre-event interval.

## 8. FileControl

Reuse the existing M0 `control-command.v1` unchanged.

Directory layout:

```text
control/
  tmp/
  commands/
  done/
```

The CLI writes a temporary command file using exclusive creation, flushes it, and atomically replaces it into `commands/`.

FileControl:
- Lists and validates command files.
- Uses strict JSON and the existing schema.
- Rejects symlinks and non-regular files.
- Enforces a 16 KiB file limit.
- Processes at most 1,000 files per scan.
- Scans at optimizer-step boundaries and while paused.
- Uses the existing state machine for classification and effects.
- Moves completed files to `done/` only after the journal protocol permits it.

It must not implement its own acceptance, expiry, priority, or effect semantics.

### Crash recovery

Preserve ADR-0003 and M3 journal semantics.

Test process death:
- After command publication.
- After acknowledgement.
- Between acknowledgement and effect.
- After lifecycle effect but before completion.
- After checkpoint publication but before event proof.
- After completion but before file movement.

Ordered appends are not crash-atomic. Recovery must prove effects using existing events and checkpoint state. Never repeat an effect merely because a command file remains.

## 9. Run status contract

Use the ten existing M0 states:

`CREATED`, `STARTING`, `RUNNING`, `PAUSED`, `STOPPING`, `STOPPED`, `COMPLETED`, `FAILED`, `CRASHED`, `LOST`.

M4 does not derive STARTING.

Precedence:
1. Corrupt history gives LOST.
2. A terminal event in the newest attempt overrides live-process evidence.
3. No events gives CREATED.
4. The latest lifecycle event determines the event-derived state.
5. For a non-terminal attempt: ALIVE retains state, DEAD gives CRASHED, UNKNOWN gives LOST after the grace period.
6. Torn final line is ignored and flagged.

Add closed schema `run-status.v1`, with fields for run identity, state, attempt, step, last sequence, worker identity, latest checkpoint, pending commands, last failure, next action, blocked reason, flags, and observation time.

Do not invent a `trust` field value. M4-0 must verify its source in existing metadata; otherwise omit it or obtain an explicit schema decision.

Provide at least 40 hand-written status vectors. These become the language-neutral reference for M5.

## 10. CLI and project configuration

- CLI command: `neuronforge`.
- Framework: standard-library `argparse`.
- Project file: `neuron.json`, JSON only.
- Global options: `--json`, `--project DIR`.
- Run references accept run ID or run-directory path.

Commands:

```text
neuronforge init DIR
neuronforge doctor
neuronforge train --model F --dataset DIR --name N
neuronforge run list
neuronforge run status RUN
neuronforge run start RUN
neuronforge run stop RUN
neuronforge run pause RUN
neuronforge run resume RUN
neuronforge run checkpoint RUN
neuronforge run logs RUN
```

The CLI must not import PyTorch for read-only commands or for orchestration that does not need model execution.

`init` creates `neuron.json`, `datasets/`, `runs/`, `configs/`, and valid example model/train configs. It refuses non-empty directories and never overwrites.

With `--json`, stdout contains exactly one JSON document. Diagnostics go to stderr.

CLI exit codes:
- 0 success.
- 1 operation failure.
- 2 usage or invalid reference.
- 3 not found.
- 4 state conflict/rejected command.
- 5 timeout.
- 6 environment failure.

## 11. Launcher and Windows verification

Launch contract:

- argv uses `sys.executable -m neuronforge.worker`.
- No shell.
- stdin is DEVNULL.
- stdout/stderr append to `logs/worker.log`.
- Set `PYTHONUTF8=1` and `PYTHONUNBUFFERED=1`.
- cwd is project root.
- POSIX uses `start_new_session=True`.
- Windows uses tested detached/process-group/breakaway flags.
- If breakaway fails, use a verified job-bound fallback.
- Use an intermediate launcher only if process-tree experiments demonstrate it is necessary.

Startup handshake requires a newer `run.started` event and heartbeat proving the current worker identity. On timeout, report `E_STARTUP_TIMEOUT` and never kill the worker automatically.

### Mandatory Windows spikes

Before M4-5:
- Venv interpreter and PID identity.
- Worker survival after launcher exit.
- Process creation-flag matrix.
- Job-object and breakaway behaviour.
- UTF-8 stdout/stderr and concurrent logging.
- Real file-control polling.
- psutil identity accuracy.
- Atomic replace under concurrent reader.
- Event log concurrent reading.
- Cold-start timings.
- Ctrl+C/Ctrl+Break behaviour.
- Process-tree termination.

The process-tree test must test both a live launcher targeted by `taskkill /F /T` and terminal closure. Testing only after the launcher exits is insufficient.

Linux and macOS remain pending until actually tested.

## 12. Doctor

Seven checks:

1. Python version.
2. Package metadata and Torch import in a bounded subprocess.
3. Project filesystem write, atomic replace, fsync, and lock semantics.
4. Process identity and detached-launch survival.
5. WSL, UNC, long-path, and cloud-sync warnings.
6. Free disk space.
7. OS, CPU, and RAM information.

The detached probe must use a unique temporary identity, verify before termination, confirm termination, and clean up all artifacts. Never kill a process by PID alone.

## 13. Security

- Same-user local trust model.
- Validate run IDs and resolved paths.
- Reject symlinked run directories.
- Do not follow symlinks inside control directories.
- Strict JSON parsing and bounded file sizes/scans.
- No shell execution, network access, or secrets in command arguments.
- Force-stop only after fresh process identity verification.
- UNKNOWN identity always fails closed.

## 14. Testing and acceptance

Required test groups:

- At least 40 status vectors.
- Trainer precondition conformance.
- Observer read-only guarantees.
- Process identity edge cases.
- Heartbeat ownership and failure tests.
- FileControl tests using real files.
- Differential and Tier 0 pause/resume tests.
- Real process-kill crash recovery.
- Detached launch and startup handshake.
- End-to-end pause/resume/checkpoint/stop/restart.
- Simultaneous start and stop races.
- CLI golden output and exit-code tests.
- Full M0–M3 regression.

Acceptance requires:
1. M4-0 report and assumption register.
2. No silently worked-around refuted assumptions.
3. Windows acceptance suite green.
4. M0–M3 regression green.
5. Differential no-control gate passed.
6. Detached worker survives launcher exit.
7. Kill-and-restart is byte-identical to uninterrupted reference.
8. Status vectors published for M5.
9. Only new runtime dependency is psutil.
10. Linux, macOS, Rust interoperability, and untested PyTorch versions explicitly remain open.
11. ADRs reviewed.
12. Completion label: **Implemented, verified on Windows only**, if Windows is the only verified platform.

## 15. M4-0 — Repository inspection and probes

M4-0 is read-only. It must not implement product code or modify M0–M3.

Only throwaway probes under `tests/probes/m4/` and their JSON results may be added.

First record:
- Git commit and working-tree status.
- Python, OS/build, Torch, NumPy, safetensors, psutil versions.
- Actual full test-suite results.
- Six differential baseline scenarios.
- Exact commands and environmental workarounds.

The historical 933 passed / 8 skipped result is not assumed to be the current baseline.

Codex must inspect actual source and report:
- Packaging and dependencies.
- Trainer signatures and preconditions.
- Control state machine and in-process control API.
- Event writer and recovery APIs.
- Run creation/opening and RunLock.
- M1 compiler and M2 dataset APIs.
- TrainConfig validation and defaults.
- M0 schemas and ADRs.
- Existing process-kill and crash-injection tests.
- Previously reported implementation limitations.

Every assumption is labelled `CONFIRMED`, `REFUTED`, or `UNVERIFIABLE`, with file, symbol, line range, and evidence.

Required probes:
- Baseline and differential scenarios.
- F1–F18 run-history matrix.
- Stop-before-first-step behaviour.
- Current pause-effect behaviour.
- In-process control pause/resume classification.
- Windows W1–W9, W11, W13, W14.
- Windows lock semantics, informational only.
- `run.started.worker_pid` verification.

If an assumption is refuted, Codex reports it and stops at the relevant gate. It does not invent a workaround.

## 16. Implementation stages

| Stage | Responsibility |
|---|---|
| M4-0 | Inspection, probes, assumption register, baselines |
| M4-1 | Status derivation, event reader, inspector, schemas, vectors |
| M4-2 | Heartbeat writer |
| M4-3 | FileControl and client publication/wait |
| M4-4 | Trainer control-port and pause/resume integration |
| M4-5 | Worker, launcher, terminator |
| M4-6 | Read-only CLI |
| M4-7 | Launch and control CLI |
| M4-8 | Doctor |
| M4-9 | End-to-end acceptance and documentation |

M4-1, M4-2, and M4-3 may be developed independently after M4-0 if file ownership is separated. M4-4's final acceptance depends on M4-3 because it includes real FileControl testing. M4-5 depends on the verified worker/control contracts.

## 17. Product decisions

The proposed baseline is:

| Decision | Approved baseline |
|---|---|
| CLI name | `neuronforge` |
| Project file | `neuron.json` |
| Process inspection | Lazy, encapsulated psutil |
| CLI framework | argparse |
| Trainer changes | T-A/T-B only, gated |
| Heartbeat | Event-derived |
| Observer lock probing | Prohibited |
| No-checkpoint interrupted run | New run required |
| Windows launch | Evidence-driven detached/job-bound policy |
| Scope | No server, Rust, data prep, eval, export, or import |
| Completion claim | Windows-only until other platforms are tested |

Initial operational defaults:
- Heartbeat interval: 2 seconds.
- Heartbeat poll: 0.5 seconds.
- Stale heartbeat advisory: 6 seconds.
- Identity grace: 10 seconds.
- No-progress advisory: 600 seconds.
- Startup timeout: 60 seconds, tuned by measurements.
- Command wait: 120 seconds.
- Command expiry: 900 seconds.
- Force-stop grace: 30 seconds.

These are operational defaults, not lifecycle semantics.

## 18. Final authorization boundary

This specification authorizes **M4-0 inspection and probes only** until its report is reviewed and the subsequent stage gates are explicitly approved.

No M4 product implementation, no M0–M3 refactor, no unapproved schema mutation, and no Git staging, commit, or push is authorized by this document.