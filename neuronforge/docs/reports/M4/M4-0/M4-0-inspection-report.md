# M4-0 Repository Inspection and Technical Verification

Date: 2026-12-21
Repository: `C:\Users\KIIT0001\Desktop\Neuron\neuronforge`
Scope: read-only M4-0 inspection; no M4 implementation.

## 1. Executive summary

The repository contains the revised M4 specification and the M0–M3 Python implementation. The actual implementation confirms the M1 ModelSpec, M2 read-only dataset, M3 event/checkpoint/run, and M3 process-local Trainer foundations. It does not contain an M4 worker, status inspector, heartbeat writer, FileControl, `neuronforge` CLI, or process identity module.

The full current Windows suite passed: **933 passed, 8 skipped, 0 failed**. The full-suite run also exercised existing real Windows CTRL_BREAK and two-process RunLock tests. It did not verify detached worker survival, FileControl, heartbeat ownership, or process-tree behavior.

M4 planning can proceed after two explicit design clarifications:

1. The specification’s R1–R9, D1–D10, F1–F18 and W1–W9/W11/W13/W14 labels are not defined as enumerated requirements in the repository specification. Section 15 references them without giving a mapping. The M4-0 assumption register and probes therefore cannot be audited or reported by those identifiers as written.
2. FileControl needs a defined Trainer completion/recovery seam. Current Trainer consumes `drain()` batches but has no operation for a backend to learn that a command’s completion event was durably appended and then move its file to `control/done/`. ADR-0013 intentionally deferred a generic `poll()/done()` protocol. The M4 spec must approve a narrow M4 seam before M4-3/M4-4 implementation.

**M4-0 exit assessment: READY WITH SPECIFICATION AMENDMENTS.** This is readiness to prepare implementation and verification plans after those clarifications; it is not authorization or readiness to implement M4.

## 2. Repository and environment baseline

- Branch: `main`
- HEAD: `ae8cd6e8cc732ca39c82e091f8c4025da135e02d`
- OS: Windows 11, build `10.0.26100-SP0`, AMD64
- Python: 3.14.4 (`C:\Python314\python.exe`)
- Other Python installations reported by `py -0p`: 3.12 and 3.11.
- PyTorch: 2.13.0+cpu
- NumPy: 2.5.1
- safetensors: 0.8.0
- psutil: not installed
- `rustc` and `cargo`: not found on PATH
- `neuronforge`: editable installation, version 0.0.0; tests configure `pythonpath = ["."]`.
- `pyproject.toml`: Python `>=3.12`; core dependencies `rfc8785>=0.1.4`, `jsonschema>=4.23`; optional extras `torch`, `data`, `hf-tokenizers`, and `dev`. There is no CLI entry point and no psutil dependency.
- Test configuration: pytest test path `tests`; documented in `docs/testing.md`.

Read-only worktree baseline, before this report was created:

- Modified: `docs/specs/M3-training-engine.md`.
- Untracked existing M3 files: `docs/adr/0013-m3-linear-trainer-lifecycle.md`, `docs/specs/M4-runtime-and-cli.md`, `python/neuronforge/{checkpoint,events,runs,training}/`, M3 schemas/fixtures/tests, and root `.claude/` plus `.tmp-m3-7-*` artifacts.
- No changes were made to those paths. The only persistent file created by this M4-0 task is this report.

M3 acceptance reports requested by the M4 spec were not found in `docs/reports`; prior results in the conversation are context, not repository evidence.

## 3. Full regression result

Exact command:

```text
python -m pytest -q -rs -p no:cacheprovider --basetemp .tmp-m4-0-regression
```

Result: **933 passed, 8 skipped, 0 failed, 0 deselected in 165.94s**. No warning summary was emitted.

Skip reasons (`-rs`):

- Checkpoint symlink validation: Windows account lacks symlink privilege (`WinError 1314`).
- One crash-recovery case: Linux only.
- Three Kaggle symlink cases: Windows privilege limitation.
- Arbitrary byte filenames: Windows filesystem limitation.
- FIFO case: POSIX only.
- Run symlink case: Windows account lacks symlink privilege.

The task-created pytest temporary directory was removed after the run. The suite did not alter product code or existing run data.

The full suite includes `tests/test_training_trainer.py::test_windows_ctrl_break_stops_checkpoints_and_resumes_in_fresh_process` and `tests/test_training_runs.py::test_two_process_lock_contention_and_automatic_release_after_termination`; both passed as part of the run. This is evidence for those narrow tests only, not for M4 detached launches or whole process trees.

## 4. M0–M3 contract verification

| Area | Actual repository evidence and behavior | M4 implication | Status |
|---|---|---|---|
| Run-directory format | `docs/formats/run-directory.md` and ADR-0001 define `run_format: 1`; immutable metadata/spec/config; one writer per file; `events.jsonl`, `heartbeat.json`, `control/{tmp,commands,done}`, checkpoints, logs and inspections. `runs/create.py:create_run` publishes metadata last; `open_run` validates snapshots without modifying run files. | M4 worker must own event, heartbeat, checkpoint and processed-file writes. Observer must not repair or mutate run data. | VERIFIED |
| Events | `events/writer.py:EventWriter` owns one writer thread, sequence numbers and append; `critical(*events)` orders event records and waits for fsync. `events/recovery.py:repair_event_log` repairs a torn tail and refuses terminated-record corruption. | Status reader must be separate and read-only; it must not call repair. Existing sequence is contiguous after repair, but no reader-side tail API exists. | VERIFIED (writer/recovery); PARTIALLY VERIFIED (observer reader absent) |
| Event identity | `schemas/event.v1.json` permits `worker_pid` in `run.started` but does not require it. `Trainer._lifecycle` writes `worker_pid=os.getpid()` on every current `run.started` (`trainer.py:342–345`). Event envelope carries `run_id`, `attempt`, `seq`, timestamp. | The heartbeat ownership rule works for events generated by this Trainer. Historical/imported records without PID must remain unproven. | VERIFIED for current Trainer; schema field optional |
| SQLite | `schemas/sql/0001_init.sql` defines rebuildable `runs`, `metrics`, `checkpoints`, and `event_offsets` tables. There is no runtime SQLite index implementation in `python/neuronforge`. ADR-0001 says CRASHED/LOST conclusions belong in supervisor/index/API, not run directory. | M4 explicitly excludes SQLite and should derive local status from files. This is consistent with the run-directory source of truth, while M0 still defines a future rebuildable index schema. | VERIFIED |
| API/WebSocket | `schemas/openapi.yaml`, bundled OpenAPI, and `schemas/ws-frame.v1.json` exist. No server/API/WebSocket implementation was found in Python. | M4 should not add or imply a server; M5/Rust work remains separate. | VERIFIED |
| Model API | `model.py:DecoderLM.forward(self, ids)` takes int64 `[B,T]` and returns logits. `build(spec)` validates and initializes CPU FP32 model; constructor RNG is isolated with `torch.random.fork_rng`, and initialization uses a private generator. `check()` validates parameter names, aliases/tied weights, shapes, buffers and graph modules. | Worker can call M3 Trainer; no M1 change is needed for launch or status work. | VERIFIED |
| ModelSpec | `spec.py:compile_spec`, `validate_spec`, `structure` validate schema/fingerprint and compiler-derived graph/params. | Status inspector can trust run snapshots only after strict validation; it must not recompile/mutate snapshots. | VERIFIED |
| Dataset | `data/store.py:open_dataset(path, verify="metadata")` validates strict manifest, schema, fingerprint, file sizes and regular files. `verify="full"` rehashes token files. `Dataset.tokens` opens read-only NumPy memmaps; `windows` creates read-time fixed windows. | Status should use manifest metadata and avoid token loading. Worker/trainer can use existing dataset APIs. | VERIFIED |
| TrainConfig | `training/config.py:validate_config`, `TrainConfig.from_dict`, `for_epochs`, `validate_for`, `load` enforce schema, cross-fields, dataset fingerprint/window count and actual ModelSpec sequence length. | M4 should not duplicate training validation. | VERIFIED |
| Checkpoints | `checkpoint.list` lists step-named directories containing a manifest file; it does not itself establish integrity. `verify` checks structural exact file set, hashes, schemas and optional run compatibility. `latest` selects newest candidate and does not fall back after verification failure. `cleanup_orphans` mutates temp/manifestless dirs and is called under Trainer’s run lock. | Status inventory must distinguish candidate from verified checkpoint and must not call orphan cleanup. Corrupt newest candidate must remain visible as a blocker rather than be skipped. | VERIFIED |
| RunLock | `runs/lock.py:RunLock.acquire/release` uses nonblocking `msvcrt.locking` on Windows / `fcntl.flock` on POSIX. A leftover `run.lock` file is not ownership. | Observer must not acquire or probe it; use event and process identity evidence only. | VERIFIED |
| Runtime/RNG | `training/runtime.py:Runtime.guard` captures/restores Python, NumPy legacy and PyTorch CPU RNG plus thread/deterministic settings; private PCG64 is run state. CUDA is not touched. Other threads using global RNG during guard are explicitly unsupported. | M4 worker process isolates the Trainer lifecycle; heartbeat should not draw from run RNG. | VERIFIED |
| Trainer lifecycle | `Trainer(run, control=None, dataset_dir=None)`, `fit()`, `resume()`; one-shot instance and process-wide nonblocking guard. It locks run, repairs events, preflights, constructs model/optimizer/sampler, emits `run.started`, then trains; cleanup restores signal/runtime and releases locks. | Worker should call the public lifecycle once and report returned/error state; launcher must not duplicate freshness logic as authority. | VERIFIED |
| Control | `InProcessControl` only has `request_stop(checkpoint=True)`, `request_checkpoint(max_age_steps=0)`, `drain()`. `apply_batch` classifies pause/resume/stop/checkpoint and enforces M0 ordering/conflicts. Trainer calls `drain()` and `apply_batch`, but its effect path handles `stop` and `checkpoint` only (`trainer.py:518–582`). | Pause/resume backend support does not currently exist. M4-4 must add it and test no training/RNG/evaluation/checkpoint activity while paused. | PARTIALLY VERIFIED; current pause effect absent |
| Process identity | No `neuronforge.runs.probe` exists; psutil is not installed. `heartbeat.v1` already requires PID and `process_start_time`, with detach mode. | R3/R4 process identity policy is design-only and cannot be claimed tested. | NOT VERIFIED |

## 5. M4 R1–R9 assumption audit

The M4 spec has no literal R1–R9 labels; the mapping below follows its topic order (sections 4–12). Labels are therefore report-local, not source identifiers.

| Assumption/topic | Finding | Status | Evidence / required action |
|---|---|---|---|
| R1 fresh/resume classification | The listed history cases are generally implementable from repaired event prefix, checkpoint candidate/verification state, and liveness. `Trainer.fit()` permits only a fresh history or known preflight failures; `resume()` requires a candidate and rejects invalid latest without fallback. Status inspector is absent. | PARTIALLY VERIFIED | M4 spec §4; `trainer.py:230–320`; `checkpoint/__init__.py:30–52, 280+`. Specify how a corrupt manifest-bearing latest candidate is distinguished from no checkpoint; do not silently skip it. |
| R2 Trainer integration | Current M3 control supports stop/checkpoint only; pause/resume command classification exists but Trainer ignores those effects. | CONTRADICTED (if interpreted as existing pause support) | `control.py:18–92, 104–128`; `trainer.py:518–582`. M4-4 is a real behavior addition, not only an adapter change. |
| R3 psutil/process identity | psutil absent; no probe module or implementation. PID reuse protections are specified in heartbeat schema/ADR but not exercised. | NOT VERIFIED | `pyproject.toml`; `schemas/heartbeat.v1.json`; `docs/adr/0006-detached-workers.md`. Install only at a later authorized M4 stage. |
| R4 Windows lifecycle | Windows CTRL_BREAK and RunLock process-death tests passed in the full suite. No M4 worker/detached launcher, breakaway/job-object, terminal-close or process-tree implementation/test exists. | PARTIALLY VERIFIED | `tests/test_training_trainer.py:854–938`; `tests/test_training_runs.py:221–242`; `docs/adr/0006-detached-workers.md` explicitly says Windows path unrun. |
| R5 observer lock probes | RunLock has an OS lock handle; lock probing would acquire/release and is prohibited. | VERIFIED | `runs/lock.py:17–63`; M4 spec §7. No observer should use it. |
| R6 event-derived heartbeat | Current `run.started` includes PID and event envelope has attempt/seq. `heartbeat.v1` has PID/start time. No heartbeat writer or read-only event-tail reader exists. `repair_event_log` mutates and is inappropriate for observers. | PARTIALLY VERIFIED | `trainer.py:342–345`; `event.v1.json`; `heartbeat.v1.json`; `events/recovery.py:50–85`. A 64 KiB tail cannot prove historical continuity without a trusted boundary; full scan is required when continuity is not anchored. |
| R7 FileControl | M0 schema, state machine and journal recovery exist. File transport, command file parsing/publication, done movement and Trainer completion callback do not. | PARTIALLY VERIFIED | `control-command.v1.json`; `control.py`; `recover_command_journal` at `recovery.py:87+`; `trainer.py` currently calls recovery with `pending=[]`. Define how durable completion authorizes movement. |
| R8 CLI/project | No `neuron.json`, CLI module, console entry point or worker exists. `argparse` can be added without a dependency; package currently has no scripts table. | NOT VERIFIED | `pyproject.toml`, Python file inventory. M4 must add CLI/worker files in later stages. |
| R9 probes | Existing regression covers some Windows lock/CTRL_BREAK behavior. Detached lifecycle, file control, heartbeat, process identity and W-labeled matrix are not covered. | PARTIALLY VERIFIED | Existing tests named above. M4 §15 references W/F labels without defining them. Publish a concrete probe-name-to-test mapping before relying on those gates. |

### F1–F18 and W labels

The specification’s §15 references F1–F18 and Windows W1–W9, W11, W13, W14 but does not define these IDs or their expected setup/outcome. The §4 table supplies history examples but no F-number mapping; §11 lists Windows spike topics but no W-number mapping. **These exact probes are UNVERIFIABLE by identifier.** The report does not claim they were executed. The full suite’s named CTRL_BREAK and lock tests are the only relevant executed Windows probes in this M4-0 run.

## 6. D1–D10 decision audit

There is no D1–D10 decision list in the repository copy of `M4-runtime-and-cli.md`. Section 17 contains an unnumbered proposed-baseline table (CLI name, project file, process inspection, CLI framework, Trainer changes, heartbeat, lock probing, interrupted run, Windows launch, scope and completion claim). The table is auditable by wording, not D identifier. All those entries are proposed/approved design baselines, not implemented facts. The concrete current facts are:

- No CLI, project config, worker, process probe, heartbeat writer or FileControl exists.
- M3 has an existing process guard and RunLock, and event-derived PID evidence.
- Pause/resume is not implemented in Trainer.
- Windows detached launch/job behavior remains untested.

If “D1–D10” refers to another decision register, that source document was not present; provide it or add explicit IDs in an approved documentation clarification before the next gate.

## 7. Windows process-lifecycle probe results

| Probe | Hypothesis/setup | Observed result | Assessment |
|---|---|---|---|
| CTRL_BREAK | Existing synchronized child in a new process group receives CTRL_BREAK; Trainer should stop gracefully, checkpoint and allow fresh-process resume. | Existing test `test_windows_ctrl_break_stops_checkpoints_and_resumes_in_fresh_process` passed as part of full suite. | Verified for that test harness only. It is not detached-worker or terminal-close evidence. |
| RunLock contention/death | One child holds run lock; second cannot acquire; process termination releases OS lock. | Existing `test_two_process_lock_contention_and_automatic_release_after_termination` passed in full suite. | Verified for same-run Windows lock behavior. Distinct-run behavior is separately covered by M3-9 prior evidence, not a new M4 probe here. |
| Detached launch / parent exit | M4 worker survives launcher exit. | Not run; `neuronforge.worker` does not exist. | Not verified; requires M4-5 and a dedicated isolated process probe. |
| Creation flags, job breakaway, terminal closure, process tree | Validate exact Windows lifetime policy. | Not run; no worker launcher and no defined W-label mapping. | Blocked until M4-5 and named W probe matrix. |
| SIGTERM translation / console versus non-console | Validate worker signal semantics under launch mode. | Not separately tested. | Not verified. Existing CTRL_BREAK test is narrower. |
| Venv interpreter/PID identity | Spawner and worker identity are distinguished. | No psutil or worker identity implementation. | Not verified. |

No unrelated process was terminated. The full suite did terminate only its own isolated RunLock-holder child as part of the named test.

## 8. Event and checkpoint recovery findings

- Event append has a single writer, monotonic contiguous `seq`, attempt envelope, critical fsync and bounded queue (`events/writer.py:39–56, 194–258`).
- M0 recovery repairs only bytes after last newline and refuses mid-file corruption (`events/recovery.py:16–85`). It is intentionally mutating; status/log observers need a read-only parser.
- A complete event prefix can include an un-fsynced record after process death; ADR-0004 requires fsync during worker startup before acting on recovered records.
- `checkpoint.list()` is a candidate listing based on step directory plus manifest presence. `verify()` performs hostile-input/hash/schema/run checks. `latest()` does not fallback after verification failure. Status must retain a corrupt newest candidate as a failure reason rather than call an older one “latest valid” and offer resume.
- `cleanup_orphans()` deletes temporary or manifestless directories. It is called by Trainer after run lock acquisition and must not be called by an observer.
- M0 heartbeat schema exists and requires `pid`, `process_start_time`, `attempt`, `last_seq`, state and `detach`. There is no heartbeat writer. The current Trainer’s `run.started.worker_pid` is correct by code (`os.getpid()`), but schema optionality means readers must treat missing PID as unknown.

## 9. Trainer integration findings

Actual public APIs: `Trainer(run, control=None, dataset_dir=None)`, `fit() -> RunResult`, `resume() -> RunResult`; `RunResult` is frozen. `Trainer._lifecycle` is single-use, guarded process-wide, and acquires RunLock before event repair/preflight. It emits `run.started` then checkpoint reconciliations and training events. `run.failed`/terminal events are writer-owned.

M4-4 must make pause/resume real, not just add FileControl. Current flow drains once per optimizer-step boundary and calls `apply_batch`; pause/resume mutate the returned state/effects but no code waits while paused, no `run.paused`/`run.resumed` event is emitted there, and no `control.completed` is emitted for those applied effects. As written, feeding such a command would leave an applied journal promise unresolved. This is the strongest integration defect to account for in planning; it is within the explicitly authorized M4-4 scope, not a reason to alter M3 now.

The current Trainer does include a successful `run.started` PID. It restores handlers/runtime, closes writer, releases RunLock and process guard via cleanup paths. M4 worker should not wrap/replace those responsibilities.

## 10. psutil and process identity

psutil is not installed and is not a core dependency. `pyproject.toml` currently has no psutil extra. M4 §6 requires `psutil>=5.9` as core but lazy-imported and encapsulated in `neuronforge.runs.probe`; this is a future dependency change requiring an authorized implementation milestone. No process identity or termination operation was executed.

A safe design must treat PID as insufficient: use PID plus start time and verify command line, worker module and exact resolved run directory before force termination. `AccessDenied`, process inspection errors, absent psutil and ambiguous/remote host must fail closed as UNKNOWN. The M4 spec defines this policy, but there is no code evidence yet for Windows zombie/access-denied behavior.

## 11. Proposed M4 file boundaries

Likely new files, subject to later approved plans:

- Worker module and process launcher/identity probe (`neuronforge.worker`, `neuronforge.runs.probe`).
- Read-only event/status inspector and heartbeat writer.
- FileControl transport plus client publication/wait helper.
- CLI parser/entry point and project configuration reader.
- `run-status.v1` and `project.v1` schemas and 40+ hand-written status vectors.
- M4 tests/probes, including Windows-only process and file-sharing tests.

Reuse without changing M0–M3 contracts:

- `open_run`, ModelSpec/TrainConfig validation, Dataset, `Trainer.fit/resume`, EventWriter/recovery, checkpoint list/verify, RunLock, control command schema, heartbeat schema, event schema and existing control state machine.

Protected surfaces: M0 schemas/ADRs/event/checkpoint/run formats, M1 model/spec interfaces, M2 dataset/fingerprint API, and M3 Trainer/checkpoint/runtime contracts except the explicitly approved narrow M4 Trainer pause/control changes.

Dependency boundary: psutil is the only new runtime dependency stated by M4. `argparse`, subprocess and filesystem primitives are standard library. No Rust/API/SQLite runtime is in M4 scope.

Potential dependency direction: `runs.probe` and status inspection should not import Trainer/PyTorch; CLI read-only paths must avoid importing torch. Worker may import Trainer. FileControl should adapt command files into the existing command shape without implementing classification/effects. Trainer needs a documented completion notification seam to authorize file movement only after durable journal completion.

## 12. Specification discrepancies and required clarifications

1. Add explicit definitions/mappings for R1–R9, D1–D10, F1–F18 and W1–W9/W11/W13/W14, or remove the references. Current spec does not define these IDs.
2. Define the minimal FileControl-to-Trainer completion/recovery seam: command source, durable ack/effect/completion notifications, recovery of acknowledged IDs, and the exact point when files move to `done/`. ADR-0013 says no generic `poll()/done()` protocol, so an approved narrow adapter contract is needed.
3. Clarify that pause/resume Trainer integration is a required behavior addition because current Trainer ignores these effects and `InProcessControl` cannot submit them. T-B suggests this, but §5’s “only two additive changes” could be read as a small control-type seam; explicitly state the missing event/paused-loop semantics are in scope.
4. Specify what status inspection does when the newest manifest-bearing checkpoint is corrupt: retain it as the latest candidate and report blocked resume, while state remains event-derived; never skip to an older checkpoint.
5. M4 §15 calls for six differential baseline scenarios but does not state whether M4-0 should produce saved byte-comparison artifacts before M4-4 or whether the acceptance comparison is performed only after M4 implementation. The current repository has no M4 status/differential harness.
6. Make the 40+ status vector source and expected schema complete before M4-1; the current spec requires the count but contains no actual vectors.

## 13. Missing evidence and external verification

- Detached worker survival after CLI/launcher exit; Windows process creation flags, job breakaway, terminal closure and process-tree behavior.
- psutil identity/start-time/PID-reuse, permission and zombie cases.
- FileControl atomic publication and all M0 command crash boundaries.
- Read-only event tail parsing and concurrent reads.
- Heartbeat ownership, stale heartbeat and startup handshake.
- M4 pause/resume Tier 0 and no-control differential comparisons.
- F/W-labeled probe matrix definitions.
- Linux and macOS behavior; Rust interoperability; required PyTorch 2.10/2.14/2.16 matrix.
- M3 acceptance reports in repository (not present).

## 14. Recommended implementation-stage dependencies

1. Approve the identifier mapping and FileControl completion/recovery seam before implementation.
2. M4-1: pure status derivation, read-only event parser, schemas and vectors; verify no mutation on torn/corrupt logs.
3. M4-2: heartbeat writer using verified event ownership and atomic replace semantics.
4. M4-3: FileControl/client transport and durable command-file movement protocol, with M0 journal crash tests.
5. M4-4: Trainer pause/resume and structural FileControl adapter; run differential/Tier 0 gate.
6. M4-5: worker/launcher/identity/termination only after Windows process/job experiments and psutil availability.
7. M4-6–8 CLI/doctor, ensuring read-only commands avoid importing torch.
8. M4-9 cross-stage/end-to-end acceptance and platform-labelled results.

Stages M4-1/M4-2/M4-3 are independently described in the spec, but their ownership interfaces should be agreed before parallel work to avoid status/worker/FileControl cycles.

## 15. Requirement matrix

| Requirement | Status | Evidence | Required action |
|---|---|---|---|
| R1 history classification | PARTIALLY VERIFIED | M4 §4; M3 Trainer and checkpoint APIs | Add status inspector and corrupt-latest handling tests |
| R2 Trainer integration/pause | CONTRADICTED as existing behavior | Trainer only handles stop/checkpoint effects | Implement pause/resume under M4-4 after seam clarification |
| R3 psutil identity | NOT VERIFIED | psutil absent; no module | Add dependency/module only in approved M4 stage and test edge cases |
| R4 Windows process lifecycle | PARTIALLY VERIFIED | CTRL_BREAK and RunLock tests pass; no worker | Execute W matrix before M4-5 |
| R5 no observer lock probing | VERIFIED | RunLock is stateful OS lock | Keep inspector read-only; no lock probing |
| R6 event-derived heartbeat | PARTIALLY VERIFIED | PID/event fields exist; no reader/writer | Implement read-only scanner and heartbeat after ownership proof |
| R7 FileControl | PARTIALLY VERIFIED | M0 schema/recovery exists; file transport absent | Clarify completion/recovery/move seam |
| R8 CLI/project | NOT VERIFIED | No CLI, scripts, project config | Plan later CLI stages; keep read-only imports torch-free |
| R9 probes | PARTIALLY VERIFIED | Two Windows tests passed; other probes absent/IDs undefined | Define and execute named probe matrix |
| Six differential baselines | NOT VERIFIED | No M4 comparison harness/artifacts | Clarify baseline timing and preserve comparison outputs |
| F1–F18/W labels | NOT VERIFIED | Identifiers referenced without definitions | Add mapping or remove opaque references |
| D1–D10 audit | NOT VERIFIED | No numbered D decision list in spec | Supply source register or assign stable IDs |
| Full M0–M3 regression | VERIFIED | 933 passed, 8 skipped, 0 failed | Keep platform skips explicit |

## 16. Final M4-0 exit assessment

**READY WITH SPECIFICATION AMENDMENTS.** Planning can proceed after the opaque probe/decision identifiers are mapped and the FileControl durable-completion/file-movement seam is approved. M4 implementation is not authorized by this report. Detached worker behavior, process identity, heartbeat, FileControl, pause/resume, CLI, and cross-platform gates remain unverified or unimplemented as identified above.
