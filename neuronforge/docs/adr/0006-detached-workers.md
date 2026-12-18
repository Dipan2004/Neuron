# ADR-0006: Detached workers, including Windows
Status: **conditionally approved** (18 December 2026). Final approval waits on Windows and macOS CI.

**Spawn.** `[sys.executable, "-m", "neuronforge.worker", "--run-dir", path]`, no shell, stdin closed, stdout and stderr to `logs/worker.log`.

- POSIX: `start_new_session=True`.
- Windows: `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB`.

**What happens on Windows**

| Event | Worker |
|---|---|
| Terminal window closes | Survives. It has no console, so it gets no close event |
| Studio or server exits, crashes or restarts | Survives. The server finds it again from run directories |
| The launcher runs inside a job that kills members on close | Survives if breakaway is allowed |
| Same, but breakaway is refused (access denied) | Respawned without the flag and marked `job_bound`. Studio warns that closing the parent app may end training |
| Sign-out, shutdown, forced reboot | Dies. Resume from the last checkpoint |
| Sleep | Suspended. The heartbeat goes stale but the process is the same one, so it is not declared dead |

**Use the worker's own pid.** In a Windows virtual environment `python.exe` can be a launcher that starts the real interpreter, so the spawner's pid may be the wrong process. Trust only `heartbeat.json`.

**Liveness**, in this order:

1. Different host: state comes from the last event only (imported run).
2. The newest attempt has a terminal event (`run.stopped`, `run.completed`, `run.failed`): finished. It need not be the last line, because `control.completed` can follow it.
3. Same pid *and* start time alive: alive. With a stale heartbeat, show "not responding". Never auto-kill.
4. Otherwise `CRASHED`, or `LOST` if there is no readable heartbeat.

**Stopping.** Always through a control file. `terminate()` on Windows is a hard kill with no cleanup, so it is only the last step after a grace period. Manifest-last checkpoints make that safe.

**File sharing.** Replacing a file that a reader has open can fail on Windows. A failed heartbeat replace skips that beat. Checkpoint renames retry with backoff for up to 5 s, then exit 30.

**Linux limit.** Some systems kill all user processes at logout. A new session does not prevent that; `doctor` should mention it for SSH users.

**Evidence.** `tests/probes/test_detach.py` passes on Linux. **The Windows and macOS paths have not been run.** The CI job runs them on first push. The virtual-environment launcher note is from memory.
