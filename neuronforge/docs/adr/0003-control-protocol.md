# ADR-0003: Control protocol
Status: **conditionally approved** (18 December 2026). Final approval waits on Windows and macOS CI and owner review of the crash-recovery fix below.

**How is ordering deterministic?** One consumer decides. The worker holds an OS file lock on `run.lock` for its lifetime, so a run never has two consumers. At each optimizer-step boundary (at most every 200 ms, and while paused) it lists `control/commands/`, sorts that batch by `cmd_id` (a ULID), and gives each command a `ctl_seq`. **`ctl_seq` is the authoritative order**, not client clocks. ULIDs only break ties inside one scan; a command seen in a later scan is later, even with an older ULID.

**Publishing.** Write `control/tmp/<cmd_id>.json`, then rename into `control/commands/`. A reader never sees a partial file.

**Classification**, first match wins:

| Check | Result |
|---|---|
| Fails schema, or file name differs from `cmd_id` | `invalid` |
| `cmd_id` already acknowledged | `duplicate` |
| Older attempt / newer attempt | `stale` / `rejected` |
| `expires_at` has passed | `expired` |
| Run is STOPPED, COMPLETED or FAILED | `rejected` |
| Run is STOPPING | `stop` is `noop`; others `rejected` |

**Conflicts in one batch**

1. `stop` beats everything, wherever it sorts. Several stops merge, and a checkpoint is taken if any of them asked for one.
2. Otherwise the last `pause` or `resume` wins and earlier ones are `superseded`.
3. `checkpoint_now` requests coalesce into one. If a checkpoint within `max_age_steps` exists (default 0, meaning this exact step), it is reused.

**Transitions**

| State | pause | resume | stop | checkpoint_now |
|---|---|---|---|---|
| RUNNING | PAUSED | noop | STOPPING | checkpoint |
| PAUSED | noop | RUNNING | STOPPING | checkpoint |
| STOPPING | rejected | rejected | noop | rejected |
| Terminal | rejected | rejected | rejected | rejected |

Commands are not read during STARTING. They wait for the first step boundary; force-kill is the way out before then.

## Command journal and crash recovery
`events.jsonl` is the journal. An `applied` ack is a promise, and `control.completed` closes it.

**Write order.** Each row is one append followed by an fsync. Effects happen between rows.

| | pause, resume | checkpoint_now | stop |
|---|---|---|---|
| 1 | `control.ack` | `control.ack` | `control.ack` |
| | *effect* | *write checkpoint* | |
| 2 | `run.paused` or `run.resumed`, then `control.completed` | `checkpoint.saved`, then `control.completed` | `run.stopping` |
| | | | *leave the training loop, write checkpoint if asked* |
| 3 | | | `checkpoint.saved`, if a checkpoint was written |
| 4 | | | `run.stopped`, then `control.completed` |
| last | Move the file to `control/done/` | Same | Same |

A shared append is **not atomic**. A crash can keep the first record and lose or tear the second. So the order inside it is fixed: the effect's own event first, `control.completed` second. The reverse could claim a stop that never became visible.

**Failure.** A `stop` or `checkpoint_now` whose checkpoint cannot be written ends the run. The last append is then `run.failed` with this `cmd_id`, followed by `control.completed` with `failed`.

If the run fails for any other reason while a command is open, the last append is `run.failed` with `cmd_id: null`, followed by `control.completed` with `abandoned`. An unrelated failure says nothing about the command.

**Correlation.** `run.paused`, `run.resumed`, `run.stopping`, `run.stopped` and `run.failed` must carry `cmd_id`. It is `null` when no command was the cause: a signal, a notebook interrupt, or an ordinary training failure. On `run.failed` it is set only when carrying out that command is what failed; happening at the same time is not enough. Leaving it out is a schema error.

**Recovery.** After log repair and before reading new commands, the next attempt closes each open promise with `reconciled: true`:

| Command | `done` if | `failed` if |
|---|---|---|
| stop | `run.stopping`, then `run.stopped` | `run.stopping`, then `run.failed` |
| pause, resume | `run.paused` or `run.resumed` | `run.failed` |
| checkpoint_now | A complete checkpoint exists at the ack's step | `run.failed`, even if files exist |

Every event named here must follow the ack, carry exactly its `cmd_id`, and belong to its attempt. The first proof wins. Without proof the outcome is `abandoned`.

Then it moves files whose `cmd_id` was already acknowledged to `control/done/`. Remaining files name an older attempt, so they become `stale`. Recovery appends before it moves, so it can itself crash and be repeated.

**An abandoned command is never re-run.** Someone has since chosen to resume the run, so an old stop may no longer be wanted. `abandoned` means "not confirmed". A stop can be abandoned after its final checkpoint was written, because the run never recorded that it stopped.

**Reading the log before any recovery.** A stopped run may never get another attempt, so nobody may ever write the missing `control.completed`. Clients and the daemon must apply the table above themselves and must not write to the log.

| Client sees | Meaning |
|---|---|
| No ack, run ended | Never applied |
| Ack other than `applied` | Final answer, nothing more will happen |
| `applied`, then the proof in the table above | Done or failed, even without `control.completed` |
| `applied`, no proof, run active | In progress |
| `applied`, no proof, worker dead or run failed with another or `null` id | Not confirmed |
| `control.completed` | Final answer |

**History.** Version 1 had no `control.completed`, so a crash after the ack lost the command. Version 2 added it but marked a stop `abandoned` even when `run.stopped` had survived, and pause and resume had the same fault. Its tests missed this because they modelled every command as one opaque effect with indivisible writes. Version 3 fixed that but ignored `run.failed`, so a stop or checkpoint known to have failed was reported as `abandoned`.

**Attempts.** After taking the lock and recovering the log, the worker uses last attempt + 1 and publishes it in `heartbeat.json`. Clients copy it from there. If a run ends with a command unacknowledged, that command was not applied.

**Evidence**, Linux only:

- 20 hand-written ordering vectors, plus an exhaustive check of every 1 to 3 command batch from four states in every file order.
- 27 hand-written recovery vectors in `tests/fixtures/journal-vectors.json`, including wrong, missing and `null` ids and ids from another attempt.
- `tests/test_crash_recovery.py` follows the write order above on a real byte log. It crashes every command at every byte and between all actions, as a killed process and as a power cut.
- For stop, six named crash points in each of three endings (stopped, failed because of the stop, failed for another reason) are combined with a crash at every byte of recovery, before and after its fsync. The command is closed exactly once, effects never repeat, and a retry is refused.
- A real process is ended between `run.stopped` or `run.failed` and `control.completed`, and inside the second record.
- Each earlier recovery logic was run against the tests written for its fix and failed: version 2 in 13 tests, version 3 in 10.
