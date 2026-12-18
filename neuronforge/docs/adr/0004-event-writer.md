# ADR-0004: Event writer ownership, recovery and failure
Status: **conditionally approved** (18 December 2026). Final approval waits on Windows and macOS CI. M3 must confirm the numbers in the product writer.

**Ownership.** One writer thread in the training worker assigns `seq` and appends to `events.jsonl`. Nothing else writes that file, including inspection workers and the server.

**Partial writes.** Events are encoded to whole lines and written unbuffered in append mode, looping on short writes. On start, after taking `run.lock`:

1. Everything after the last newline is torn. Save it to `events.torn-<attempt>.bin`, truncate, fsync. A final line without a newline is torn even if it parses.
2. Every terminated line must parse as strict JSON (UTF-8, finite numbers, no duplicate keys, integer `seq`) with `seq` contiguous from 1 and `attempt` non-decreasing. Otherwise the log is corrupt: refuse to append, exit 21, change nothing.
3. Fsync even if nothing was cut. A killed worker may have left complete records that are readable but not yet on disk, and recovery is about to act on them.
4. Continue at `last_seq + 1`.

Only a tail is ever discarded automatically. Damage in the middle means something other than a crash happened.

**Durability.** Flush to the OS every 250 ms. Fsync for critical events (`run.*`, `checkpoint.saved`, `control.ack`, `control.completed`). A killed process loses at most the unflushed window. A power cut can lose more, so a client cursor beyond `last_seq` gets a resync.

**Backpressure.** The queue is bounded. Metrics coalesce when it is full and a `telemetry.dropped` event records how many. Critical events wait at most 10 s.

**Writer failure.** Never retry an append after a failed write, because the tail may be torn.

1. The writer records the error and sets a failed flag, which the training thread checks at every step and in every queue wait.
2. Training stops at that boundary without a checkpoint. The usual cause is a full disk, and earlier checkpoints are intact.
3. The worker tries once to write `worker-error.json` and stderr, then exits 20.
4. A 10 s deadline covers all of this. Past it, the process calls `os._exit(20)`, because a thread stuck in a kernel write cannot be joined.

So the worst case is about 20 s from failure to exit, and never a hang in our code. A process stuck in uninterruptible disk I/O can outlast even `_exit`; the supervisor then reports it as stalled.

| Exit | Meaning |
|---|---|
| 0 | Completed or stopped on request |
| 1 | Unhandled training error |
| 2 | Bad arguments or invalid input files |
| 20 | Telemetry writer failed |
| 21 | Event log corrupt |
| 30 | Checkpoint could not be written or loaded |
| 40 | Run already locked by another worker |

**Evidence**, from models in `tests/reference` run as real processes on Linux:

| Case | Result |
|---|---|
| 11 damaged or clean logs; a log cut at every byte | Recovered or refused as specified |
| Log file repaired on disk | Tail kept in `events.torn-N.bin`; corrupt log untouched |
| Disk full after half a line; real `/dev/full` | Exit 20, log recoverable |
| Write never returns, during metrics or a critical event | Exit 20 within the deadline |
| Error report also never returns | Exit 20 within the second deadline |
| Writes of 7 bytes at a time | Complete log; kept plus dropped equals sent |
| Worker killed at 5 points | Log recoverable |

Not covered: real power loss, and a process stuck in uninterruptible disk I/O.
