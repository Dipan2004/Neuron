# ADR-0013: M3 linear runs and Trainer lifecycle

Status: accepted for M3-8 implementation (20 December 2026).

## Context

M3-8 integration review found that explicit older-checkpoint resume conflicts with M3-7's strictly increasing checkpoint-step publication and with the linear event history indexed by `(run_id, step)`. M3 also needs a recovery order that respects the M0 rule that an attempt starts with `run.started`, except a preflight-failed attempt, which starts with `run.failed`.

## Decisions

1. **M3 runs are linear.** `resume()` selects and fully verifies the latest checkpoint candidate and never falls back. The caller may quarantine or delete a corrupt candidate and retry. In-place rewind and checkpoint archiving are out of scope. Rewind/fork is deferred to a future operation that creates a new run referring to a parent checkpoint. M3-7 save behavior, checkpoint files, and run metadata schemas remain unchanged.
2. **M3 startup defers journal reconciliation until preflight succeeds.** Under `run.lock`, repair and read the event log and calculate pending M0 journal reconciliations. On preflight failure, `run.failed` is the first event and reconciliation remains pending. On success, append `run.started` first, then reconciled `control.completed` records with the original `cmd_id` and `reconciled: true`; only afterwards process new controls. Never re-execute an acknowledged command. Acknowledged command files, where a future file-backed worker uses them, move only after the completion append is durable. This clarifies M3 startup order without changing ADR-0003 or ADR-0004.
3. **Checkpoint events remain inside M0's event contract.** M3-8 captures the existing M3-7 `checkpoint.save()` event through a Trainer-owned adapter. A successful `checkpoint_now` submits `checkpoint.saved` followed by `control.completed` in one `EventWriter.critical(*events)` batch. The batch is ordered and durable, not atomic; M0 journal recovery remains responsible for interrupted writes. Ordinary checkpoint events are emitted once. Verified checkpoints without matching durable saved events are reconciled idempotently after `run.started`, keyed by run identity, path/step and manifest hash.
4. **Publication, retention and control outcomes stay distinct.** A publication failure emits no successful `checkpoint.saved`. A published checkpoint remains valid if event writing or retention later fails. A live command-caused retention failure preserves `checkpoint.saved`, reports `run.failed` with its `cmd_id`, then `control.completed` with `outcome: failed`, as required by ADR-0003; it is not reported as a successful/done completion. If a process dies before the failure proof is durable, recovery follows ADR-0003's existing proof rule: a complete checkpoint at the acknowledged step can establish `done`. M3 adds no event or checkpoint format to encode an exception that was never durably recorded.
5. **Trainer lifecycle is process-serialized.** A non-blocking process-wide Trainer guard prevents concurrent Trainer lifecycles from racing over process-global RNG/settings and SIGINT handling. It is acquired before `Runtime.guard()` and released after writer closure, signal/runtime restoration and run-lock release. Nested Runtime guards remain supported. Other threads drawing from global RNGs remain unsupported.

## Consequences

- M3-8 has one public resume mode and no branch/rewind semantics; M3-7's save ordering remains intact.
- M0 event and journal schemas, event ordering, run-directory layout, checkpoint format and recovery proofs are unchanged.
- M3 has in-process stop/checkpoint controls only. File-backed command reading and movement remain deferred to M4.
- A missing checkpoint candidate, completed run, non-fresh run or reused Trainer is caller misuse with no event/attempt. Corrupt or incompatible existing checkpoint candidates fail preflight with `run.failed`.
- The completed local regression report of 866 passed, 8 skipped and 0 failures is historical M3-7 evidence. The specified PyTorch 2.10/2.14/2.16 compatibility matrix remains pending and is not claimed as passed.

## Rejected alternatives

- Selecting an older checkpoint within the same run: incompatible with the frozen M3-7 save-order rule and linear run history.
- Silently falling back when the latest candidate is corrupt: changes the resume point without caller knowledge and violates the M3 no-fallback requirement.
- Changing `checkpoint.save()`, M0 events/journal contracts, checkpoint format or run metadata to support branching: outside this clarification's scope.
- Starting M3 file-based command consumption: belongs to M4 and would duplicate its ownership.
