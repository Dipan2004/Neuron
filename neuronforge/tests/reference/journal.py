"""Executable model of the ADR-0003 command journal. Not product code: the M4 worker must follow actions() and recover().

events.jsonl is the journal. An 'applied' ack is a promise, control.completed closes it.
A promise left open by a crash is closed by the next attempt and never re-run.
"""

PROOF = {"pause": "run.paused", "resume": "run.resumed", "stop": "run.stopped"}


def actions(ack, stop_checkpoint=True, failure=None):
    """The worker's write order for one decided command.

    ("write", [(type, payload), ...]) is one append followed by fsync. The effect's own event always precedes control.completed.
    failure: None, "command" (writing this command's checkpoint failed) or "unrelated" (the run failed for another reason first).
    """
    cmd, step = ack["cmd_id"], ack["step"]
    cause = {"step": step, "cmd_id": cmd}
    done = ("control.completed", {"cmd_id": cmd, "outcome": "done"})
    path = f"checkpoints/step_{step:06d}"
    run_failed = [("run.failed", {"step": step, "exit_code": 30 if failure == "command" else 1, "message": "",
                                  "error_code": "E_CHECKPOINT_WRITE" if failure == "command" else "E_TRAINING", "cmd_id": cmd if failure == "command" else None}),
                  ("control.completed", {"cmd_id": cmd, "outcome": "failed" if failure == "command" else "abandoned"})]
    saved = {"step": step, "path": path, "manifest_sha256": "0" * 64}

    yield "write", [("control.ack", ack)]
    if ack["result"] == "applied":
        match ack["command"]:
            case "pause" | "resume" as name:
                yield "effect", name
                yield "write", [(PROOF[name], cause), done]
            case "checkpoint_now" if failure:
                yield "write", run_failed
            case "checkpoint_now":
                yield "effect", "checkpoint"
                yield "write", [("checkpoint.saved", {**saved, "reason": "command"}), done]
            case "stop":
                yield "write", [("run.stopping", cause)]
                yield "effect", "stop"  # the training loop ends here
                if failure:
                    yield "write", run_failed
                    yield "move", cmd
                    return
                if stop_checkpoint:
                    yield "effect", "checkpoint"
                    yield "write", [("checkpoint.saved", {**saved, "reason": "stop"})]
                yield "write", [("run.stopped", {**cause, "exit_code": 0, "final_checkpoint": path if stop_checkpoint else None}), done]
    yield "move", cmd


def recover(events, pending, checkpoint_steps):
    """events: repaired, decoded log. pending: cmd_ids still in control/commands. checkpoint_steps: complete checkpoints on disk.

    Returns (completions to append durably, cmd_ids to move to control/done). Append first, then move.
    """
    acks, closed, stopping, verdict = {}, set(), set(), {}
    for e in events:
        p, cmd, attempt = e["payload"], e["payload"].get("cmd_id"), e["attempt"]
        if cmd is None:
            continue
        if e["type"] == "control.ack":
            acks.setdefault(cmd, (p, attempt))  # the first ack is the decision; a later 'duplicate' changes nothing
        elif e["type"] == "control.completed":
            closed.add(cmd)
        elif cmd in acks and acks[cmd][1] == attempt:  # proof counts only after the ack, in the same attempt
            command = acks[cmd][0]["command"]
            if e["type"] == "run.stopping":
                stopping.add(cmd)
            elif command == "stop" and cmd not in stopping:
                continue  # a stop that never began cannot have finished or failed
            elif e["type"] == "run.failed":
                verdict.setdefault(cmd, "failed")
            elif e["type"] == PROOF.get(command):
                verdict.setdefault(cmd, "done")
    completions = []
    for cmd, (ack, _) in acks.items():
        if ack["result"] == "applied" and cmd not in closed:
            on_disk = ack["command"] == "checkpoint_now" and ack["step"] in checkpoint_steps
            outcome = verdict.get(cmd) or ("done" if on_disk else "abandoned")
            completions.append({"cmd_id": cmd, "outcome": outcome, "reconciled": True})
    return completions, [c for c in pending if c in acks]
