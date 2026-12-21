"""M0-compatible recovery for append-only event logs and the command journal."""
from __future__ import annotations

import os
from pathlib import Path

from neuronforge.contracts import loads_strict


class EventLogCorrupt(ValueError):
    """A terminated event line or sequence violates the M0 event-log contract."""

    error_code = "E_EVENT_LOG_CORRUPT"


def recover_event_bytes(data: bytes):
    """Inspect a log using ADR-0004 rules; only bytes after the last LF are torn."""
    if not isinstance(data, bytes):
        raise TypeError("event log data must be bytes")
    valid_len = data.rfind(b"\n") + 1
    last_seq = last_attempt = 0
    last_run_id = None
    for line in data[:valid_len].split(b"\n")[:-1]:
        try:
            event = loads_strict(line)
            if not isinstance(event, dict):
                raise TypeError("event is not an object")
            seq, attempt = event["seq"], event["attempt"]
            if type(seq) is not int or type(attempt) is not int:
                raise TypeError("seq and attempt must be integers")
        except (ValueError, KeyError, TypeError) as exc:
            return {"status": "corrupt", "error": "mid_file_invalid_line", "last_seq": last_seq,
                    "last_attempt": last_attempt, "last_run_id": last_run_id, "message": str(exc)}
        if seq <= last_seq:
            return {"status": "corrupt", "error": "seq_regression", "last_seq": last_seq,
                    "last_attempt": last_attempt, "last_run_id": last_run_id}
        if seq != last_seq + 1:
            return {"status": "corrupt", "error": "seq_gap", "last_seq": last_seq,
                    "last_attempt": last_attempt, "last_run_id": last_run_id}
        if attempt < last_attempt:
            return {"status": "corrupt", "error": "attempt_regression", "last_seq": last_seq,
                    "last_attempt": last_attempt, "last_run_id": last_run_id}
        last_seq, last_attempt, last_run_id = seq, attempt, event.get("run_id")
    torn = len(data) - valid_len
    return {"status": "repaired" if torn else "clean", "last_seq": last_seq,
            "last_attempt": last_attempt, "last_run_id": last_run_id,
            "truncated_bytes": torn, "valid_len": valid_len}


def repair_event_log(path, attempt):
    """Preserve a torn tail then truncate and fsync it; never alter a corrupt log."""
    if type(attempt) is not int or attempt < 1:
        raise ValueError("attempt must be a positive integer")
    path = Path(path)
    if not path.exists():
        return {"status": "clean", "last_seq": 0, "last_attempt": 0,
                "last_run_id": None, "truncated_bytes": 0, "valid_len": 0}
    data = path.read_bytes()
    result = recover_event_bytes(data)
    if result["status"] == "corrupt":
        return result
    if result["status"] == "repaired":
        tail_path = path.with_name(f"events.torn-{attempt}.bin")
        tail_fd = os.open(tail_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o644)
        try:
            tail = memoryview(data[result["valid_len"]:])
            while tail:
                written = os.write(tail_fd, tail)
                if written <= 0:
                    raise OSError("short write while preserving torn event tail")
                tail = tail[written:]
            os.fsync(tail_fd)
        finally:
            os.close(tail_fd)
        with open(path, "r+b", buffering=0) as stream:
            stream.truncate(result["valid_len"])
            os.fsync(stream.fileno())
    else:
        fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return result


def recover_command_journal(events, pending, checkpoint_steps):
    """Return durable ``control.completed`` payloads and acknowledged command ids to move.

    Events must already be repaired and schema-validated. A proof only counts after its
    matching applied ack, for the same command id and attempt. Append completions before
    moving the corresponding pending command files.
    """
    proof_type = {"pause": "run.paused", "resume": "run.resumed", "stop": "run.stopped"}
    acks, closed, stopping, verdict = {}, set(), set(), {}
    checkpoint_steps = set(checkpoint_steps)
    for event in events:
        payload = event["payload"]
        cmd_id = payload.get("cmd_id")
        if cmd_id is None:
            continue
        if event["type"] == "control.ack":
            acks.setdefault(cmd_id, (payload, event["attempt"]))
        elif event["type"] == "control.completed":
            closed.add(cmd_id)
        elif cmd_id in acks and acks[cmd_id][1] == event["attempt"]:
            command = acks[cmd_id][0]["command"]
            if event["type"] == "run.stopping":
                stopping.add(cmd_id)
            elif command == "stop" and cmd_id not in stopping:
                continue
            elif event["type"] == "run.failed":
                verdict.setdefault(cmd_id, "failed")
            elif event["type"] == proof_type.get(command):
                verdict.setdefault(cmd_id, "done")
    completions = []
    for cmd_id, (ack, _) in acks.items():
        if ack["result"] == "applied" and cmd_id not in closed:
            checkpoint_exists = ack["command"] == "checkpoint_now" and ack["step"] in checkpoint_steps
            outcome = verdict.get(cmd_id) or ("done" if checkpoint_exists else "abandoned")
            completions.append({"cmd_id": cmd_id, "outcome": outcome, "reconciled": True})
    return completions, [cmd_id for cmd_id in pending if cmd_id in acks]
