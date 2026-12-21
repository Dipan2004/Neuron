"""M0 control command ordering and the M3 in-process stop/checkpoint requests."""
from __future__ import annotations

import secrets
import threading
import time
from datetime import datetime


TERMINAL = {"STOPPED", "COMPLETED", "FAILED"}
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def _time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def apply_batch(state, commands, now):
    """Apply one observed command batch using ADR-0003 ordering and conflict rules."""
    effects, acks, live = [], [], []

    def ack(cmd_id, command, result, before, **extra):
        state["ctl_seq"] += 1
        acks.append({"cmd_id": cmd_id, "command": command, "ctl_seq": state["ctl_seq"], "result": result,
                     "state_before": before, "state_after": state["state"], "step": state["step"], **extra})

    invalid = sorted((command for command in commands if "invalid" in command), key=lambda command: command["invalid"])
    good = sorted((command for command in commands if "invalid" not in command), key=lambda command: command["id"])
    for command in invalid:
        ack(f"invalid:{command['invalid']}", "unknown", "invalid", state["state"], reason=command["reason"])

    verdicts = {}
    for command in good:
        cmd_id, attempt = command["id"], command.get("attempt", state["attempt"])
        if cmd_id in state["seen"]:
            verdicts[cmd_id] = ("duplicate", {})
        elif attempt < state["attempt"]:
            verdicts[cmd_id] = ("stale", {"reason": "older_attempt"})
        elif attempt > state["attempt"]:
            verdicts[cmd_id] = ("rejected", {"reason": "future_attempt"})
        elif "expires_at" in command and _time(command["expires_at"]) <= _time(now):
            verdicts[cmd_id] = ("expired", {})
        elif state["state"] in TERMINAL:
            verdicts[cmd_id] = ("rejected", {"reason": "terminal"})
        elif state["state"] == "STOPPING":
            verdicts[cmd_id] = (("noop", {"reason": "already_stopping"}) if command["command"] == "stop"
                                else ("rejected", {"reason": "stopping"}))
        else:
            live.append(command)

    stops = [command for command in live if command["command"] == "stop"]
    desired = [command for command in live if command["command"] in ("pause", "resume")]
    winner = stops[0] if stops else (desired[-1] if desired else None)
    want_checkpoint = any(command.get("args", {}).get("checkpoint", True) for command in stops)

    checkpoint_taken = False
    for command in good:
        cmd_id, name, before = command["id"], command["command"], state["state"]
        state["seen"].append(cmd_id)
        if cmd_id in verdicts:
            result, extra = verdicts[cmd_id]
            ack(cmd_id, name, result, before, **extra)
        elif name == "stop":
            if command is winner:
                state["state"] = "STOPPING"
                effects.append({"effect": "stop", "checkpoint": want_checkpoint})
                ack(cmd_id, name, "applied", before)
            else:
                ack(cmd_id, name, "noop", before, reason="already_stopping")
        elif stops or (name != "checkpoint_now" and command is not winner):
            ack(cmd_id, name, "superseded", before, superseded_by=winner["id"])
        elif name == "checkpoint_now":
            latest, max_age = state["latest_checkpoint_step"], command.get("args", {}).get("max_age_steps", 0)
            if checkpoint_taken:
                ack(cmd_id, name, "noop", before, reason="coalesced")
            elif latest is not None and state["step"] - latest <= max_age:
                ack(cmd_id, name, "noop", before, reason="reuse_existing")
            else:
                checkpoint_taken = True
                state["latest_checkpoint_step"] = state["step"]
                effects.append({"effect": "checkpoint"})
                ack(cmd_id, name, "applied", before)
        else:
            target = {"pause": "PAUSED", "resume": "RUNNING"}[name]
            if before == target:
                ack(cmd_id, name, "noop", before, reason=f"already_{target.lower()}")
            else:
                state["state"] = target
                effects.append({"effect": name})
                ack(cmd_id, name, "applied", before)
    return effects, acks


def _new_ulid():
    """Create a ULID without touching Python, NumPy, or PyTorch global RNG state."""
    value = ((int(time.time() * 1000) & ((1 << 48) - 1)) << 80) | secrets.randbits(80)
    chars = []
    for _ in range(26):
        chars.append(_CROCKFORD[value & 31])
        value >>= 5
    return "".join(reversed(chars))


class InProcessControl:
    """Thread-safe stop and checkpoint request queue for a future Trainer."""

    def __init__(self):
        self._lock = threading.Lock()
        self._commands = []

    def request_stop(self, checkpoint=True):
        if type(checkpoint) is not bool:
            raise ValueError("checkpoint must be a boolean")
        return self._add("stop", {"checkpoint": checkpoint})

    def request_checkpoint(self, max_age_steps=0):
        if type(max_age_steps) is not int or max_age_steps < 0:
            raise ValueError("max_age_steps must be a non-negative integer")
        return self._add("checkpoint_now", {"max_age_steps": max_age_steps})

    def _add(self, command, args):
        cmd_id = _new_ulid()
        with self._lock:
            self._commands.append({"id": cmd_id, "command": command, "args": args})
        return cmd_id

    def drain(self):
        """Return queued requests in insertion order and clear the queue."""
        with self._lock:
            commands, self._commands = self._commands, []
            return commands
