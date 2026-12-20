"""Executable model of ADR-0003. Not product code: the M4 worker must pass the same vectors."""
from datetime import datetime

TERMINAL = {"STOPPED", "COMPLETED", "FAILED"}


def _time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def apply_batch(st, commands, now):
    """Apply one directory scan. Mutates st; returns (effects, acks)."""
    effects, acks, live = [], [], []

    def ack(cmd_id, command, result, before, **extra):
        st["ctl_seq"] += 1
        acks.append({"cmd_id": cmd_id, "command": command, "ctl_seq": st["ctl_seq"], "result": result,
                     "state_before": before, "state_after": st["state"], "step": st["step"], **extra})

    bad = sorted((c for c in commands if "invalid" in c), key=lambda c: c["invalid"])
    good = sorted((c for c in commands if "invalid" not in c), key=lambda c: c["id"])
    for c in bad:
        ack(f"invalid:{c['invalid']}", "unknown", "invalid", st["state"], reason=c["reason"])

    # Pass 1: classify, in cmd_id order, without changing state.
    verdicts = {}
    for c in good:
        cid, attempt = c["id"], c.get("attempt", st["attempt"])
        if cid in st["seen"]:
            verdicts[cid] = ("duplicate", {})
        elif attempt < st["attempt"]:
            verdicts[cid] = ("stale", {"reason": "older_attempt"})
        elif attempt > st["attempt"]:
            verdicts[cid] = ("rejected", {"reason": "future_attempt"})
        elif "expires_at" in c and _time(c["expires_at"]) <= _time(now):
            verdicts[cid] = ("expired", {})
        elif st["state"] in TERMINAL:
            verdicts[cid] = ("rejected", {"reason": "terminal"})
        elif st["state"] == "STOPPING":
            verdicts[cid] = ("noop", {"reason": "already_stopping"}) if c["command"] == "stop" else ("rejected", {"reason": "stopping"})
        else:
            live.append(c)

    # Pass 2: pick the winner. stop beats everything; otherwise the last pause/resume wins.
    stops = [c for c in live if c["command"] == "stop"]
    desired = [c for c in live if c["command"] in ("pause", "resume")]
    winner = stops[0] if stops else (desired[-1] if desired else None)
    want_ckpt = any(c.get("args", {}).get("checkpoint", True) for c in stops)

    # Pass 3: ack and apply, in cmd_id order.
    ckpt_taken = False
    for c in good:
        cid, name, before = c["id"], c["command"], st["state"]
        st["seen"].append(cid)
        if cid in verdicts:
            result, extra = verdicts[cid]
            ack(cid, name, result, before, **extra)
        elif name == "stop":
            if c is winner:
                st["state"] = "STOPPING"
                effects.append({"effect": "stop", "checkpoint": want_ckpt})
                ack(cid, name, "applied", before)
            else:
                ack(cid, name, "noop", before, reason="already_stopping")
        elif stops or (name != "checkpoint_now" and c is not winner):
            ack(cid, name, "superseded", before, superseded_by=winner["id"])
        elif name == "checkpoint_now":
            latest, max_age = st["latest_checkpoint_step"], c.get("args", {}).get("max_age_steps", 0)
            if ckpt_taken:
                ack(cid, name, "noop", before, reason="coalesced")
            elif latest is not None and st["step"] - latest <= max_age:
                ack(cid, name, "noop", before, reason="reuse_existing")
            else:
                ckpt_taken, st["latest_checkpoint_step"] = True, st["step"]
                effects.append({"effect": "checkpoint"})
                ack(cid, name, "applied", before)
        else:
            target = {"pause": "PAUSED", "resume": "RUNNING"}[name]
            if before == target:
                ack(cid, name, "noop", before, reason=f"already_{target.lower()}")
            else:
                st["state"] = target
                effects.append({"effect": name})
                ack(cid, name, "applied", before)
    return effects, acks
