"""Writes tests/fixtures/control-vectors/*.json. Expectations are HAND-WRITTEN here (not computed by the reference model)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "control-vectors"
OUT.mkdir(parents=True, exist_ok=True)
NOW = "2026-12-18T10:00:00Z"


def init(state="RUNNING", attempt=1, step=100, ckpt=None, seen=(), ctl=0):
    return {"state": state, "attempt": attempt, "step": step, "latest_checkpoint_step": ckpt, "seen": list(seen), "ctl_seq": ctl}


def a(i, result, after, **kw): return {"id": i, "result": result, "state_after": after, **kw}


V = {}
V["pause_running"] = ("RUNNING + pause => PAUSED", init(), [
    ([{"id": 1, "command": "pause"}], {"state": "PAUSED", "effects": [{"effect": "pause"}], "acks": [a(1, "applied", "PAUSED", ctl_seq=1)]})])
V["pause_when_paused_is_noop"] = ("idempotent pause", init("PAUSED"), [
    ([{"id": 1, "command": "pause"}], {"state": "PAUSED", "effects": [], "acks": [a(1, "noop", "PAUSED", reason="already_paused")]})])
V["resume_when_running_is_noop"] = ("idempotent resume", init(), [
    ([{"id": 1, "command": "resume"}], {"state": "RUNNING", "effects": [], "acks": [a(1, "noop", "RUNNING", reason="already_running")]})])
V["pause_then_resume_same_batch"] = ("last desired state wins; net no-op", init(), [
    ([{"id": 1, "command": "pause"}, {"id": 2, "command": "resume"}],
     {"state": "RUNNING", "effects": [], "acks": [a(1, "superseded", "RUNNING", superseded_by=2), a(2, "noop", "RUNNING", reason="already_running")]})])
V["resume_then_pause_same_batch_from_paused"] = ("last desired state wins", init("PAUSED"), [
    ([{"id": 1, "command": "resume"}, {"id": 2, "command": "pause"}],
     {"state": "PAUSED", "effects": [], "acks": [a(1, "superseded", "PAUSED", superseded_by=2), a(2, "noop", "PAUSED", reason="already_paused")]})])
V["stop_dominates_batch"] = ("stop supersedes pause and checkpoint_now regardless of order", init(), [
    ([{"id": 1, "command": "pause"}, {"id": 2, "command": "stop"}, {"id": 3, "command": "checkpoint_now"}],
     {"state": "STOPPING", "effects": [{"effect": "stop", "checkpoint": True}],
      "acks": [a(1, "superseded", "RUNNING", superseded_by=2), a(2, "applied", "STOPPING"), a(3, "superseded", "STOPPING", superseded_by=2)]})])
V["two_stops_merge_checkpoint_flag_with_or"] = ("never lose a requested checkpoint", init(), [
    ([{"id": 1, "command": "stop", "args": {"checkpoint": False}}, {"id": 2, "command": "stop", "args": {"checkpoint": True}}],
     {"state": "STOPPING", "effects": [{"effect": "stop", "checkpoint": True}],
      "acks": [a(1, "applied", "STOPPING"), a(2, "noop", "STOPPING", reason="already_stopping")]})])
V["duplicate_across_batches"] = ("a retried cmd_id is never re-applied", init(), [
    ([{"id": 1, "command": "pause"}], {"state": "PAUSED", "effects": [{"effect": "pause"}], "acks": [a(1, "applied", "PAUSED")]}),
    ([{"id": 1, "command": "pause"}], {"state": "PAUSED", "effects": [], "acks": [a(1, "duplicate", "PAUSED")]})])
V["duplicate_known_from_earlier_attempt"] = ("seen-set rebuilt from control.ack events after resume", init(attempt=2, seen=[1]), [
    ([{"id": 1, "command": "pause", "attempt": 2}], {"state": "RUNNING", "effects": [], "acks": [a(1, "duplicate", "RUNNING")]})])
V["stale_and_future_attempt"] = ("attempt IDs", init(attempt=2), [
    ([{"id": 1, "command": "pause", "attempt": 1}, {"id": 2, "command": "pause", "attempt": 3}],
     {"state": "RUNNING", "effects": [], "acks": [a(1, "stale", "RUNNING", reason="older_attempt"), a(2, "rejected", "RUNNING", reason="future_attempt")]})])
V["expired_command"] = ("expires_at in the past", init(), [
    ([{"id": 1, "command": "pause", "expires_at": "2026-12-18T09:59:59Z"}], {"state": "RUNNING", "effects": [], "acks": [a(1, "expired", "RUNNING")]})])
V["terminal_rejects_everything"] = ("STOPPED is final", init("STOPPED"), [
    ([{"id": 1, "command": "resume"}, {"id": 2, "command": "stop"}],
     {"state": "STOPPED", "effects": [], "acks": [a(1, "rejected", "STOPPED", reason="terminal"), a(2, "rejected", "STOPPED", reason="terminal")]})])
V["stopping_rejects_others_and_stop_is_noop"] = ("no state change while STOPPING", init("STOPPING"), [
    ([{"id": 1, "command": "pause"}, {"id": 2, "command": "stop"}],
     {"state": "STOPPING", "effects": [], "acks": [a(1, "rejected", "STOPPING", reason="stopping"), a(2, "noop", "STOPPING", reason="already_stopping")]})])
V["checkpoint_now_coalesces"] = ("two requests, one checkpoint", init(), [
    ([{"id": 1, "command": "checkpoint_now"}, {"id": 2, "command": "checkpoint_now"}],
     {"state": "RUNNING", "effects": [{"effect": "checkpoint"}], "acks": [a(1, "applied", "RUNNING"), a(2, "noop", "RUNNING", reason="coalesced")]})])
V["checkpoint_now_reuses_recent_checkpoint"] = ("amendment D: do not force a new checkpoint", init(step=120, ckpt=100), [
    ([{"id": 1, "command": "checkpoint_now", "args": {"max_age_steps": 50}}], {"state": "RUNNING", "effects": [], "acks": [a(1, "noop", "RUNNING", reason="reuse_existing")]})])
V["checkpoint_now_forces_when_too_old"] = ("max_age_steps exceeded", init(step=120, ckpt=100), [
    ([{"id": 1, "command": "checkpoint_now", "args": {"max_age_steps": 10}}], {"state": "RUNNING", "effects": [{"effect": "checkpoint"}], "acks": [a(1, "applied", "RUNNING")]})])
V["checkpoint_now_while_paused"] = ("allowed in PAUSED", init("PAUSED"), [
    ([{"id": 1, "command": "checkpoint_now"}], {"state": "PAUSED", "effects": [{"effect": "checkpoint"}], "acks": [a(1, "applied", "PAUSED")]})])
V["invalid_file_is_acked_and_quarantined"] = ("schema-invalid command file", init(), [
    ([{"invalid": "garbage.json", "reason": "schema_invalid"}],
     {"state": "RUNNING", "effects": [], "acks": [{"cmd_id": "invalid:garbage.json", "result": "invalid", "state_after": "RUNNING", "reason": "schema_invalid"}]})])
V["late_arrival_runs_in_observation_order"] = ("ordering across scans is observation order", init(), [
    ([{"id": 5, "command": "pause"}], {"state": "PAUSED", "effects": [{"effect": "pause"}], "acks": [a(5, "applied", "PAUSED", ctl_seq=1)]}),
    ([{"id": 3, "command": "resume"}], {"state": "RUNNING", "effects": [{"effect": "resume"}], "acks": [a(3, "applied", "RUNNING", ctl_seq=2)]})])
V["ctl_seq_is_monotonic_within_batch"] = ("authoritative order", init(ctl=10), [
    ([{"id": 1, "command": "checkpoint_now"}, {"id": 2, "command": "pause"}],
     {"state": "PAUSED", "effects": [{"effect": "checkpoint"}, {"effect": "pause"}], "acks": [a(1, "applied", "RUNNING", ctl_seq=11), a(2, "applied", "PAUSED", ctl_seq=12)]})])

for name, (desc, initial, batches) in V.items():
    doc = {"name": name, "description": desc, "now": NOW, "initial": initial,
           "batches": [{"commands": cmds, "expect": exp} for cmds, exp in batches]}
    (OUT / f"{name}.json").write_bytes((json.dumps(doc, indent=2) + "\n").encode())
print(len(V), "control vectors written")
