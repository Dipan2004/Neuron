"""ADR-0003 and ADR-0004 under crashes and failed writes. Needs no torch."""
import json
import signal
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import pytest

from tests.reference import control, eventlog, journal, strictjson
from tests.test_contracts import FX, _ulid, validate

ROOT = Path(__file__).resolve().parents[1]
NOW = "2026-12-18T10:00:00Z"


# ---- Command journal
def encode(seq, attempt, typ, payload):
    return _encode(seq, attempt, typ, json.dumps(payload))


@lru_cache(None)  # the crash sweeps write the same few events thousands of times
def _encode(seq, attempt, typ, payload):
    e = {"v": 1, "run_id": "run_001", "attempt": attempt, "seq": seq, "ts": NOW, "type": typ, "payload": json.loads(payload)}
    validate("event", e)
    return json.dumps(e).encode() + b"\n"


VECTORS = {k: v for k, v in strictjson.loads((FX / "journal-vectors.json").read_bytes()).items() if not k.startswith("_")}


@pytest.mark.parametrize("name", VECTORS)
def test_journal_vector(name):
    v, events = VECTORS[name], []
    for attempt, typ, cmd, *extra in v["log"]:
        cmd_id = cmd and _ulid(cmd)
        payload = {"control.ack": lambda: {"cmd_id": cmd_id, "ctl_seq": 1, "command": extra[0], "result": "applied", "state_before": "RUNNING", "state_after": "RUNNING", "step": 7},
                   "control.completed": lambda: {"cmd_id": cmd_id, "outcome": extra[0]},
                   "run.stopped": lambda: {"step": 7, "cmd_id": cmd_id, "exit_code": 0},
                   "run.failed": lambda: {"step": 7, "cmd_id": cmd_id, "exit_code": 1, "error_code": "E_X", "message": ""}}.get(typ, lambda: {"step": 7, "cmd_id": cmd_id})()
        events.append(strictjson.loads(encode(len(events) + 1, attempt, typ, payload)))
    completions, _ = journal.recover(events, [], set(v.get("checkpoints", [])))
    assert {c["cmd_id"]: c["outcome"] for c in completions} == {_ulid(int(k)): o for k, o in v["expect"].items()}


class Crash(Exception):
    pass


class Disk:
    """What survives a crash. The log is real bytes, so a write can be cut inside a record or between two."""

    def __init__(self):
        self.log, self.synced, self.pending, self.done = b"", 0, [_ulid(1)], []
        self.checkpoints, self.effects, self.ticks, self.crash_at = set(), [], 0, None

    def tick(self, n=1):
        """Spend up to n crash points; returns how many were reached."""
        if self.crash_at is not None and self.ticks + n > self.crash_at:
            reached = self.crash_at - self.ticks
            self.ticks = self.crash_at
            return reached
        self.ticks += n
        return n

    def step(self):
        if self.tick() == 0:
            raise Crash

    def write(self, attempt, events):
        seq = self.log.count(b"\n")
        data = b"".join(encode(seq + i, attempt, *e) for i, e in enumerate(events, 1))
        reached = self.tick(len(data))  # one crash point per byte
        self.log += data[:reached]
        if reached < len(data):
            raise Crash
        self.step()
        self.synced = len(self.log)

    def move(self, cmd_id):
        self.step()
        self.pending.remove(cmd_id)
        self.done.append(cmd_id)

    def decoded(self):
        return [strictjson.loads(line) for line in self.log.splitlines()]


def decide(name):
    state = "PAUSED" if name == "resume" else "RUNNING"
    st = {"state": state, "attempt": 1, "step": 7, "latest_checkpoint_step": None, "seen": [], "ctl_seq": 0}
    return control.apply_batch(st, [{"id": _ulid(1), "command": name}], NOW)[1][0]


def work(disk, name, stop_checkpoint, failure=None):
    for kind, arg in journal.actions(decide(name), stop_checkpoint, failure):
        if kind == "write":
            disk.write(1, arg)
        elif kind == "move":
            disk.move(arg)
        else:
            disk.step()
            disk.effects.append(arg)
            if arg == "checkpoint":
                disk.checkpoints.add(7)


def start_attempt(disk, attempt):
    """What the next worker does before it reads commands: repair, then close open promises, then move files."""
    got = eventlog.recover(disk.log)
    assert got["status"] != "corrupt"
    disk.log = disk.log[:got["valid_len"]]
    disk.synced = len(disk.log)
    completions, moves = journal.recover(disk.decoded(), disk.pending, disk.checkpoints)
    if completions:
        disk.write(attempt, [("control.completed", c) for c in completions])
    for m in moves:
        disk.move(m)


def crash(disk, at, fn, *args, power_cut):
    """Run fn until crash point `at` (None: to the end). Returns True if it crashed."""
    disk.ticks, disk.crash_at = 0, at
    try:
        fn(disk, *args)
        return False
    except Crash:
        if power_cut:
            disk.log = disk.log[:disk.synced]
        return True


def check_closed(disk, name, stop_checkpoint):
    """Judge the result from the log and the effects alone, without asking journal.recover."""
    events = disk.decoded()
    of = lambda typ: [e for e in events if e["type"] == typ]
    expected = ["stop", "checkpoint"][: 1 + stop_checkpoint] if name == "stop" else ["checkpoint" if name == "checkpoint_now" else name]
    assert disk.effects == expected[: len(disk.effects)]  # in order, none repeated
    # A client retries the same cmd_id, and the old file may still be there: neither may act again.
    seen = [e["payload"]["cmd_id"] for e in of("control.ack")]
    st = {"state": "RUNNING", "attempt": 9, "step": 7, "latest_checkpoint_step": None, "seen": seen, "ctl_seq": 1}
    if not seen:  # never decided
        assert disk.effects == [] and disk.pending == [_ulid(1)] and not of("control.completed")
        effects, (ack,) = control.apply_batch(st, [{"id": _ulid(1), "command": name, "attempt": 1}], NOW)
        assert (effects, ack["result"]) == ([], "stale")
        return None
    effects, (ack,) = control.apply_batch(st, [{"id": _ulid(1), "command": name, "attempt": 9}], NOW)
    assert (effects, ack["result"]) == ([], "duplicate")
    assert disk.done == [_ulid(1)] and disk.pending == []
    (closing,) = of("control.completed")  # exactly once
    proof = {"pause": "run.paused", "resume": "run.resumed", "stop": "run.stopped"}.get(name)
    happened = bool(of(proof)) if proof else bool(disk.checkpoints)
    failed = any(e["payload"]["cmd_id"] == _ulid(1) for e in of("run.failed"))
    assert closing["payload"]["outcome"] == ("failed" if failed else "done" if happened else "abandoned")
    return closing["payload"]["outcome"], closing["attempt"] > 1


@pytest.mark.parametrize("power_cut", [False, True], ids=["killed", "power_cut"])
@pytest.mark.parametrize("name,stop_checkpoint,failure,outcome", [
    ("pause", False, None, "done"), ("resume", False, None, "done"), ("checkpoint_now", False, None, "done"),
    ("stop", False, None, "done"), ("stop", True, None, "done"),
    ("stop", True, "command", "failed"), ("checkpoint_now", False, "command", "failed"),
    ("stop", True, "unrelated", "abandoned"), ("checkpoint_now", False, "unrelated", "abandoned"),
])
def test_crash_at_every_byte_and_action(name, stop_checkpoint, failure, outcome, power_cut):
    results, at, crashed = set(), 0, True
    while crashed:
        disk = Disk()
        crashed = crash(disk, at, work, name, stop_checkpoint, failure, power_cut=power_cut)
        assert crash(disk, None, start_attempt, 2, power_cut=power_cut) is False
        results.add(check_closed(disk, name, stop_checkpoint))
        at += 1
    # Never decided; closed by the worker; closed by recovery, both ways.
    want = {None, (outcome, False), (outcome, True), ("abandoned", True)}
    if power_cut and outcome != "abandoned" and (name != "checkpoint_now" or failure):
        want.remove((outcome, True))  # proof and completion share one fsync, so a power cut takes both
    assert results == want


def stop_points(failure, terminal):
    """Crash points by name, found by watching the log of an uninterrupted stop that ends in `terminal`."""
    disk, points, at = Disk(), {}, 0
    crash(disk, None, work, "stop", True, failure, power_cut=False)
    full = disk.log
    end = {t: full.index(b"\n", full.index(f'"type": "{t}"'.encode())) + 1 for t in ("run.stopping", terminal, "control.completed")}
    before_terminal = full.rindex(b"\n", 0, end[terminal] - 1) + 1
    while True:
        disk = Disk()
        if not crash(disk, at, work, "stop", True, failure, power_cut=False):
            return points
        size = len(disk.log)
        for t in end:
            if size == end[t]:
                points.setdefault(f"after {t}", at)
        if size == before_terminal:
            points["before terminal"] = at  # last such point: the final checkpoint, if any, is written
        if before_terminal < size < end[terminal]:
            points["inside terminal"] = at  # last such point: only its newline is missing
        if end[terminal] < size < end["control.completed"]:
            points.setdefault("inside control.completed", at)
        at += 1


@pytest.mark.parametrize("failure,terminal,outcome", [(None, "run.stopped", "done"), ("command", "run.failed", "failed"), ("unrelated", "run.failed", "abandoned")])
@pytest.mark.parametrize("point,proven,closed_by_recovery", [
    ("after run.stopping", False, True),
    ("before terminal", False, True),
    ("inside terminal", False, True),
    ("after terminal", True, True),
    ("inside control.completed", True, True),
    ("after control.completed", True, False),
])
def test_stop_crash_points_with_crashes_during_recovery(failure, terminal, outcome, point, proven, closed_by_recovery):
    first, at, crashed = stop_points(failure, terminal)[point.replace("after terminal", f"after {terminal}")], 0, True
    while crashed:  # crash the recovery itself at every byte, before and after its fsync, then run it again
        for power_cut in (False, True):
            disk = Disk()
            assert crash(disk, first, work, "stop", True, failure, power_cut=False)
            crashed = crash(disk, at, start_attempt, 2, power_cut=power_cut)
            assert crash(disk, None, start_attempt, 3, power_cut=power_cut) is False
            assert check_closed(disk, "stop", True) == (outcome if proven else "abandoned", closed_by_recovery)
        at += 1
    assert at > (200 if closed_by_recovery else 1)  # the recovery write really was cut byte by byte


# ---- Log repair on a real file
@pytest.mark.parametrize("name", ["torn_partial_json.jsonl", "torn_then_nul.jsonl", "only_torn_first_line.jsonl"])
def test_repair_cuts_the_tail_and_keeps_it(tmp_path, name):
    log, original = tmp_path / "events.jsonl", (FX / "event-stream" / name).read_bytes()
    log.write_bytes(original)
    assert eventlog.repair(log, 2)["status"] == "repaired"
    assert log.read_bytes() + (tmp_path / "events.torn-2.bin").read_bytes() == original
    assert eventlog.repair(log, 2)["status"] == "clean"


def test_repair_never_touches_a_corrupt_log(tmp_path):
    log, original = tmp_path / "events.jsonl", (FX / "event-stream/midfile_corruption.jsonl").read_bytes()
    log.write_bytes(original)
    assert eventlog.repair(log, 2)["status"] == "corrupt"
    assert log.read_bytes() == original and list(tmp_path.iterdir()) == [log]


# ---- Writer failure, in a real process
WORKER = """
import errno, os, sys, time
from tests.reference.eventwriter import EventWriter, TelemetryError, exit_failed
from tests.reference.journal import actions
mode, path, D = sys.argv[1], sys.argv[2], 0.5
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o644)
calls = 0
def write(data):
    global calls
    calls += 1
    if mode == "short": return os.write(fd, data[:7])
    if calls > 20 and mode == "disk_full":
        if calls == 21: return os.write(fd, data[:30])
        raise OSError(errno.ENOSPC, "No space left on device")
    if calls > 20 and mode in ("stall", "stall_report"): time.sleep(3600)
    if mode.startswith("cut") and (b"run.stopped" in data or b"run.failed" in data):
        os.write(fd, data[:data.index(b"\\n") + 1 + int(mode.split(":")[2])])
        os._exit(9)
    return os.write(fd, data)
def report(text):
    if mode == "stall_report": time.sleep(3600)
    print(text, file=sys.stderr, flush=True)
w = EventWriter(write, lambda: os.fsync(fd), "run_001", 1, deadline=D, capacity=8)
try:
    if mode.startswith("cut"):
        for kind, events in actions({"cmd_id": "01JFBZ8Q6R5M7T9V1W3X5Y7Z01", "ctl_seq": 1, "command": "stop", "result": "applied", "state_before": "RUNNING", "state_after": "STOPPING", "step": 7}, True, mode.split(":")[1] or None):
            if kind == "write": w.critical(*events)
    w.critical(("run.started", {"spec_fingerprint": "sha256:" + "0" * 64, "resumed_from_step": None}))
    step = 0
    while mode != "short" or step < 200:
        step += 1
        w.metrics({"step": step, "train_loss": 1.0, "lr": 0.1})
        if mode == "critical_stall" and step == 5: w._write = lambda data: time.sleep(3600)
        if mode == "critical_stall" and step > 5: w.critical(("run.paused", {"step": step}))
        time.sleep(0.001)
    w.critical(("run.completed", {"step": step, "exit_code": 0}))
except TelemetryError as e:
    exit_failed(e, report, D)
"""


def start(mode, log):
    return subprocess.Popen([sys.executable, "-c", WORKER, mode, str(log)], cwd=ROOT, stderr=subprocess.PIPE, text=True)


def check_log(log):
    data = log.read_bytes()
    got = eventlog.recover(data)
    assert got["status"] != "corrupt"
    events = [strictjson.loads(line) for line in data[:got["valid_len"]].splitlines()]
    for e in events:
        validate("event", e)
    return got, events


@pytest.mark.parametrize("mode,message", [("disk_full", "No space left"), ("stall", "stalled"), ("critical_stall", "stalled"), ("stall_report", "")])
def test_writer_failure_exits_20_and_never_hangs(tmp_path, mode, message):
    p = start(mode, tmp_path / "events.jsonl")
    _, err = p.communicate(timeout=15)  # generous for slow CI; the deadlines inside are 0.5 s each
    assert p.returncode == 20 and message in err, err
    got, _ = check_log(tmp_path / "events.jsonl")
    assert got["last_seq"] >= 1
    assert (got["status"] == "repaired") == (mode == "disk_full")  # the half-written line is the only damage


def test_short_writes_and_drops_are_complete_and_counted(tmp_path):
    p = start("short", tmp_path / "events.jsonl")
    _, err = p.communicate(timeout=60)
    assert p.returncode == 0, err
    got, events = check_log(tmp_path / "events.jsonl")
    assert got["status"] == "clean"
    kept = sum(e["type"] == "training.metrics" for e in events)
    assert kept + sum(e["payload"]["count"] for e in events if e["type"] == "telemetry.dropped") == 200


@pytest.mark.parametrize("extra", [0, 1, 40])
@pytest.mark.parametrize("failure,outcome", [("", "done"), ("command", "failed"), ("unrelated", "abandoned")])
def test_real_process_dies_between_terminal_event_and_completed(tmp_path, failure, outcome, extra):
    log = tmp_path / "events.jsonl"
    p = start(f"cut:{failure}:{extra}", log)
    _, err = p.communicate(timeout=15)
    assert p.returncode == 9, err
    assert eventlog.repair(log, 2)["status"] == ("repaired" if extra else "clean")
    events = check_log(log)[1]
    assert [e["type"] for e in events] == ["control.ack", "run.stopping", *(["run.failed"] if failure else ["checkpoint.saved", "run.stopped"])]
    assert journal.recover(events, [], set()) == ([{"cmd_id": _ulid(1), "outcome": outcome, "reconciled": True}], [])


def test_killed_worker_leaves_a_recoverable_log(tmp_path):
    log = tmp_path / "events.jsonl"
    for i in range(5):
        log.unlink(missing_ok=True)
        p = start("run", log)
        for _ in range(500):
            if log.exists() and log.stat().st_size > 2000:
                break
            time.sleep(0.01)
        time.sleep(0.007 * i)
        p.send_signal(signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL)  # both are immediate
        p.communicate(timeout=15)
        assert check_log(log)[0]["last_seq"] > 1


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="Linux only")
def test_real_full_device():
    p = start("real", "/dev/full")
    _, err = p.communicate(timeout=15)
    assert p.returncode == 20 and "No space left" in err
