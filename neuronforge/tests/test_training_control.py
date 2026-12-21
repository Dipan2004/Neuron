"""M3-3 command state-machine and journal compatibility tests."""
import copy
import json
import random
import re
from itertools import permutations, product
from pathlib import Path

import pytest
import numpy as np
import torch

from neuronforge.contracts import schema_errors
from neuronforge.events.recovery import recover_command_journal
from neuronforge.training.control import InProcessControl, apply_batch
from tests.reference import control as reference_control
from tests.reference import journal as reference_journal

ROOT = Path(__file__).resolve().parents[1]
VECTORS = ROOT / "tests" / "fixtures" / "control-vectors"
JOURNAL = json.loads((ROOT / "tests" / "fixtures" / "journal-vectors.json").read_text("utf-8"))


def ulid(n):
    return f"01JFBZ8Q6R5M7T9V1W3X5Y7Z{n:02d}"


@pytest.mark.parametrize("path", sorted(VECTORS.glob("*.json")), ids=lambda p: p.stem)
def test_control_matches_every_m0_vector(path):
    vector = json.loads(path.read_text("utf-8"))
    state = copy.deepcopy(vector["initial"])
    for batch in vector["batches"]:
        effects, acks = apply_batch(state, batch["commands"], vector["now"])
        expected = batch["expect"]
        assert (state["state"], effects) == (expected["state"], expected["effects"])
        assert len(acks) == len(expected["acks"])
        for got, wanted in zip(acks, expected["acks"]):
            wanted = dict(wanted)
            wanted.setdefault("cmd_id", wanted.pop("id", None))
            assert {key: got.get(key) for key in wanted} == wanted
            payload = dict(got)
            for key in ("cmd_id", "superseded_by"):
                if isinstance(payload.get(key), int):
                    payload[key] = ulid(payload[key])
            event = {"v": 1, "run_id": "run_001", "attempt": 1, "seq": 1,
                     "ts": vector["now"], "type": "control.ack", "payload": payload}
            assert schema_errors("event", event) == []


def test_control_batch_order_invariants_match_reference():
    for start in ("RUNNING", "PAUSED", "STOPPING", "STOPPED"):
        for size in (1, 2, 3):
            for names in product(("pause", "resume", "stop", "checkpoint_now"), repeat=size):
                commands = [{"id": i, "command": name} for i, name in enumerate(names)]
                outcomes = []
                for order in permutations(commands):
                    left = {"state": start, "attempt": 1, "step": 5, "latest_checkpoint_step": None, "seen": [], "ctl_seq": 0}
                    right = copy.deepcopy(left)
                    result = apply_batch(left, list(order), "2026-12-18T10:00:00Z")
                    assert result == reference_control.apply_batch(right, list(order), "2026-12-18T10:00:00Z")
                    outcomes.append((result, left["state"]))
                assert all(item == outcomes[0] for item in outcomes)


def _journal_event(row, index):
    attempt, event_type, command_number, extra = (list(row) + [None])[:4]
    cmd_id = ulid(command_number) if command_number is not None else None
    if event_type == "control.ack":
        payload = {"cmd_id": cmd_id, "command": extra, "result": "applied", "step": 7}
    elif event_type == "control.completed":
        payload = {"cmd_id": cmd_id, "outcome": extra}
    else:
        payload = {"cmd_id": cmd_id, "step": 7}
    return {"attempt": attempt, "seq": index, "type": event_type, "payload": payload}


@pytest.mark.parametrize("name", [key for key in JOURNAL if not key.startswith("_")])
def test_command_journal_recovery_matches_all_m0_vectors(name):
    vector = JOURNAL[name]
    events = [_journal_event(row, index) for index, row in enumerate(vector["log"], 1)]
    pending = [ulid(1), ulid(2)]
    checkpoint_steps = vector.get("checkpoints", [])
    actual = recover_command_journal(events, pending, checkpoint_steps)
    expected = reference_journal.recover(events, pending, checkpoint_steps)
    assert actual == expected
    want = {ulid(int(key)): outcome for key, outcome in vector.get("expect", {}).items()}
    assert {item["cmd_id"]: item["outcome"] for item in actual[0]} == want


def test_in_process_control_requests_have_valid_ids_and_drain_once():
    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()
    control = InProcessControl()
    ids = [control.request_stop(checkpoint=False), control.request_checkpoint(max_age_steps=3)]
    assert all(re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", value) for value in ids)
    assert control.drain() == [
        {"id": ids[0], "command": "stop", "args": {"checkpoint": False}},
        {"id": ids[1], "command": "checkpoint_now", "args": {"max_age_steps": 3}},
    ]
    assert control.drain() == []
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert numpy_after[0] == numpy_before[0]
    np.testing.assert_array_equal(numpy_after[1], numpy_before[1])
    assert numpy_after[2:] == numpy_before[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_before)


@pytest.mark.parametrize("call", [lambda c: c.request_stop(checkpoint=1), lambda c: c.request_checkpoint(True),
                                   lambda c: c.request_checkpoint(-1)])
def test_in_process_control_rejects_bad_arguments(call):
    with pytest.raises(ValueError):
        call(InProcessControl())
