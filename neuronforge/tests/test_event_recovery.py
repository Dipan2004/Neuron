"""M3-3 event-log and command-journal recovery against M0 fixtures."""
import json
from pathlib import Path

import pytest

from neuronforge.events.recovery import EventLogCorrupt, recover_event_bytes, repair_event_log
from tests.reference import eventlog as reference_eventlog

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "event-stream"
EXPECTED = json.loads((FIXTURES / "expectations.json").read_text("utf-8"))


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_all_m0_event_stream_bytes_match_reference(name):
    data = (FIXTURES / name).read_bytes()
    expected = reference_eventlog.recover(data)
    actual = recover_event_bytes(data)
    for key in expected:
        assert actual.get(key) == expected[key]


def test_recovery_matches_reference_at_every_byte_cut():
    data = (FIXTURES / "clean.jsonl").read_bytes()
    for cut in range(len(data) + 1):
        expected = reference_eventlog.recover(data[:cut])
        actual = recover_event_bytes(data[:cut])
        for key in expected:
            assert actual.get(key) == expected[key], cut


@pytest.mark.parametrize("name", ["torn_partial_json.jsonl", "torn_then_nul.jsonl", "only_torn_first_line.jsonl"])
def test_repair_preserves_exact_torn_tail_before_truncation(tmp_path, name):
    original = (FIXTURES / name).read_bytes()
    path = tmp_path / "events.jsonl"
    path.write_bytes(original)
    result = repair_event_log(path, 2)
    valid_len = original.rfind(b"\n") + 1
    assert result["status"] == "repaired"
    assert path.read_bytes() == original[:valid_len]
    assert (tmp_path / "events.torn-2.bin").read_bytes() == original[valid_len:]
    assert repair_event_log(path, 2)["status"] == "clean"


def test_corrupt_log_is_never_repaired_or_rewritten(tmp_path):
    path = tmp_path / "events.jsonl"
    original = (FIXTURES / "midfile_corruption.jsonl").read_bytes()
    path.write_bytes(original)
    result = repair_event_log(path, 2)
    assert result["status"] == "corrupt"
    assert path.read_bytes() == original
    assert not (tmp_path / "events.torn-2.bin").exists()


def test_repair_validates_attempt_and_bytes_types():
    with pytest.raises(ValueError):
        repair_event_log("unused.jsonl", 0)
    with pytest.raises(TypeError):
        recover_event_bytes("not bytes")


def test_recovery_checks_attempt_regression_and_strict_sequence_types():
    one = b'{"seq":1,"attempt":2,"run_id":"run_001"}\n'
    two = b'{"seq":2,"attempt":1,"run_id":"run_001"}\n'
    assert recover_event_bytes(one + two)["error"] == "attempt_regression"
    bad_bool = b'{"seq":true,"attempt":1,"run_id":"run_001"}\n'
    assert recover_event_bytes(bad_bool)["error"] == "mid_file_invalid_line"

