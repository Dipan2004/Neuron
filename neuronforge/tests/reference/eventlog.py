"""Executable model of ADR-0004 recovery. Not product code: the M3 writer must pass the same fixtures."""
import os

from . import strictjson


def recover(data: bytes):
    """Only bytes after the last newline may be discarded. Any bad terminated line is corruption."""
    valid_len = data.rfind(b"\n") + 1
    last_seq = last_attempt = 0
    for line in data[:valid_len].split(b"\n")[:-1]:
        try:
            event = strictjson.loads(line)
            seq, attempt = event["seq"], event["attempt"]
            if type(seq) is not int or type(attempt) is not int:  # bool and 1.0 compare equal to 1
                raise TypeError
        except (ValueError, KeyError, TypeError):
            return {"status": "corrupt", "error": "mid_file_invalid_line", "last_seq": last_seq}
        if seq <= last_seq:
            return {"status": "corrupt", "error": "seq_regression", "last_seq": last_seq}
        if seq != last_seq + 1:
            return {"status": "corrupt", "error": "seq_gap", "last_seq": last_seq}
        if attempt < last_attempt:
            return {"status": "corrupt", "error": "attempt_regression", "last_seq": last_seq}
        last_seq, last_attempt = seq, attempt
    torn = len(data) - valid_len
    return {"status": "repaired" if torn else "clean", "last_seq": last_seq, "truncated_bytes": torn, "valid_len": valid_len}


def repair(path, attempt):
    """recover() applied to a file. Safe to crash at any point and run again."""
    with open(path, "r+b") as f:
        data = f.read()
        result = recover(data)
        if result["status"] == "repaired":
            with open(path.with_name(f"events.torn-{attempt}.bin"), "wb") as torn:  # keep the evidence before cutting
                torn.write(data[result["valid_len"]:])
                torn.flush()
                os.fsync(torn.fileno())
            f.truncate(result["valid_len"])
        if result["status"] != "corrupt":
            os.fsync(f.fileno())  # even when clean: a killed worker may have left records that are not on disk yet
    return result
