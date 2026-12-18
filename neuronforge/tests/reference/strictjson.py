"""Strict JSON: rejects NaN/Infinity and duplicate keys, which Python's json accepts by default."""
import json


def _pairs(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate key")
    return out


def _constant(name):
    raise ValueError(f"non-finite number {name}")


def loads(data):
    return json.loads(data, object_pairs_hook=_pairs, parse_constant=_constant)
