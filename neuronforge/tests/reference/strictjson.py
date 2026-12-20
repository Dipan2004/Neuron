"""Strict JSON: UTF-8 only, finite numbers, no duplicate keys. Python's json accepts all three mistakes by default."""
import json
from math import isfinite


def _pairs(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate key")
    return out


def _constant(name):
    raise ValueError(f"non-finite number {name}")


def _float(text):
    value = float(text)
    if not isfinite(value):  # 1e999
        raise ValueError(f"number out of range {text}")
    return value


def loads(data):
    if isinstance(data, (bytes, bytearray)):
        data = data.decode("utf-8")  # json.loads would also guess UTF-16 and UTF-32
    try:
        return json.loads(data, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=_float)
    except RecursionError:
        raise ValueError("nested too deeply") from None
