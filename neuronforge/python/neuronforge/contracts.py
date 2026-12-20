"""Shared contract helpers: schema validation, strict JSON, RFC 8785 fingerprints. No torch, no numpy."""
import functools
import hashlib
import json
import math
from pathlib import Path

import rfc8785


def fingerprint(doc):
    """sha256 of the RFC 8785 canonical JSON of doc without its 'fingerprint' member."""
    body = {k: v for k, v in doc.items() if k != "fingerprint"}
    return "sha256:" + hashlib.sha256(rfc8785.dumps(body)).hexdigest()


def _schema_dir():
    packaged = Path(__file__).with_name("schemas")  # wheel: force-included by pyproject
    return packaged if packaged.is_dir() else Path(__file__).resolve().parents[2] / "schemas"  # source checkout


@functools.cache
def _registry():
    from referencing import Registry, Resource  # lazy: keeps compile_spec import-light (ADR-0007)

    schemas = [json.loads(p.read_text("utf-8")) for p in sorted(_schema_dir().glob("*.v1.json"))]
    return Registry().with_resources((s["$id"], Resource.from_contents(s)) for s in schemas)


@functools.cache
def validator(name):
    """Draft 2020-12 validator for schemas/<name>.v1.json, with every other schema resolvable."""
    from jsonschema import Draft202012Validator

    return Draft202012Validator({"$ref": f"urn:neuronforge:schema:{name}:1"}, registry=_registry())


def schema_errors(name, doc):
    """[(path, message)] sorted by path; empty means valid."""
    errs = sorted(validator(name).iter_errors(doc), key=lambda e: (list(map(str, e.absolute_path)), e.message))
    return [("/".join(str(p) for p in e.absolute_path), e.message[:300]) for e in errs]


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def _finite(text):
    value = float(text)
    if not math.isfinite(value):  # 1e999
        raise ValueError(f"number out of range {text}")
    return value


def loads_strict(text):
    """json.loads that rejects NaN, Infinity, overflowing numbers and duplicate keys (Python accepts all by default)."""
    return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant, parse_float=_finite)
