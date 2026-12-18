"""Hostile-input checks for a checkpoint directory (ADR-0002). Returns a list of violations."""
import hashlib
import json
import struct
from math import prod

from . import modelspec, strictjson

MAX_HEADER = 16 * 1024 * 1024
MAX_JSON = 64 * 1024 * 1024
DTYPES = {"F32": ("fp32", 4), "F16": ("fp16", 2), "BF16": ("bf16", 2)}


def tensors(path):
    """Read only the safetensors header, bounded, and check that offsets tile the file."""
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(8)
        if len(head) < 8 or (n := struct.unpack("<Q", head)[0]) > min(MAX_HEADER, size - 8):
            raise ValueError("header")
        meta = strictjson.loads(f.read(n))
    meta.pop("__metadata__", None)
    end = 0
    for t in sorted(meta.values(), key=lambda t: t["data_offsets"]):
        lo, hi = t["data_offsets"]
        if lo != end or t["dtype"] not in DTYPES or hi - lo != prod(t["shape"]) * DTYPES[t["dtype"]][1]:
            raise ValueError("offsets")
        end = hi
    if end != size - 8 - n:
        raise ValueError("length")
    return {k: (DTYPES[v["dtype"]][0], v["shape"]) for k, v in meta.items()}


def violations(root, validate):
    """validate(schema_ref, doc) raises on schema failure."""
    manifest = root / "manifest.json"
    if not manifest.is_file() or manifest.is_symlink():
        return ["incomplete"]
    try:
        doc = strictjson.loads(manifest.read_bytes())
        validate("checkpoint-manifest", doc)
    except Exception:
        return ["manifest_invalid"]
    for name, want in doc["files"].items():  # names are a closed set in the schema: no traversal possible
        p = root / name
        if p.is_symlink() or not p.is_file():
            return [f"missing:{name}"]
        if p.stat().st_size != want["size"]:
            return [f"size:{name}"]
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != want["sha256"]:
                return [f"sha256:{name}"]
    state = {}
    for part, ref in [("spec", "modelspec"), ("optimizer", "checkpoint-state#optimizer"), ("scheduler", "checkpoint-state#scheduler"),
                      ("scaler", "checkpoint-state#scaler"), ("rng", "checkpoint-state#rng"), ("dataloader", "checkpoint-state#dataloader")]:
        p = root / f"{part}.json"
        try:
            if p.stat().st_size > MAX_JSON:
                raise ValueError
            state[part] = strictjson.loads(p.read_bytes())
            validate(ref, state[part])
        except Exception:
            return [f"schema:{part}.json"]
    spec, opt = state["spec"], state["optimizer"]
    if modelspec.violations(spec) or spec["fingerprint"] != doc["spec_fingerprint"]:
        return ["spec_mismatch"]
    try:
        weights, slots = tensors(root / "model.safetensors"), tensors(root / "optimizer.safetensors")
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return ["safetensors_invalid"]
    want = {p["name"]: (p["dtype"], p["shape"]) for p in spec["params"]}
    if weights != want:
        return ["model_tensors_mismatch"]
    trained = {p["name"] for p in spec["params"] if p["trainable"]}
    listed = [n for g in opt["groups"] for n in g["params"]]
    if sorted(listed) != sorted(trained) or set(opt["param_steps"]) != trained:
        return ["optimizer_params_mismatch"]
    if slots != {f"{n}/{s}": ("fp32", want[n][1]) for n in trained for s in opt["slots"]}:
        return ["optimizer_tensors_mismatch"]
    return []
