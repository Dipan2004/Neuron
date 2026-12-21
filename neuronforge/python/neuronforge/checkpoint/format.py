"""Closed checkpoint-v1 documents and bounded safetensors-header inspection."""
from __future__ import annotations

import json
import struct
from math import prod
from pathlib import Path

from neuronforge.contracts import schema_errors, validator
from neuronforge.checkpoint import io
from neuronforge.training.runtime import TRAIN_DTYPE_FP32

MAX_HEADER = 16 * 1024 * 1024
MAX_JSON = 64 * 1024 * 1024
SAFE_DTYPES = {"F32": (TRAIN_DTYPE_FP32, 4)}


def json_bytes(document, *, pretty=False):
    return (json.dumps(document, ensure_ascii=False, allow_nan=False,
                       indent=2 if pretty else None,
                       separators=None if pretty else (",", ":")) + "\n").encode("utf-8")


def strict_document(path):
    path = Path(path)
    if io.file_size(path) > MAX_JSON:
        raise ValueError("JSON document exceeds the checkpoint size limit")
    from neuronforge.contracts import loads_strict

    return loads_strict(io.read_bytes(path).decode("utf-8"))


def validate_manifest(document):
    errors = schema_errors("checkpoint-manifest", document)
    if errors:
        raise ValueError(f"manifest schema: {errors[0][0] or '<root>'}: {errors[0][1]}")


def validate_state(name, document):
    base = validator("checkpoint-state")
    base.evolve(schema={"$ref": f"urn:neuronforge:schema:checkpoint-state:1#/$defs/{name}"}).validate(document)


def tensor_headers(path):
    """Return {name: (dtype, shape)} after bounded header and data-layout checks."""
    path = Path(path)
    size = io.file_size(path)
    with io.open_file(path, "rb") as stream:
        first = stream.read(8)
        if len(first) != 8:
            raise ValueError("safetensors header is truncated")
        header_size = struct.unpack("<Q", first)[0]
        if header_size > MAX_HEADER or header_size > size - 8:
            raise ValueError("safetensors header exceeds its limit")
        from neuronforge.contracts import loads_strict

        header = loads_strict(stream.read(header_size).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be an object")
    header.pop("__metadata__", None)
    result = {}
    spans = []
    for name, tensor in header.items():
        if not isinstance(tensor, dict) or set(tensor) != {"dtype", "shape", "data_offsets"}:
            raise ValueError("invalid safetensors tensor header")
        dtype = tensor["dtype"]
        shape = tensor["shape"]
        offsets = tensor["data_offsets"]
        if dtype not in SAFE_DTYPES or not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError("unsupported safetensors dtype or shape")
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                any(type(offset) is not int or offset < 0 for offset in offsets)):
            raise ValueError("invalid safetensors offsets")
        low, high = offsets
        if high < low or high - low != prod(shape) * SAFE_DTYPES[dtype][1]:
            raise ValueError("safetensors tensor byte size does not match shape")
        spans.append((low, high))
        result[name] = (SAFE_DTYPES[dtype][0], shape)
    cursor = 0
    for low, high in sorted(spans):
        if low != cursor:
            raise ValueError("safetensors offsets do not tile the data region")
        cursor = high
    if cursor != size - 8 - header_size:
        raise ValueError("safetensors data length does not match the file")
    return result
