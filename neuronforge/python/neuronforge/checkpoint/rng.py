"""M0-compatible JSON encoding for the M3-5 run RNG state."""
from __future__ import annotations

import base64
import random

import numpy as np
import torch

from neuronforge.checkpoint.errors import CheckpointError


def encode(runtime):
    state = runtime.capture_run_rng_state()
    version, internal, gauss_next = state["python"]
    pcg = state["numpy_pcg64"]
    torch_bytes = bytes(state["torch_cpu"].tolist())
    return {
        "v": 1,
        "python": {"version": version, "state": list(internal), "gauss_next": gauss_next},
        "numpy": {
            "bit_generator": pcg["bit_generator"],
            "state": str(pcg["state"]["state"]),
            "inc": str(pcg["state"]["inc"]),
            "has_uint32": pcg["has_uint32"],
            "uinteger": pcg["uinteger"],
        },
        "torch_cpu": base64.b64encode(torch_bytes).decode("ascii"),
        "torch_cuda": [],
    }


def decode(document):
    """Validate and decode an already schema-validated rng.json document."""
    try:
        python_state = document["python"]
        pcg = document["numpy"]
        torch_state = torch.tensor(list(base64.b64decode(document["torch_cpu"], validate=True)), dtype=torch.uint8)
        result = {
            "python": (python_state["version"], tuple(python_state["state"]), python_state["gauss_next"]),
            "numpy_pcg64": {
                "bit_generator": pcg["bit_generator"],
                "state": {"state": int(pcg["state"]), "inc": int(pcg["inc"])},
                "has_uint32": pcg["has_uint32"],
                "uinteger": pcg["uinteger"],
            },
            "torch_cpu": torch_state,
        }
        # Validate state representations without touching the process globals.
        random.Random().setstate(result["python"])
        bit_generator = np.random.PCG64()
        bit_generator.state = result["numpy_pcg64"]
        torch.Generator().set_state(torch_state)
        return result
    except (KeyError, TypeError, ValueError, OverflowError, RuntimeError) as exc:
        raise CheckpointError(f"invalid checkpoint RNG state: {exc}") from exc
