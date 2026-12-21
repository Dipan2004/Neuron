"""Verified checkpoint and weights-only loading into accepted M1/M3 objects."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch

from neuronforge.checkpoint.errors import CheckpointError
from neuronforge.checkpoint.format import strict_document, tensor_headers
from neuronforge.checkpoint import io
from neuronforge.checkpoint.rng import decode as decode_rng
from neuronforge.spec import validate_spec
from neuronforge.training.runtime import TRAIN_DTYPE_FP32


@dataclass(frozen=True)
class LoadedCheckpoint:
    path: Path
    step: int
    epoch: int
    tokens_seen: int
    scheduler: dict


def _load_safetensors(path, *, device):
    try:
        return io.load_tensors(path, device=device)
    except ImportError as exc:
        raise CheckpointError(str(exc), error_code="E_CHECKPOINT_CORRUPT") from exc
    except Exception as exc:
        raise CheckpointError(f"cannot load safetensors file {path}: {exc}") from exc


def _load_model_tensors(path, spec, runtime):
    tensor_path = Path(path) / "model.safetensors"
    if io.is_symlink(tensor_path) or not io.is_file(tensor_path):
        raise CheckpointError(f"model.safetensors is missing or unsafe in {path}")
    expected = {entry["name"]: (entry["dtype"], entry["shape"]) for entry in spec["params"]}
    try:
        actual = tensor_headers(tensor_path)
    except Exception as exc:
        raise CheckpointError(f"invalid model.safetensors: {exc}") from exc
    if actual != expected:
        raise CheckpointError("model tensor names, shapes, or dtypes do not match ModelSpec")
    return _load_safetensors(tensor_path, device=runtime.device)


def load_model(path, *, runtime):
    """Load a weights-only directory containing model.safetensors and spec.json."""
    from neuronforge.model import build

    path = Path(path)
    if io.is_symlink(path) or not io.is_dir(path):
        raise CheckpointError(f"weights directory is missing or unsafe: {path}", error_code="E_CHECKPOINT_NOT_RESUMABLE")
    if io.is_file(path / "manifest.json"):
        from neuronforge.checkpoint import verify

        verify(path)
    try:
        if io.is_symlink(path / "spec.json"):
            raise ValueError("spec.json is a symlink")
        spec = strict_document(path / "spec.json")
        validate_spec(spec)
    except Exception as exc:
        raise CheckpointError(f"weights-only spec.json is invalid: {exc}", error_code="E_SPEC_MISMATCH") from exc
    tensors = _load_model_tensors(path, spec, runtime)
    model = build(spec).to(runtime.device)
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(tensors[name])
    return model


def _optimizer_state(optimizer, model, document, tensors):
    names_by_id = {id(parameter): name for name, parameter in model.named_parameters()}
    state_dict = optimizer.state_dict()
    state = {}
    for group_index, runtime_group in enumerate(optimizer.param_groups):
        saved_group = document["groups"][group_index]
        if [names_by_id.get(id(parameter)) for parameter in runtime_group["params"]] != saved_group["params"]:
            raise CheckpointError("runtime optimizer group order differs from checkpoint")
        ids = state_dict["param_groups"][group_index]["params"]
        for name, parameter_id in zip(saved_group["params"], ids):
            parameter_state = {}
            if document["type"] == "adamw" and document["param_steps"][name] > 0:
                parameter_state["step"] = torch.tensor(float(document["param_steps"][name]), dtype=torch.float32)
            for slot in document["slots"]:
                parameter_state[slot] = tensors[f"{name}/{slot}"]
            if parameter_state:
                state[parameter_id] = parameter_state
        hyper = saved_group["hyper"]
        runtime_saved_group = state_dict["param_groups"][group_index]
        runtime_saved_group["lr"] = hyper["lr"]
        runtime_saved_group["weight_decay"] = hyper["weight_decay"]
        if document["type"] == "adamw":
            runtime_saved_group["betas"] = (hyper["beta1"], hyper["beta2"])
            runtime_saved_group["eps"] = hyper["eps"]
        else:
            runtime_saved_group["momentum"] = hyper["momentum"]
            runtime_saved_group["nesterov"] = hyper["nesterov"]
    state_dict["state"] = state
    return state_dict


def load(run, checkpoint=None, *, model, optimizer, sampler, runtime):
    """Verify then restore model, optimizer, sampler, scheduler metadata, and run RNG."""
    from neuronforge.checkpoint import verify

    info = verify(checkpoint, run=run)
    from neuronforge.checkpoint import _structural

    _, documents = _structural(info.path)
    try:
        model_tensors = _load_model_tensors(info.path, run.spec, runtime)
        optimizer_tensors = _load_safetensors(info.path / "optimizer.safetensors", device=runtime.device)
        rng_state = decode_rng(documents["rng"])
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"cannot read checkpoint state: {exc}") from exc

    parameters = dict(model.named_parameters())
    if set(parameters) != set(model_tensors):
        raise CheckpointError("current model parameter names differ from checkpoint")
    for name, parameter in parameters.items():
        if tuple(parameter.shape) != tuple(model_tensors[name].shape) or parameter.dtype != runtime.dtype:
            raise CheckpointError(f"current model parameter shape or dtype differs: {name}")
    optimizer_state = _optimizer_state(optimizer, model, documents["optimizer"], optimizer_tensors)
    sampler_state = {key: documents["dataloader"][key]
                     for key in ("epoch", "cursor", "seed", "sequence_length")}

    # Decode/validate the sampler without publishing any checkpoint state.
    if sampler_state["seed"] != run.config.to_dict()["seed"] or sampler_state["sequence_length"] != run.spec["dims"]["seq_len"]:
        raise CheckpointError("checkpoint sampler seed or sequence length differs from run", error_code="E_CHECKPOINT_MISMATCH")
    if sampler_state["cursor"] > sampler.window_count:
        raise CheckpointError("checkpoint sampler cursor exceeds dataset windows", error_code="E_CHECKPOINT_MISMATCH")
    # Validate every sampler field and its dataset binding before changing model,
    # optimizer, RNG, or the caller's sampler instance.
    try:
        sampler_preflight = copy.copy(sampler)
        sampler_preflight.load_state_dict(sampler_state, dataset_fingerprint=run.dataset.fingerprint)
    except Exception as exc:
        raise CheckpointError(f"checkpoint sampler state is incompatible: {exc}",
                              error_code="E_CHECKPOINT_MISMATCH") from exc
    runtime_before = runtime.capture_run_rng_state()
    model_before = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    sampler_before = sampler.state_dict()
    try:
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(model_tensors[name])
        optimizer.load_state_dict(optimizer_state)
        sampler.load_state_dict(sampler_state, dataset_fingerprint=run.dataset.fingerprint)
        runtime.restore_run_rng_state(rng_state)
    except BaseException as exc:
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(model_before[name])
        try:
            optimizer.load_state_dict(optimizer_before)
        except Exception:
            pass
        try:
            sampler.load_state_dict(sampler_before, dataset_fingerprint=run.dataset.fingerprint)
        except Exception:
            pass
        try:
            runtime.restore_run_rng_state(runtime_before)
        except Exception:
            pass
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise CheckpointError(f"cannot restore checkpoint state: {exc}", error_code="E_CHECKPOINT_MISMATCH") from exc
    manifest = info.manifest
    return LoadedCheckpoint(info.path, manifest["step"], manifest["epoch"], manifest["tokens_seen"],
                            documents["scheduler"])
