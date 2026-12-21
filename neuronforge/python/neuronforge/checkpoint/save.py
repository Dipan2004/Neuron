"""Atomic checkpoint-v1 serialization and retention."""
from __future__ import annotations

import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from neuronforge.checkpoint.errors import CheckpointError
from neuronforge.checkpoint.format import json_bytes, validate_manifest, validate_state
from neuronforge.checkpoint import io
from neuronforge.checkpoint.rng import encode as encode_rng
from neuronforge.training.runtime import TRAIN_DTYPE_FP32

_STEP_NAME = re.compile(r"^step_(\d{6,})$")


def _model_tensors(model, run, runtime):
    parameters = dict(model.named_parameters())
    expected = {entry["name"]: entry for entry in run.spec["params"]}
    if set(parameters) != set(expected):
        raise CheckpointError("model parameter names differ from the run ModelSpec", error_code="E_CHECKPOINT_MISMATCH")
    result = {}
    for name, parameter in parameters.items():
        entry = expected[name]
        if tuple(parameter.shape) != tuple(entry["shape"]) or parameter.dtype != runtime.dtype:
            raise CheckpointError(f"model parameter shape or dtype differs from ModelSpec: {name}",
                                  error_code="E_CHECKPOINT_MISMATCH")
        result[name] = parameter.detach().to(device=runtime.device).contiguous()
    return parameters, result


def _optimizer_documents(model, optimizer, run, runtime, step):
    if isinstance(optimizer, torch.optim.AdamW):
        optimizer_type = "adamw"
        slots = ["exp_avg", "exp_avg_sq"] if step else []
    elif isinstance(optimizer, torch.optim.SGD):
        optimizer_type = "sgd"
        slots = ["momentum_buffer"] if step and optimizer.defaults["momentum"] > 0 else []
    else:
        raise CheckpointError("checkpoint supports only AdamW and SGD", error_code="E_CHECKPOINT_MISMATCH")
    configured_type = run.config.to_dict()["optimizer"]["type"]
    if optimizer_type != configured_type:
        raise CheckpointError("optimizer type differs from TrainConfig", error_code="E_CHECKPOINT_MISMATCH")

    name_by_id = {id(parameter): name for name, parameter in model.named_parameters()}
    groups = []
    all_parameters = []
    for group in optimizer.param_groups:
        names = []
        for parameter in group["params"]:
            name = name_by_id.get(id(parameter))
            if name is None:
                raise CheckpointError("optimizer contains a parameter absent from the model", error_code="E_CHECKPOINT_MISMATCH")
            names.append(name)
            all_parameters.append((name, parameter))
        hyper = {"lr": float(group["lr"]), "weight_decay": float(group["weight_decay"])}
        if optimizer_type == "adamw":
            hyper.update({"beta1": float(group["betas"][0]), "beta2": float(group["betas"][1]),
                          "eps": float(group["eps"])})
        else:
            hyper.update({"momentum": float(group["momentum"]), "nesterov": bool(group["nesterov"])})
        groups.append({"params": names, "hyper": hyper})

    expected_trainable = {entry["name"] for entry in run.spec["params"] if entry["trainable"]}
    names = [name for name, _ in all_parameters]
    if len(names) != len(set(names)) or set(names) != expected_trainable:
        raise CheckpointError("optimizer membership differs from trainable ModelSpec parameters",
                              error_code="E_CHECKPOINT_MISMATCH")
    trainable = [entry for entry in run.spec["params"] if entry["trainable"]]
    expected_groups = ([entry["name"] for entry in trainable if len(entry["shape"]) >= 2],
                       [entry["name"] for entry in trainable if len(entry["shape"]) < 2])
    if len(groups) != 2 or [group["params"] for group in groups] != [list(group) for group in expected_groups]:
        raise CheckpointError("optimizer parameter groups differ from the ModelSpec grouping",
                              error_code="E_CHECKPOINT_MISMATCH")

    tensor_state = {}
    param_steps = {}
    observed_slots = set()
    populated = 0
    for name, parameter in all_parameters:
        state = optimizer.state.get(parameter, {})
        state_slots = set(state) - {"step"}
        if state_slots - {"exp_avg", "exp_avg_sq", "momentum_buffer"}:
            raise CheckpointError(f"unsupported optimizer state for {name}", error_code="E_CHECKPOINT_MISMATCH")
        if state:
            populated += 1
        observed_slots.update(state_slots)
        if optimizer_type == "adamw" and "step" in state:
            raw_step = state["step"]
            actual_step = int(raw_step.item()) if isinstance(raw_step, torch.Tensor) else int(raw_step)
            if actual_step != step:
                raise CheckpointError(f"AdamW step count for {name} differs from manifest step",
                                      error_code="E_CHECKPOINT_MISMATCH")
        elif optimizer_type == "adamw" and step:
            raise CheckpointError(f"AdamW state is missing for {name}", error_code="E_CHECKPOINT_MISMATCH")
        param_steps[name] = step
        for slot in state_slots:
            value = state[slot]
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(parameter.shape) or value.dtype != runtime.dtype:
                raise CheckpointError(f"optimizer tensor has an invalid shape or dtype: {name}/{slot}",
                                      error_code="E_CHECKPOINT_MISMATCH")
            tensor_state[f"{name}/{slot}"] = value.detach().to(device=runtime.device).contiguous()

    expected_slot_set = set(slots)
    if observed_slots != expected_slot_set:
        if not (step == 0 and not observed_slots):
            raise CheckpointError("optimizer slot state is incomplete or inconsistent", error_code="E_CHECKPOINT_MISMATCH")
    if populated not in (0, len(all_parameters)):
        raise CheckpointError("optimizer state is populated for only part of the model", error_code="E_CHECKPOINT_MISMATCH")
    if expected_slot_set and populated == 0:
        raise CheckpointError("optimizer state is empty after completed steps", error_code="E_CHECKPOINT_MISMATCH")
    return ({"v": 1, "type": optimizer_type, "groups": groups, "param_steps": param_steps,
             "slots": slots}, tensor_state)


def _scheduler_document(run, step):
    config = run.config.to_dict()
    scheduler = config["scheduler"]
    schedule_config = {"lr": config["optimizer"]["lr"]}
    if scheduler["type"] == "linear_warmup_cosine":
        schedule_config.update({"warmup_steps": scheduler["warmup_steps"],
                                "max_steps": config["length"]["max_steps"],
                                "min_lr_ratio": scheduler["min_lr_ratio"]})
    return {"v": 1, "type": scheduler["type"], "config": schedule_config, "last_step": step}


def _environment(runtime):
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": str(runtime.device),
        "dtype": TRAIN_DTYPE_FP32,
        "num_threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
    }


def _retention(run, keep_last, *, protected_path=None):
    if keep_last is None:
        return
    if type(keep_last) is not int or keep_last < 1:
        raise CheckpointError("checkpoint keep_last must be a positive integer or null",
                              error_code="E_CHECKPOINT_WRITE")
    root = Path(run.path) / "checkpoints"
    candidates = []
    for path in io.iterdir(root):
        match = _STEP_NAME.fullmatch(path.name)
        if match and io.is_dir(path) and not io.is_symlink(path) and io.is_file(path / "manifest.json"):
            try:
                from neuronforge.checkpoint import verify

                verify(path, run=run)
            except Exception:
                # A manifest-bearing but corrupt checkpoint does not count toward retention.
                continue
            candidates.append((int(match.group(1)), path))
    candidates.sort()
    retained = {path for _, path in candidates[-keep_last:]}
    if protected_path is not None:
        protected_path = Path(protected_path)
        if protected_path not in {path for _, path in candidates}:
            raise CheckpointError("new checkpoint is not valid for retention", error_code="E_CHECKPOINT_CORRUPT")
        retained.add(protected_path)
    for _, old in candidates:
        if old in retained:
            continue
        # Invalidate first; a crash during removal cannot expose a partial checkpoint.
        manifest = old / "manifest.json"
        if io.is_symlink(manifest) or not io.is_file(manifest):
            continue
        io.unlink(manifest)
        io.sync_directory(old)
        for child in io.iterdir(old):
            if io.is_symlink(child) or io.is_file(child):
                io.unlink(child)
            elif io.is_dir(child):
                io.remove_tree(child)
        io.rmdir(old)
        io.sync_directory(root)


def save(run, model, optimizer, sampler, runtime, *, attempt, step, tokens_seen, event_writer, reason="interval"):
    """Save one resumable checkpoint, publish its manifest last, then report it durably."""
    if type(step) is not int or step < 0 or type(tokens_seen) is not int or tokens_seen < 0:
        raise CheckpointError("step and tokens_seen must be non-negative integers", error_code="E_CHECKPOINT_MISMATCH")
    if type(attempt) is not int or attempt < 1:
        raise CheckpointError("attempt must be a positive integer", error_code="E_CHECKPOINT_MISMATCH")
    if reason not in {"interval", "time", "command", "stop", "final"}:
        raise CheckpointError("unsupported checkpoint reason", error_code="E_CHECKPOINT_MISMATCH")
    if not callable(getattr(event_writer, "emit", None)):
        raise CheckpointError("checkpoint save requires the accepted EventWriter interface",
                              error_code="E_CHECKPOINT_WRITE")
    config = run.config.to_dict()
    sequence_length = run.spec["dims"]["seq_len"]
    expected_tokens = step * config["batch"]["micro_batch_size"] * config["batch"]["grad_accum_steps"] * sequence_length
    if tokens_seen != expected_tokens or step > config["length"]["max_steps"]:
        raise CheckpointError("step or tokens_seen is inconsistent with TrainConfig", error_code="E_CHECKPOINT_MISMATCH")
    try:
        sampler_state = sampler.state_dict()
        if (sampler_state["seed"] != config["seed"] or sampler_state["sequence_length"] != sequence_length or
                sampler_state["cursor"] > sampler.window_count):
            raise CheckpointError("sampler state differs from run configuration", error_code="E_CHECKPOINT_MISMATCH")
        step_windows = config["batch"]["micro_batch_size"] * config["batch"]["grad_accum_steps"]
        steps_per_epoch = sampler.window_count // step_windows
        if step == 0:
            expected_epoch, expected_cursor = 0, 0
        elif steps_per_epoch:
            expected_epoch = (step - 1) // steps_per_epoch
            expected_cursor = ((step - 1) % steps_per_epoch + 1) * step_windows
        else:
            raise CheckpointError("dataset cannot fit one optimizer step per epoch", error_code="E_CHECKPOINT_MISMATCH")
        if (sampler_state["epoch"], sampler_state["cursor"]) != (expected_epoch, expected_cursor):
            raise CheckpointError("sampler position does not match completed optimizer steps",
                                  error_code="E_CHECKPOINT_MISMATCH")
        _, model_tensors = _model_tensors(model, run, runtime)
        optimizer_document, optimizer_tensors = _optimizer_documents(model, optimizer, run, runtime, step)
        run_spec_bytes = io.read_bytes(Path(run.path) / "spec.json")
        run_config_bytes = io.read_bytes(Path(run.path) / "train_config.json")
        if not run_spec_bytes or not run_config_bytes:
            raise OSError("run snapshot is empty")
        from neuronforge.checkpoint.format import strict_document
        if strict_document(Path(run.path) / "spec.json") != run.spec:
            raise CheckpointError("run spec.json differs from its validated ModelSpec", error_code="E_SPEC_MISMATCH")
        if strict_document(Path(run.path) / "train_config.json") != config:
            raise CheckpointError("run train_config.json differs from its validated TrainConfig",
                                  error_code="E_CONFIG_MISMATCH")
        if run.dataset.fingerprint != config["dataset"]["fingerprint"]:
            raise CheckpointError("run dataset fingerprint differs from TrainConfig", error_code="E_DATASET_MISMATCH")
        run_rng_document = encode_rng(runtime)
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"cannot capture checkpoint state: {exc}", error_code="E_CHECKPOINT_WRITE") from exc

    dataloader = {"v": 1, **sampler_state}
    scheduler_document = _scheduler_document(run, step)
    scaler_document = {"v": 1, "enabled": False, "scale": None, "growth_tracker": None}
    documents = {
        "optimizer.json": optimizer_document,
        "scheduler.json": scheduler_document,
        "scaler.json": scaler_document,
        "rng.json": run_rng_document,
        "dataloader.json": dataloader,
    }
    try:
        for part, document in (("optimizer", optimizer_document), ("scheduler", scheduler_document),
                               ("scaler", scaler_document), ("rng", run_rng_document),
                               ("dataloader", dataloader)):
            validate_state(part, document)
    except Exception as exc:
        raise CheckpointError(f"captured checkpoint state violates the M0 schema: {exc}",
                              error_code="E_CHECKPOINT_MISMATCH") from exc
    run_dir = Path(run.path)
    root = run_dir / "checkpoints"
    if io.is_dir(root) and not io.is_symlink(root):
        allocated_steps = []
        for path in io.iterdir(root):
            match = _STEP_NAME.fullmatch(path.name)
            if match:
                allocated_steps.append(int(match.group(1)))
        if allocated_steps and step <= max(allocated_steps):
            raise CheckpointError("checkpoint steps must be strictly increasing within a run",
                                  error_code="E_CHECKPOINT_MISMATCH")
    io.mkdir(root, exist_ok=True)
    if io.is_symlink(root) or not io.is_dir(root):
        raise CheckpointError("checkpoint root is not a regular directory", error_code="E_CHECKPOINT_WRITE")
    name = f"step_{step:06d}"
    temporary = root / f"{name}.tmp"
    final = root / name
    if io.exists(temporary) or io.is_symlink(temporary) or io.exists(final) or io.is_symlink(final):
        raise CheckpointError(f"checkpoint destination already exists: {final}", error_code="E_CHECKPOINT_WRITE")

    owned_temporary = False
    published_directory = False
    manifest_published = False
    try:
        io.mkdir(temporary)
        owned_temporary = True
        io.save_tensors(temporary / "model.safetensors", model_tensors)
        io.sync_file(temporary / "model.safetensors")
        io.save_tensors(temporary / "optimizer.safetensors", optimizer_tensors)
        io.sync_file(temporary / "optimizer.safetensors")
        for file_name, document in documents.items():
            io.write_new(temporary / file_name, json_bytes(document))
        io.write_new(temporary / "spec.json", run_spec_bytes)
        io.write_new(temporary / "train_config.json", run_config_bytes)
        for child in io.iterdir(temporary):
            if io.is_file(child):
                io.sync_file(child)
        io.sync_directory(temporary)
        files = {child.name: {"sha256": io.sha256_file(child), "size": io.file_size(child)}
                 for child in io.iterdir(temporary) if io.is_file(child)}
        if set(files) != {"model.safetensors", "optimizer.safetensors", *documents, "spec.json", "train_config.json"}:
            raise OSError("checkpoint file set is incomplete before publication")
        metadata = run.metadata
        manifest = {
            "format_version": 1,
            "run_id": run.run_id,
            "attempt": attempt,
            "step": step,
            "epoch": sampler_state["epoch"],
            "tokens_seen": tokens_seen,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
            "spec_fingerprint": metadata["spec_fingerprint"],
            "train_config_fingerprint": metadata["train_config_fingerprint"],
            "dataset_fingerprint": metadata["dataset_fingerprint"],
            "environment": _environment(runtime),
            "files": files,
        }
        validate_manifest(manifest)
        io.rename_directory(temporary, final)
        published_directory = True
        io.sync_directory(root)
        manifest_temp = final / "manifest.json.tmp"
        io.write_new(manifest_temp, json_bytes(manifest, pretty=True))
        io.replace_file(manifest_temp, final / "manifest.json")
        manifest_published = True
        io.sync_directory(final)
        io.sync_directory(root)
    except BaseException as exc:
        for cleanup in (temporary if owned_temporary else None,
                        final if published_directory and not manifest_published else None):
            if cleanup is None:
                continue
            try:
                io.remove_tree(cleanup)
            except OSError:
                pass
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        if isinstance(exc, CheckpointError):
            raise
        raise CheckpointError(f"checkpoint write failed for {final}: {exc}", error_code="E_CHECKPOINT_WRITE") from exc

    manifest_hash = io.sha256_file(final / "manifest.json")
    event_writer.emit("checkpoint.saved", {
        "step": step,
        "path": f"checkpoints/{name}",
        "manifest_sha256": manifest_hash,
        "reason": reason,
    })
    try:
        _retention(run, config["checkpoint"]["keep_last"], protected_path=final)
    except Exception as exc:
        raise CheckpointError(f"checkpoint retention failed after publishing {final}: {exc}",
                              error_code="E_CHECKPOINT_WRITE") from exc
    return final
