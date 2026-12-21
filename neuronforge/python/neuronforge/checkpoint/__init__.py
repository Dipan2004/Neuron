"""M0-compatible checkpoint discovery and hostile-input verification."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from neuronforge.checkpoint.errors import CheckpointError
from neuronforge.checkpoint.format import strict_document, tensor_headers, validate_manifest, validate_state
from neuronforge.checkpoint import io
from neuronforge.spec import SpecError, validate_spec

_STEP_NAME = re.compile(r"^step_(\d{6,})$")
_STATE_FILES = frozenset({
    "model.safetensors", "optimizer.safetensors", "optimizer.json", "scheduler.json",
    "scaler.json", "rng.json", "dataloader.json", "spec.json", "train_config.json",
})


@dataclass(frozen=True)
class CheckpointInfo:
    path: Path
    manifest: dict


def _run_path(run_or_path):
    return Path(run_or_path.path if hasattr(run_or_path, "path") else run_or_path)


def list(run_or_path):
    """List manifest-bearing checkpoint directories in integer step order."""
    root = _run_path(run_or_path) / "checkpoints"
    if not io.is_dir(root) or io.is_symlink(root):
        return []
    entries = []
    for path in io.iterdir(root):
        match = _STEP_NAME.fullmatch(path.name)
        if match and io.is_dir(path) and not io.is_symlink(path) and io.is_file(path / "manifest.json"):
            entries.append((int(match.group(1)), path))
    return [path for _, path in sorted(entries)]


def latest(run_or_path):
    """Return the newest checkpoint candidate without falling back after verification failure."""
    candidates = list(run_or_path)
    if not candidates:
        raise CheckpointError(f"no complete checkpoint found for {_run_path(run_or_path)}",
                              error_code="E_CHECKPOINT_NOT_FOUND")
    return candidates[-1]


def cleanup_orphans(run_or_path):
    """Remove only checkpoint temp or manifest-less directories left by interrupted saves."""
    from neuronforge.checkpoint.io import remove_tree, sync_directory

    root = _run_path(run_or_path) / "checkpoints"
    if not io.is_dir(root) or io.is_symlink(root):
        return 0
    removed = 0
    for path in io.iterdir(root):
        if io.is_symlink(path):
            continue
        if re.fullmatch(r"step_\d{6,}\.tmp", path.name) or (
                _STEP_NAME.fullmatch(path.name) and io.is_dir(path) and not io.exists(path / "manifest.json")):
            remove_tree(path)
            removed += 1
    if removed:
        sync_directory(root)
    return removed


def _fail(code, message):
    raise CheckpointError(message, error_code=code)


def _structural(path):
    path = Path(path)
    manifest_path = path / "manifest.json"
    if io.is_symlink(path) or not io.is_dir(path):
        _fail("E_CHECKPOINT_CORRUPT", f"checkpoint directory is missing or unsafe: {path}")
    if not io.exists(manifest_path) or io.is_symlink(manifest_path):
        entries = {child.name for child in io.iterdir(path)}
        if entries == {"model.safetensors", "spec.json"}:
            _fail("E_CHECKPOINT_NOT_RESUMABLE", f"weights-only directory is not resumable: {path}")
        _fail("E_CHECKPOINT_CORRUPT", f"checkpoint manifest is missing: {path}")
    try:
        manifest = strict_document(manifest_path)
        if not isinstance(manifest, dict):
            raise ValueError("manifest must be an object")
        version = manifest.get("format_version")
        if type(version) is not int or version != 1:
            _fail("E_CHECKPOINT_UNSUPPORTED", f"unsupported checkpoint format version: {version!r}")
        validate_manifest(manifest)
    except CheckpointError:
        raise
    except Exception as exc:
        _fail("E_CHECKPOINT_CORRUPT", f"invalid checkpoint manifest at {path}: {exc}")

    if set(manifest["files"]) != _STATE_FILES:
        _fail("E_CHECKPOINT_CORRUPT", "checkpoint manifest file set does not match checkpoint v1")
    permitted_entries = _STATE_FILES | {"manifest.json"}
    try:
        actual_entries = {}
        for child in io.iterdir(path):
            if io.is_symlink(child):
                _fail("E_CHECKPOINT_CORRUPT", f"checkpoint contains a symlink: {child.name}")
            actual_entries[child.name] = child
        if set(actual_entries) != permitted_entries:
            _fail("E_CHECKPOINT_CORRUPT", "checkpoint directory entries do not match checkpoint v1")
        if any(not io.is_file(actual_entries[name]) for name in permitted_entries):
            _fail("E_CHECKPOINT_CORRUPT", "checkpoint contains a non-file entry")
    except CheckpointError:
        raise
    except OSError as exc:
        _fail("E_CHECKPOINT_CORRUPT", f"cannot enumerate checkpoint directory: {exc}")
    for name, expected in manifest["files"].items():
        file_path = path / name
        if io.is_symlink(file_path) or not io.is_file(file_path):
            _fail("E_CHECKPOINT_CORRUPT", f"checkpoint file is missing or unsafe: {name}")
        try:
            if io.file_size(file_path) != expected["size"]:
                _fail("E_CHECKPOINT_CORRUPT", f"checkpoint file size mismatch: {name}")
            if io.sha256_file(file_path) != expected["sha256"]:
                _fail("E_CHECKPOINT_CORRUPT", f"checkpoint file hash mismatch: {name}")
        except OSError as exc:
            _fail("E_CHECKPOINT_CORRUPT", f"cannot read checkpoint file {name}: {exc}")

    documents = {}
    refs = {"optimizer": "optimizer", "scheduler": "scheduler", "scaler": "scaler",
            "rng": "rng", "dataloader": "dataloader"}
    try:
        documents["spec"] = strict_document(path / "spec.json")
        validate_spec(documents["spec"])
        for file_stem, schema_part in refs.items():
            document = strict_document(path / f"{file_stem}.json")
            validate_state(schema_part, document)
            documents[file_stem] = document
        model_tensors = tensor_headers(path / "model.safetensors")
        optimizer_tensors = tensor_headers(path / "optimizer.safetensors")
    except Exception as exc:
        _fail("E_CHECKPOINT_CORRUPT", f"invalid checkpoint contents at {path}: {exc}")

    spec = documents["spec"]
    if spec["fingerprint"] != manifest["spec_fingerprint"]:
        _fail("E_SPEC_MISMATCH", "checkpoint ModelSpec fingerprint differs from its manifest")
    match = _STEP_NAME.fullmatch(path.name)
    if match and int(match.group(1)) != manifest["step"]:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint directory step differs from manifest step")
    expected_model = {entry["name"]: (entry["dtype"], entry["shape"]) for entry in spec["params"]}
    if model_tensors != expected_model:
        _fail("E_CHECKPOINT_CORRUPT", "model tensor names, shapes, or dtypes do not match the ModelSpec")
    trained = {entry["name"] for entry in spec["params"] if entry["trainable"]}
    optimizer = documents["optimizer"]
    listed = [name for group in optimizer["groups"] for name in group["params"]]
    if len(listed) != len(set(listed)) or set(listed) != trained or set(optimizer["param_steps"]) != trained:
        _fail("E_CHECKPOINT_MISMATCH", "optimizer parameter membership does not match the ModelSpec")
    expected_slots = {f"{name}/{slot}": ("fp32", expected_model[name][1])
                      for name in trained for slot in optimizer["slots"]}
    if optimizer_tensors != expected_slots:
        _fail("E_CHECKPOINT_CORRUPT", "optimizer tensor names, shapes, or dtypes do not match optimizer.json")
    return CheckpointInfo(path, manifest), documents


def _verify_run(info, documents, run):
    manifest, path = info.manifest, info.path
    config = run.config.to_dict()
    spec = run.spec
    if manifest["run_id"] != run.run_id:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint run_id does not match the open run")
    if manifest["spec_fingerprint"] != spec["fingerprint"] or documents["spec"] != spec:
        _fail("E_SPEC_MISMATCH", "checkpoint ModelSpec does not match the run")
    if manifest["dataset_fingerprint"] != config["dataset"]["fingerprint"]:
        _fail("E_DATASET_MISMATCH", "checkpoint dataset fingerprint differs from TrainConfig")
    if manifest["dataset_fingerprint"] != run.dataset.fingerprint:
        _fail("E_DATASET_MISMATCH", ("checkpoint dataset fingerprint differs from the current dataset: "
                                     f"checkpoint {manifest['dataset_fingerprint']}, current {run.dataset.fingerprint}"))
    try:
        run_spec_bytes = io.read_bytes(_run_path(run) / "spec.json")
        run_config_bytes = io.read_bytes(_run_path(run) / "train_config.json")
        if io.read_bytes(path / "spec.json") != run_spec_bytes:
            _fail("E_SPEC_MISMATCH", "checkpoint spec.json is not the run's immutable ModelSpec copy")
        if io.read_bytes(path / "train_config.json") != run_config_bytes:
            _fail("E_CONFIG_MISMATCH", "checkpoint train_config.json differs from the run snapshot")
    except OSError as exc:
        _fail("E_CHECKPOINT_CORRUPT", f"cannot compare checkpoint snapshots: {exc}")
    if manifest["train_config_fingerprint"] != run.config.fingerprint:
        _fail("E_CONFIG_MISMATCH", "checkpoint TrainConfig fingerprint differs from the run")
    if manifest["dataset_fingerprint"] != run.metadata["dataset_fingerprint"]:
        _fail("E_DATASET_MISMATCH", "checkpoint dataset fingerprint differs from run metadata")
    if manifest["spec_fingerprint"] != run.metadata["spec_fingerprint"]:
        _fail("E_SPEC_MISMATCH", "checkpoint spec fingerprint differs from run metadata")
    if manifest["train_config_fingerprint"] != run.metadata["train_config_fingerprint"]:
        _fail("E_CONFIG_MISMATCH", "checkpoint TrainConfig fingerprint differs from run metadata")

    step = manifest["step"]
    if step > config["length"]["max_steps"]:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint step exceeds TrainConfig length.max_steps")
    dataloader = documents["dataloader"]
    if dataloader["seed"] != config["seed"] or dataloader["sequence_length"] != spec["dims"]["seq_len"]:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint dataloader seed or sequence length differs from the run")
    if dataloader["epoch"] != manifest["epoch"]:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint dataloader epoch differs from manifest epoch")
    from neuronforge.data.store import window_counts
    train_tokens = run.dataset.manifest["splits"]["train"]["tokens"]
    windows, _ = window_counts(train_tokens, spec["dims"]["seq_len"])
    step_windows = config["batch"]["micro_batch_size"] * config["batch"]["grad_accum_steps"]
    if dataloader["cursor"] > windows or dataloader["cursor"] % step_windows:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint dataloader cursor is not a valid optimizer-step boundary")
    steps_per_epoch = windows // step_windows
    if not steps_per_epoch:
        _fail("E_CHECKPOINT_MISMATCH", "run dataset cannot fit one optimizer step per epoch")
    if step == 0:
        expected_epoch, expected_cursor = 0, 0
    else:
        expected_epoch = (step - 1) // steps_per_epoch
        expected_cursor = ((step - 1) % steps_per_epoch + 1) * step_windows
    if (dataloader["epoch"], dataloader["cursor"]) != (expected_epoch, expected_cursor):
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint sampler position does not match completed optimizer steps")
    if manifest["tokens_seen"] != step * config["batch"]["micro_batch_size"] * config["batch"]["grad_accum_steps"] * spec["dims"]["seq_len"]:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint tokens_seen differs from completed optimizer steps")
    if documents["scheduler"]["last_step"] != step:
        _fail("E_CHECKPOINT_MISMATCH", "scheduler last_step differs from manifest step")
    if documents["scaler"] != {"v": 1, "enabled": False, "scale": None, "growth_tracker": None}:
        _fail("E_CHECKPOINT_MISMATCH", "M3 CPU FP32 checkpoint scaler must be disabled")
    _validate_optimizer_against_run(documents["optimizer"], spec, config, step)
    _validate_scheduler_against_run(documents["scheduler"], config)
    return info


def _expected_groups(spec):
    trainable = [entry for entry in spec["params"] if entry["trainable"]]
    return ([entry["name"] for entry in trainable if len(entry["shape"]) >= 2],
            [entry["name"] for entry in trainable if len(entry["shape"]) < 2])


def _validate_optimizer_against_run(document, spec, config, step):
    optimizer_cfg = config["optimizer"]
    if document["type"] != optimizer_cfg["type"]:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint optimizer type differs from TrainConfig")
    expected = _expected_groups(spec)
    groups = document["groups"]
    if len(groups) != 2 or [group["params"] for group in groups] != [[name for name in names] for names in expected]:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint optimizer groups differ from ModelSpec parameter grouping")
    for name, value in document["param_steps"].items():
        if value != step:
            _fail("E_CHECKPOINT_MISMATCH", f"checkpoint optimizer step for {name} differs from manifest step")
    if optimizer_cfg["type"] == "adamw":
        expected_slots = ["exp_avg", "exp_avg_sq"] if step else []
        fixed = {"beta1": optimizer_cfg["beta1"], "beta2": optimizer_cfg["beta2"],
                 "eps": optimizer_cfg["eps"]}
    else:
        expected_slots = ["momentum_buffer"] if step and optimizer_cfg["momentum"] > 0 else []
        fixed = {"momentum": optimizer_cfg["momentum"], "nesterov": optimizer_cfg["nesterov"]}
    if document["slots"] != expected_slots:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint optimizer slots do not match optimizer configuration")
    for index, group in enumerate(groups):
        hyper = group["hyper"]
        expected_keys = {"lr", "weight_decay", *fixed}
        if set(hyper) != expected_keys:
            _fail("E_CHECKPOINT_MISMATCH", "checkpoint optimizer hyperparameters have unexpected fields")
        expected_decay = optimizer_cfg["weight_decay"] if index == 0 else 0.0
        if hyper.get("weight_decay") != expected_decay or not isinstance(hyper.get("lr"), (int, float)) or hyper["lr"] <= 0:
            _fail("E_CHECKPOINT_MISMATCH", "checkpoint optimizer learning rate or weight decay is invalid")
        if any(hyper.get(key) != value for key, value in fixed.items()):
            _fail("E_CHECKPOINT_MISMATCH", "checkpoint optimizer hyperparameters differ from TrainConfig")


def _validate_scheduler_against_run(document, config):
    scheduler = config["scheduler"]
    if document["type"] != scheduler["type"]:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint scheduler type differs from TrainConfig")
    expected = {"lr": config["optimizer"]["lr"]}
    if scheduler["type"] == "linear_warmup_cosine":
        expected.update({"warmup_steps": scheduler["warmup_steps"], "max_steps": config["length"]["max_steps"],
                         "min_lr_ratio": scheduler["min_lr_ratio"]})
    if document["config"] != expected:
        _fail("E_CHECKPOINT_MISMATCH", "checkpoint scheduler config differs from TrainConfig")


def verify(checkpoint=None, *, run=None):
    """Verify the M0 checkpoint contract and, when supplied, its run compatibility."""
    if checkpoint is None:
        if run is None:
            raise TypeError("verify requires a checkpoint path or run")
        path = latest(run)
    elif hasattr(checkpoint, "path") and hasattr(checkpoint, "metadata"):
        run = checkpoint if run is None else run
        path = latest(checkpoint)
    else:
        path = Path(checkpoint)
    info, documents = _structural(path)
    if run is not None:
        _verify_run(info, documents, run)
    return info


from neuronforge.checkpoint.load import load, load_model
from neuronforge.checkpoint.save import save

__all__ = ["CheckpointError", "CheckpointInfo", "cleanup_orphans", "latest", "list", "load", "load_model", "save", "verify"]
