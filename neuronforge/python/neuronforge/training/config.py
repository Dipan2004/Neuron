"""Resolved M3 TrainConfig v1 documents, validation, JSON I/O and fingerprints.

This module deliberately depends only on the existing contract helpers and the Python
standard library. It does not import torch, NumPy, or PyYAML.
"""
from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping
from pathlib import Path

from neuronforge.contracts import fingerprint as _fingerprint, loads_strict, schema_errors
from neuronforge.training.runtime import DEVICE_CPU, TRAIN_DTYPE_FP32


class TrainConfigError(ValueError):
    """Invalid TrainConfig v1 document or an invalid dataset-aware configuration."""


def _finite_values(value, path=""):
    if isinstance(value, float) and not math.isfinite(value):
        return [(path or "<root>", "must be finite")]
    if isinstance(value, Mapping):
        errors = []
        for key, item in value.items():
            errors.extend(_finite_values(item, f"{path}.{key}" if path else str(key)))
        return errors
    if isinstance(value, (list, tuple)):
        errors = []
        for i, item in enumerate(value):
            errors.extend(_finite_values(item, f"{path}/{i}"))
        return errors
    return []


def _window_counts(dataset, sequence_length):
    """Read train/validation window counts from an M2 Dataset or its manifest, without reading token bytes."""
    from neuronforge.data.store import window_counts

    manifest = getattr(dataset, "manifest", dataset)
    if not isinstance(manifest, Mapping) or not isinstance(manifest.get("splits"), Mapping):
        raise TrainConfigError("dataset must be an M2 Dataset or dataset manifest with split token counts")
    counts = {}
    for split in ("train", "validation"):
        entry = manifest["splits"].get(split)
        if not isinstance(entry, Mapping) or type(entry.get("tokens")) is not int:
            raise TrainConfigError(f"dataset manifest is missing the {split} token count")
        counts[split], _ = window_counts(entry["tokens"], sequence_length)
    return counts


def validate_config(document, *, dataset=None, sequence_length=None):
    """Validate a TrainConfig document; optionally enforce M2 dataset-size rules.

    Returns ``None`` on success and raises ``TrainConfigError`` with field paths on failure.
    Dataset-size checks require both an M2 Dataset/manifest and the M1 sequence length.
    Calling without either argument performs schema and static cross-field validation
    only; a training entry point must use dataset-aware validation before starting.
    They inspect only manifest token counts; token arrays are not opened or mapped.
    """
    if not isinstance(document, Mapping):
        raise TrainConfigError(f"TrainConfig must be an object, got {type(document).__name__}")
    if errors := _finite_values(document):
        path, message = errors[0]
        raise TrainConfigError(f"{path}: {message}")
    if errors := schema_errors("train-config", document):
        path, message = errors[0]
        suffix = f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""
        raise TrainConfigError(f"schema: {path or '<root>'}: {message}{suffix}")

    optimizer = document["optimizer"]
    if optimizer["type"] == "sgd" and optimizer["nesterov"] and optimizer["momentum"] <= 0:
        raise TrainConfigError("optimizer.nesterov requires optimizer.momentum > 0")
    scheduler = document["scheduler"]
    if scheduler["type"] == "linear_warmup_cosine" and scheduler["warmup_steps"] >= document["length"]["max_steps"]:
        raise TrainConfigError("scheduler.warmup_steps must be less than length.max_steps")

    if (dataset is None) != (sequence_length is None):
        raise TrainConfigError("dataset and sequence_length must be provided together")
    if dataset is not None:
        if type(sequence_length) is not int or sequence_length < 1:
            raise TrainConfigError("sequence_length must be a positive integer")
        if hasattr(dataset, "fingerprint") and document["dataset"]["fingerprint"] != dataset.fingerprint:
            raise TrainConfigError("dataset fingerprint does not match the supplied M2 Dataset")
        counts = _window_counts(dataset, sequence_length)
        required = document["batch"]["micro_batch_size"] * document["batch"]["grad_accum_steps"]
        if counts["train"] < required:
            raise TrainConfigError("E_DATASET_TOO_SMALL: training split cannot fit one optimizer step")
        if counts["validation"] < 1:
            raise TrainConfigError("E_DATASET_TOO_SMALL: validation split must contain at least one window")
    return None


def config_fingerprint(document):
    """RFC 8785 SHA-256 fingerprint of a valid config, excluding only ``dataset.path``."""
    validate_config(document)
    body = copy.deepcopy(dict(document))
    body["dataset"].pop("path")
    return _fingerprint(body)


def _dataset_identity(dataset):
    if isinstance(dataset, Mapping):
        if "path" not in dataset or "fingerprint" not in dataset:
            raise TrainConfigError("dataset mapping must contain path and fingerprint")
        return {"path": str(dataset["path"]), "fingerprint": dataset["fingerprint"]}
    if not hasattr(dataset, "path") or not hasattr(dataset, "fingerprint"):
        raise TrainConfigError("dataset must be an M2 Dataset or a path/fingerprint mapping")
    return {"path": str(dataset.path), "fingerprint": dataset.fingerprint}


def _resolved_sections(max_steps, optimizer, scheduler, grad_clip, logging, checkpoint, runtime):
    if optimizer is None:
        optimizer = {"type": "adamw"}
    if isinstance(optimizer, Mapping) and optimizer.get("type") == "adamw":
        optimizer = {
            "type": "adamw", "lr": 3e-4, "beta1": 0.9, "beta2": 0.95,
            "eps": 1e-8, "weight_decay": 0.1, **dict(optimizer),
        }
    if scheduler is None:
        scheduler = {"type": "linear_warmup_cosine"}
    if isinstance(scheduler, Mapping) and scheduler.get("type") == "linear_warmup_cosine":
        scheduler = {
            "type": "linear_warmup_cosine", "warmup_steps": max_steps // 20,
            "min_lr_ratio": 0.1, **dict(scheduler),
        }
    return {
        "optimizer": optimizer,
        "scheduler": scheduler,
        "grad_clip": {"max_norm": 1.0} if grad_clip is None else grad_clip,
        "logging": {"every_steps": 10} if logging is None else logging,
        "checkpoint": {"every_steps": 0, "every_minutes": 0, "keep_last": None} if checkpoint is None else checkpoint,
        "runtime": {"device": DEVICE_CPU, "dtype": TRAIN_DTYPE_FP32, "num_threads": None, "deterministic": True} if runtime is None else runtime,
    }


class TrainConfig:
    """Immutable resolved TrainConfig v1.

    Constructor inputs mirror the persisted JSON sections. Dataset, seed, batch, length,
    and eval are required. The documented SDK defaults are filled for optimizer, scheduler,
    clipping, logging, checkpoint retention/intervals, and CPU runtime settings.
    """

    __slots__ = ("_serialized",)

    def __init__(self, *, dataset, seed, batch, length, eval, optimizer=None,
                 scheduler=None, grad_clip=None, logging=None, checkpoint=None, runtime=None):
        if not isinstance(length, Mapping) or type(length.get("max_steps")) is not int:
            raise TrainConfigError("length.max_steps is required; use for_epochs() to derive it")
        sections = _resolved_sections(length["max_steps"], optimizer, scheduler, grad_clip, logging, checkpoint, runtime)
        document = {
            "schema_version": 1,
            "dataset": _dataset_identity(dataset),
            "seed": seed,
            "batch": copy.deepcopy(batch),
            "length": copy.deepcopy(dict(length)),
            **{k: copy.deepcopy(v) for k, v in sections.items()},
            "eval": copy.deepcopy(eval),
        }
        # Keep JSON key order aligned with the contract/example, independent of constructor order.
        document = {k: document[k] for k in (
            "schema_version", "dataset", "seed", "batch", "length", "optimizer", "scheduler",
            "grad_clip", "eval", "logging", "checkpoint", "runtime",
        )}
        validate_config(document)
        object.__setattr__(self, "_serialized", _serialize(document))

    @classmethod
    def _from_resolved(cls, document):
        validate_config(document)
        obj = object.__new__(cls)
        object.__setattr__(obj, "_serialized", _serialize(document))
        return obj

    @classmethod
    def from_dict(cls, document, *, dataset=None, sequence_length=None):
        if dataset is None or sequence_length is None:
            raise TrainConfigError("from_dict requires dataset and sequence_length for dataset-aware validation")
        validate_config(document, dataset=dataset, sequence_length=sequence_length)
        return cls._from_resolved(document)

    @classmethod
    def for_epochs(cls, n, dataset, sequence_length, *, seed, batch, eval,
                   optimizer=None, scheduler=None, grad_clip=None, logging=None,
                   checkpoint=None, runtime=None):
        """Build a config for ``n`` full epochs using the M1 sequence length.

        ``sequence_length`` is explicit because M2 datasets do not store an M1 model's length.
        Incomplete final optimizer steps are dropped, matching the training spec.
        """
        if type(n) is not int or n < 1:
            raise TrainConfigError("n must be a positive integer")
        if type(sequence_length) is not int or sequence_length < 1:
            raise TrainConfigError("sequence_length must be a positive integer")
        if not isinstance(batch, Mapping):
            raise TrainConfigError("batch must be an object")
        micro = batch.get("micro_batch_size")
        accum = batch.get("grad_accum_steps")
        if type(micro) is not int or micro < 1 or type(accum) is not int or accum < 1:
            raise TrainConfigError("batch micro_batch_size and grad_accum_steps must be positive integers")
        counts = _window_counts(dataset, sequence_length)
        per_epoch = counts["train"] // (micro * accum)
        if per_epoch < 1:
            raise TrainConfigError("E_DATASET_TOO_SMALL: training split cannot fit one optimizer step per epoch")
        length = {"max_steps": n * per_epoch}
        config = cls(
            dataset=dataset, seed=seed, batch=batch, length=length, eval=eval,
            optimizer=optimizer, scheduler=scheduler, grad_clip=grad_clip,
            logging=logging, checkpoint=checkpoint, runtime=runtime,
        )
        validate_config(config.to_dict(), dataset=dataset, sequence_length=sequence_length)
        return config

    def validate_for(self, spec, dataset):
        """Validate dataset cross-fields against an M1 ModelSpec and M2 Dataset.

        The model sequence length is read from the actual ModelSpec, not supplied by the
        caller. This is the validation entry point future create_run/Trainer code must call.
        """
        if not isinstance(spec, Mapping):
            raise TrainConfigError("spec must be a validated M1 ModelSpec object")
        try:
            sequence_length = spec["dims"]["seq_len"]
            config_length = spec["config"]["sequence_length"]
        except (KeyError, TypeError):
            raise TrainConfigError("spec is missing dims.seq_len or config.sequence_length") from None
        if type(sequence_length) is not int or sequence_length < 1 or sequence_length != config_length:
            raise TrainConfigError("spec dims.seq_len must equal config.sequence_length and be positive")
        validate_config(self.to_dict(), dataset=dataset, sequence_length=sequence_length)
        return self

    def __setattr__(self, name, value):
        raise AttributeError("TrainConfig is immutable")

    def to_dict(self):
        return loads_strict(self._serialized.decode("utf-8"))

    @property
    def fingerprint(self):
        return config_fingerprint(self.to_dict())

    def dump(self, path):
        dump(self, path)


def load(path, *, dataset, spec):
    """Load strict JSON and validate it against the supplied M2 Dataset and M1 ModelSpec."""
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise TrainConfigError(f"TrainConfig files must use .json: {path}")
    try:
        document = loads_strict(path.read_bytes().decode("utf-8"))
    except OSError as e:
        raise TrainConfigError(f"cannot read TrainConfig {path}: {e.strerror}") from None
    except (UnicodeDecodeError, ValueError) as e:
        raise TrainConfigError(f"TrainConfig {path} is not strict UTF-8 JSON: {e}") from None
    if not isinstance(spec, Mapping):
        raise TrainConfigError("load requires the validated M1 ModelSpec")
    try:
        sequence_length = spec["dims"]["seq_len"]
    except (KeyError, TypeError):
        raise TrainConfigError("spec is missing dims.seq_len") from None
    config = TrainConfig.from_dict(document, dataset=dataset, sequence_length=sequence_length)
    return config.validate_for(spec, dataset)


def _serialize(document):
    return (json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def dump(config, path):
    """Write a validated TrainConfig as stable, strict UTF-8 JSON."""
    if not isinstance(config, TrainConfig):
        raise TypeError("config must be a TrainConfig")
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise TrainConfigError(f"TrainConfig files must use .json: {path}")
    document = config.to_dict()
    validate_config(document)
    payload = (json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    try:
        path.write_bytes(payload)
    except OSError as e:
        raise TrainConfigError(f"cannot write TrainConfig {path}: {e.strerror}") from None
