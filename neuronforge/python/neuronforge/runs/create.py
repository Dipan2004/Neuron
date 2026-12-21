"""Creation and strict reopening of M0 run-directory snapshots."""
from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Mapping

from neuronforge import __version__
from neuronforge.contracts import loads_strict, schema_errors
from neuronforge.data.sources import DataError
from neuronforge.data.store import open_dataset
from neuronforge.spec import SpecError, validate_spec
from neuronforge.training.config import TrainConfig, TrainConfigError, config_fingerprint
from neuronforge.training.errors import RunCreationError, RunNotFoundError, RunValidationError


_RUN_ID = re.compile(r"^run_[0-9a-z]{3,32}$")


@dataclass(frozen=True)
class RunDirectory:
    """Validated, immutable view of one run's M0 snapshots."""

    path: Path
    metadata: dict
    spec: dict
    config: TrainConfig
    dataset: object

    @property
    def run_id(self):
        return self.metadata["run_id"]


def _json_bytes(document, *, pretty=False):
    return (json.dumps(document, ensure_ascii=False, allow_nan=False,
                       indent=2 if pretty else None, separators=None if pretty else (",", ":")) + "\n").encode("utf-8")


def _write_new(path, data):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o644)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("write returned zero bytes")
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path):
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _run_id(number):
    value = "run_" + f"{number:03d}"
    if not _RUN_ID.fullmatch(value):
        raise RunCreationError("run id allocation exceeded the M0 run_id contract")
    return value


def _config_document(config):
    if isinstance(config, TrainConfig):
        return config.to_dict(), config
    raise RunValidationError("config must be an M3 TrainConfig instance")


def _input_dataset_fingerprint(dataset):
    if hasattr(dataset, "fingerprint"):
        return dataset.fingerprint
    if isinstance(dataset, Mapping):
        return dataset.get("fingerprint")
    return None


def _dataset_path(dataset, config_document, project_root, override=None):
    configured = Path(override if override is not None else config_document["dataset"]["path"])
    resolved = configured if configured.is_absolute() else project_root / configured
    resolved = resolved.resolve()
    if dataset is not None and hasattr(dataset, "path"):
        supplied = Path(dataset.path).resolve()
        if supplied != resolved:
            raise RunValidationError(f"configured dataset path resolves to {resolved}, supplied dataset is {supplied}",
                                     error_code="E_DATASET_MISMATCH")
    return resolved


def _validate_snapshots(path, *, dataset_dir=None):
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        raise RunNotFoundError(f"run directory does not exist or is not a directory: {path}")
    for filename in ("metadata.json", "spec.json", "train_config.json"):
        file = path / filename
        if file.is_symlink() or not file.is_file():
            raise RunValidationError(f"run snapshot is missing or not a regular file: {filename}")
    try:
        metadata = loads_strict((path / "metadata.json").read_bytes().decode("utf-8"))
        spec = loads_strict((path / "spec.json").read_bytes().decode("utf-8"))
        config_doc = loads_strict((path / "train_config.json").read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise RunValidationError(f"run snapshot is not readable strict UTF-8 JSON: {exc}") from exc
    if errors := schema_errors("run-meta", metadata):
        raise RunValidationError(f"metadata.json schema: {errors[0][0] or '<root>'}: {errors[0][1]}")
    try:
        validate_spec(spec)
    except SpecError as exc:
        raise RunValidationError(f"spec.json is invalid: {exc}", error_code="E_SPEC_INVALID") from exc
    if metadata["run_id"] != path.name or not _RUN_ID.fullmatch(path.name):
        raise RunValidationError("metadata run_id does not match the run directory name")
    if metadata["spec_fingerprint"] != spec["fingerprint"]:
        raise RunValidationError("metadata and ModelSpec fingerprints differ", error_code="E_SPEC_MISMATCH")
    try:
        from neuronforge.training.config import validate_config

        validate_config(config_doc)
    except TrainConfigError as exc:
        raise RunValidationError(f"train_config.json is invalid: {exc}", error_code="E_CONFIG_INVALID") from exc
    if metadata["train_config_fingerprint"] != config_fingerprint(config_doc):
        raise RunValidationError("metadata and TrainConfig fingerprints differ", error_code="E_CONFIG_MISMATCH")
    if metadata["dataset_fingerprint"] != config_doc["dataset"]["fingerprint"]:
        raise RunValidationError("metadata and TrainConfig dataset fingerprints differ", error_code="E_DATASET_MISMATCH")
    project_root = path.parent.parent.resolve()
    resolved_dataset = _dataset_path(None, config_doc, project_root, dataset_dir)
    try:
        dataset = open_dataset(resolved_dataset, verify="metadata")
    except (DataError, OSError) as exc:
        code = "E_DATASET_MISSING" if not resolved_dataset.exists() else "E_DATASET_MISMATCH"
        raise RunValidationError(f"dataset is unavailable or invalid at {resolved_dataset}: {exc}", error_code=code) from exc
    if dataset.fingerprint != config_doc["dataset"]["fingerprint"]:
        raise RunValidationError(
            f"dataset fingerprint mismatch: config has {config_doc['dataset']['fingerprint']}, dataset has {dataset.fingerprint}",
            error_code="E_DATASET_MISMATCH")
    try:
        config = TrainConfig.from_dict(config_doc, dataset=dataset, sequence_length=spec["dims"]["seq_len"])
        config.validate_for(spec, dataset)
    except TrainConfigError as exc:
        code = "E_DATASET_TOO_SMALL" if "E_DATASET_TOO_SMALL" in str(exc) else "E_CONFIG_INVALID"
        raise RunValidationError(f"run configuration does not match its dataset and ModelSpec: {exc}", error_code=code) from exc
    return RunDirectory(path.resolve(), metadata, spec, config, dataset)


def create_run(runs_dir, *, spec, dataset, config, name="", tags=()):
    """Create one immutable run directory, validating all inputs before allocation.

    A run directory is allocated with exclusive ``mkdir``. Its metadata is written last,
    so ``open_run`` never accepts a partially initialized directory.
    """
    runs_dir = Path(runs_dir).resolve()
    project_root = runs_dir.parent
    try:
        runs_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RunCreationError(f"cannot create runs directory {runs_dir}: {exc}") from exc
    try:
        validate_spec(spec)
    except SpecError as exc:
        raise RunValidationError(f"invalid ModelSpec: {exc}", error_code="E_SPEC_INVALID") from exc
    config_doc, config_obj = _config_document(config)
    resolved_dataset = _dataset_path(dataset, config_doc, project_root)
    try:
        disk_dataset = open_dataset(resolved_dataset, verify="metadata")
    except (DataError, OSError) as exc:
        code = "E_DATASET_MISSING" if not resolved_dataset.exists() else "E_DATASET_MISMATCH"
        raise RunValidationError(f"dataset is unavailable or invalid at {resolved_dataset}: {exc}", error_code=code) from exc
    input_fp = _input_dataset_fingerprint(dataset)
    if input_fp is not None and input_fp != disk_dataset.fingerprint:
        raise RunValidationError("supplied dataset fingerprint differs from the dataset on disk", error_code="E_DATASET_MISMATCH")
    if disk_dataset.fingerprint != config_doc["dataset"]["fingerprint"]:
        raise RunValidationError("TrainConfig dataset fingerprint differs from the dataset on disk", error_code="E_DATASET_MISMATCH")
    try:
        config_obj.validate_for(spec, disk_dataset)
    except TrainConfigError as exc:
        raise RunValidationError(f"invalid TrainConfig for this ModelSpec and dataset: {exc}",
                                 error_code="E_DATASET_TOO_SMALL" if "E_DATASET_TOO_SMALL" in str(exc) else "E_CONFIG_INVALID") from exc
    config_bytes = _json_bytes(config_doc, pretty=True)
    spec_bytes = _json_bytes(spec, pretty=True)
    now = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    number = 1
    while True:
        run_id = _run_id(number)
        target = runs_dir / run_id
        try:
            target.mkdir()
        except FileExistsError:
            number += 1
            continue
        except OSError as exc:
            raise RunCreationError(f"cannot allocate {target}: {exc}") from exc
        break
    metadata = {
        "run_format": 1, "run_id": run_id, "name": name, "created_at": now,
        "created_by": {"name": "neuronforge", "version": __version__},
        "spec_fingerprint": spec["fingerprint"],
        "train_config_fingerprint": config_obj.fingerprint,
        "dataset_fingerprint": disk_dataset.fingerprint, "trust": "local",
    }
    if tags:
        metadata["tags"] = list(tags)
    if errors := schema_errors("run-meta", metadata):
        shutil.rmtree(target, ignore_errors=True)
        raise RunValidationError(f"invalid run metadata: {errors[0][0] or '<root>'}: {errors[0][1]}")
    published = False
    try:
        _write_new(target / "spec.json", spec_bytes)
        _write_new(target / "train_config.json", config_bytes)
        _fsync_dir(target)
        _write_new(target / "metadata.json", _json_bytes(metadata, pretty=True))
        published = True
        _fsync_dir(target)
        _fsync_dir(runs_dir)
    except BaseException as exc:
        if not published:
            shutil.rmtree(target, ignore_errors=True)
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        disposition = "complete run retained" if published else "incomplete directory removed"
        identity = f" for {run_id} at {target}" if published else ""
        raise RunCreationError(f"run creation failed{identity}; {disposition}: {exc}",
                               run_id=run_id if published else None,
                               run_dir=target if published else None) from exc
    return _validate_snapshots(target)


def open_run(path, *, dataset_dir=None):
    """Open and validate a run snapshot and its dataset without modifying run files."""
    path = Path(path)
    if not path.exists():
        raise RunNotFoundError(f"run directory does not exist: {path}")
    return _validate_snapshots(path, dataset_dir=dataset_dir)
