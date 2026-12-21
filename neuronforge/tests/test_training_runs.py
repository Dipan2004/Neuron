"""M3-4 run snapshots, validation, collision handling, and OS lock tests."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from neuronforge.contracts import schema_errors
from neuronforge.data import open_dataset, prepare
from neuronforge.runs import RunLock, create_run, open_run
from neuronforge.training import (
    RunCreationError, RunLockedError, RunNotFoundError, RunValidationError, TrainConfig, TrainConfigError,
    config_fingerprint,
)
from tests.test_data_pipeline import config as data_config, lines_source

ROOT = Path(__file__).resolve().parents[1]
BASE_SPEC = json.loads((ROOT / "tests/fixtures/modelspec/tiny_tied_rmsnorm.json").read_text("utf-8"))


def make_dataset(project, *, name="tiny", count=100):
    project.mkdir(parents=True, exist_ok=True)
    source_root = project / "source"
    source_root.mkdir(exist_ok=True)
    docs = [f"document {i} has enough tokens to produce training windows" for i in range(count)]
    source = lines_source(source_root, docs, "corpus.txt")
    path = project / "datasets" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    prepare(data_config(source, fraction=0.3), path)
    return open_dataset(path)


def make_config(dataset, dataset_path="datasets/tiny"):
    return TrainConfig(
        dataset={"path": dataset_path, "fingerprint": dataset.fingerprint}, seed=42,
        batch={"micro_batch_size": 1, "grad_accum_steps": 1}, length={"max_steps": 5},
        eval={"every_steps": 0, "batches": None},
    )


def create(project, *, runs_dir=None, spec=None, dataset=None, config=None, **kwargs):
    dataset = dataset or make_dataset(project)
    return create_run(runs_dir or project / "runs", spec=spec or BASE_SPEC, dataset=dataset,
                      config=config or make_config(dataset), **kwargs)


def test_create_and_reopen_run_writes_m0_snapshots_and_resolves_dataset_from_project_root(tmp_path):
    project = tmp_path / "project"
    dataset = make_dataset(project)
    run = create(project, dataset=dataset, name="tiny", tags=("demo", "cpu"))

    assert run.run_id == "run_001"
    assert run.path == project / "runs" / "run_001"
    assert run.dataset.path == project / "datasets" / "tiny"
    assert run.metadata["trust"] == "local"
    assert run.metadata["tags"] == ["demo", "cpu"]
    assert schema_errors("run-meta", run.metadata) == []
    assert schema_errors("modelspec", run.spec) == []
    assert schema_errors("train-config", run.config.to_dict()) == []
    assert json.loads((run.path / "spec.json").read_text("utf-8")) == BASE_SPEC
    assert json.loads((run.path / "train_config.json").read_text("utf-8")) == run.config.to_dict()

    reopened = open_run(run.path)
    assert reopened.run_id == run.run_id
    assert reopened.metadata == run.metadata
    assert reopened.spec == run.spec
    assert reopened.config.to_dict() == run.config.to_dict()
    assert sorted(p.name for p in run.path.iterdir()) == ["metadata.json", "spec.json", "train_config.json"]


def test_create_run_does_not_overwrite_and_chooses_next_unique_id(tmp_path):
    project = tmp_path / "project"
    first = create(project)
    old = (first.path / "metadata.json").read_bytes()
    second = create(project, dataset=first.dataset)
    assert (first.run_id, second.run_id) == ("run_001", "run_002")
    assert (first.path / "metadata.json").read_bytes() == old


def test_concurrent_run_id_collisions_are_resolved_with_exclusive_mkdir(tmp_path):
    project = tmp_path / "project"
    dataset = make_dataset(project)
    runs = project / "runs"
    runs.mkdir()
    (runs / "run_001").mkdir()  # Existing incomplete/reserved run is never overwritten.
    run = create(project, dataset=dataset)
    assert run.run_id == "run_002"
    assert list((runs / "run_001").iterdir()) == []


def test_concurrent_creators_receive_distinct_ids_without_overwriting(tmp_path):
    project = tmp_path / "project"
    dataset = make_dataset(project)
    cfg = make_config(dataset)

    def allocate(_):
        return create_run(project / "runs", spec=BASE_SPEC, dataset=dataset, config=cfg)

    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(allocate, range(4)))
    assert sorted(run.run_id for run in runs) == ["run_001", "run_002", "run_003", "run_004"]
    assert all(open_run(run.path).run_id == run.run_id for run in runs)


def test_invalid_spec_device_and_config_are_rejected_before_run_allocation(tmp_path):
    project = tmp_path / "project"
    dataset = make_dataset(project)
    with pytest.raises(RunValidationError) as bad_spec:
        create(project, dataset=dataset, spec={"schema_version": 1})
    assert bad_spec.value.error_code == "E_SPEC_INVALID"
    assert list((project / "runs").glob("run_*")) == []

    bad_device = make_config(dataset).to_dict()
    bad_device["runtime"]["device"] = "cuda"
    with pytest.raises(TrainConfigError, match="schema"):
        TrainConfig.from_dict(bad_device, dataset=dataset, sequence_length=BASE_SPEC["dims"]["seq_len"])
    with pytest.raises(RunValidationError) as mismatch:
        create(project, dataset={"fingerprint": dataset.fingerprint}, config=make_config(dataset, "missing/tiny"))
    assert mismatch.value.error_code == "E_DATASET_MISSING"


def test_metadata_spec_config_and_dataset_fingerprint_mismatches_are_rejected(tmp_path):
    project = tmp_path / "project"
    run = create(project)
    metadata_path = run.path / "metadata.json"
    metadata = json.loads(metadata_path.read_text("utf-8"))
    metadata["spec_fingerprint"] = "sha256:" + "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RunValidationError) as exc:
        open_run(run.path)
    assert exc.value.error_code == "E_SPEC_MISMATCH"

    run = create(tmp_path / "other")
    metadata_path = run.path / "metadata.json"
    metadata = json.loads(metadata_path.read_text("utf-8"))
    metadata["dataset_fingerprint"] = "sha256:" + "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RunValidationError) as exc:
        open_run(run.path)
    assert exc.value.error_code == "E_DATASET_MISMATCH"

    run = create(tmp_path / "config-mismatch")
    metadata_path = run.path / "metadata.json"
    metadata = json.loads(metadata_path.read_text("utf-8"))
    metadata["train_config_fingerprint"] = "sha256:" + "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RunValidationError) as exc:
        open_run(run.path)
    assert exc.value.error_code == "E_CONFIG_MISMATCH"


def test_open_run_rejects_partial_or_malformed_snapshots_without_rewriting(tmp_path):
    run = create(tmp_path / "project")
    spec_path = run.path / "spec.json"
    original = spec_path.read_bytes()
    spec_path.unlink()
    with pytest.raises(RunValidationError, match="missing"):
        open_run(run.path)
    assert not spec_path.exists()
    spec_path.write_bytes(original)
    train_path = run.path / "train_config.json"
    train_path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
    with pytest.raises(RunValidationError, match="strict UTF-8 JSON"):
        open_run(run.path)


def test_open_run_dataset_override_and_relative_paths_do_not_change_snapshot(tmp_path):
    project = tmp_path / "project"
    run = create(project)
    dataset_dir = run.path / "dataset_override"
    original = run.config.to_dict()
    with pytest.raises(RunValidationError) as missing:
        open_run(run.path, dataset_dir=dataset_dir)
    assert missing.value.error_code == "E_DATASET_MISSING"
    assert run.config.to_dict() == original


def test_relative_dataset_locator_is_resolved_from_project_root_even_with_parent_segments(tmp_path):
    project = tmp_path / "project"
    dataset = make_dataset(tmp_path / "external")
    cfg = make_config(dataset, "../external/datasets/tiny")
    run = create(project, dataset=dataset, config=cfg)
    assert run.dataset.path == tmp_path / "external" / "datasets" / "tiny"
    assert open_run(run.path).dataset.fingerprint == dataset.fingerprint


def test_missing_run_and_symlinked_snapshot_are_rejected(tmp_path):
    with pytest.raises(RunNotFoundError) as missing:
        open_run(tmp_path / "runs" / "run_001")
    assert missing.value.error_code == "E_RUN_NOT_FOUND"
    run = create(tmp_path / "project")
    spec = run.path / "spec.json"
    moved = run.path / "spec.old"
    spec.rename(moved)
    try:
        spec.symlink_to(moved)
    except OSError:
        pytest.skip("symlink creation is unavailable for this Windows account")
    with pytest.raises(RunValidationError, match="regular file"):
        open_run(run.path)


def test_run_lock_is_nonblocking_and_leftover_file_is_not_an_active_lock(tmp_path):
    run_dir = tmp_path / "run_001"
    run_dir.mkdir()
    lock_path = run_dir / "run.lock"
    lock_path.write_bytes(b"")
    first = RunLock(run_dir).acquire()
    with pytest.raises(RunLockedError) as exc:
        RunLock(run_dir).acquire()
    assert exc.value.error_code == "E_RUN_LOCKED" and exc.value.exit_code == 40
    first.release()
    assert lock_path.exists()
    with RunLock(run_dir):
        pass


def test_two_process_lock_contention_and_automatic_release_after_termination(tmp_path):
    run_dir = tmp_path / "run_001"
    run_dir.mkdir()
    code = (
        "import sys,time; from neuronforge.runs import RunLock; "
        "lock=RunLock(sys.argv[1]).acquire(); print('READY', flush=True); time.sleep(60)"
    )
    process = subprocess.Popen([sys.executable, "-c", code, str(run_dir)], cwd=ROOT,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "READY"
        with pytest.raises(RunLockedError):
            RunLock(run_dir).acquire()
        process.terminate()
        process.wait(timeout=5)
        with RunLock(run_dir):
            pass
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_create_failure_removes_only_its_incomplete_run(tmp_path, monkeypatch):
    import neuronforge.runs.create as module

    project = tmp_path / "project"
    dataset = make_dataset(project)
    sentinel = project / "runs" / "run_001"
    sentinel.mkdir(parents=True)
    (sentinel / "keep.txt").write_text("preserve", encoding="utf-8")
    original = module._write_new
    calls = 0

    def fail_config(path, data):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected disk full")
        return original(path, data)

    monkeypatch.setattr(module, "_write_new", fail_config)
    with pytest.raises(RunCreationError, match="incomplete directory removed"):
        create(project, dataset=dataset)
    assert (sentinel / "keep.txt").read_text("utf-8") == "preserve"
    assert not (project / "runs" / "run_002").exists()


def test_failure_after_metadata_publication_leaves_a_complete_valid_run(tmp_path, monkeypatch):
    import neuronforge.runs.create as module

    project = tmp_path / "project"
    dataset = make_dataset(project)
    real_fsync_dir = module._fsync_dir
    calls = 0

    def fail_parent_sync(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated directory sync error")
        real_fsync_dir(path)

    monkeypatch.setattr(module, "_fsync_dir", fail_parent_sync)
    with pytest.raises(RunCreationError, match="run_001.*complete run retained") as failure:
        create(project, dataset=dataset)
    assert failure.value.run_id == "run_001"
    assert failure.value.run_dir == project / "runs" / "run_001"
    assert "run_001" in str(failure.value) and str(failure.value.run_dir) in str(failure.value)
    assert open_run(failure.value.run_dir).run_id == failure.value.run_id
    assert sorted(path.name for path in (project / "runs").iterdir()) == ["run_001"]
