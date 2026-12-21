"""M3-7 checkpoint format, atomicity, validation, retention, and Tier 0 tests."""
from __future__ import annotations

import copy
import hashlib
import json
import random
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from neuronforge.checkpoint import CheckpointError, cleanup_orphans, latest, load, load_model, save, verify
from neuronforge.checkpoint import io as checkpoint_io
from neuronforge.data import open_dataset
from neuronforge.events import EventWriter
from neuronforge.model import build
from neuronforge.runs import create_run
from neuronforge.spec import compile_spec
from neuronforge.training import LRSchedule, Runtime, TrainConfig, build_optimizer, train_step
from neuronforge.training.sampler import WindowSampler
from tests.test_training_runs import BASE_SPEC, make_dataset

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/checkpoint/step_000100"
SPEC_CONFIG = copy.deepcopy(BASE_SPEC["config"])
SPEC_CONFIG["vocab_size"] = 257
TRAIN_SPEC = compile_spec(SPEC_CONFIG)


class RecordingWriter:
    def __init__(self):
        self.events = []

    def emit(self, event_type, payload):
        self.events.append((event_type, payload))
        return True


def make_run(tmp_path, *, keep_last=None, optimizer=None, max_steps=8, scheduler=None, spec=TRAIN_SPEC):
    project = tmp_path / "project"
    dataset = make_dataset(project, count=24)
    config = TrainConfig(
        dataset={"path": "datasets/tiny", "fingerprint": dataset.fingerprint}, seed=1337,
        batch={"micro_batch_size": 1, "grad_accum_steps": 2}, length={"max_steps": max_steps},
        eval={"every_steps": 0, "batches": None}, optimizer=optimizer,
        scheduler=scheduler or {"type": "linear_warmup_cosine", "warmup_steps": 2, "min_lr_ratio": 0.1},
        checkpoint={"every_steps": 0, "every_minutes": 0, "keep_last": keep_last},
        runtime={"device": "cpu", "dtype": "fp32", "num_threads": 1, "deterministic": True},
    )
    return create_run(project / "runs", spec=spec, dataset=dataset, config=config)


def objects(run):
    runtime = Runtime(run.config)
    model = build(run.spec)
    optimizer = build_optimizer(model, run.config)
    sampler = WindowSampler(run.dataset, run.spec["dims"]["seq_len"], run.config.to_dict()["seed"],
                            run.config.to_dict()["batch"]["micro_batch_size"],
                            run.config.to_dict()["batch"]["grad_accum_steps"])
    return runtime, model, optimizer, sampler


def run_step(runtime, model, optimizer, sampler, schedule, completed_step):
    micro_batches = sampler.next_step()
    result = train_step(model, optimizer, micro_batches,
                        learning_rate=schedule(completed_step), max_norm=1.0)
    # Exercise every run generator so a resumed state must continue all three streams.
    random.random()
    runtime.numpy_generator.random()
    torch.rand(())
    return result.loss


def assert_tree_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            assert_tree_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_tree_equal(left, right)
    else:
        assert actual == expected


def do_save(run, runtime, model, optimizer, sampler, step, writer=None):
    writer = writer or RecordingWriter()
    info = save(run, model, optimizer, sampler, runtime, attempt=1, step=step,
                tokens_seen=step * 2 * run.spec["dims"]["seq_len"], event_writer=writer)
    return info, writer


def test_m0_checkpoint_fixture_verifies_and_lists_by_integer_step():
    info = verify(FIXTURE)
    assert info.manifest["step"] == 100
    assert set(info.manifest["files"]) == {
        "model.safetensors", "optimizer.safetensors", "optimizer.json", "scheduler.json",
        "scaler.json", "rng.json", "dataloader.json", "spec.json", "train_config.json",
    }


@pytest.mark.parametrize("entry_kind", ["unexpected_file", "unexpected_symlink", "unexpected_directory", "missing_file"])
def test_verify_requires_exact_actual_checkpoint_directory_entries(tmp_path, entry_kind):
    run = make_run(tmp_path)
    runtime, model, optimizer, sampler = objects(run)
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        run_step(runtime, model, optimizer, sampler, LRSchedule(run.config), 0)
        path, _ = do_save(run, runtime, model, optimizer, sampler, 1)
    if entry_kind == "unexpected_file":
        (path / "extra.json").write_text("{}", encoding="utf-8")
    elif entry_kind == "unexpected_directory":
        (path / "extra-dir").mkdir()
    elif entry_kind == "missing_file":
        (path / "optimizer.json").unlink()
    else:
        try:
            (path / "extra-link").symlink_to(path / "spec.json")
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlink creation is unavailable in this Windows environment: {exc}")
    with pytest.raises(CheckpointError) as exc:
        verify(path)
    assert exc.value.error_code == "E_CHECKPOINT_CORRUPT"


def test_save_load_roundtrip_restores_model_optimizer_sampler_scheduler_and_rng(tmp_path):
    run = make_run(tmp_path)
    writer = EventWriter(run.path / "events.jsonl", run.run_id, 1)
    runtime, model, optimizer, sampler = objects(run)
    try:
        writer.emit("run.started", {"spec_fingerprint": run.spec["fingerprint"], "resumed_from_step": None})
        with runtime.guard():
            runtime.apply_settings()
            runtime.seed_fresh(run.config.to_dict()["seed"])
            schedule = LRSchedule(run.config)
            loss = run_step(runtime, model, optimizer, sampler, schedule, 0)
            checkpoint_path = save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                                   tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer)
            expected_parameters = {name: p.detach().clone() for name, p in model.named_parameters()}
            expected_optimizer = copy.deepcopy(optimizer.state_dict())
            expected_sampler = sampler.state_dict()
            expected_rng = runtime.capture_run_rng_state()
        writer.close()

        info = verify(checkpoint_path, run=run)
        assert info.manifest["step"] == 1
        assert info.manifest["tokens_seen"] == 2 * run.spec["dims"]["seq_len"]
        assert info.manifest["files"]["model.safetensors"]["size"] > 0
        assert (checkpoint_path / "optimizer.safetensors").is_file()
        assert (checkpoint_path / "scaler.json").read_bytes()
        events = [json.loads(line) for line in (run.path / "events.jsonl").read_text("utf-8").splitlines()]
        checkpoint_event = next(event for event in events if event["type"] == "checkpoint.saved")
        assert checkpoint_event["payload"]["path"] == "checkpoints/step_000001"
        assert checkpoint_event["payload"]["manifest_sha256"] == hashlib.sha256((checkpoint_path / "manifest.json").read_bytes()).hexdigest()

        rt2, model2, optimizer2, sampler2 = objects(run)
        with rt2.guard():
            rt2.apply_settings()
            rt2.seed_fresh(run.config.to_dict()["seed"])
            loaded = load(run, checkpoint_path, model=model2, optimizer=optimizer2, sampler=sampler2, runtime=rt2)
            assert loaded.step == 1 and loaded.epoch == expected_sampler["epoch"]
            assert loaded.scheduler["last_step"] == 1
            for name, parameter in model2.named_parameters():
                assert torch.equal(parameter, expected_parameters[name])
            assert_tree_equal(optimizer2.state_dict(), expected_optimizer)
            assert sampler2.state_dict() == expected_sampler
            restored_rng = rt2.capture_run_rng_state()
            assert restored_rng["python"] == expected_rng["python"]
            assert restored_rng["numpy_pcg64"] == expected_rng["numpy_pcg64"]
            assert torch.equal(restored_rng["torch_cpu"], expected_rng["torch_cpu"])
            assert loss > 0
    finally:
        if not writer._closed:
            writer.close()


@pytest.mark.parametrize("momentum", [0.0, 0.9], ids=["sgd-empty-slots", "sgd-momentum"])
def test_sgd_checkpoint_roundtrip_with_and_without_momentum(tmp_path, momentum):
    optimizer_cfg = {"type": "sgd", "lr": 0.01, "momentum": momentum,
                     "nesterov": bool(momentum), "weight_decay": 0.0}
    run = make_run(tmp_path, optimizer=optimizer_cfg)
    runtime, model, optimizer, sampler = objects(run)
    writer = RecordingWriter()
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        schedule = LRSchedule(run.config)
        run_step(runtime, model, optimizer, sampler, schedule, 0)
        path = save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                    tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer)
        expected = copy.deepcopy(optimizer.state_dict())
        document = json.loads((path / "optimizer.json").read_text("utf-8"))
        assert document["slots"] == (["momentum_buffer"] if momentum else [])

    rt2, model2, optimizer2, sampler2 = objects(run)
    with rt2.guard():
        rt2.apply_settings()
        rt2.seed_fresh(run.config.to_dict()["seed"])
        load(run, path, model=model2, optimizer=optimizer2, sampler=sampler2, runtime=rt2)
        assert_tree_equal(optimizer2.state_dict(), expected)


@pytest.mark.parametrize("mutation,code", [
    ("hash", "E_CHECKPOINT_CORRUPT"),
    ("missing", "E_CHECKPOINT_CORRUPT"),
    ("manifest", "E_CHECKPOINT_CORRUPT"),
    ("version", "E_CHECKPOINT_UNSUPPORTED"),
])
def test_corrupted_missing_invalid_and_unsupported_checkpoints_are_rejected(tmp_path, mutation, code):
    target = tmp_path / "step_000100"
    shutil.copytree(FIXTURE, target)
    if mutation == "hash":
        with (target / "model.safetensors").open("ab") as stream:
            stream.write(b"x")
    elif mutation == "missing":
        (target / "optimizer.json").unlink()
    elif mutation == "manifest":
        (target / "manifest.json").write_text("{broken", encoding="utf-8")
    else:
        manifest = json.loads((target / "manifest.json").read_text("utf-8"))
        manifest["format_version"] = 2
        (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CheckpointError) as exc:
        verify(target)
    assert exc.value.error_code == code


@pytest.mark.parametrize("case", [
    "size", "sha256", "truncated-header", "invalid-header", "model-shape", "optimizer-tensor-name",
    "optimizer-parameters", "optimizer-schema", "rng-schema", "spec-mismatch", "manifest-schema",
])
def test_product_verdict_matches_m0_reference_for_hostile_checkpoint_fixtures(tmp_path, case):
    from tests.reference.checkpoint import violations as reference_violations
    from tests.test_contracts import validate as validate_contract

    target = tmp_path / "step_000100"
    shutil.copytree(FIXTURE, target)
    manifest_path = target / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))

    def replace_bytes(file_name, before, after):
        file_path = target / file_name
        file_path.write_bytes(file_path.read_bytes().replace(before, after))

    rehash = True
    if case == "size":
        (target / "model.safetensors").write_bytes((target / "model.safetensors").read_bytes()[:-4])
        rehash = False
    elif case == "sha256":
        with (target / "model.safetensors").open("ab") as stream:
            stream.write(b"x")
        rehash = False
    elif case == "truncated-header":
        file_path = target / "model.safetensors"
        file_path.write_bytes(file_path.read_bytes()[:-4])
    elif case == "invalid-header":
        replace_bytes("model.safetensors", (target / "model.safetensors").read_bytes()[:8], b"\xff" * 8)
    elif case == "model-shape":
        replace_bytes("model.safetensors", b'"shape":[64,16]', b'"shape":[16,64]')
    elif case == "optimizer-tensor-name":
        replace_bytes("optimizer.safetensors", b"ln_f.weight/exp_avg_sq", b"ln_x.weight/exp_avg_sq")
    elif case == "optimizer-parameters":
        doc = json.loads((target / "optimizer.json").read_text("utf-8"))
        doc["groups"][0]["params"].pop()
        (target / "optimizer.json").write_text(json.dumps(doc), encoding="utf-8")
    elif case == "optimizer-schema":
        doc = json.loads((target / "optimizer.json").read_text("utf-8"))
        doc["type"] = "lion"
        (target / "optimizer.json").write_text(json.dumps(doc), encoding="utf-8")
    elif case == "rng-schema":
        doc = json.loads((target / "rng.json").read_text("utf-8"))
        doc["python"]["state"].pop()
        (target / "rng.json").write_text(json.dumps(doc), encoding="utf-8")
    elif case == "spec-mismatch":
        doc = json.loads((target / "spec.json").read_text("utf-8"))
        doc["config"]["seed"] = 1
        (target / "spec.json").write_text(json.dumps(doc), encoding="utf-8")
    else:
        manifest["files"]["../evil"] = {"sha256": "0" * 64, "size": 1}
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        rehash = False

    if rehash:
        manifest = json.loads(manifest_path.read_text("utf-8"))
        for name in manifest["files"]:
            file_path = target / name
            manifest["files"][name] = {"sha256": hashlib.sha256(file_path.read_bytes()).hexdigest(),
                                       "size": file_path.stat().st_size}
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    expected = reference_violations(target, validate_contract)
    assert expected
    with pytest.raises(CheckpointError):
        verify(target)


@pytest.mark.parametrize("mutation", ["name", "shape", "dtype"])
def test_wrong_tensor_names_shapes_and_dtypes_are_rejected_before_model_loading(tmp_path, mutation):
    target = tmp_path / "step_000100"
    shutil.copytree(FIXTURE, target)
    tensors_path = target / "model.safetensors"
    tensors = __import__("safetensors.torch", fromlist=["load_file"]).load_file(str(tensors_path))
    name = "tok_emb.weight"
    if mutation == "name":
        tensors["wrong.weight"] = tensors.pop(name)
    elif mutation == "shape":
        tensors[name] = tensors[name].t().contiguous()
    else:
        tensors[name] = tensors[name].to(torch.float64)
    save_file(tensors, str(tensors_path))
    manifest_path = target / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["files"]["model.safetensors"] = {
        "sha256": hashlib.sha256(tensors_path.read_bytes()).hexdigest(),
        "size": tensors_path.stat().st_size,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CheckpointError) as exc:
        verify(target)
    assert exc.value.error_code == "E_CHECKPOINT_CORRUPT"


def test_weights_only_directory_is_not_resumable_and_load_model_works(tmp_path):
    run = make_run(tmp_path)
    runtime, source, _, _ = objects(run)
    weights = tmp_path / "weights"
    weights.mkdir()
    save_file({name: p.detach().contiguous() for name, p in source.named_parameters()}, str(weights / "model.safetensors"))
    shutil.copyfile(run.path / "spec.json", weights / "spec.json")
    with pytest.raises(CheckpointError) as exc:
        verify(weights)
    assert exc.value.error_code == "E_CHECKPOINT_NOT_RESUMABLE"
    loaded = load_model(weights, runtime=runtime)
    assert all(torch.equal(a, b) for a, b in zip(source.parameters(), loaded.parameters()))


def test_orphan_cleanup_ignores_manifestless_and_temp_directories(tmp_path):
    run = make_run(tmp_path)
    root = run.path / "checkpoints"
    root.mkdir()
    (root / "step_000002.tmp").mkdir()
    incomplete = root / "step_000001"
    incomplete.mkdir()
    (incomplete / "model.safetensors").write_bytes(b"partial")
    assert cleanup_orphans(run) == 2
    assert list(root.iterdir()) == []


def test_manifest_publish_is_atomic_and_failed_save_keeps_previous_checkpoint(tmp_path, monkeypatch):
    import importlib

    save_module = importlib.import_module("neuronforge.checkpoint.save")

    run = make_run(tmp_path)
    runtime, model, optimizer, sampler = objects(run)
    writer = RecordingWriter()
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        schedule = LRSchedule(run.config)
        run_step(runtime, model, optimizer, sampler, schedule, 0)
        first = save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                     tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer)
        old_hash = hashlib.sha256((first / "manifest.json").read_bytes()).hexdigest()
        run_step(runtime, model, optimizer, sampler, schedule, 1)
        original_replace = save_module.io.replace_file

        def fail_manifest_replace(source, target):
            assert Path(target).name == "manifest.json"
            assert Path(target).parent.name == "step_000002"
            assert not Path(target).exists()
            raise OSError("injected manifest publication failure")

        monkeypatch.setattr(save_module.io, "replace_file", fail_manifest_replace)
        with pytest.raises(CheckpointError) as exc:
            save(run, model, optimizer, sampler, runtime, attempt=1, step=2,
                 tokens_seen=4 * run.spec["dims"]["seq_len"], event_writer=writer)
        assert exc.value.error_code == "E_CHECKPOINT_WRITE"
        assert verify(first, run=run).manifest["step"] == 1
        assert hashlib.sha256((first / "manifest.json").read_bytes()).hexdigest() == old_hash
        assert not (run.path / "checkpoints/step_000002").exists()
        assert not (run.path / "checkpoints/step_000002.tmp").exists()
        monkeypatch.setattr(save_module.io, "replace_file", original_replace)


@pytest.mark.parametrize("failure_point", [
    "save_tensors", "write_new", "sync_file", "sync_directory", "rename_directory", "replace_file",
])
def test_checkpoint_io_failures_never_publish_partial_checkpoint(tmp_path, monkeypatch, failure_point):
    """Inject failures at each publication phase and preserve the prior checkpoint."""
    import importlib

    save_module = importlib.import_module("neuronforge.checkpoint.save")
    run = make_run(tmp_path)
    runtime, model, optimizer, sampler = objects(run)
    writer = RecordingWriter()
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        schedule = LRSchedule(run.config)
        run_step(runtime, model, optimizer, sampler, schedule, 0)
        first = save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                     tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer)
        run_step(runtime, model, optimizer, sampler, schedule, 1)

        original = getattr(save_module.io, failure_point)

        def injected(*args, **kwargs):
            path = Path(args[-1]) if args else None
            source = Path(args[0]) if args else None
            matches = {
                "save_tensors": lambda: Path(args[0]).parent.name == "step_000002.tmp",
                "write_new": lambda: Path(args[0]).parent.name == "step_000002.tmp" and Path(args[0]).name == "optimizer.json",
                "sync_file": lambda: Path(args[0]).parent.name == "step_000002.tmp" and Path(args[0]).name == "model.safetensors",
                "sync_directory": lambda: Path(args[0]).name == "step_000002.tmp",
                "rename_directory": lambda: Path(args[0]).name == "step_000002.tmp",
                "replace_file": lambda: Path(args[1]).name == "manifest.json" and Path(args[1]).parent.name == "step_000002",
            }[failure_point]
            if matches():
                raise OSError(f"injected {failure_point} failure")
            return original(*args, **kwargs)

        monkeypatch.setattr(save_module.io, failure_point, injected)
        with pytest.raises(CheckpointError) as exc:
            save(run, model, optimizer, sampler, runtime, attempt=1, step=2,
                 tokens_seen=4 * run.spec["dims"]["seq_len"], event_writer=writer)
        assert exc.value.error_code == "E_CHECKPOINT_WRITE"
        assert verify(first, run=run).manifest["step"] == 1
        assert not (run.path / "checkpoints/step_000002").exists()
        assert not (run.path / "checkpoints/step_000002.tmp").exists()


def test_retention_keeps_newest_and_never_removes_it_on_save_failure(tmp_path):
    run = make_run(tmp_path, keep_last=1)
    runtime, model, optimizer, sampler = objects(run)
    writer = RecordingWriter()
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        schedule = LRSchedule(run.config)
        run_step(runtime, model, optimizer, sampler, schedule, 0)
        first = save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                     tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer)
        run_step(runtime, model, optimizer, sampler, schedule, 1)
        second = save(run, model, optimizer, sampler, runtime, attempt=1, step=2,
                      tokens_seen=4 * run.spec["dims"]["seq_len"], event_writer=writer)
    assert not first.exists()
    assert verify(second, run=run).manifest["step"] == 2
    assert latest(run) == second


def test_out_of_order_final_save_is_rejected_before_publication(tmp_path):
    run = make_run(tmp_path, keep_last=1)
    runtime, model, optimizer, sampler = objects(run)
    writer = RecordingWriter()
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        schedule = LRSchedule(run.config)
        run_step(runtime, model, optimizer, sampler, schedule, 0)
        run_step(runtime, model, optimizer, sampler, schedule, 1)
        step_two = save(run, model, optimizer, sampler, runtime, attempt=1, step=2,
                        tokens_seen=4 * run.spec["dims"]["seq_len"], event_writer=writer)

    runtime_one, model_one, optimizer_one, sampler_one = objects(run)
    with runtime_one.guard():
        runtime_one.apply_settings()
        runtime_one.seed_fresh(run.config.to_dict()["seed"])
        run_step(runtime_one, model_one, optimizer_one, sampler_one, LRSchedule(run.config), 0)
        with pytest.raises(CheckpointError) as exc:
            save(run, model_one, optimizer_one, sampler_one, runtime_one, attempt=1, step=1,
                 tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer, reason="final")
    assert exc.value.error_code == "E_CHECKPOINT_MISMATCH"
    assert verify(step_two, run=run).manifest["step"] == 2
    assert not (run.path / "checkpoints/step_000001").exists()


def test_repeated_save_at_existing_step_is_rejected_without_replacing_checkpoint(tmp_path):
    run = make_run(tmp_path, keep_last=1)
    runtime, model, optimizer, sampler = objects(run)
    writer = RecordingWriter()
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        run_step(runtime, model, optimizer, sampler, LRSchedule(run.config), 0)
        first = save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                     tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer)
        before = hashlib.sha256((first / "manifest.json").read_bytes()).hexdigest()
        with pytest.raises(CheckpointError) as exc:
            save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                 tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer)
    assert exc.value.error_code == "E_CHECKPOINT_MISMATCH"
    assert hashlib.sha256((first / "manifest.json").read_bytes()).hexdigest() == before
    assert [event[0] for event in writer.events].count("checkpoint.saved") == 1


def test_corrupt_checkpoint_does_not_count_against_valid_retention(tmp_path):
    run = make_run(tmp_path, keep_last=1)
    runtime, model, optimizer, sampler = objects(run)
    writer = RecordingWriter()
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        schedule = LRSchedule(run.config)
        run_step(runtime, model, optimizer, sampler, schedule, 0)
        corrupt = save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                       tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer)
        with (corrupt / "model.safetensors").open("ab") as stream:
            stream.write(b"corrupt")
        run_step(runtime, model, optimizer, sampler, schedule, 1)
        newest = save(run, model, optimizer, sampler, runtime, attempt=1, step=2,
                      tokens_seen=4 * run.spec["dims"]["seq_len"], event_writer=writer)
    assert corrupt.exists()
    with pytest.raises(CheckpointError):
        verify(corrupt, run=run)
    assert verify(newest, run=run).manifest["step"] == 2
    assert latest(run) == newest


def test_retention_with_only_one_valid_checkpoint_keeps_it(tmp_path):
    run = make_run(tmp_path, keep_last=1)
    runtime, model, optimizer, sampler = objects(run)
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        run_step(runtime, model, optimizer, sampler, LRSchedule(run.config), 0)
        checkpoint = save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                          tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=RecordingWriter(),
                          reason="final")
    assert verify(checkpoint, run=run).manifest["step"] == 1
    assert latest(run) == checkpoint


def test_retention_interruption_leaves_newest_checkpoint_valid(tmp_path, monkeypatch):
    run = make_run(tmp_path, keep_last=1)
    runtime, model, optimizer, sampler = objects(run)
    writer = RecordingWriter()
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        schedule = LRSchedule(run.config)
        run_step(runtime, model, optimizer, sampler, schedule, 0)
        first = save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                     tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer)
        run_step(runtime, model, optimizer, sampler, schedule, 1)
        original_unlink = checkpoint_io.unlink

        def fail_after_invalidation(path):
            path = Path(path)
            if path.parent == first and path.name != "manifest.json":
                raise OSError("injected retention interruption")
            return original_unlink(path)

        monkeypatch.setattr(checkpoint_io, "unlink", fail_after_invalidation)
        with pytest.raises(CheckpointError) as exc:
            save(run, model, optimizer, sampler, runtime, attempt=1, step=2,
                 tokens_seen=4 * run.spec["dims"]["seq_len"], event_writer=writer)
        assert exc.value.error_code == "E_CHECKPOINT_WRITE"
        second = run.path / "checkpoints/step_000002"
        assert verify(second, run=run).manifest["step"] == 2
        assert not (first / "manifest.json").exists()


def test_corrupt_newest_checkpoint_is_not_silently_replaced_by_older_one(tmp_path):
    run = make_run(tmp_path)
    runtime, model, optimizer, sampler = objects(run)
    writer = RecordingWriter()
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        schedule = LRSchedule(run.config)
        run_step(runtime, model, optimizer, sampler, schedule, 0)
        older = save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                     tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer)
        run_step(runtime, model, optimizer, sampler, schedule, 1)
        newest = save(run, model, optimizer, sampler, runtime, attempt=1, step=2,
                      tokens_seen=4 * run.spec["dims"]["seq_len"], event_writer=writer)
    with (newest / "model.safetensors").open("ab") as stream:
        stream.write(b"corrupt")
    assert latest(run) == newest
    with pytest.raises(CheckpointError) as exc:
        verify(run)
    assert exc.value.error_code == "E_CHECKPOINT_CORRUPT"
    assert older.exists()


def test_incompatible_config_and_dataset_are_rejected(tmp_path):
    run = make_run(tmp_path)
    runtime, model, optimizer, sampler = objects(run)
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        run_step(runtime, model, optimizer, sampler, LRSchedule(run.config), 0)
        checkpoint_path, _ = do_save(run, runtime, model, optimizer, sampler, 1)
    altered_config = TrainConfig(
        dataset=run.config.to_dict()["dataset"], seed=run.config.to_dict()["seed"],
        batch=run.config.to_dict()["batch"], length={"max_steps": 7},
        eval=run.config.to_dict()["eval"], scheduler={"type": "constant"},
        checkpoint=run.config.to_dict()["checkpoint"], runtime=run.config.to_dict()["runtime"],
    )
    with pytest.raises(CheckpointError) as config_error:
        verify(checkpoint_path, run=replace(run, config=altered_config))
    assert config_error.value.error_code == "E_CONFIG_MISMATCH"
    altered_spec_config = copy.deepcopy(run.spec["config"])
    altered_spec_config["hidden_size"] += 8
    from neuronforge.spec import compile_spec

    with pytest.raises(CheckpointError) as spec_error:
        verify(checkpoint_path, run=replace(run, spec=compile_spec(altered_spec_config)))
    assert spec_error.value.error_code == "E_SPEC_MISMATCH"
    different_dataset = SimpleNamespace(fingerprint="sha256:" + "0" * 64, manifest=run.dataset.manifest)
    with pytest.raises(CheckpointError) as data_error:
        verify(checkpoint_path, run=replace(run, dataset=different_dataset))
    assert data_error.value.error_code == "E_DATASET_MISMATCH"


def test_sampler_validation_failure_happens_before_checkpoint_state_mutation(tmp_path):
    run = make_run(tmp_path)
    runtime, model, optimizer, sampler = objects(run)
    writer = RecordingWriter()
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(run.config.to_dict()["seed"])
        run_step(runtime, model, optimizer, sampler, LRSchedule(run.config), 0)
        checkpoint_path = save(run, model, optimizer, sampler, runtime, attempt=1, step=1,
                               tokens_seen=2 * run.spec["dims"]["seq_len"], event_writer=writer)

    runtime2, model2, optimizer2, sampler2 = objects(run)
    with runtime2.guard():
        runtime2.apply_settings()
        runtime2.seed_fresh(run.config.to_dict()["seed"])
        parameter = next(model2.parameters())
        with torch.no_grad():
            parameter.add_(0.125)
        before_parameters = {name: value.detach().clone() for name, value in model2.named_parameters()}
        before_optimizer = copy.deepcopy(optimizer2.state_dict())
        before_sampler = sampler2.state_dict()
        before_rng = runtime2.capture_run_rng_state()
        bad_dataset = replace(run, dataset=SimpleNamespace(fingerprint="sha256:" + "0" * 64,
                                                            manifest=run.dataset.manifest))
        with pytest.raises(CheckpointError) as exc:
            load(bad_dataset, checkpoint_path, model=model2, optimizer=optimizer2,
                 sampler=sampler2, runtime=runtime2)
        assert exc.value.error_code == "E_DATASET_MISMATCH"
        for name, value in model2.named_parameters():
            assert torch.equal(value, before_parameters[name])
        assert_tree_equal(optimizer2.state_dict(), before_optimizer)
        assert sampler2.state_dict() == before_sampler
        after_rng = runtime2.capture_run_rng_state()
        assert after_rng["python"] == before_rng["python"]
        assert after_rng["numpy_pcg64"] == before_rng["numpy_pcg64"]
        assert torch.equal(after_rng["torch_cpu"], before_rng["torch_cpu"])


def test_tier0_continuous_and_save_reload_runs_are_bit_identical(tmp_path):
    dropout_config = copy.deepcopy(SPEC_CONFIG)
    dropout_config["dropout"] = {"embedding": 0.1, "attention": 0.1, "residual": 0.1}
    run = make_run(tmp_path, max_steps=64, spec=compile_spec(dropout_config))
    schedule = LRSchedule(run.config)
    writer = RecordingWriter()
    probe_sampler = objects(run)[3]
    epoch_steps = probe_sampler.window_count // (run.config.to_dict()["batch"]["micro_batch_size"] *
                                                 run.config.to_dict()["batch"]["grad_accum_steps"])
    assert epoch_steps > 2
    total_steps = epoch_steps + 2

    with_runtime, model_a, optimizer_a, sampler_a = objects(run)
    losses_a = []
    with with_runtime.guard():
        with_runtime.apply_settings()
        with_runtime.seed_fresh(run.config.to_dict()["seed"])
        for step in range(total_steps):
            losses_a.append(run_step(with_runtime, model_a, optimizer_a, sampler_a, schedule, step))
        state_a = with_runtime.capture_run_rng_state()
        parameters_a = {name: p.detach().clone() for name, p in model_a.named_parameters()}
        optimizer_state_a = copy.deepcopy(optimizer_a.state_dict())
        sampler_state_a = sampler_a.state_dict()

    runtime_b, model_b, optimizer_b, sampler_b = objects(run)
    losses_b = []
    with runtime_b.guard():
        runtime_b.apply_settings()
        runtime_b.seed_fresh(run.config.to_dict()["seed"])
        for step in range(epoch_steps):
            losses_b.append(run_step(runtime_b, model_b, optimizer_b, sampler_b, schedule, step))
        checkpoint_path = save(run, model_b, optimizer_b, sampler_b, runtime_b, attempt=1, step=epoch_steps,
                               tokens_seen=epoch_steps * 2 * run.spec["dims"]["seq_len"], event_writer=writer)

    runtime_c, model_c, optimizer_c, sampler_c = objects(run)
    with runtime_c.guard():
        runtime_c.apply_settings()
        runtime_c.seed_fresh(run.config.to_dict()["seed"])
        restored = load(run, checkpoint_path, model=model_c, optimizer=optimizer_c,
                        sampler=sampler_c, runtime=runtime_c)
        assert restored.step == epoch_steps
        losses_b.append(run_step(runtime_c, model_c, optimizer_c, sampler_c, schedule, epoch_steps))
        second_path = save(run, model_c, optimizer_c, sampler_c, runtime_c, attempt=1, step=epoch_steps + 1,
                           tokens_seen=(epoch_steps + 1) * 2 * run.spec["dims"]["seq_len"], event_writer=writer)

    runtime_d, model_d, optimizer_d, sampler_d = objects(run)
    with runtime_d.guard():
        runtime_d.apply_settings()
        runtime_d.seed_fresh(run.config.to_dict()["seed"])
        restored = load(run, second_path, model=model_d, optimizer=optimizer_d,
                        sampler=sampler_d, runtime=runtime_d)
        assert restored.step == epoch_steps + 1
        for step in range(epoch_steps + 1, total_steps):
            losses_b.append(run_step(runtime_d, model_d, optimizer_d, sampler_d, schedule, step))
        state_b = runtime_d.capture_run_rng_state()
    assert losses_b == losses_a
    for name, parameter in model_d.named_parameters():
        assert torch.equal(parameter, parameters_a[name])
    assert_tree_equal(optimizer_d.state_dict(), optimizer_state_a)
    assert sampler_d.state_dict() == sampler_state_a
    assert state_b["python"] == state_a["python"]
    assert state_b["numpy_pcg64"] == state_a["numpy_pcg64"]
    assert torch.equal(state_b["torch_cpu"], state_a["torch_cpu"])
