"""M3-1 TrainConfig v1 validation, defaults, fingerprints, and JSON I/O."""
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import rfc8785

from neuronforge.training import TrainConfig, TrainConfigError, config_fingerprint, dump, load, validate_config

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "tests" / "fixtures" / "documents" / "train-config.json"
FIXTURE = json.loads(DOCS.read_text("utf-8"))
VALID = FIXTURE["valid"]["adamw_cosine"]
MODEL_SPEC = json.loads((ROOT / "tests" / "fixtures" / "modelspec" / "tiny_tied_rmsnorm.json").read_text("utf-8"))


class FakeDataset:
    def __init__(self, path="datasets/tiny", train_tokens=101, validation_tokens=101):
        self.path = Path(path)
        self.fingerprint = "sha256:" + "a" * 64
        self.manifest = {
            "splits": {
                "train": {"tokens": train_tokens},
                "validation": {"tokens": validation_tokens},
            }
        }


def test_fixture_documents_match_schema():
    """The contract-level test also discovers these fixtures; exercise the product validator too."""
    for document in FIXTURE["valid"].values():
        validate_config(document)
    for name, document in FIXTURE["invalid"].items():
        with pytest.raises(TrainConfigError, match="schema"):
            validate_config(document)


@pytest.mark.parametrize("document", [VALID, FIXTURE["valid"]["sgd_constant_no_clip_full_eval"]])
def test_valid_documents_round_trip(document):
    dataset = FakeDataset(train_tokens=4097, validation_tokens=4097)
    dataset.fingerprint = document["dataset"]["fingerprint"]
    config = TrainConfig.from_dict(document, dataset=dataset, sequence_length=10)
    assert config.to_dict() == document
    assert config.fingerprint == config_fingerprint(document)


def test_constructor_fills_only_documented_sdk_defaults():
    config = TrainConfig(
        dataset=FakeDataset(), seed=1337,
        batch={"micro_batch_size": 8, "grad_accum_steps": 1},
        length={"max_steps": 1000}, eval={"every_steps": 100, "batches": 20},
    ).to_dict()
    assert config["optimizer"] == {
        "type": "adamw", "lr": 3e-4, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.1,
    }
    assert config["scheduler"] == {"type": "linear_warmup_cosine", "warmup_steps": 50, "min_lr_ratio": 0.1}
    assert config["grad_clip"] == {"max_norm": 1.0}
    assert config["logging"] == {"every_steps": 10}
    assert config["checkpoint"] == {"every_steps": 0, "every_minutes": 0, "keep_last": None}
    assert config["runtime"] == {"device": "cpu", "dtype": "fp32", "num_threads": None, "deterministic": True}


@pytest.mark.parametrize("max_steps,expected", [(1, 0), (19, 0), (20, 1), (21, 1), (40, 2)])
def test_default_warmup_uses_floor_five_percent_at_boundaries(max_steps, expected):
    config = TrainConfig(
        dataset=FakeDataset(), seed=1,
        batch={"micro_batch_size": 1, "grad_accum_steps": 1},
        length={"max_steps": max_steps}, eval={"every_steps": 0, "batches": None},
    )
    assert config.to_dict()["scheduler"]["warmup_steps"] == max_steps // 20 == expected


def test_adamw_epsilon_round_trips_and_is_fingerprinted(tmp_path):
    config = TrainConfig.from_dict(VALID, dataset=FakeDataset(), sequence_length=10)
    path = tmp_path / "epsilon.json"
    dump(config, path)
    assert json.loads(path.read_text("utf-8"))["optimizer"]["eps"] == 1e-8
    dataset = FakeDataset(train_tokens=4097, validation_tokens=4097)
    assert load(path, dataset=dataset, spec=MODEL_SPEC).fingerprint == config.fingerprint
    changed = copy.deepcopy(config.to_dict())
    changed["optimizer"]["eps"] = 1e-7
    assert config_fingerprint(changed) != config.fingerprint


def test_checkpoint_defaults_encode_disabled_intervals_and_unbounded_retention():
    checkpoint = TrainConfig(
        dataset=FakeDataset(), seed=1,
        batch={"micro_batch_size": 1, "grad_accum_steps": 1},
        length={"max_steps": 20}, eval={"every_steps": 0, "batches": None},
    ).to_dict()["checkpoint"]
    assert checkpoint == {"every_steps": 0, "every_minutes": 0, "keep_last": None}
    assert checkpoint["every_steps"] == 0 and checkpoint["every_minutes"] == 0
    assert checkpoint["keep_last"] is None


def test_constructor_does_not_mutate_input_mappings():
    batch = {"micro_batch_size": 2, "grad_accum_steps": 3}
    optimizer = {"type": "adamw", "lr": 0.002}
    before_batch, before_optimizer = copy.deepcopy(batch), copy.deepcopy(optimizer)
    TrainConfig(dataset=FakeDataset(), seed=4, batch=batch, length={"max_steps": 20},
                optimizer=optimizer, eval={"every_steps": 0, "batches": None})
    assert batch == before_batch and optimizer == before_optimizer


@pytest.mark.parametrize("path", ["datasets/tiny", "./datasets/tiny", "C:/data/tiny", "\\\\server\\share\\data"])
def test_fingerprint_excludes_only_dataset_path(path):
    left, right = copy.deepcopy(VALID), copy.deepcopy(VALID)
    left["dataset"]["path"], right["dataset"]["path"] = path, "another/location"
    assert config_fingerprint(left) == config_fingerprint(right)
    right["dataset"]["fingerprint"] = "sha256:" + "c" * 64
    assert config_fingerprint(left) != config_fingerprint(right)


def test_fingerprint_matches_independent_rfc8785_calculation():
    body = copy.deepcopy(VALID)
    body["dataset"].pop("path")
    expected = "sha256:" + hashlib.sha256(rfc8785.dumps(body)).hexdigest()
    assert config_fingerprint(VALID) == expected


@pytest.mark.parametrize("change", [
    lambda d: d.update(seed=1338),
    lambda d: d["batch"].update(micro_batch_size=9),
    lambda d: d["length"].update(max_steps=999),
    lambda d: d["optimizer"].update(lr=0.0004),
    lambda d: d["scheduler"].update(min_lr_ratio=0.2),
    lambda d: d["grad_clip"].update(max_norm=None),
    lambda d: d["eval"].update(every_steps=0),
    lambda d: d["logging"].update(every_steps=11),
    lambda d: d["checkpoint"].update(keep_last=2),
    lambda d: d["runtime"].update(deterministic=False),
])
def test_fingerprint_tracks_every_non_path_section(change):
    other = copy.deepcopy(VALID)
    change(other)
    assert config_fingerprint(other) != config_fingerprint(VALID)


@pytest.mark.parametrize("mutation, message", [
    (lambda d: d["scheduler"].update(warmup_steps=d["length"]["max_steps"]), "warmup_steps"),
    (lambda d: d["optimizer"].update(type="sgd", lr=0.01, momentum=0, nesterov=True, weight_decay=0), "nesterov"),
])
def test_cross_field_rules(mutation, message):
    bad = copy.deepcopy(VALID)
    mutation(bad)
    with pytest.raises(TrainConfigError, match=message):
        validate_config(bad)


def test_direct_python_nonfinite_numbers_are_rejected():
    bad = copy.deepcopy(VALID)
    bad["optimizer"]["lr"] = float("nan")
    with pytest.raises(TrainConfigError, match="finite"):
        validate_config(bad)
    bad["optimizer"]["lr"] = float("inf")
    with pytest.raises(TrainConfigError, match="finite"):
        validate_config(bad)


@pytest.mark.parametrize("payload", [
    b'{"x": NaN}', b'{"x": Infinity}', b'{"x": 1e999}',
    b'{"x": 1, "x": 2}', b'{"x": {"y": 1, "y": 2}}',
    b'\xff',
])
def test_loader_rejects_hostile_json(tmp_path, payload):
    path = tmp_path / "bad.json"
    path.write_bytes(payload)
    with pytest.raises(TrainConfigError):
        load(path, dataset=FakeDataset(train_tokens=4097, validation_tokens=4097), spec=MODEL_SPEC)


def test_loader_rejects_yaml_and_non_json_suffix(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("schema_version: 1\n", encoding="utf-8")
    with pytest.raises(TrainConfigError, match=r"\.json"):
        load(path, dataset=FakeDataset(train_tokens=4097, validation_tokens=4097), spec=MODEL_SPEC)


def test_load_dump_round_trip_and_unicode(tmp_path):
    document = copy.deepcopy(VALID)
    document["dataset"]["path"] = "données/模型"
    config = TrainConfig.from_dict(document, dataset=FakeDataset(train_tokens=4097, validation_tokens=4097), sequence_length=10)
    path = tmp_path / "train_config.json"
    dump(config, path)
    loaded = load(path, dataset=FakeDataset(train_tokens=4097, validation_tokens=4097), spec=MODEL_SPEC)
    assert loaded.to_dict() == document
    assert loaded.fingerprint == config.fingerprint
    assert path.read_bytes().endswith(b"\n")


def test_dump_refuses_non_json_suffix(tmp_path):
    config = TrainConfig.from_dict(VALID, dataset=FakeDataset(), sequence_length=10)
    with pytest.raises(TrainConfigError, match=r"\.json"):
        dump(config, tmp_path / "config.yaml")


@pytest.mark.parametrize("dataset,sequence_length,expected", [
    (FakeDataset(train_tokens=101, validation_tokens=51), 10, 10),  # 10 train windows / global batch 2, 2 epochs
    (FakeDataset(train_tokens=101, validation_tokens=51), 20, 4),  # 5 windows / global batch 2, 2 epochs
])
def test_for_epochs_calculates_full_optimizer_steps(dataset, sequence_length, expected):
    config = TrainConfig.for_epochs(
        2, dataset, sequence_length, seed=7,
        batch={"micro_batch_size": 1, "grad_accum_steps": 2},
        eval={"every_steps": 0, "batches": None},
        scheduler={"type": "constant"},
    )
    assert config.to_dict()["length"]["max_steps"] == expected


def test_for_epochs_requires_explicit_sequence_length():
    with pytest.raises(TypeError):
        TrainConfig.for_epochs(2, FakeDataset(), seed=1, batch={"micro_batch_size": 1, "grad_accum_steps": 1},
                               eval={"every_steps": 0, "batches": None})


@pytest.mark.parametrize("n,sequence_length", [(0, 10), (True, 10), (2, 0), (2, True)])
def test_for_epochs_rejects_invalid_counts(n, sequence_length):
    with pytest.raises(TrainConfigError):
        TrainConfig.for_epochs(n, FakeDataset(), sequence_length, seed=1,
                               batch={"micro_batch_size": 1, "grad_accum_steps": 1},
                               eval={"every_steps": 0, "batches": None})


def test_dataset_size_rules_use_manifest_without_loading_tokens():
    dataset = FakeDataset(train_tokens=101, validation_tokens=21)
    validate_config(VALID, dataset=dataset, sequence_length=10)
    with pytest.raises(TrainConfigError, match="E_DATASET_TOO_SMALL"):
        validate_config(VALID, dataset=FakeDataset(train_tokens=80, validation_tokens=21), sequence_length=10)
    with pytest.raises(TrainConfigError, match="validation split"):
        validate_config(VALID, dataset=FakeDataset(train_tokens=101, validation_tokens=10), sequence_length=10)


def test_dataset_and_sequence_length_must_be_paired():
    with pytest.raises(TrainConfigError, match="provided together"):
        validate_config(VALID, dataset=FakeDataset())
    with pytest.raises(TrainConfigError, match="provided together"):
        validate_config(VALID, sequence_length=10)


def test_from_dict_and_to_dict_are_defensive_copies():
    config = TrainConfig.from_dict(VALID, dataset=FakeDataset(), sequence_length=10)
    first = config.to_dict()
    first["dataset"]["path"] = "mutated"
    assert config.to_dict()["dataset"]["path"] == VALID["dataset"]["path"]
    with pytest.raises(AttributeError, match="immutable"):
        config._serialized = b"{}"


def test_dataset_aware_validation_checks_fingerprint_identity():
    dataset = FakeDataset()
    dataset.fingerprint = "sha256:" + "c" * 64
    with pytest.raises(TrainConfigError, match="fingerprint"):
        validate_config(VALID, dataset=dataset, sequence_length=10)


def test_actual_m2_dataset_interface_is_accepted():
    from neuronforge.data.store import Dataset

    manifest = {
        "fingerprint": "sha256:" + "a" * 64,
        "splits": {"train": {"tokens": 101}, "validation": {"tokens": 51}},
    }
    dataset = Dataset(Path("datasets/tiny"), manifest)
    config = TrainConfig.for_epochs(
        2, dataset, 10, seed=7,
        batch={"micro_batch_size": 1, "grad_accum_steps": 2},
        eval={"every_steps": 0, "batches": None},
        scheduler={"type": "constant"},
    )
    saved = config.to_dict()["dataset"]
    assert Path(saved["path"]) == Path("datasets/tiny")
    assert saved["fingerprint"] == manifest["fingerprint"]
    assert config.to_dict()["length"]["max_steps"] == 10


def test_loaded_json_requires_dataset_and_model_spec_and_checks_real_model_length(tmp_path):
    path = tmp_path / "train_config.json"
    path.write_text(json.dumps(VALID), encoding="utf-8")
    with pytest.raises(TypeError):
        load(path)
    dataset = FakeDataset(train_tokens=4097, validation_tokens=4097)
    dataset.fingerprint = VALID["dataset"]["fingerprint"]
    loaded = load(path, dataset=dataset, spec=MODEL_SPEC)
    assert loaded.to_dict() == VALID
    too_small = FakeDataset(train_tokens=31, validation_tokens=4097)
    too_small.fingerprint = VALID["dataset"]["fingerprint"]
    with pytest.raises(TrainConfigError, match="E_DATASET_TOO_SMALL"):
        load(path, dataset=too_small, spec=MODEL_SPEC)
    wrong_spec = copy.deepcopy(MODEL_SPEC)
    wrong_spec["config"]["sequence_length"] = 31
    with pytest.raises(TrainConfigError, match="sequence_length"):
        load(path, dataset=dataset, spec=wrong_spec)


def test_validate_for_reads_only_actual_m2_manifest_metadata(monkeypatch):
    from neuronforge.data.store import Dataset

    def forbidden_tokens(*args, **kwargs):
        pytest.fail("dataset-aware validation must not read token bytes")

    monkeypatch.setattr(Dataset, "tokens", forbidden_tokens)
    manifest = {"fingerprint": VALID["dataset"]["fingerprint"],
                "splits": {"train": {"tokens": 4097}, "validation": {"tokens": 4097}}}
    dataset = Dataset(Path("datasets/tiny"), manifest)
    config = TrainConfig.from_dict(VALID, dataset=dataset, sequence_length=32)
    assert config.validate_for(MODEL_SPEC, dataset) is config


def test_training_config_import_message_when_torch_is_unavailable():
    code = """
import builtins
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise ImportError('blocked for test')
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
try:
    import neuronforge.training
except ImportError as exc:
    assert "neuronforge[torch]" in str(exc)
else:
    raise AssertionError('training import unexpectedly succeeded without torch')
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_neuronforge_base_import_stays_ml_dependency_free():
    code = "import sys, neuronforge; assert not {'torch', 'numpy', 'neuronforge.training'} & set(sys.modules)"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
