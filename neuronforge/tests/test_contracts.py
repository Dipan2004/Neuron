"""M0 gate: every schema, fixture and reference model agrees. Needs no torch."""
import copy
import hashlib
import json
import re
import shutil
import sqlite3
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry, Resource

from tests.reference import checkpoint, control, eventlog, modelspec, strictjson

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "tests" / "fixtures"
SCHEMAS = {p.name.removesuffix(".v1.json"): json.loads(p.read_text("utf-8")) for p in (ROOT / "schemas").glob("*.v1.json")}
REGISTRY = Registry().with_resources((s["$id"], Resource.from_contents(s)) for s in SCHEMAS.values())


def validate(ref, doc):
    name, _, part = ref.partition("#")
    schema = {"$ref": SCHEMAS[name]["$id"] + (f"#/$defs/{part}" if part else "")}
    Draft202012Validator(schema, registry=REGISTRY).validate(doc)


def load(path):
    return strictjson.loads(path.read_bytes())


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_schema_is_valid(name):
    Draft202012Validator.check_schema(SCHEMAS[name])
    assert SCHEMAS[name]["$id"] == f"urn:neuronforge:schema:{name}:1"


def _documents():
    for p in sorted((FX / "documents").glob("*.json")):
        for kind, docs in load(p).items():
            for label, doc in docs.items():
                yield pytest.param(p.stem, kind, doc, id=f"{p.stem}-{kind}-{label}")


@pytest.mark.parametrize("schema,kind,doc", list(_documents()))
def test_documents(schema, kind, doc):
    if kind == "valid":
        validate(schema, doc)
    else:
        with pytest.raises(ValidationError):
            validate(schema, doc)


# ---- ModelSpec
@pytest.mark.parametrize("path", sorted((FX / "modelspec").glob("*.json")), ids=lambda p: p.stem)
def test_modelspec(path):
    spec = load(path)
    validate("modelspec", spec)
    assert modelspec.violations(spec) == []
    c = spec["config"]
    V, d, L, T = c["vocab_size"], c["hidden_size"], c["num_layers"], c["sequence_length"]
    bias, ln_bias = c["bias"]["attention"], c["norm"]["bias"]
    block = 12 * d * d + 2 * d + (9 * d if bias else 0) + (2 * d if ln_bias else 0)  # independent closed form
    total = V * d + T * d + L * block + d + (d if ln_bias else 0) + (0 if c["tie_word_embeddings"] else V * d)
    assert spec["estimates"]["param_count"] == total


@pytest.mark.parametrize("mutate,code", [
    (lambda s: s["config"].update(num_heads=3), "heads_do_not_divide_hidden"),
    (lambda s: s["params"][0].update(aliases=[]), "tie_mismatch"),
    (lambda s: s["params"].append(s["params"][1]), "duplicate_param_name"),
    (lambda s: s["graph"]["edges"].append(["tok_emb", "ghost"]), "dangling_edge"),
    (lambda s: s["estimates"].update(param_count=1), "param_count_mismatch"),
    (lambda s: s["config"]["norm"].update(eps=1e-6), "fingerprint_mismatch"),
])
def test_modelspec_mutations_are_caught(mutate, code):
    spec = load(FX / "modelspec/tiny_tied_rmsnorm.json")
    mutate(spec)
    assert code in modelspec.violations(spec)


@pytest.mark.parametrize("seq", [True, 1.0, "1"])
def test_event_log_rejects_seq_that_only_looks_like_an_integer(seq):
    assert eventlog.recover(json.dumps({"seq": seq, "attempt": 1}).encode() + b"\n")["error"] == "mid_file_invalid_line"


def test_fingerprint_ignores_key_order_and_is_pinned():
    spec = load(FX / "modelspec/tiny_tied_rmsnorm.json")
    assert modelspec.fingerprint(dict(reversed(spec.items()))) == spec["fingerprint"]
    # Golden value: changing it is a breaking format change, not a fixture refresh.
    assert spec["fingerprint"] == "sha256:91263dd175bd66fd3cb0a53c6211fc65fd9c881b632daa6ee062d52c3a01db16"


# ---- Control protocol
def _ulid(n):
    return f"01JFBZ8Q6R5M7T9V1W3X5Y7Z{n:02d}"


@pytest.mark.parametrize("path", sorted((FX / "control-vectors").glob("*.json")), ids=lambda p: p.stem)
def test_control_vector(path):
    v = load(path)
    state = v["initial"]
    for batch in v["batches"]:
        effects, acks = control.apply_batch(state, batch["commands"], v["now"])
        want = batch["expect"]
        assert (state["state"], effects) == (want["state"], want["effects"])
        assert len(acks) == len(want["acks"])
        for got, exp in zip(acks, want["acks"]):
            exp = dict(exp)
            exp.setdefault("cmd_id", exp.pop("id", None))
            assert {k: got.get(k) for k in exp} == exp
            if "reason" in got:
                assert got["reason"] == exp.get("reason")
            payload = dict(got)
            for k in ("cmd_id", "superseded_by"):
                if isinstance(payload.get(k), int):
                    payload[k] = _ulid(payload[k])
            validate("event", {"v": 1, "run_id": "run_001", "attempt": 1, "seq": 1, "ts": v["now"], "type": "control.ack", "payload": payload})


def test_control_invariants_exhaustively():
    """Every sequence of up to 3 commands from each state: order-independent, one ack each, seq contiguous, replay inert."""
    from itertools import permutations, product
    for start in ("RUNNING", "PAUSED", "STOPPING", "STOPPED"):
        for n in (1, 2, 3):
            for names in product(("pause", "resume", "stop", "checkpoint_now"), repeat=n):
                cmds = [{"id": i, "command": c} for i, c in enumerate(names)]
                results = []
                for order in permutations(cmds):
                    st = {"state": start, "attempt": 1, "step": 5, "latest_checkpoint_step": None, "seen": [], "ctl_seq": 0}
                    results.append((control.apply_batch(st, list(order), "2026-12-18T10:00:00Z"), st["state"]))
                    assert control.apply_batch(st, list(order), "2026-12-18T10:00:00Z")[0] == []
                assert all(r == results[0] for r in results)
                (effects, acks), end = results[0]
                assert [a["ctl_seq"] for a in acks] == list(range(1, n + 1))
                assert sum(e["effect"] != "checkpoint" for e in effects) <= 1
                if "stop" in names and start in ("RUNNING", "PAUSED"):
                    assert end == "STOPPING"
                if start == "STOPPED":
                    assert end == "STOPPED" and effects == []


# ---- Event log
EXPECT = load(FX / "event-stream/expectations.json")


@pytest.mark.parametrize("name", sorted(EXPECT))
def test_event_stream(name):
    want, data = dict(EXPECT[name]), (FX / "event-stream" / name).read_bytes()
    want.pop("note", None)
    if ref := want.pop("valid_len_is_size_of", None):
        want["valid_len"] = (FX / "event-stream" / ref).stat().st_size
    got = eventlog.recover(data)
    assert {k: got.get(k) for k in want} == want
    if got["status"] != "corrupt":
        kept = data[:got["valid_len"]]
        for line in kept.splitlines():
            validate("event", strictjson.loads(line))
        assert eventlog.recover(kept)["status"] == "clean"


def test_event_log_survives_a_cut_at_every_byte():
    data = (FX / "event-stream/clean.jsonl").read_bytes()
    for cut in range(len(data) + 1):
        got = eventlog.recover(data[:cut])
        assert got["status"] != "corrupt" and got["last_seq"] == data[:cut].count(b"\n")


@pytest.mark.parametrize("bad", ['{"a":NaN}', '{"a":Infinity}', '{"a":1,"a":2}', '{"a":{"b":1,"b":2}}', '{"a":1e999}', '{"a":1}'.encode("utf-16"), "[" * 100_000],
                         ids=["nan", "infinity", "duplicate_key", "nested_duplicate_key", "overflow", "utf16", "deep_nesting"])  # short ids: Windows caps PYTEST_CURRENT_TEST
def test_strict_json(bad):
    with pytest.raises(ValueError):
        strictjson.loads(bad)


# ---- Checkpoints
@pytest.fixture
def ckpt(tmp_path):
    return Path(shutil.copytree(FX / "checkpoint/step_000100", tmp_path / "ck"))


def _edit(ckpt, name, fn, rehash=True):
    """Edit a file and, like a capable attacker, fix its hash so deeper checks are reached."""
    p = ckpt / name
    p.write_bytes(fn(p.read_bytes()))
    if rehash:
        m = json.loads((ckpt / "manifest.json").read_text())
        m["files"][name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "size": p.stat().st_size}
        (ckpt / "manifest.json").write_text(json.dumps(m))


def _json(fn):
    def edit(raw):
        doc = json.loads(raw)
        fn(doc)
        return json.dumps(doc).encode()
    return edit


def test_checkpoint_ok(ckpt):
    assert checkpoint.violations(ckpt, validate) == []


def test_checkpoint_without_manifest_is_incomplete(ckpt):
    (ckpt / "manifest.json").unlink()
    assert checkpoint.violations(ckpt, validate) == ["incomplete"]


@pytest.mark.parametrize("name,fn,rehash,code", [
    ("model.safetensors", lambda b: b[:-4], False, "size:model.safetensors"),
    ("model.safetensors", lambda b: b[:-1] + b"\x01", False, "sha256:model.safetensors"),
    ("model.safetensors", lambda b: b[:-4], True, "safetensors_invalid"),
    ("model.safetensors", lambda b: b"\xff" * 8 + b[8:], True, "safetensors_invalid"),
    ("model.safetensors", lambda b: b.replace(b'"shape":[64,16]', b'"shape":[16,64]'), True, "model_tensors_mismatch"),
    ("optimizer.safetensors", lambda b: b.replace(b"ln_f.weight/exp_avg_sq", b"ln_x.weight/exp_avg_sq"), True, "optimizer_tensors_mismatch"),
    ("optimizer.json", _json(lambda d: d["groups"][0]["params"].pop()), True, "optimizer_params_mismatch"),
    ("optimizer.json", _json(lambda d: d.update(type="lion")), True, "schema:optimizer.json"),
    ("rng.json", _json(lambda d: d["python"]["state"].pop()), True, "schema:rng.json"),
    ("spec.json", _json(lambda d: d["config"].update(seed=1)), True, "spec_mismatch"),
    ("manifest.json", _json(lambda d: d["files"].update({"../evil": {"sha256": "0" * 64, "size": 1}})), False, "manifest_invalid"),
])
def test_hostile_checkpoints(ckpt, name, fn, rehash, code):
    before = (ckpt / name).read_bytes()
    _edit(ckpt, name, fn, rehash)
    assert (ckpt / name).read_bytes() != before
    assert checkpoint.violations(ckpt, validate) == [code]


# ---- SQL and API
def test_sql_migration():
    db = sqlite3.connect(":memory:")
    db.executescript((ROOT / "schemas/sql/0001_init.sql").read_text("utf-8"))
    assert db.execute("PRAGMA user_version").fetchone() == (1,)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO runs(run_id,path,name,created_at,spec_fingerprint,dataset_fingerprint,trust,state) VALUES('a','b','c','d','e','f','local','BOGUS')")


def test_openapi_bundle_is_current_valid_and_self_contained():
    from openapi_spec_validator import validate as validate_openapi
    from tools.bundle_openapi import render
    raw = (ROOT / "schemas/openapi.bundled.json").read_bytes()
    assert raw == render(), "run python tools/bundle_openapi.py"
    api = json.loads(raw)
    validate_openapi(api)
    refs = set(re.findall(rb'"\$ref": "([^"]+)"', raw))
    assert refs
    for ref in refs:
        node = api
        assert ref.startswith(b"#/components/")
        for part in ref.decode()[2:].split("/"):
            node = node[part]


def test_run_states_agree_across_contracts():
    api = set(yaml.safe_load((ROOT / "schemas/openapi.yaml").read_text("utf-8"))["components"]["schemas"]["RunSummary"]["properties"]["state"]["enum"])
    worker = set(SCHEMAS["heartbeat"]["properties"]["state"]["enum"])
    sql = set(re.findall(r"'([A-Z]+)'", re.search(r"state IN \((.*?)\)", (ROOT / "schemas/sql/0001_init.sql").read_text("utf-8"))[1]))
    assert api == sql == worker | {"CREATED", "CRASHED", "LOST"}
