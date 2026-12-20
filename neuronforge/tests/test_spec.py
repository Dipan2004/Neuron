"""M1 compiler tests. No torch. Fixtures and tests/reference are the independent oracle."""
import copy
import hashlib
import json
import subprocess
import sys

import pytest
import rfc8785

from neuronforge import spec as S
from tests.reference import modelspec as ref
from tests.test_contracts import FX, load, validate

FIXTURES = sorted((FX / "modelspec").glob("*.json"))
TINY = load(FX / "modelspec/tiny_tied_rmsnorm.json")["config"]


def cfg(**over):
    c = copy.deepcopy(TINY)
    for path, v in over.items():
        *head, last = path.split("__")
        node = c
        for h in head:
            node = node[h]
        node[last] = v
    return c


def errors(c):
    return S.validate_config(c)


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_compiles_every_fixture_structurally_identically(path):
    fixture = load(path)
    out = S.compile_spec(fixture["config"])
    assert S.structure(out) == S.structure(fixture)
    assert out["compiler"] == {"name": "neuronforge", "version": "0.0.0"}


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_output_passes_schema_and_reference_rules(path):
    out = S.compile_spec(load(path)["config"])
    validate("modelspec", out)
    assert ref.violations(out) == []


def test_fingerprint_is_independently_correct():
    out = S.compile_spec(TINY)
    body = {k: v for k, v in out.items() if k != "fingerprint"}
    assert out["fingerprint"] == "sha256:" + hashlib.sha256(rfc8785.dumps(body)).hexdigest() == ref.fingerprint(out)
    # Pinned golden values: a change here is a format change.
    assert S.fingerprint(load(FX / "modelspec/tiny_tied_rmsnorm.json")) == "sha256:91263dd175bd66fd3cb0a53c6211fc65fd9c881b632daa6ee062d52c3a01db16"
    assert out["fingerprint"] != load(FX / "modelspec/tiny_tied_rmsnorm.json")["fingerprint"]  # compiler metadata is hashed


def test_deterministic_json_round_trip_and_no_input_mutation():
    c = cfg()
    before = copy.deepcopy(c)
    a, b = S.compile_spec(c), S.compile_spec(c)
    assert c == before
    assert json.dumps(a) == json.dumps(b)
    again = json.loads(json.dumps(a))
    assert again == a and S.fingerprint(again) == a["fingerprint"]
    S.validate_spec(again)
    a["config"]["vocab_size"] = 999  # output does not share structure with the input
    assert c["vocab_size"] == 64


def test_compiler_does_not_import_torch():
    code = "import sys, neuronforge.spec as s; s.compile_spec(%r); assert 'torch' not in sys.modules" % (TINY,)
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("over,path", [
    ({"num_heads": 3}, "num_heads"),
    ({"hidden_size": 0}, "hidden_size"),
    ({"vocab_size": 1}, "vocab_size"),
    ({"num_layers": -1}, "num_layers"),
    ({"sequence_length": 2.0}, "sequence_length"),
    ({"ffn_multiplier": True}, "ffn_multiplier"),
    ({"seed": 2**53}, "seed"),
    ({"dropout__attention": 1.0}, "dropout.attention"),
    ({"dropout__residual": -0.1}, "dropout.residual"),
    ({"dropout__embedding": float("nan")}, "dropout.embedding"),
    ({"norm__eps": 0}, "norm.eps"),
    ({"norm__type": "batchnorm"}, "norm.type"),
    ({"norm__bias": True}, "norm.bias"),  # rmsnorm
    ({"norm__type": "layernorm", "norm__bias": True, "norm__elementwise_affine": False}, "norm.bias"),
    ({"activation": "relu"}, "activation"),
    ({"positional_encoding": "rope"}, "positional_encoding"),
    ({"attention_impl": "flash"}, "attention_impl"),
    ({"bias__mlp": 1}, "bias.mlp"),
    ({"tie_word_embeddings": "yes"}, "tie_word_embeddings"),
])
def test_invalid_config_reports_the_field(over, path):
    errs = errors(cfg(**over))
    assert [p for p, _ in errs] == [path], errs
    with pytest.raises(S.ConfigError) as e:
        S.compile_spec(cfg(**over))
    assert e.value.fields == errs


def test_unknown_and_missing_fields_and_non_object():
    c = cfg()
    c["max_sequence_length"] = 64
    del c["seed"]
    del c["norm"]["eps"]
    assert errors(c) == [("max_sequence_length", "unknown field"), ("norm.eps", "required"), ("seed", "required")]
    assert errors(None) == [("", "must be an object")]
    assert errors(cfg(norm=[])) == [("norm", "must be an object")]


def test_heads_message_matches_rpc_fixture():
    rpc = json.loads((FX / "documents/compile-rpc.json").read_text("utf-8"))
    want = next(f for d in rpc["valid"].values() if isinstance(d, dict) for f in d.get("error", {}).get("fields", []))
    assert errors(cfg(hidden_size=256, num_heads=3)) == [(want["path"], want["message"])]


NORMS = [("rmsnorm", True, False), ("rmsnorm", False, False), ("layernorm", True, False), ("layernorm", True, True), ("layernorm", False, False)]
BIASES = [(False, False, False), (True, False, True), (False, True, False)]


@pytest.mark.parametrize("norm,affine,nbias", NORMS)
@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("attn_b,mlp_b,head_b", BIASES)
def test_option_grid_is_schema_valid_with_exact_count(norm, affine, nbias, tie, attn_b, mlp_b, head_b):
    c = cfg(norm__type=norm, norm__elementwise_affine=affine, norm__bias=nbias, tie_word_embeddings=tie,
            bias__attention=attn_b, bias__mlp=mlp_b, bias__lm_head=head_b)
    out = S.compile_spec(c)
    validate("modelspec", out)
    assert ref.violations(out) == []
    V, d, L, T, F = 64, 16, 2, 32, 64
    norm_p = (d if affine else 0) + (d if nbias else 0)
    block = 2 * norm_p + (3 * d * d + d * d) + (4 * d if attn_b else 0) + 2 * d * F + ((F + d) if mlp_b else 0)
    want = V * d + T * d + L * block + norm_p + (0 if tie else V * d) + (V if head_b else 0)
    assert out["estimates"]["param_count"] == want


def test_validate_spec_rejects_tampering():
    good = S.compile_spec(TINY)
    S.validate_spec(good)
    bad = copy.deepcopy(good)
    bad["params"][1]["shape"] = [33, 16]
    with pytest.raises(S.SpecError, match="fingerprint"):
        S.validate_spec(bad)
    bad["fingerprint"] = S.fingerprint(bad)  # consistent hash, wrong structure
    with pytest.raises(S.SpecError, match="does not match"):
        S.validate_spec(bad)
    other = copy.deepcopy(good)
    other["init"]["policy"] = "xavier_v1"
    other["fingerprint"] = S.fingerprint(other)
    with pytest.raises(S.SpecError, match="init policy"):
        S.validate_spec(other)
    future = {**good, "schema_version": 2}
    with pytest.raises(S.SpecError):
        S.validate_spec(future)


def _drop(*path):
    def f(s):
        node = s
        for p in path[:-1]:
            node = node[p]
        del node[path[-1]]
    return f


def _set(value, *path):
    def f(s):
        node = s
        for p in path[:-1]:
            node = node[p]
        node[path[-1]] = value
    return f


ADVERSARIAL = {
    "schema_version_true": (_set(True, "schema_version"), "schema_version"),
    "schema_version_string": (_set("1", "schema_version"), "schema_version"),
    "missing_compiler": (_drop("compiler"), "compiler"),
    "compiler_is_list": (_set(["neuronforge", "0.0.0"], "compiler"), "compiler"),
    "missing_compiler_name": (_drop("compiler", "name"), "name"),
    "compiler_version_not_string": (_set(0, "compiler", "version"), "compiler/version"),
    "compiler_extra_member": (_set("x", "compiler", "build"), "compiler"),
    "missing_init": (_drop("init"), "init"),
    "init_is_string": (_set("neuron_gpt_v1", "init"), "init"),
    "missing_init_policy": (_drop("init", "policy"), "policy"),
    "unknown_init_policy": (_set("xavier_v1", "init", "policy"), "init policy"),
    "malformed_init_policy": (_set("Xavier", "init", "policy"), "init/policy"),
    "init_seed_negative": (_set(-1, "init", "seed"), "init/seed"),
    "init_seed_differs": (_set(1, "init", "seed"), "init.seed"),
    "unknown_top_level": (_set(1, "extra"), "extra"),
    "missing_params": (_drop("params"), "params"),
    "missing_graph": (_drop("graph"), "graph"),
    "missing_estimates": (_drop("estimates"), "estimates"),
    "kind_wrong": (_set("encoder", "kind"), "kind"),
    "config_invalid_by_rule": (_set(3, "config", "num_heads"), "invalid config"),
    "config_unknown_field": (_set(1, "config", "rope"), "config"),
    "param_count_lies": (_set(1, "estimates", "param_count"), "estimates"),
    "extra_param": (lambda s: s["params"].append({**s["params"][1], "name": "ghost.weight"}), "params"),
    "shape_tampered": (_set([33, 16], "params", 1, "shape"), "params"),
    "edge_dropped": (lambda s: s["graph"]["edges"].pop(), "graph"),
    "infinite_eps": (_set(float("inf"), "config", "norm", "eps"), "canonicalize"),
}


@pytest.mark.parametrize("name", sorted(ADVERSARIAL))
@pytest.mark.parametrize("rehash", [False, True], ids=["as_tampered", "refingerprinted"])
def test_validate_spec_rejects_malformed_documents(name, rehash):
    mutate, where = ADVERSARIAL[name]
    spec = S.compile_spec(TINY)
    mutate(spec)
    if rehash and isinstance(spec.get("fingerprint"), str):
        try:
            spec["fingerprint"] = S.fingerprint(spec)  # a correct hash must not rescue a malformed document
        except ValueError:
            pass  # not canonicalizable at all
    with pytest.raises(S.SpecError) as e:
        S.validate_spec(spec)
    msg = str(e.value)
    # Un-rehashed, a schema-valid tamper is caught by the fingerprint first; re-hashed, the real reason must show.
    assert where in msg or (not rehash and msg == "fingerprint mismatch"), msg


@pytest.mark.parametrize("value", [None, [], "spec", 1, True])
def test_validate_spec_rejects_non_objects(value):
    with pytest.raises(S.SpecError, match="must be an object"):
        S.validate_spec(value)


def test_validate_spec_fingerprint_missing_wrong_or_malformed():
    spec = S.compile_spec(TINY)
    for bad, msg in ((None, "fingerprint"), ("sha256:" + "0" * 64, "fingerprint mismatch"), ("md5:abc", "fingerprint")):
        s = copy.deepcopy(spec)
        if bad is None:
            del s["fingerprint"]
        else:
            s["fingerprint"] = bad
        with pytest.raises(S.SpecError, match=msg):
            S.validate_spec(s)


def test_compiler_metadata_is_validated_but_not_compared():
    spec = S.compile_spec(TINY)
    spec["compiler"] = {"name": "other-tool", "version": "9.9"}  # schema-valid, different producer
    spec["fingerprint"] = S.fingerprint(spec)
    S.validate_spec(spec)


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_validate_spec_accepts_every_fixture_as_written(path):
    S.validate_spec(load(path))  # compiler "neuronforge-fixture", fingerprint pinned by the fixture
