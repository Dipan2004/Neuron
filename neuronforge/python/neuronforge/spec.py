"""ModelSpec v1 compiler: full explicit config -> validated, deterministic ModelSpec.

No torch import (ADR-0007). No defaults: every config field is required. The decoder topology is
fixed; components are a closed registry of declarations, never user code.
"""
import copy
import math
from math import prod

from neuronforge import __version__
from neuronforge.contracts import fingerprint, schema_errors

COMPILER = {"name": "neuronforge", "version": __version__}
INIT_POLICY = "neuron_gpt_v1"
MAX_SAFE_INT = 2**53 - 1

# Leaf rules mirror config in schemas/modelspec.v1.json; nested dicts are objects.
CONFIG_RULES = {
    "vocab_size": ("int", 2),
    "hidden_size": ("int", 1),
    "num_layers": ("int", 1),
    "num_heads": ("int", 1),
    "sequence_length": ("int", 1),
    "ffn_multiplier": ("int", 1),
    "activation": ("enum", "gelu"),
    "norm": {"type": ("enum", "rmsnorm", "layernorm"), "eps": ("positive",), "elementwise_affine": ("bool",), "bias": ("bool",)},
    "positional_encoding": ("enum", "learned"),
    "attention_impl": ("enum", "sdpa", "explicit"),
    "bias": {"attention": ("bool",), "mlp": ("bool",), "lm_head": ("bool",)},
    "dropout": {"embedding": ("prob",), "attention": ("prob",), "residual": ("prob",)},
    "tie_word_embeddings": ("bool",),
    "seed": ("int", 0),
}


class ConfigError(ValueError):
    """E_CONFIG_INVALID. fields: [(path, message)], path dotted relative to config."""

    def __init__(self, fields):
        self.fields = fields
        super().__init__("; ".join(f"{p or '<config>'}: {m}" for p, m in fields))


class SpecError(ValueError):
    """A ModelSpec document that this compiler would not have produced."""


def _leaf(rule, v):
    kind = rule[0]
    if kind == "bool":
        return None if isinstance(v, bool) else "must be a boolean"
    if kind == "enum":
        return None if isinstance(v, str) and v in rule[1:] else f"must be one of {list(rule[1:])}"
    if kind == "int":
        if not isinstance(v, int) or isinstance(v, bool):
            return "must be an integer"
        return None if rule[1] <= v <= MAX_SAFE_INT else f"must be between {rule[1]} and {MAX_SAFE_INT}"
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
        return "must be a finite number"
    if kind == "positive":
        return None if v > 0 else "must be > 0"
    return None if 0 <= v < 1 else "must be in [0, 1)"  # prob


def _walk(rules, value, path, errs):
    if not isinstance(value, dict):
        errs.append((path, "must be an object"))
        return
    join = (lambda k: f"{path}.{k}") if path else (lambda k: k)
    errs += [(join(k), "unknown field") for k in sorted(value.keys() - rules.keys())]
    for k, rule in rules.items():
        if k not in value:
            errs.append((join(k), "required"))
        elif isinstance(rule, dict):
            _walk(rule, value[k], join(k), errs)
        elif (msg := _leaf(rule, value[k])) is not None:
            errs.append((join(k), msg))


def validate_config(c):
    """Returns [(path, message)]; empty means valid. Cross-field rules run only on well-typed configs."""
    errs = []
    _walk(CONFIG_RULES, c, "", errs)
    if errs:
        return errs
    if c["hidden_size"] % c["num_heads"]:
        errs.append(("num_heads", f"{c['num_heads']} does not divide {c['hidden_size']}"))
    n = c["norm"]
    if n["type"] == "rmsnorm" and n["bias"]:
        errs.append(("norm.bias", "rmsnorm has no bias"))
    if n["type"] == "layernorm" and n["bias"] and not n["elementwise_affine"]:
        errs.append(("norm.bias", "layernorm bias requires elementwise_affine"))
    return errs


# ---- Component registry: node type -> parameter declarations (suffix, shape, group, init_role).
# model.py holds the matching torch modules; check() there proves the two agree.
def _embedding(c, num, group):
    return [("weight", [num, c["hidden_size"]], group, "embedding")]


def _norm(c):
    n = c["norm"]
    out = [("weight", [c["hidden_size"]], "norm", "norm_weight")] if n["elementwise_affine"] else []
    return out + ([("bias", [c["hidden_size"]], "norm", "bias")] if n["bias"] else [])


def _linear(sub, fan_in, fan_out, group, bias, role="linear"):
    return [(f"{sub}weight", [fan_out, fan_in], group, role)] + ([(f"{sub}bias", [fan_out], group, "bias")] if bias else [])


COMPONENTS = {
    "token_embedding": lambda c: _embedding(c, c["vocab_size"], "embedding"),
    "positional_embedding": lambda c: _embedding(c, c["sequence_length"], "embedding"),
    "rmsnorm": _norm,
    "layernorm": _norm,
    "causal_self_attention": lambda c: (
        _linear("qkv.", c["hidden_size"], 3 * c["hidden_size"], "attention", c["bias"]["attention"])
        + _linear("proj.", c["hidden_size"], c["hidden_size"], "attention", c["bias"]["attention"], "linear_residual_out")),
    "mlp_gelu": lambda c: (
        _linear("fc.", c["hidden_size"], c["hidden_size"] * c["ffn_multiplier"], "mlp", c["bias"]["mlp"])
        + _linear("proj.", c["hidden_size"] * c["ffn_multiplier"], c["hidden_size"], "mlp", c["bias"]["mlp"], "linear_residual_out")),
    "lm_head": lambda c: _linear("", c["hidden_size"], c["vocab_size"], "head", c["bias"]["lm_head"]),
}
# Registry name -> node "type" written into the graph (fixtures fix these strings).
NODE_TYPE = {"token_embedding": "embedding", "positional_embedding": "embedding", "lm_head": "linear"}


def compile_spec(config):
    """Full explicit config -> ModelSpec dict. Raises ConfigError. Input is not mutated."""
    if errs := validate_config(config):
        raise ConfigError(errs)
    c = copy.deepcopy(config)
    d, V, T, tie = c["hidden_size"], c["vocab_size"], c["sequence_length"], c["tie_word_embeddings"]
    full = ["B", "T", d]
    params, nodes, edges = [], [], []

    def module(mid, component, ins, out, skip=()):
        for suffix, shape, group, role in COMPONENTS[component](c):
            name = f"{mid}.{suffix}"
            if name not in skip:
                params.append({"name": name, "shape": shape, "dtype": "fp32", "group": group, "trainable": True, "aliases": [], "init_role": role})
        nodes.append({"id": mid, "kind": "module", "type": NODE_TYPE.get(component, component), "in": ins, "out": [out]})

    def op(oid, ins, out):
        nodes.append({"id": oid, "kind": "op", "type": "add", "in": ins, "out": [out]})

    norm = c["norm"]["type"]
    module("tok_emb", "token_embedding", [["B", "T"]], full)
    if tie:
        params[0]["aliases"] = ["lm_head.weight"]
    module("pos_emb", "positional_embedding", [["T"]], ["T", d])
    op("embed_add", [full, ["T", d]], full)
    edges += [["tok_emb", "embed_add"], ["pos_emb", "embed_add"]]
    prev = "embed_add"
    for i in range(c["num_layers"]):
        b = f"blocks.{i}"
        for ln, body, component in (("ln1", "attn", "causal_self_attention"), ("ln2", "mlp", "mlp_gelu")):
            module(f"{b}.{ln}", norm, [full], full)
            module(f"{b}.{body}", component, [full], full)
            op(f"{b}.{body}_add", [full, full], full)
            edges += [[prev, f"{b}.{ln}"], [f"{b}.{ln}", f"{b}.{body}"], [f"{b}.{body}", f"{b}.{body}_add"], [prev, f"{b}.{body}_add"]]
            prev = f"{b}.{body}_add"
    module("ln_f", norm, [full], full)
    module("lm_head", "lm_head", [full], ["B", "T", V], skip={"lm_head.weight"} if tie else ())
    edges += [[prev, "ln_f"], ["ln_f", "lm_head"]]

    count = sum(prod(p["shape"]) for p in params)  # aliases are not separate entries: tied storage counted once
    spec = {
        "schema_version": 1, "kind": "decoder_lm", "compiler": dict(COMPILER), "config": c,
        "dims": {"vocab": V, "d_model": d, "n_layers": c["num_layers"], "n_heads": c["num_heads"],
                 "head_dim": d // c["num_heads"], "d_ff": d * c["ffn_multiplier"], "seq_len": T},
        "init": {"policy": INIT_POLICY, "seed": c["seed"]},
        "graph": {"nodes": nodes, "edges": edges},
        "params": params, "buffers": [],
        "state_dict_keys": sorted([p["name"] for p in params] + [a for p in params for a in p["aliases"]]),
        "estimates": {"param_count": count, "weights_bytes_fp32": 4 * count, "adamw_state_bytes_fp32": 8 * count},
    }
    spec["fingerprint"] = fingerprint(spec)
    return spec


def structure(spec):
    """The spec without compiler metadata and fingerprint: what two compilers must agree on."""
    return {k: v for k, v in spec.items() if k not in ("compiler", "fingerprint")}


def validate_spec(spec):
    """Raises SpecError unless spec is a complete, schema-valid ModelSpec v1 with a correct fingerprint whose
    structure equals what this compiler emits for its config. A correct fingerprint alone proves nothing:
    anyone can re-hash a malformed document. Compiler metadata is validated but not compared."""
    if not isinstance(spec, dict):
        raise SpecError(f"ModelSpec must be an object, got {type(spec).__name__}")
    v = spec.get("schema_version")
    if type(v) is not int or v != 1:  # bool is an int subclass: reject true explicitly
        raise SpecError(f"schema_version must be the integer 1, got {v!r}")
    if errors := schema_errors("modelspec", spec):
        where, message = errors[0]
        raise SpecError(f"schema: {where or '<root>'}: {message}" + (f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""))
    if spec["init"]["policy"] != INIT_POLICY:
        raise SpecError(f"unknown init policy {spec['init']['policy']!r}")
    if spec["init"]["seed"] != spec["config"]["seed"]:
        raise SpecError("init.seed differs from config.seed")
    try:
        expected = fingerprint(spec)
    except ValueError as e:  # rfc8785.CanonicalizationError: e.g. a number JCS cannot represent
        raise SpecError(f"cannot canonicalize spec: {e}") from None
    if spec["fingerprint"] != expected:
        raise SpecError("fingerprint mismatch")
    try:
        compiled = compile_spec(spec["config"])
    except ConfigError as e:
        raise SpecError(f"invalid config: {e}") from None
    if structure(compiled) != structure(spec):
        diff = sorted(k for k in structure(spec) if structure(spec)[k] != structure(compiled).get(k))
        raise SpecError(f"spec does not match its config as compiled by this compiler: {diff}")
