"""Decoder-only Transformer built from a validated ModelSpec. Requires the `torch` extra.

Pre-norm GPT: x = tok_emb(ids) + pos_emb(pos); per block x += attn(ln1(x)); x += mlp(ln2(x));
logits = lm_head(ln_f(x)). Parameter names, shapes and module ids are those of the ModelSpec.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from neuronforge.spec import SpecError, validate_spec


class CausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, b = c["hidden_size"], c["bias"]["attention"]
        self.n_heads, self.impl, self.p = c["num_heads"], c["attention_impl"], c["dropout"]["attention"]
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=b), nn.Linear(d, d, bias=b)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        p = self.p if self.training else 0.0  # dropout is explicitly off in eval
        if self.impl == "sdpa":
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
        else:  # explicit: same math, materialized weights (reference path, later inspection)
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(q.shape[-1]))
            y = F.dropout(att.masked_fill(~mask, float("-inf")).softmax(-1), p, self.training) @ v
        return self.proj(y.transpose(1, 2).reshape(B, T, d))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, f, b = c["hidden_size"], c["hidden_size"] * c["ffn_multiplier"], c["bias"]["mlp"]
        self.fc, self.proj = nn.Linear(d, f, bias=b), nn.Linear(f, d, bias=b)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))  # exact (erf) GELU


def _norm(c):
    n, d = c["norm"], c["hidden_size"]
    if n["type"] == "rmsnorm":
        return nn.RMSNorm(d, eps=n["eps"], elementwise_affine=n["elementwise_affine"])
    return nn.LayerNorm(d, eps=n["eps"], elementwise_affine=n["elementwise_affine"], bias=n["bias"])


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.p = c["dropout"]["residual"]
        self.ln1, self.attn, self.ln2, self.mlp = _norm(c), CausalSelfAttention(c), _norm(c), MLP(c)

    def forward(self, x):
        x = x + F.dropout(self.attn(self.ln1(x)), self.p, self.training)
        return x + F.dropout(self.mlp(self.ln2(x)), self.p, self.training)


class DecoderLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, V = c["hidden_size"], c["vocab_size"]
        self.seq_len, self.p = c["sequence_length"], c["dropout"]["embedding"]
        self.tok_emb, self.pos_emb = nn.Embedding(V, d), nn.Embedding(self.seq_len, d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c["num_layers"]))
        self.ln_f, self.lm_head = _norm(c), nn.Linear(d, V, bias=c["bias"]["lm_head"])
        if c["tie_word_embeddings"]:
            self.lm_head.weight = self.tok_emb.weight  # one Parameter object, two names

    def forward(self, ids):
        """ids: int64 [B, T], T <= sequence_length -> logits fp32 [B, T, vocab]."""
        if ids.dim() != 2 or ids.dtype != torch.long:
            raise ValueError(f"ids must be int64 [B, T], got {ids.dtype} {list(ids.shape)}")
        T = ids.shape[1]
        if not 1 <= T <= self.seq_len:
            raise ValueError(f"sequence length {T} outside [1, {self.seq_len}]")
        x = self.tok_emb(ids) + self.pos_emb(torch.arange(T, device=ids.device))
        x = F.dropout(x, self.p, self.training)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


# Node type in the graph -> torch module class that must sit at that id.
MODULES = {"embedding": nn.Embedding, "rmsnorm": nn.RMSNorm, "layernorm": nn.LayerNorm,
           "causal_self_attention": CausalSelfAttention, "mlp_gelu": MLP, "linear": nn.Linear}


def init_neuron_gpt_v1(model, spec):
    """neuron_gpt_v1 (GPT-2 style; a sensible default, not a claim of optimality):
    embedding, linear ~ N(0, 0.02); linear_residual_out ~ N(0, 0.02 / sqrt(2 * num_layers)), which keeps
    the variance of the residual stream from growing with depth (two residual adds per block);
    bias = 0; norm_weight = 1. Draws come from a local torch.Generator(seed), one tensor at a time in
    ModelSpec param order. Aliases are not params entries, so a tied tensor is initialized once.
    Global RNG state is untouched. Bit-identical for the same seed on the same torch version."""
    g = torch.Generator().manual_seed(spec["init"]["seed"])
    std = {"embedding": 0.02, "linear": 0.02, "linear_residual_out": 0.02 / math.sqrt(2 * spec["config"]["num_layers"])}
    with torch.no_grad():
        for p in spec["params"]:
            t, role = model.get_parameter(p["name"]), p["init_role"]
            if role in std:
                t.normal_(0.0, std[role], generator=g)
            else:
                t.fill_(1.0 if role == "norm_weight" else 0.0)


def check(model, spec):
    """Raises SpecError unless the module is exactly what the spec declares."""
    params = {p["name"]: p for p in spec["params"]}
    actual = dict(model.named_parameters())  # tied storage listed once, under its first name
    every = {n for n, _ in model.named_parameters(remove_duplicate=False)}
    declared = set(params) | {a for p in params.values() for a in p["aliases"]}
    problems = []
    if list(actual) != list(params):
        problems.append(f"parameters {list(actual)} != declared {list(params)}")
    if every != declared:
        problems.append(f"unregistered or missing names: {sorted(every ^ declared)}")
    for name, p in params.items():
        t = actual.get(name)
        if t is not None and (list(t.shape) != p["shape"] or t.dtype != torch.float32 or t.requires_grad != p["trainable"]):
            problems.append(f"{name}: {list(t.shape)} {t.dtype} grad={t.requires_grad}, declared {p['shape']} fp32 grad={p['trainable']}")
        for a in p["aliases"]:
            if t is None or model.get_parameter(a) is not t:
                problems.append(f"{a} is not the same Parameter as {name}")
    if sorted(model.state_dict()) != spec["state_dict_keys"]:
        problems.append("state_dict keys differ from spec")
    if [n for n, _ in model.named_buffers()] != [b["name"] for b in spec["buffers"]]:
        problems.append("buffers differ from spec")
    for node in spec["graph"]["nodes"]:
        if node["kind"] == "module" and not isinstance(model.get_submodule(node["id"]), MODULES[node["type"]]):
            problems.append(f"{node['id']} is not a {node['type']}")
    if problems:
        raise SpecError("; ".join(problems))


def build(spec):
    """Validated ModelSpec -> initialized, checked DecoderLM on CPU, fp32, train mode.
    The caller's global RNG is not consumed (construction runs under fork_rng)."""
    validate_spec(spec)
    with torch.random.fork_rng(devices=[]):  # nn.Linear/Embedding constructors draw from the global RNG
        model = DecoderLM(spec["config"])
    init_neuron_gpt_v1(model, spec)
    check(model, spec)
    return model
