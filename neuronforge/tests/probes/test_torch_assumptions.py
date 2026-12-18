"""Checks the PyTorch behaviour the ADRs rely on. The GPT here is a throwaway probe, not the M1 model."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import numpy as np  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

SPECS = Path(__file__).resolve().parents[1] / "fixtures" / "modelspec"


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight


class Attn(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads, self.qkv, self.proj = heads, nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)

    def forward(self, x, explicit=False):
        B, T, d = x.shape
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        if explicit:
            mask = torch.ones(T, T, dtype=torch.bool).tril()
            y = (q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5).masked_fill(~mask, float("-inf")).softmax(-1) @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, d))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc, self.proj = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.attn, self.ln2, self.mlp = RMSNorm(d), Attn(d, heads), RMSNorm(d), MLP(d)

    def forward(self, x, explicit=False):
        x = x + F.dropout(self.attn(self.ln1(x), explicit), 0.1, self.training)
        return x + F.dropout(self.mlp(self.ln2(x)), 0.1, self.training)


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        V, d = c["vocab_size"], c["hidden_size"]
        self.tok_emb, self.pos_emb = nn.Embedding(V, d), nn.Embedding(c["sequence_length"], d)
        self.blocks = nn.ModuleList(Block(d, c["num_heads"]) for _ in range(c["num_layers"]))
        self.ln_f, self.lm_head = RMSNorm(d), nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, ids, explicit=False):
        x = self.tok_emb(ids) + self.pos_emb.weight[: ids.shape[1]]
        for b in self.blocks:
            x = b(x, explicit)
        return self.lm_head(self.ln_f(x))


def spec(name="tiny_tied_rmsnorm"):
    return json.loads((SPECS / f"{name}.json").read_text("utf-8"))


@pytest.fixture(autouse=True)
def tier0():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(old)


@pytest.mark.parametrize("name", ["tiny_tied_rmsnorm", "milestone_1m"])
def test_spec_equals_real_module(name):
    s = spec(name)
    m = GPT(s["config"])
    assert {n: list(p.shape) for n, p in m.named_parameters()} == {p["name"]: p["shape"] for p in s["params"]}
    assert sorted(m.state_dict()) == s["state_dict_keys"]  # both tied names appear here, only one above
    assert sum(p.numel() for p in m.parameters()) == s["estimates"]["param_count"]
    for node in s["graph"]["nodes"]:
        if node["kind"] == "module":
            m.get_submodule(node["id"])


def test_safetensors_refuses_tied_state_dict(tmp_path):
    with pytest.raises(RuntimeError, match="share memory"):
        save_file(GPT(spec()["config"]).state_dict(), tmp_path / "x.safetensors")


def test_explicit_attention_matches_sdpa():
    torch.manual_seed(0)
    s = spec()
    m = GPT(s["config"]).eval()
    ids = torch.randint(0, s["dims"]["vocab"], (2, 32))
    torch.testing.assert_close(m(ids), m(ids, explicit=True), rtol=1e-5, atol=1e-5)


def make():
    m = GPT(spec()["config"]).train()
    return m, torch.optim.AdamW(m.parameters(), lr=1e-3), np.random.Generator(np.random.PCG64(7))


def steps(m, opt, rng, n):
    losses = []
    for _ in range(n):
        ids = torch.from_numpy(rng.integers(0, 64, (4, 33)))
        loss = F.cross_entropy(m(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def test_tier0_resume_is_bit_identical_without_pickle(tmp_path):
    torch.manual_seed(1)
    m, opt, rng = make()
    steps(m, opt, rng, 10)
    named = dict(m.named_parameters())
    save_file({n: p.detach() for n, p in named.items()}, tmp_path / "model.safetensors")
    save_file({f"{n}/{k}": opt.state[p][k] for n, p in named.items() for k in ("exp_avg", "exp_avg_sq")}, tmp_path / "opt.safetensors")
    (tmp_path / "state.json").write_text(json.dumps({
        "steps": {n: int(opt.state[p]["step"]) for n, p in named.items()}, "torch": torch.get_rng_state().tolist(), "numpy": rng.bit_generator.state}))
    want = steps(m, opt, rng, 10)

    torch.manual_seed(999)  # deliberately wrong until restored
    m2, opt2, rng2 = make()
    state, slots = json.loads((tmp_path / "state.json").read_text()), load_file(tmp_path / "opt.safetensors")
    weights = load_file(tmp_path / "model.safetensors")
    with torch.no_grad():
        for n, p in m2.named_parameters():
            p.copy_(weights[n])
            opt2.state[p] = {"step": torch.tensor(float(state["steps"][n])), **{k: slots[f"{n}/{k}"] for k in ("exp_avg", "exp_avg_sq")}}
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    rng2.bit_generator.state = state["numpy"]
    assert steps(m2, opt2, rng2, 10) == want
    assert all(torch.equal(a, b) for a, b in zip(m.parameters(), m2.parameters()))
