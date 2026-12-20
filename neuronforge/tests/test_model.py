"""M1 model tests: real tensors on CPU. Tiny models for units, milestone_1m for integration."""
import copy
import math

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from neuronforge import model as M  # noqa: E402
from neuronforge import spec as S  # noqa: E402
from tests.test_contracts import FX, load  # noqa: E402

TINY = load(FX / "modelspec/tiny_tied_rmsnorm.json")["config"]
MILESTONE = load(FX / "modelspec/milestone_1m.json")


def cfg(**over):
    c = copy.deepcopy(TINY)
    for path, v in over.items():
        *head, last = path.split("__")
        node = c
        for h in head:
            node = node[h]
        node[last] = v
    return c


def make(**over):
    spec = S.compile_spec(cfg(**over))
    return M.build(spec), spec


def ids(B=2, T=32, V=64, seed=0):
    return torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(seed))


GRID = [dict(attention_impl=a, norm__type=n, norm__bias=nb, norm__elementwise_affine=aff, tie_word_embeddings=t,
             bias__attention=b, bias__mlp=b, bias__lm_head=hb)
        for a in ("sdpa", "explicit")
        for n, nb, aff in (("rmsnorm", False, True), ("layernorm", True, True), ("layernorm", False, False))
        for t in (True, False)
        for b, hb in ((False, False), (True, True))]


@pytest.mark.parametrize("over", GRID, ids=lambda o: "-".join(str(v) for v in o.values()))
def test_grid_forward_shape_finite_backward(over):
    m, spec = make(**over)
    assert sum(p.numel() for p in m.parameters()) == spec["estimates"]["param_count"]
    logits = m(ids(T=17))
    assert logits.shape == (2, 17, 64) and logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    loss = nn.functional.cross_entropy(logits.flatten(0, 1), ids(T=17, seed=1).flatten())
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, f"{name} got no gradient"


@pytest.mark.parametrize("path", sorted((FX / "modelspec").glob("*.json")), ids=lambda p: p.stem)
def test_fixture_specs_build_exactly(path):
    spec = S.compile_spec(load(path)["config"])
    m = M.build(spec)
    assert {n: list(p.shape) for n, p in m.named_parameters()} == {p["name"]: p["shape"] for p in load(path)["params"]}
    assert sorted(m.state_dict()) == load(path)["state_dict_keys"]
    assert sum(p.numel() for p in m.parameters()) == load(path)["estimates"]["param_count"]


def test_tied_weights_share_one_parameter_object():
    m, _ = make()
    assert m.lm_head.weight is m.tok_emb.weight
    assert m.state_dict()["lm_head.weight"].data_ptr() == m.state_dict()["tok_emb.weight"].data_ptr()
    assert len(list(m.parameters())) == len(list(m.named_parameters(remove_duplicate=False))) - 1
    u, _ = make(tie_word_embeddings=False)
    assert u.lm_head.weight is not u.tok_emb.weight and u.lm_head.weight.data_ptr() != u.tok_emb.weight.data_ptr()


@pytest.mark.parametrize("impl", ["sdpa", "explicit"])
def test_causal_future_tokens_do_not_affect_past_logits(impl):
    m, _ = make(attention_impl=impl, num_layers=3)
    m.eval()
    a = ids()
    for t in (0, 5, 31):
        b = a.clone()
        b[:, t:] = (b[:, t:] + 1) % 64  # change every token from t on
        with torch.no_grad():
            la, lb = m(a), m(b)
        torch.testing.assert_close(la[:, :t], lb[:, :t], rtol=0, atol=1e-6)
        assert (la[:, t] - lb[:, t]).abs().max() > 1e-4  # the change is visible where it is allowed


def test_causal_gradient_has_no_path_from_future():
    m, _ = make(attention_impl="explicit")
    m.eval()
    x = m.tok_emb(ids(B=1)).detach().requires_grad_(True)
    h = x + m.pos_emb.weight[:32]
    for blk in m.blocks:
        h = blk(h)
    m.lm_head(m.ln_f(h))[0, 10].sum().backward()
    assert x.grad[0, 11:].abs().max() == 0 and x.grad[0, :11].abs().max() > 0


def test_sdpa_matches_explicit_attention():
    a, _ = make(attention_impl="sdpa")
    b, _ = make(attention_impl="explicit")  # same seed, same init
    a.eval(), b.eval()
    with torch.no_grad():
        torch.testing.assert_close(a(ids()), b(ids()), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("impl", ["sdpa", "explicit"])
def test_dropout_off_in_eval_on_in_train(impl):
    m, _ = make(attention_impl=impl, dropout__attention=0.5, dropout__residual=0.3, dropout__embedding=0.2)
    x = ids()
    m.eval()
    with torch.no_grad():
        torch.testing.assert_close(m(x), m(x), rtol=0, atol=0)
        ref, _ = make(attention_impl=impl)  # same weights, no dropout at all
        torch.testing.assert_close(m(x), ref.eval()(x), rtol=0, atol=0)
    m.train()
    with torch.no_grad():
        assert not torch.equal(m(x), m(x))


def test_initialization_is_deterministic_and_seeded():
    a, _ = make()
    b, _ = make()
    c, _ = make(seed=7)
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k]), k
    assert not torch.equal(a.tok_emb.weight, c.tok_emb.weight)


def test_build_leaves_global_rng_untouched():
    torch.manual_seed(123)
    before = torch.get_rng_state()
    make()
    assert torch.equal(torch.get_rng_state(), before)


def test_init_policy_statistics():
    spec = S.compile_spec({**MILESTONE["config"], "bias": {"attention": True, "mlp": True, "lm_head": True},
                           "norm": {"type": "layernorm", "eps": 1e-5, "elementwise_affine": True, "bias": True},
                           "tie_word_embeddings": False})
    m = M.build(spec)
    resid = 0.02 / math.sqrt(2 * spec["config"]["num_layers"])
    for p in spec["params"]:
        t = m.get_parameter(p["name"])
        role = p["init_role"]
        if role == "norm_weight":
            assert torch.all(t == 1), p["name"]
        elif role == "bias":
            assert torch.all(t == 0), p["name"]
        else:
            want = resid if role == "linear_residual_out" else 0.02
            assert abs(t.mean().item()) < 3 * want / math.sqrt(t.numel()) + 1e-6, p["name"]
            assert abs(t.std().item() / want - 1) < 0.05, (p["name"], t.std().item(), want)


def test_tied_parameter_is_initialized_once_as_embedding():
    m, spec = make()
    g = torch.Generator().manual_seed(spec["init"]["seed"])
    expected = torch.empty(64, 16).normal_(0, 0.02, generator=g)  # first param in spec order
    assert torch.equal(m.tok_emb.weight, expected) and m.lm_head.weight is m.tok_emb.weight


def test_check_rejects_mismatched_modules():
    m, spec = make()
    m.lm_head.weight = nn.Parameter(m.tok_emb.weight.detach().clone())  # broken tie
    with pytest.raises(S.SpecError, match="same Parameter"):
        M.check(m, spec)
    m, spec = make()
    m.blocks[0].extra = nn.Parameter(torch.zeros(1))  # unregistered in spec
    with pytest.raises(S.SpecError, match="unregistered"):
        M.check(m, spec)
    m, spec = make()
    m.blocks[1].mlp.fc = nn.Linear(16, 65, bias=False)  # wrong shape
    with pytest.raises(S.SpecError, match="mlp.fc.weight"):
        M.check(m, spec)
    m, spec = make()
    m.blocks[0].ln1 = nn.LayerNorm(16, bias=False)  # right params, wrong component type
    with pytest.raises(S.SpecError, match="is not a rmsnorm"):
        M.check(m, spec)


def test_build_rejects_tampered_spec_and_bad_input():
    _, spec = make()
    bad = copy.deepcopy(spec)
    bad["params"][0]["shape"] = [65, 16]
    with pytest.raises(S.SpecError):
        M.build(bad)
    m = M.build(spec)
    with pytest.raises(ValueError, match="outside"):
        m(ids(T=33))
    with pytest.raises(ValueError, match="int64"):
        m(ids().float())


def test_milestone_1m_cpu_forward_and_backward():
    spec = S.compile_spec(MILESTONE["config"])
    m = M.build(spec)
    assert sum(p.numel() for p in m.parameters()) == spec["estimates"]["param_count"] == 1_079_280
    assert next(m.parameters()).device.type == "cpu"
    x = ids(B=8, T=256, V=2048)
    logits = m(x)
    assert logits.shape == (8, 256, 2048) and torch.isfinite(logits).all()
    loss = nn.functional.cross_entropy(logits.flatten(0, 1), ids(B=8, T=256, V=2048, seed=1).flatten())
    assert abs(loss.item() - math.log(2048)) < 0.5  # near-uniform at init
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
