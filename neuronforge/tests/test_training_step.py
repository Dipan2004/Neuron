"""M3-6 optimizer, schedule, accumulated step, and evaluation tests."""
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from neuronforge.model import build
from neuronforge.training import (
    LRSchedule, NonFiniteStepError, Runtime, TrainConfig, TrainConfigError,
    build_optimizer, evaluate, train_step,
)
from neuronforge.training.runtime import capture_rng_state

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "tests/fixtures/modelspec/tiny_tied_rmsnorm.json").read_text("utf-8"))


class TinyTableLM(nn.Module):
    """Small deterministic next-token model for independent optimizer oracles."""

    def __init__(self, vocab=8):
        super().__init__()
        self.table = nn.Parameter(torch.zeros(vocab, vocab))

    def forward(self, ids):
        return self.table[ids]


class InfiniteGradientLM(TinyTableLM):
    class _InfiniteBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value

        @staticmethod
        def backward(ctx, grad):
            return torch.full_like(grad, float("inf"))

    def forward(self, ids):
        return self._InfiniteBackward.apply(self.table[ids])


class RecordingSGD(torch.optim.SGD):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.grad_norm_at_step = None

    def step(self, closure=None):
        grads = [p.grad.detach() for group in self.param_groups for p in group["params"] if p.grad is not None]
        self.grad_norm_at_step = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
        return super().step(closure)


def make_config(*, optimizer=None, scheduler=None, clip=1.0, max_steps=10, eval_every=0):
    return TrainConfig(
        dataset={"path": "datasets/tiny", "fingerprint": "sha256:" + "a" * 64}, seed=9,
        batch={"micro_batch_size": 2, "grad_accum_steps": 1}, length={"max_steps": max_steps},
        eval={"every_steps": eval_every, "batches": None}, optimizer=optimizer, scheduler=scheduler,
        grad_clip={"max_norm": clip},
    )


def test_adamw_groups_decay_by_ndim_and_include_tied_parameter_once():
    model = build(SPEC)
    cfg = make_config(optimizer={"type": "adamw", "lr": 0.001, "beta1": 0.8, "beta2": 0.97,
                                 "eps": 1e-7, "weight_decay": 0.2})
    optimizer = build_optimizer(model, cfg)
    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["foreach"] is False and optimizer.defaults["fused"] is False
    assert optimizer.defaults["betas"] == (0.8, 0.97) and optimizer.defaults["eps"] == 1e-7
    assert len(optimizer.param_groups) == 2
    expected_decay = {id(p) for _, p in model.named_parameters() if p.ndim >= 2}
    expected_no_decay = {id(p) for _, p in model.named_parameters() if p.ndim < 2}
    got_decay = {id(p) for p in optimizer.param_groups[0]["params"]}
    got_no_decay = {id(p) for p in optimizer.param_groups[1]["params"]}
    assert got_decay == expected_decay and got_no_decay == expected_no_decay
    assert len(got_decay | got_no_decay) == len(list(model.parameters()))
    assert optimizer.param_groups[0]["weight_decay"] == 0.2
    assert optimizer.param_groups[1]["weight_decay"] == 0.0


def test_sgd_supports_momentum_nesterov_and_no_momentum():
    model = TinyTableLM()
    cfg = make_config(optimizer={"type": "sgd", "lr": 0.02, "momentum": 0.8,
                                 "nesterov": True, "weight_decay": 0.03})
    optimizer = build_optimizer(model, cfg)
    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.defaults["momentum"] == 0.8 and optimizer.defaults["nesterov"] is True
    assert optimizer.defaults["foreach"] is False and optimizer.defaults["fused"] is False
    no_momentum = make_config(optimizer={"type": "sgd", "lr": 0.02, "momentum": 0,
                                         "nesterov": False, "weight_decay": 0})
    no_momentum_optimizer = build_optimizer(model, no_momentum)
    assert no_momentum_optimizer.defaults["momentum"] == 0
    assert no_momentum_optimizer.defaults["foreach"] is False and no_momentum_optimizer.defaults["fused"] is False


def test_optimizer_rejects_unvalidated_type_and_empty_model():
    with pytest.raises(TrainConfigError):
        build_optimizer(TinyTableLM(), {"schema_version": 1})

    class Empty(nn.Module):
        def forward(self, value):
            return value

    cfg = make_config()
    with pytest.raises(ValueError, match="no parameters"):
        build_optimizer(Empty(), cfg)


def test_constant_and_warmup_cosine_schedule_match_independent_values():
    constant = LRSchedule(make_config(optimizer={"type": "sgd", "lr": 0.25, "momentum": 0,
                                                 "nesterov": False, "weight_decay": 0},
                                      scheduler={"type": "constant"}))
    assert [constant(step) for step in range(11)] == [0.25] * 11

    cfg = make_config(optimizer={"type": "adamw", "lr": 2.0, "beta1": 0.9, "beta2": 0.95,
                                 "eps": 1e-8, "weight_decay": 0},
                      scheduler={"type": "linear_warmup_cosine", "warmup_steps": 2,
                                 "min_lr_ratio": 0.1}, max_steps=10)
    schedule = LRSchedule(cfg)
    expected = []
    for step in range(11):
        if step < 2:
            expected.append(2.0 * (step + 1) / 2)
        else:
            p = (step - 2) / (10 - 2)
            expected.append(2.0 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))))
    assert [schedule(step) for step in range(11)] == pytest.approx(expected, abs=1e-15)
    with pytest.raises(ValueError):
        schedule(11)
    with pytest.raises(ValueError):
        schedule(True)


def test_train_step_matches_independent_single_batch_reference_and_sets_all_group_lrs():
    model = TinyTableLM(vocab=4)
    with torch.no_grad():
        model.table.copy_(torch.tensor([[0.0, 0.1, 0.2, 0.3], [0.3, 0.2, 0.1, 0.0],
                                        [0.0, -0.1, 0.1, 0.2], [0.2, 0.0, -0.2, 0.1]]))
    reference = copy.deepcopy(model)
    optimizer = RecordingSGD(model.parameters(), lr=0.7, momentum=0, foreach=False)
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.07, momentum=0, foreach=False)
    x = torch.tensor([[0, 1, 2], [3, 2, 1]], dtype=torch.long)
    y = torch.tensor([[1, 2, 3], [0, 3, 2]], dtype=torch.long)
    ref_loss = F.cross_entropy(reference(x).reshape(-1, 4), y.reshape(-1))
    ref_loss.backward()
    ref_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.5, foreach=False)
    ref_optimizer.step()
    result = train_step(model, optimizer, ((x, y),), learning_rate=0.07, max_norm=0.5)
    torch.testing.assert_close(model.table, reference.table, rtol=0, atol=1e-7)
    assert result.loss == pytest.approx(float(ref_loss.detach()), abs=1e-7)
    assert result.grad_norm == pytest.approx(float(ref_norm), abs=1e-7)
    assert result.learning_rate == 0.07 and optimizer.grad_norm_at_step == pytest.approx(float(ref_norm))
    assert all(group["lr"] == 0.07 for group in optimizer.param_groups)
    assert model.table.grad is None


def test_gradient_accumulation_matches_one_effective_batch():
    torch.manual_seed(123)
    single = TinyTableLM(vocab=5)
    accumulated = copy.deepcopy(single)
    full_optimizer = torch.optim.SGD(single.parameters(), lr=0.03, foreach=False)
    accum_optimizer = torch.optim.SGD(accumulated.parameters(), lr=0.03, foreach=False)
    x = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4], [4, 3, 2]], dtype=torch.long)
    y = (x + 1) % 5
    full = train_step(single, full_optimizer, ((x, y),), learning_rate=0.03, max_norm=None)
    micro = tuple((x[i:i + 1], y[i:i + 1]) for i in range(4))
    split = train_step(accumulated, accum_optimizer, micro, learning_rate=0.03, max_norm=None)
    assert split.loss == pytest.approx(full.loss, abs=1e-7)
    assert split.grad_norm == pytest.approx(full.grad_norm, abs=1e-6)
    torch.testing.assert_close(accumulated.table, single.table, rtol=0, atol=1e-7)


def test_clipping_reports_preclip_norm_and_only_changes_above_threshold():
    model = TinyTableLM(vocab=3)
    optimizer = RecordingSGD(model.parameters(), lr=0.01, foreach=False)
    x = torch.tensor([[0, 1, 2]], dtype=torch.long)
    y = torch.tensor([[2, 2, 0]], dtype=torch.long)
    result = train_step(model, optimizer, ((x, y),), learning_rate=0.01, max_norm=0.05)
    assert result.grad_norm > 0.05
    assert float(optimizer.grad_norm_at_step) == pytest.approx(0.05, abs=1e-6)

    class BelowThresholdSGD(RecordingSGD):
        pass

    model2 = TinyTableLM(vocab=3)
    optimizer2 = BelowThresholdSGD(model2.parameters(), lr=0.01, foreach=False)
    with torch.no_grad():
        model2.table.zero_()
    # A large threshold leaves the step gradient unchanged.
    result2 = train_step(model2, optimizer2, ((x, y),), learning_rate=0.01, max_norm=100.0)
    assert float(optimizer2.grad_norm_at_step) == pytest.approx(result2.grad_norm, abs=1e-6)


@pytest.mark.parametrize("model", [TinyTableLM(vocab=4), InfiniteGradientLM(vocab=4)], ids=["nan-loss", "infinite-gradient"])
def test_nonfinite_loss_or_gradient_never_applies_an_optimizer_update(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.5, foreach=False, fused=False)
    x = torch.tensor([[0, 1]], dtype=torch.long)
    y = torch.tensor([[1, 2]], dtype=torch.long)
    if isinstance(model, TinyTableLM) and not isinstance(model, InfiniteGradientLM):
        # NaN logits make the loss non-finite before backward.
        with torch.no_grad():
            model.table[0, 0] = float("nan")
    before = [parameter.detach().clone() for parameter in model.parameters()]
    original_step = optimizer.step
    calls = []

    def record_step(*args, **kwargs):
        calls.append(True)
        return original_step(*args, **kwargs)

    optimizer.step = record_step
    with pytest.raises(NonFiniteStepError) as exc:
        train_step(model, optimizer, ((x, y),), learning_rate=0.1, max_norm=1.0)
    assert exc.value.error_code == "E_NONFINITE"
    assert calls == []
    for parameter, old in zip(model.parameters(), before):
        assert torch.equal(torch.isnan(parameter), torch.isnan(old))
        torch.testing.assert_close(parameter[torch.isfinite(parameter)], old[torch.isfinite(old)], rtol=0, atol=0)
        assert parameter.grad is None


def test_evaluate_is_token_weighted_and_restores_modes_gradients_optimizer_and_rng():
    model = build(SPEC)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, foreach=False)
    x0 = torch.arange(8, dtype=torch.long).reshape(1, 8) % 64
    y0 = (x0 + 1) % 64
    x1 = torch.arange(24, dtype=torch.long).reshape(3, 8) % 64
    y1 = (x1 + 3) % 64
    model.train()
    model.blocks[0].attn.eval()  # mixed module modes must be restored exactly
    state_parameter = next(model.parameters())
    state_parameter.grad = torch.full_like(state_parameter, 0.125)
    optimizer.state[state_parameter]["sentinel"] = torch.tensor(7.0)
    modes_before = [module.training for module in model.modules()]
    parameters_before = [p.detach().clone() for p in model.parameters()]
    grads_before = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    rng_before = capture_rng_state()
    grad_enabled_before = torch.is_grad_enabled()

    actual = evaluate(model, ((x0, y0), (x1, y1)))
    with torch.no_grad():
        losses = [F.cross_entropy(model(x0).reshape(-1, 64), y0.reshape(-1), reduction="sum"),
                  F.cross_entropy(model(x1).reshape(-1, 64), y1.reshape(-1), reduction="sum")]
        expected = float(sum(losses) / (y0.numel() + y1.numel()))
    assert actual == pytest.approx(expected, abs=1e-7)
    assert [module.training for module in model.modules()] == modes_before
    assert torch.is_grad_enabled() is grad_enabled_before
    for parameter, old, grad in zip(model.parameters(), parameters_before, grads_before):
        assert torch.equal(parameter, old)
        assert (parameter.grad is None) == (grad is None)
        if grad is not None:
            assert torch.equal(parameter.grad, grad)
    assert optimizer.state_dict()["state"].keys() == optimizer_before["state"].keys()
    assert torch.equal(optimizer.state[state_parameter]["sentinel"], optimizer_before["state"][0]["sentinel"])
    after = capture_rng_state()
    assert after.python == rng_before.python
    assert after.numpy_legacy[0] == rng_before.numpy_legacy[0]
    np.testing.assert_array_equal(after.numpy_legacy[1], rng_before.numpy_legacy[1])
    assert after.numpy_legacy[2:] == rng_before.numpy_legacy[2:]
    assert torch.equal(after.torch_cpu, rng_before.torch_cpu)


def test_evaluate_empty_input_fails_and_restores_mode():
    model = TinyTableLM()
    model.train()
    with pytest.raises(ValueError, match="at least one"):
        evaluate(model, ())
    assert model.training


def test_nonrandom_train_step_does_not_mutate_caller_rngs():
    model = TinyTableLM()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=False)
    rng = capture_rng_state()
    x = torch.tensor([[0, 1, 2]], dtype=torch.long)
    train_step(model, optimizer, ((x, (x + 1) % 8),), learning_rate=0.01, max_norm=None)
    after = capture_rng_state()
    assert after.python == rng.python
    assert after.numpy_legacy[0] == rng.numpy_legacy[0]
    np.testing.assert_array_equal(after.numpy_legacy[1], rng.numpy_legacy[1])
    assert after.numpy_legacy[2:] == rng.numpy_legacy[2:]
    assert torch.equal(after.torch_cpu, rng.torch_cpu)


def test_accumulation_rejects_unequal_micro_batches_and_clears_partial_gradients():
    model = TinyTableLM()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=False)
    x = torch.tensor([[0, 1, 2]], dtype=torch.long)
    with pytest.raises(ValueError, match=r"equal \[B, T\]"):
        train_step(model, optimizer, ((x, (x + 1) % 8),
                                      (x[:, :2], (x[:, :2] + 1) % 8)),
                   learning_rate=0.01, max_norm=1.0)
    assert model.table.grad is None


@pytest.mark.parametrize(
    ("micro_batches", "learning_rate", "max_norm", "message"),
    [
        ((), 0.01, 1.0, "non-empty sequence"),
        (((torch.tensor([[0, 1]], dtype=torch.long), torch.tensor([[1, 2]], dtype=torch.long)),), float("nan"), 1.0,
         "learning_rate must be a finite positive number"),
        (((torch.tensor([[0, 1]], dtype=torch.long), torch.tensor([[1, 2]], dtype=torch.long)),), 0.01, 0.0,
         "max_norm must be a finite positive number or None"),
    ],
    ids=["empty-sequence", "invalid-learning-rate", "invalid-clipping-limit"],
)
def test_early_validation_failures_clear_preexisting_gradients(micro_batches, learning_rate, max_norm, message):
    model = TinyTableLM()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=False)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    with pytest.raises(ValueError, match=message):
        train_step(model, optimizer, micro_batches, learning_rate=learning_rate, max_norm=max_norm)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert not optimizer.state


def test_early_validation_error_is_preserved_when_gradient_cleanup_raises():
    class CleanupFailureSGD(torch.optim.SGD):
        def zero_grad(self, set_to_none=True):
            raise RuntimeError("cleanup failed")

    model = TinyTableLM()
    optimizer = CleanupFailureSGD(model.parameters(), lr=0.01, foreach=False)
    next(model.parameters()).grad = torch.ones_like(model.table)
    with pytest.raises(ValueError, match="learning_rate must be a finite positive number"):
        train_step(model, optimizer, ((torch.tensor([[0]], dtype=torch.long),
                                      torch.tensor([[1]], dtype=torch.long)),),
                   learning_rate=float("nan"), max_norm=1.0)


def test_same_run_twice_is_bit_identical_with_runtime_guard():
    runtime = Runtime({"device": "cpu", "dtype": "fp32", "num_threads": 1, "deterministic": True})
    x = torch.arange(64, dtype=torch.long).reshape(2, 32) % 64
    y = (x + 1) % 64

    def run():
        with runtime.guard():
            runtime.apply_settings()
            model = build(SPEC)
            runtime.seed_fresh(337)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.5, foreach=False)
            losses = []
            for _ in range(5):
                losses.append(train_step(model, optimizer, ((x, y),), learning_rate=0.001,
                                         max_norm=1.0).loss)
            return [parameter.detach().clone() for parameter in model.parameters()], losses

    weights_a, losses_a = run()
    weights_b, losses_b = run()
    assert losses_a == losses_b
    assert all(torch.equal(a, b) for a, b in zip(weights_a, weights_b))


def test_a2_iid_random_tokens_do_not_collapse_below_entropy_baseline():
    # One small update is well below an epoch; held-out iid tokens cannot be predicted
    # from their prefixes, so cross-entropy remains close to ln(V).
    torch.manual_seed(1001)
    model = build(SPEC)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=False)
    stream = torch.randint(64, (8, 13), dtype=torch.long)
    x, y = stream[:, :-1], stream[:, 1:]
    train_step(model, optimizer, ((x, y),), learning_rate=0.01, max_norm=1.0)
    hx = torch.randint(64, (8, 12), dtype=torch.long)
    hy = torch.randint(64, (8, 12), dtype=torch.long)
    heldout = evaluate(model, ((hx, hy),))
    assert abs(heldout - math.log(64)) < 0.2


def test_a3_decoder_learns_repeating_next_plus_one_cycle():
    runtime = Runtime({"device": "cpu", "dtype": "fp32", "num_threads": 1, "deterministic": True})
    with runtime.guard():
        runtime.apply_settings()
        model = build(SPEC)
        runtime.seed_fresh(74)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0,
                                      foreach=False, fused=False)
        x0 = torch.arange(32, dtype=torch.long).repeat(8, 1)
        y0 = (x0 + 1) % 64
        x1 = torch.arange(32, 64, dtype=torch.long).repeat(8, 1)
        y1 = (x1 + 1) % 64
        micro_batches = ((x0, y0), (x1, y1))
        for _ in range(80):
            result = train_step(model, optimizer, micro_batches, learning_rate=0.01, max_norm=1.0)
        assert result.loss < 0.1
        model.eval()
        probe0 = torch.arange(32, dtype=torch.long).reshape(1, -1)
        probe1 = torch.arange(32, 64, dtype=torch.long).reshape(1, -1)
        prediction = torch.cat((model(probe0).argmax(-1), model(probe1).argmax(-1)), dim=1)
        expected = (torch.arange(64, dtype=torch.long).reshape(1, -1) + 1) % 64
        assert torch.equal(prediction, expected)
        assert prediction[0, -1].item() == 0  # explicitly verify the 63 -> 0 wraparound

