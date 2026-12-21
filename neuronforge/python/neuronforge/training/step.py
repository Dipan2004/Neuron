"""M3-6 pure optimizer-step and validation computations (no run or event I/O)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from neuronforge.training.runtime import DEVICE_CPU


class NonFiniteStepError(RuntimeError):
    """A non-finite loss or gradient norm prevented an optimizer update."""

    error_code = "E_NONFINITE"
    exit_code = 1

    def __init__(self, where, *, loss=None, grad_norm=None):
        self.where = where
        self.loss = loss
        self.grad_norm = grad_norm
        super().__init__(f"non-finite {where}; optimizer update was not applied")


@dataclass(frozen=True)
class StepResult:
    loss: float
    grad_norm: float
    learning_rate: float


def _check_batch(x, y):
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise TypeError("each micro-batch must contain torch tensors (x, y)")
    if x.dim() != 2 or y.shape != x.shape:
        raise ValueError("micro-batch x and y must have the same [B, T] shape")
    if x.device.type != DEVICE_CPU or y.device.type != DEVICE_CPU:
        raise ValueError("M3 training batches must use the configured runtime device")
    if x.dtype != torch.long or y.dtype != torch.long:
        raise ValueError("M1 token inputs and targets must be int64")


def _clear_gradients_preserving_error(optimizer):
    """Best-effort cleanup that never replaces the failure being handled."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        return
    try:
        optimizer.zero_grad(set_to_none=True)
    except BaseException:
        pass


def train_step(model, optimizer, micro_batches, *, learning_rate, max_norm=None):
    """Apply one gradient-accumulated optimizer step and return its raw metrics.

    ``micro_batches`` is the tuple produced by ``WindowSampler.next_step``. Each
    micro-batch contributes its mean token loss divided by the accumulation count.
    A non-finite loss or pre-clip norm raises before ``optimizer.step``.
    """
    try:
        if not isinstance(micro_batches, (tuple, list)) or not micro_batches:
            raise ValueError("micro_batches must be a non-empty sequence")
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive number")
        if max_norm is not None and (isinstance(max_norm, bool) or not isinstance(max_norm, (int, float)) or
                                     not math.isfinite(max_norm) or max_norm <= 0):
            raise ValueError("max_norm must be a finite positive number or None")

        parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
        if not parameters:
            raise ValueError("optimizer has no parameters")
        for group in optimizer.param_groups:
            group["lr"] = float(learning_rate)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        accumulation = len(micro_batches)
        expected_shape = None
        for x, y in micro_batches:
            _check_batch(x, y)
            if expected_shape is None:
                expected_shape = tuple(x.shape)
            elif tuple(x.shape) != expected_shape:
                raise ValueError("gradient-accumulation micro-batches must have equal [B, T] shapes")
            logits = model(x)
            if logits.dim() != 3 or logits.shape[:2] != y.shape:
                raise ValueError("model logits must have shape [B, T, V] matching targets")
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            if not bool(torch.isfinite(loss).item()):
                raise NonFiniteStepError("loss", loss=float(loss.detach().item()))
            losses.append(float(loss.detach().item()))
            (loss / accumulation).backward()

        step_loss = sum(losses) / accumulation
        clip_limit = float("inf") if max_norm is None else float(max_norm)
        norm_tensor = torch.nn.utils.clip_grad_norm_(parameters, clip_limit, error_if_nonfinite=False, foreach=False)
        grad_norm = float(norm_tensor.detach().item())
        if not math.isfinite(step_loss):
            raise NonFiniteStepError("loss", loss=step_loss, grad_norm=grad_norm)
        if not math.isfinite(grad_norm):
            raise NonFiniteStepError("gradient norm", loss=step_loss, grad_norm=grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return StepResult(step_loss, grad_norm, float(learning_rate))
    except BaseException:
        _clear_gradients_preserving_error(optimizer)
        raise


def evaluate(model, batches):
    """Return token-weighted mean next-token cross-entropy without changing model state."""
    modes = [(module, module.training) for module in model.modules()]
    weighted_loss = 0.0
    token_count = 0
    try:
        model.eval()
        with torch.no_grad():
            for x, y in batches:
                _check_batch(x, y)
                logits = model(x)
                if logits.dim() != 3 or logits.shape[:2] != y.shape:
                    raise ValueError("model logits must have shape [B, T, V] matching targets")
                loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
                weighted_loss += float(loss_sum.item())
                token_count += y.numel()
    finally:
        for module, training in modes:
            module.training = training
    if token_count == 0:
        raise ValueError("evaluation requires at least one target token")
    return weighted_loss / token_count

