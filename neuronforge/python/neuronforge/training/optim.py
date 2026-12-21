"""M3-6 optimizer construction and pure learning-rate schedule."""
from __future__ import annotations

import math

import torch

from neuronforge.training.config import TrainConfig, TrainConfigError, validate_config


def _document(config):
    if isinstance(config, TrainConfig):
        config = config.to_dict()
    if not isinstance(config, dict):
        raise TrainConfigError("optimizer and schedule require a resolved TrainConfig")
    validate_config(config)
    return config


def build_optimizer(model, config):
    """Build AdamW or SGD with canonical two-group ndim-based weight decay."""
    document = _document(config)
    decayed, not_decayed = [], []
    seen = set()
    for name, parameter in model.named_parameters():
        if id(parameter) in seen:
            raise ValueError(f"model.named_parameters() returned duplicate parameter object: {name}")
        seen.add(id(parameter))
        (decayed if parameter.ndim >= 2 else not_decayed).append(parameter)
    if not seen:
        raise ValueError("cannot build an optimizer for a model with no parameters")

    optimizer_config = document["optimizer"]
    weight_decay = optimizer_config["weight_decay"]
    groups = [
        {"params": decayed, "weight_decay": weight_decay},
        {"params": not_decayed, "weight_decay": 0.0},
    ]
    common = {"lr": optimizer_config["lr"], "foreach": False}
    if optimizer_config["type"] == "adamw":
        return torch.optim.AdamW(
            groups, betas=(optimizer_config["beta1"], optimizer_config["beta2"]),
            eps=optimizer_config["eps"], fused=False, **common,
        )
    if optimizer_config["type"] == "sgd":
        return torch.optim.SGD(
            groups, momentum=optimizer_config["momentum"], nesterov=optimizer_config["nesterov"],
            fused=False, **common,
        )
    raise TrainConfigError(f"unsupported optimizer type: {optimizer_config['type']}")


class LRSchedule:
    """Pure function of completed optimizer steps; no torch scheduler state."""

    def __init__(self, config):
        document = _document(config)
        self.base_lr = document["optimizer"]["lr"]
        self.config = document["scheduler"]
        self.max_steps = document["length"]["max_steps"]

    def __call__(self, step):
        if type(step) is not int or not 0 <= step <= self.max_steps:
            raise ValueError(f"step must be an integer in [0, {self.max_steps}]")
        if self.config["type"] == "constant":
            return self.base_lr
        warmup = self.config["warmup_steps"]
        if step < warmup:
            return self.base_lr * (step + 1) / warmup
        minimum = self.config["min_lr_ratio"]
        progress = (step - warmup) / (self.max_steps - warmup)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.base_lr * (minimum + (1.0 - minimum) * cosine)

