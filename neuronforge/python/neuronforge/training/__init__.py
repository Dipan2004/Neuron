"""NEURON M3 training package.

M3-1 exposes TrainConfig; M3-2 adds deterministic window sampling and batching.
M3-3 adds the event writer and in-process control queue; M3-5 adds the runtime;
M3-6 adds optimizer, schedule, step, and evaluation primitives. PyTorch remains
an optional project extra.
"""
try:
    import torch  # noqa: F401
except ImportError:
    raise ImportError("NEURON training requires PyTorch; install with: pip install 'neuronforge[torch]'") from None

from neuronforge.training.config import TrainConfig, TrainConfigError, config_fingerprint, dump, load, validate_config
from neuronforge.training.control import InProcessControl, apply_batch
from neuronforge.training.errors import RunCreationError, RunError, RunLockedError, RunNotFoundError, RunValidationError, TrainingError
from neuronforge.training.sampler import SamplerError, WindowSampler, iter_validation_batches
from neuronforge.training.runtime import GlobalRNGState, Runtime, RuntimeConfigError, capture_rng_state, restore_rng_state
from neuronforge.training.optim import LRSchedule, build_optimizer
from neuronforge.training.step import NonFiniteStepError, StepResult, evaluate, train_step

__all__ = ["GlobalRNGState", "InProcessControl", "LRSchedule", "NonFiniteStepError", "RunCreationError", "RunDirectory", "RunError", "RunLockedError", "RunNotFoundError", "RunResult", "RunValidationError", "Runtime", "RuntimeConfigError", "SamplerError", "StepResult", "TrainConfig", "TrainConfigError", "Trainer", "TrainingError", "WindowSampler", "apply_batch", "build_optimizer", "capture_rng_state", "config_fingerprint", "create_run", "dump", "evaluate", "iter_validation_batches", "load", "open_run", "restore_rng_state", "train_step", "validate_config"]


def __getattr__(name):
    if name in {"RunResult", "Trainer"}:
        from neuronforge.training import trainer

        return getattr(trainer, name)
    if name in {"RunDirectory", "RunLock", "create_run", "open_run"}:
        from neuronforge import runs

        return getattr(runs, name)
    raise AttributeError(name)
