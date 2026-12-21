"""CPU FP32 runtime settings and isolated Python/NumPy/PyTorch RNG state."""
from __future__ import annotations

import copy
import random
import warnings
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass


DEVICE_CPU = "cpu"
TRAIN_DTYPE_FP32 = "fp32"
_numpy = None
_torch = None


def _load_dependencies():
    global _numpy, _torch
    if _numpy is None:
        import numpy as numpy

        _numpy = numpy
    if _torch is None:
        import torch as torch_module

        _torch = torch_module
    return _numpy, _torch


class RuntimeConfigError(ValueError):
    """Unsupported runtime configuration; CPU and fp32 are the only M3 values."""

    error_code = "E_CONFIG_INVALID"
    exit_code = 2


@dataclass(frozen=True)
class GlobalRNGState:
    """Exact snapshot of the caller-owned global generators covered by M3."""

    python: object
    numpy_legacy: tuple
    torch_cpu: object


def capture_rng_state():
    """Capture Python, NumPy legacy, and PyTorch CPU global RNG states."""
    numpy, torch = _load_dependencies()
    numpy_state = numpy.random.get_state()
    return GlobalRNGState(
        python=random.getstate(),
        numpy_legacy=(numpy_state[0], numpy_state[1].copy(), *numpy_state[2:]),
        torch_cpu=torch.default_generator.get_state().clone(),
    )


def restore_rng_state(state):
    """Restore a snapshot returned by :func:`capture_rng_state`. Does not touch CUDA."""
    if not isinstance(state, GlobalRNGState):
        raise TypeError("state must be a GlobalRNGState")
    numpy, torch = _load_dependencies()
    random.setstate(state.python)
    numpy_state = state.numpy_legacy
    numpy.random.set_state((numpy_state[0], numpy_state[1].copy(), *numpy_state[2:]))
    torch.default_generator.set_state(state.torch_cpu.clone())


def _runtime_section(config):
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    if not isinstance(config, Mapping):
        raise RuntimeConfigError("runtime config must be an object")
    if "runtime" in config:
        config = config["runtime"]
    if not isinstance(config, Mapping):
        raise RuntimeConfigError("runtime config must be an object")
    required = {"device", "dtype", "num_threads", "deterministic"}
    if set(config) != required:
        raise RuntimeConfigError("runtime config must contain device, dtype, num_threads, deterministic")
    if config["device"] != DEVICE_CPU:
        raise RuntimeConfigError("supported devices: cpu")
    if config["dtype"] != TRAIN_DTYPE_FP32:
        raise RuntimeConfigError("supported training dtypes: fp32")
    threads = config["num_threads"]
    if threads is not None and (type(threads) is not int or threads < 1):
        raise RuntimeConfigError("runtime.num_threads must be a positive integer or null")
    if type(config["deterministic"]) is not bool:
        raise RuntimeConfigError("runtime.deterministic must be a boolean")
    return {key: config[key] for key in required}


class Runtime:
    """Small M3 runtime. Settings apply only after ``apply_settings`` in a guard."""

    def __init__(self, config):
        self.config = _runtime_section(config)
        _, torch = _load_dependencies()
        self.device = torch.device(DEVICE_CPU)
        self.dtype = torch.float32
        self.numpy_generator = None
        self._frames = []

    @property
    def active(self):
        return bool(self._frames)

    @contextmanager
    def guard(self):
        """Capture caller RNG/settings and restore them on every exit, including nesting.

        Global RNGs are process-wide. Other threads drawing from them during this
        guard are unsupported; their draws may be overwritten when the guard exits.
        """
        numpy, torch = _load_dependencies()
        frame = {
            "rng": capture_rng_state(),
            "threads": torch.get_num_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "numpy_generator": self.numpy_generator,
            "numpy_generator_state": (copy.deepcopy(self.numpy_generator.bit_generator.state)
                                      if self.numpy_generator is not None else None),
        }
        self._frames.append(frame)
        try:
            yield self
        finally:
            self._frames.pop()
            try:
                try:
                    torch.set_num_threads(frame["threads"])
                finally:
                    torch.use_deterministic_algorithms(frame["deterministic"], warn_only=frame["warn_only"])
            finally:
                try:
                    if frame["numpy_generator"] is None:
                        self.numpy_generator = None
                    else:
                        self.numpy_generator = frame["numpy_generator"]
                        self.numpy_generator.bit_generator.state = copy.deepcopy(frame["numpy_generator_state"])
                finally:
                    restore_rng_state(frame["rng"])

    def apply_settings(self):
        """Apply configured CPU thread and deterministic-algorithm settings inside a guard."""
        if not self.active:
            raise RuntimeError("runtime settings must be applied inside runtime.guard()")
        _, torch = _load_dependencies()
        if self.config["num_threads"] is not None:
            torch.set_num_threads(self.config["num_threads"])
        if self.config["deterministic"] and self.config["num_threads"] is not None and self.config["num_threads"] > 1:
            warnings.warn("Tier 0 reproducibility is not claimed with more than one CPU thread", RuntimeWarning,
                          stacklevel=2)
        torch.use_deterministic_algorithms(self.config["deterministic"], warn_only=False)

    def seed_fresh(self, seed):
        """Seed run-global Python/CPU torch generators and create the private PCG64 stream.

        Call this after M1 model initialization, as required by the run startup order.
        The NumPy legacy global is intentionally not seeded.
        """
        if not self.active:
            raise RuntimeError("run RNG initialization must happen inside runtime.guard()")
        if type(seed) is not int or not 0 <= seed <= 2**53 - 1:
            raise RuntimeConfigError("seed must be a non-negative safe integer")
        numpy, torch = _load_dependencies()
        random.seed(seed)
        torch.default_generator.manual_seed(seed)
        self.numpy_generator = numpy.random.Generator(numpy.random.PCG64(numpy.random.SeedSequence([seed])))
        return self.numpy_generator

    def capture_run_rng_state(self):
        """Capture the three run generators for the later checkpoint milestone."""
        if not self.active or self.numpy_generator is None:
            raise RuntimeError("run RNG state is available after seed_fresh or restore_run_rng_state")
        _, torch = _load_dependencies()
        return {
            "python": random.getstate(),
            "numpy_pcg64": copy.deepcopy(self.numpy_generator.bit_generator.state),
            "torch_cpu": torch.default_generator.get_state().clone(),
        }

    def restore_run_rng_state(self, state):
        """Restore run generators from an in-memory state; checkpoint I/O is out of scope."""
        if not self.active:
            raise RuntimeError("run RNG restoration must happen inside runtime.guard()")
        if not isinstance(state, Mapping) or set(state) != {"python", "numpy_pcg64", "torch_cpu"}:
            raise RuntimeConfigError("run RNG state must contain python, numpy_pcg64, and torch_cpu")
        numpy, torch = _load_dependencies()
        if self.numpy_generator is None:
            self.numpy_generator = numpy.random.Generator(numpy.random.PCG64())
        # Restore private state first, then globals. The guard restores caller state if
        # any supplied state is invalid and raises during this operation.
        try:
            self.numpy_generator.bit_generator.state = copy.deepcopy(state["numpy_pcg64"])
            random.setstate(state["python"])
            if not isinstance(state["torch_cpu"], torch.Tensor):
                raise TypeError("torch_cpu RNG state must be a tensor")
            torch.default_generator.set_state(state["torch_cpu"].clone())
        except (TypeError, ValueError, RuntimeError) as exc:
            raise RuntimeConfigError(f"invalid run RNG state: {exc}") from exc

    def available_memory_bytes(self):
        """Return available host memory when psutil is installed, otherwise ``None``."""
        try:
            import psutil
        except ImportError:
            return None
        return int(psutil.virtual_memory().available)
