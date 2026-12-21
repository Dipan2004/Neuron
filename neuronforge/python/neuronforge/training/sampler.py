"""Deterministic M2 training-window ordering and micro-batch construction."""
from __future__ import annotations

from collections.abc import Mapping

from neuronforge.data.store import window_counts


MAX_WINDOWS = 1 << 26
_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_MIX1 = 0xBF58476D1CE4E5B9
_MIX2 = 0x94D049BB133111EB
_STATE_KEYS = {"epoch", "cursor", "seed", "sequence_length"}


class SamplerError(ValueError):
    """Invalid sampler input or state; ``code`` is a stable M3 error code."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(f"{code}: {message}")


def _mix_scalar(value):
    value = (value + _GOLDEN) & _MASK64
    value = ((value ^ (value >> 30)) * _MIX1) & _MASK64
    value = ((value ^ (value >> 27)) * _MIX2) & _MASK64
    return value ^ (value >> 31)


def _order_for(seed, epoch, count):
    """Return the spec's stable splitmix64-key permutation as int64 window indices."""
    import numpy as np

    base = _mix_scalar(_mix_scalar(seed) ^ epoch)
    indices = np.arange(count, dtype=np.uint64)
    with np.errstate(over="ignore"):
        keys = indices ^ np.uint64(base)
        keys = (keys + np.uint64(_GOLDEN))
        keys = (keys ^ (keys >> np.uint64(30))) * np.uint64(_MIX1)
        keys = (keys ^ (keys >> np.uint64(27))) * np.uint64(_MIX2)
        keys = keys ^ (keys >> np.uint64(31))
    return np.argsort(keys, kind="stable")


def _gather(windows, indices):
    import numpy as np
    import torch

    try:
        joined = np.stack([windows[int(index)] for index in indices]).astype(np.int64, copy=False)
    except Exception as exc:
        raise SamplerError("E_DATASET_READ", f"cannot gather M2 windows: {exc}") from exc
    return torch.from_numpy(joined[:, :-1]), torch.from_numpy(joined[:, 1:])


def iter_validation_batches(dataset, sequence_length, micro_batch_size, batches=None):
    """Yield fixed storage-order validation batches, including a shorter final batch.

    ``batches`` is the number of micro-batches to evaluate, or ``None`` for all
    validation windows. Only one bounded batch is copied at a time.
    """
    for name, value in (("sequence_length", sequence_length), ("micro_batch_size", micro_batch_size)):
        if type(value) is not int or value < 1:
            raise SamplerError("E_INVALID_SAMPLER", f"{name} must be a positive integer")
    if batches is not None and (type(batches) is not int or batches < 1):
        raise SamplerError("E_INVALID_SAMPLER", "batches must be a positive integer or None")
    manifest = getattr(dataset, "manifest", None)
    if not isinstance(manifest, Mapping) or not isinstance(manifest.get("splits"), Mapping):
        raise SamplerError("E_INVALID_DATASET", "dataset must be an M2 Dataset with a split manifest")
    split = manifest["splits"].get("validation")
    if not isinstance(split, Mapping) or type(split.get("tokens")) is not int or split["tokens"] < 0:
        raise SamplerError("E_INVALID_DATASET", "dataset manifest is missing a valid validation token count")
    count, _ = window_counts(split["tokens"], sequence_length)
    if count < 1:
        raise SamplerError("E_DATASET_TOO_SMALL", "validation split must contain at least one window")
    selected = count if batches is None else min(count, batches * micro_batch_size)
    windows = dataset.windows("validation", sequence_length)
    if len(windows) != count:
        raise SamplerError("E_INVALID_DATASET", "M2 validation window count disagrees with the manifest")
    for start in range(0, selected, micro_batch_size):
        yield _gather(windows, range(start, min(start + micro_batch_size, selected)))


class WindowSampler:
    """Step-batched deterministic sampler over an M2 ``Dataset``.

    ``next_step()`` returns ``grad_accum_steps`` ``(x, y)`` CPU torch.int64 pairs,
    each shaped ``(micro_batch_size, sequence_length)``. Cursor state advances only
    after a complete optimizer-step worth of windows has been gathered.
    """

    def __init__(self, dataset, sequence_length, seed, micro_batch_size, grad_accum_steps=1):
        for name, value in (("sequence_length", sequence_length), ("seed", seed),
                            ("micro_batch_size", micro_batch_size), ("grad_accum_steps", grad_accum_steps)):
            if type(value) is not int or value < (0 if name == "seed" else 1) or (name == "seed" and value > 9007199254740991):
                raise SamplerError("E_INVALID_SAMPLER", f"{name} must be a {'non-negative' if name == 'seed' else 'positive'} integer")
        manifest = getattr(dataset, "manifest", None)
        if not isinstance(manifest, Mapping) or not isinstance(manifest.get("splits"), Mapping):
            raise SamplerError("E_INVALID_DATASET", "dataset must be an M2 Dataset with a split manifest")
        dataset_fingerprint = getattr(dataset, "fingerprint", None)
        if not isinstance(dataset_fingerprint, str) or not dataset_fingerprint:
            raise SamplerError("E_INVALID_DATASET", "dataset must expose its M2 fingerprint")
        split = manifest["splits"].get("train")
        if not isinstance(split, Mapping) or type(split.get("tokens")) is not int or split["tokens"] < 0:
            raise SamplerError("E_INVALID_DATASET", "dataset manifest is missing a valid train token count")

        count, _ = window_counts(split["tokens"], sequence_length)
        if count > MAX_WINDOWS:
            raise SamplerError("E_DATASET_TOO_LARGE", f"training split has {count} windows; limit is {MAX_WINDOWS}")
        step_windows = micro_batch_size * grad_accum_steps
        if count < step_windows:
            raise SamplerError("E_DATASET_TOO_SMALL", "training split cannot fit one complete optimizer step")
        if not callable(getattr(dataset, "windows", None)):
            raise SamplerError("E_INVALID_DATASET", "dataset must provide the M2 windows(split, sequence_length) interface")

        # Mapping token storage is deferred until after size and one-step guards.
        try:
            windows = dataset.windows("train", sequence_length)
        except Exception as exc:
            raise SamplerError("E_INVALID_DATASET", f"cannot open M2 training windows: {exc}") from exc
        if len(windows) != count:
            raise SamplerError("E_INVALID_DATASET", "M2 window count disagrees with the manifest")

        self._windows = windows
        self._dataset_fingerprint = dataset_fingerprint
        self._count = count
        self._seed = seed
        self._sequence_length = sequence_length
        self._micro_batch_size = micro_batch_size
        self._grad_accum_steps = grad_accum_steps
        self._step_windows = step_windows
        self._epoch = 0
        self._cursor = 0
        self._order_epoch = None
        self._order = None

    @property
    def window_count(self):
        return self._count

    @property
    def epoch(self):
        return self._epoch

    @property
    def cursor(self):
        return self._cursor

    def next_step(self):
        """Gather one complete optimizer step, dropping an incomplete epoch tail."""
        epoch, cursor = self._epoch, self._cursor
        if self._count - cursor < self._step_windows:
            epoch, cursor = epoch + 1, 0
        if self._order_epoch == epoch:
            order = self._order
        else:
            # Keep epoch/cursor unchanged until every micro-batch has been gathered.
            order = _order_for(self._seed, epoch, self._count)
        batches = []
        for micro_index in range(self._grad_accum_steps):
            start = cursor + micro_index * self._micro_batch_size
            indices = order[start:start + self._micro_batch_size]
            batches.append(_gather(self._windows, indices))
        self._epoch = epoch
        self._cursor = cursor + self._step_windows
        self._order_epoch, self._order = epoch, order
        return tuple(batches)

    def state_dict(self):
        """Return the checkpoint-compatible dataloader state at an optimizer boundary."""
        return {"epoch": self._epoch, "cursor": self._cursor, "seed": self._seed,
                "sequence_length": self._sequence_length}

    def load_state_dict(self, state, *, dataset_fingerprint):
        """Restore state bound by the checkpoint manifest to this M2 dataset.

        The persisted dataloader state stays at the spec-defined four fields; the
        checkpoint's dataset fingerprint must accompany it during verified restore.
        """
        if not isinstance(state, Mapping) or set(state) != _STATE_KEYS:
            raise SamplerError("E_INVALID_SAMPLER_STATE", "state must contain exactly epoch, cursor, seed, sequence_length")
        for name in ("epoch", "cursor", "seed", "sequence_length"):
            if type(state[name]) is not int or state[name] < 0:
                raise SamplerError("E_INVALID_SAMPLER_STATE", f"{name} must be a non-negative integer")
        if state["seed"] != self._seed or state["sequence_length"] != self._sequence_length:
            raise SamplerError("E_INVALID_SAMPLER_STATE", "seed and sequence_length must match this sampler")
        if dataset_fingerprint != self._dataset_fingerprint:
            raise SamplerError("E_DATASET_MISMATCH", "checkpoint dataset fingerprint does not match the sampler dataset")
        if state["cursor"] > self._count or state["cursor"] % self._step_windows:
            raise SamplerError("E_INVALID_SAMPLER_STATE", "cursor must be an optimizer-step boundary within the epoch")
        self._epoch = state["epoch"]
        self._cursor = state["cursor"]
        self._order_epoch = None
        self._order = None
        return self

