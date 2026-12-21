"""M3-2 deterministic window order, batching, guards, and sampler state."""
import copy
import json
import random
import numpy as np
import pytest
import torch

from neuronforge.data.store import Windows
from neuronforge.training import SamplerError, WindowSampler, iter_validation_batches


class MemoryDataset:
    """Small M2-shaped dataset; windows() records whether data access was attempted."""

    def __init__(self, count, sequence_length=4, *, allocate_tokens=True, fingerprint=None):
        self.sequence_length = sequence_length
        self.manifest = {"splits": {"train": {"tokens": count * sequence_length + 1}}}
        self.manifest["splits"]["validation"] = {"tokens": count * sequence_length + 1}
        self.tokens_array = np.arange(count * sequence_length + 1, dtype=np.uint16) if allocate_tokens else None
        self.windows_calls = 0
        self._fingerprint = fingerprint or ("sha256:" + "a" * 64)

    @property
    def fingerprint(self):
        return self._fingerprint

    def windows(self, split, sequence_length):
        self.windows_calls += 1
        assert split in {"train", "validation"}
        assert sequence_length == self.sequence_length
        return Windows(self.tokens_array, sequence_length)


def make(count=10, *, seed=1337, batch=2, accum=1, sequence_length=4):
    return WindowSampler(MemoryDataset(count, sequence_length), sequence_length, seed, batch, accum)


def pure_python_order(seed, epoch, count):
    mask = (1 << 64) - 1

    def mix(x):
        x = (x + 0x9E3779B97F4A7C15) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)

    base = mix(mix(seed) ^ epoch)
    return sorted(range(count), key=lambda i: mix(base ^ i))


@pytest.mark.parametrize("seed,epoch,count,expected", [
    (1337, 0, 10, [4, 3, 5, 0, 8, 6, 9, 2, 1, 7]),
    (1337, 1, 10, [3, 1, 6, 4, 9, 0, 2, 5, 7, 8]),
    (42, 3, 17, [12, 0, 14, 9, 1, 10, 16, 8, 11, 5, 7, 15, 13, 3, 4, 2, 6]),
])
def test_golden_orders(seed, epoch, count, expected):
    sampler = make(count, seed=seed)
    sampler.load_state_dict({"epoch": epoch, "cursor": 0, "seed": seed, "sequence_length": 4},
                            dataset_fingerprint=sampler._dataset_fingerprint)
    # Private order is exposed through emitted window inputs, without adding a debug API.
    batches = sampler.next_step()[0][0]
    got = (batches[:, 0] // 4).tolist()
    assert got == expected[:2]
    from neuronforge.training.sampler import _order_for
    assert _order_for(seed, epoch, count).tolist() == expected


@pytest.mark.parametrize("seed,epoch,count", [(0, 0, 257), (1337, 8, 64), (2**53, 19, 100)])
def test_numpy_hash_order_matches_pure_python(seed, epoch, count):
    from neuronforge.training.sampler import _order_for

    assert _order_for(seed, epoch, count).tolist() == pure_python_order(seed, epoch, count)


def test_order_is_a_permutation_and_changes_with_seed_and_epoch():
    from neuronforge.training.sampler import _order_for

    base = _order_for(7, 0, 512)
    assert sorted(base.tolist()) == list(range(512))
    assert not np.array_equal(base, _order_for(8, 0, 512))
    assert not np.array_equal(base, _order_for(7, 1, 512))


def test_first_position_spread_over_epochs_is_roughly_uniform():
    from neuronforge.training.sampler import _order_for

    counts = np.bincount([int(_order_for(1337, epoch, 32)[0]) for epoch in range(1024)], minlength=32)
    assert counts.min() > 15
    assert counts.max() < 50


def test_micro_batches_are_aligned_and_gradient_accumulation_compatible():
    sampler = make(count=13, batch=2, accum=3)
    micro_batches = sampler.next_step()
    assert len(micro_batches) == 3
    assert sampler.cursor == 6
    all_indices = []
    for x, y in micro_batches:
        assert x.shape == y.shape == (2, 4)
        assert x.dtype == y.dtype == torch.int64
        np.testing.assert_array_equal(y[:, :-1], x[:, 1:])
        all_indices.extend((x[:, 0] // 4).tolist())
    assert len(set(all_indices)) == 6


def test_validation_uses_storage_order_is_repeatable_and_allows_short_final_batch():
    dataset = MemoryDataset(5)
    train_sampler = WindowSampler(dataset, 4, 12, 2, 2)
    training_state = train_sampler.state_dict()
    first = list(iter_validation_batches(dataset, 4, 2, batches=None))
    second = list(iter_validation_batches(dataset, 4, 2, batches=None))
    assert [x.shape[0] for x, _ in first] == [2, 2, 1]
    for (x1, y1), (x2, y2) in zip(first, second):
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(y1, y2)
    assert torch.cat([x[:, 0] for x, _ in first]).tolist() == [0, 4, 8, 12, 16]
    limited = list(iter_validation_batches(dataset, 4, 2, batches=2))
    assert [x.shape[0] for x, _ in limited] == [2, 2]
    assert train_sampler.state_dict() == training_state


def test_incomplete_epoch_tail_is_dropped_before_next_step():
    sampler = make(count=5, batch=2)
    sampler.next_step()
    assert (sampler.epoch, sampler.cursor) == (0, 2)
    sampler.next_step()
    assert (sampler.epoch, sampler.cursor) == (0, 4)
    sampler.next_step()
    assert (sampler.epoch, sampler.cursor) == (1, 2)


def test_exact_epoch_end_rolls_over_on_next_request():
    sampler = make(count=4, batch=2)
    sampler.next_step()
    sampler.next_step()
    assert sampler.cursor == 4
    sampler.next_step()
    assert (sampler.epoch, sampler.cursor) == (1, 2)


@pytest.mark.parametrize("steps", [0, 1, 2, 4])
def test_state_is_json_serializable_and_restores_next_batches(steps):
    uninterrupted = make(count=7, batch=2, accum=2)
    for _ in range(steps):
        uninterrupted.next_step()
    state = uninterrupted.state_dict()
    serialized = json.loads(json.dumps(state))
    expected = uninterrupted.next_step()

    restored = make(count=7, batch=2, accum=2)
    assert restored.load_state_dict(serialized, dataset_fingerprint=restored._dataset_fingerprint) is restored
    actual = restored.next_step()
    assert restored.state_dict() == uninterrupted.state_dict()
    for (want_x, want_y), (got_x, got_y) in zip(expected, actual):
        np.testing.assert_array_equal(got_x, want_x)
        np.testing.assert_array_equal(got_y, want_y)


@pytest.mark.parametrize("state", [
    {},
    {"epoch": True, "cursor": 0, "seed": 1, "sequence_length": 4},
    {"epoch": -1, "cursor": 0, "seed": 1, "sequence_length": 4},
    {"epoch": 0, "cursor": 1, "seed": 1, "sequence_length": 4},
    {"epoch": 0, "cursor": 12, "seed": 1, "sequence_length": 4},
    {"epoch": 0, "cursor": 0, "seed": 2, "sequence_length": 4},
    {"epoch": 0, "cursor": 0, "seed": 1, "sequence_length": 8},
    {"epoch": 0, "cursor": 0, "seed": 1, "sequence_length": 4, "extra": 1},
])
def test_invalid_or_incompatible_states_are_rejected(state):
    with pytest.raises(SamplerError) as exc:
        sampler = make(count=10, seed=1, batch=2)
        sampler.load_state_dict(state, dataset_fingerprint=sampler._dataset_fingerprint)
    assert exc.value.code == "E_INVALID_SAMPLER_STATE"


@pytest.mark.parametrize("args", [
    (0, 1, 1, 1), (4, -1, 1, 1), (4, 1, 0, 1), (4, 1, 1, 0),
    (True, 1, 1, 1), (4, True, 1, 1), (4, 1, True, 1),
])
def test_invalid_constructor_dimensions_are_rejected(args):
    with pytest.raises(SamplerError):
        WindowSampler(MemoryDataset(10), *args)


def test_small_dataset_fails_before_opening_windows():
    dataset = MemoryDataset(3)
    with pytest.raises(SamplerError) as exc:
        WindowSampler(dataset, 4, 0, 2, 2)
    assert exc.value.code == "E_DATASET_TOO_SMALL"
    assert dataset.windows_calls == 0


def test_actual_m2_dataset_memmap_interface(tmp_path):
    from neuronforge.data.store import Dataset

    token_path = tmp_path / "train.u16"
    np.arange(21, dtype="<u2").tofile(token_path)
    manifest = {"fingerprint": "sha256:" + "a" * 64, "splits": {
        "train": {"tokens": 21, "file": "train.u16", "dtype": "uint16"},
        "validation": {"tokens": 21, "file": "train.u16", "dtype": "uint16"},
    }}
    dataset = Dataset(tmp_path, manifest)
    sampler = WindowSampler(dataset, 4, 3, 2, 2)
    pairs = sampler.next_step()
    assert len(pairs) == 2
    for x, y in pairs:
        assert x.shape == y.shape == (2, 4)
        np.testing.assert_array_equal(y[:, :-1], x[:, 1:])
    assert [batch[0].shape[0] for batch in iter_validation_batches(dataset, 4, 3)] == [3, 2]


def test_restore_rejects_checkpoint_bound_to_a_different_dataset():
    source = make(count=10)
    source.next_step()
    saved = source.state_dict()
    different = WindowSampler(MemoryDataset(10, fingerprint="sha256:" + "b" * 64), 4, 1337, 2, 1)
    with pytest.raises(SamplerError) as exc:
        different.load_state_dict(saved, dataset_fingerprint=source._dataset_fingerprint)
    assert exc.value.code == "E_DATASET_MISMATCH"


def test_failed_gather_does_not_advance_epoch_or_cursor():
    sampler = make(count=5, batch=2)
    sampler.next_step()
    sampler.next_step()
    before = sampler.state_dict()

    class BrokenWindows:
        def __getitem__(self, index):
            raise OSError("simulated memmap read failure")

    sampler._windows = BrokenWindows()
    with pytest.raises(SamplerError, match="E_DATASET_READ"):
        sampler.next_step()  # rollover would be needed, but must not commit on failure
    assert sampler.state_dict() == before


def test_oversize_guard_runs_before_permutation_or_dataset_window_access(monkeypatch):
    import neuronforge.training.sampler as sampler_module

    dataset = MemoryDataset((1 << 26) + 1, allocate_tokens=False)
    monkeypatch.setattr(sampler_module, "MAX_WINDOWS", 1 << 26)
    monkeypatch.setattr(np, "arange", lambda *a, **k: pytest.fail("allocation attempted before size guard"))
    monkeypatch.setattr(np, "argsort", lambda *a, **k: pytest.fail("sort attempted before size guard"))
    with pytest.raises(SamplerError) as exc:
        WindowSampler(dataset, 4, 0, 1, 1)
    assert exc.value.code == "E_DATASET_TOO_LARGE"
    assert dataset.windows_calls == 0


def test_exact_window_limit_is_accepted_before_lazy_permutation(monkeypatch):
    import neuronforge.training.sampler as sampler_module

    class MetadataDataset:
        manifest = {"splits": {"train": {"tokens": 33}}}  # eight windows at T=4
        fingerprint = "sha256:" + "a" * 64

        def windows(self, split, sequence_length):
            assert split == "train" and sequence_length == 4
            return type("WindowsMetadata", (), {"__len__": lambda self: 8})()

    monkeypatch.setattr(sampler_module, "MAX_WINDOWS", 8)
    sampler = WindowSampler(MetadataDataset(), 4, 0, 1, 1)
    assert sampler.window_count == 8
    assert sampler.state_dict() == {"epoch": 0, "cursor": 0, "seed": 0, "sequence_length": 4}


def test_sampler_does_not_mutate_python_numpy_or_torch_global_rng():
    sampler = make(count=10, seed=73, batch=2)
    original_python = random.getstate()
    original_numpy = copy.deepcopy(np.random.get_state())
    original_torch = torch.random.get_rng_state().clone()
    try:
        random.seed(981)
        np.random.seed(287)
        torch.manual_seed(9182)
        py_before = random.getstate()
        np_before = copy.deepcopy(np.random.get_state())
        torch_before = torch.random.get_rng_state().clone()

        sampler.next_step()

        assert random.getstate() == py_before
        np_after = np.random.get_state()
        assert np_after[0] == np_before[0]
        np.testing.assert_array_equal(np_after[1], np_before[1])
        assert np_after[2:] == np_before[2:]
        assert torch.equal(torch.random.get_rng_state(), torch_before)
    finally:
        random.setstate(original_python)
        np.random.set_state(original_numpy)
        torch.random.set_rng_state(original_torch)


def test_failed_gather_does_not_mutate_global_rng_states():
    sampler = make(count=8)

    class BrokenWindows:
        def __getitem__(self, index):
            raise OSError("simulated read failure")

    sampler._windows = BrokenWindows()
    py_before = random.getstate()
    np_before = copy.deepcopy(np.random.get_state())
    torch_before = torch.random.get_rng_state().clone()
    with pytest.raises(SamplerError, match="E_DATASET_READ"):
        sampler.next_step()
    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert np_after[0] == np_before[0]
    np.testing.assert_array_equal(np_after[1], np_before[1])
    assert np_after[2:] == np_before[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_before)

