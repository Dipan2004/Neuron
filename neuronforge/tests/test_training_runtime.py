"""M3-5 CPU runtime settings, RNG isolation, and deterministic run streams."""
import random
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from neuronforge.training import Runtime, RuntimeConfigError, TrainConfig
from neuronforge.training.runtime import capture_rng_state, restore_rng_state

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "tests/fixtures/modelspec/tiny_tied_rmsnorm.json").read_text("utf-8"))


def config(*, threads=1, deterministic=True, device="cpu", dtype="fp32"):
    return {"device": device, "dtype": dtype, "num_threads": threads, "deterministic": deterministic}


def assert_rng_equal(left, right):
    assert left.python == right.python
    assert left.numpy_legacy[0] == right.numpy_legacy[0]
    np.testing.assert_array_equal(left.numpy_legacy[1], right.numpy_legacy[1])
    assert left.numpy_legacy[2:] == right.numpy_legacy[2:]
    assert torch.equal(left.torch_cpu, right.torch_cpu)


def run_draws(runtime, seed):
    with runtime.guard():
        runtime.apply_settings()
        generator = runtime.seed_fresh(seed)
        return (random.random(), np.random.random(), generator.random(4).tolist(),
                torch.rand(4).tolist())


def test_runtime_is_cpu_fp32_and_validates_runtime_or_trainconfig_input():
    runtime = Runtime(config(threads=None))
    assert runtime.device.type == "cpu"
    assert runtime.dtype is torch.float32
    cfg = TrainConfig(
        dataset={"path": "datasets/tiny", "fingerprint": "sha256:" + "a" * 64}, seed=5,
        batch={"micro_batch_size": 1, "grad_accum_steps": 1}, length={"max_steps": 2},
        eval={"every_steps": 0, "batches": None}, runtime=config(threads=None),
    )
    assert Runtime(cfg).config == config(threads=None)


def test_h2_device_and_training_dtype_literals_are_centralized_in_runtime():
    roots = [ROOT / "python/neuronforge/training", ROOT / "python/neuronforge/runs"]
    literal = re.compile(r"(?<![A-Za-z0-9_])(['\"])(?:cpu|fp32)\1")
    offenders = []
    for root in roots:
        for path in root.rglob("*.py"):
            if path.name == "runtime.py":
                continue
            for number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
                if literal.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}:{number}")
    assert offenders == []


@pytest.mark.parametrize("runtime_config, message", [
    (config(device="cuda"), "supported devices: cpu"),
    (config(device="mps"), "supported devices: cpu"),
    (config(dtype="fp16"), "supported training dtypes: fp32"),
    (config(threads=0), "positive integer or null"),
    (config(threads=True), "positive integer or null"),
    ({**config(), "extra": 1}, "must contain"),
])
def test_runtime_rejects_unsupported_or_malformed_configuration(runtime_config, message):
    with pytest.raises(RuntimeConfigError, match=message) as exc:
        Runtime(runtime_config)
    assert exc.value.error_code == "E_CONFIG_INVALID"
    assert exc.value.exit_code == 2


def test_global_rng_snapshot_restores_exact_caller_states():
    random.seed(13)
    np.random.seed(17)
    torch.default_generator.manual_seed(19)
    before = capture_rng_state()
    _ = (random.random(), np.random.random(), torch.rand(2))
    restore_rng_state(before)
    assert_rng_equal(capture_rng_state(), before)


def test_guard_restores_all_global_rngs_after_normal_and_exceptional_exit():
    runtime = Runtime(config())
    for exceptional in (False, True):
        random.seed(91)
        np.random.seed(92)
        torch.default_generator.manual_seed(93)
        before = capture_rng_state()
        if exceptional:
            with pytest.raises(RuntimeError, match="setup failed"):
                with runtime.guard():
                    runtime.apply_settings()
                    runtime.seed_fresh(1001)
                    _ = (random.random(), np.random.random(), torch.rand(2))
                    raise RuntimeError("setup failed")
        else:
            with runtime.guard():
                runtime.apply_settings()
                runtime.seed_fresh(1001)
                _ = (random.random(), np.random.random(), torch.rand(2))
        assert_rng_equal(capture_rng_state(), before)


def test_fresh_run_rng_is_repeatable_and_private_numpy_generator_uses_seedsequence():
    runtime = Runtime(config())
    assert run_draws(runtime, 1234) == run_draws(runtime, 1234)
    assert run_draws(runtime, 1234) != run_draws(runtime, 1235)


def test_fresh_seed_does_not_seed_numpy_legacy_global_generator():
    np.random.seed(41)
    expected = np.random.get_state()
    runtime = Runtime(config())
    with runtime.guard():
        runtime.seed_fresh(8)
        actual = np.random.get_state()
        assert actual[0] == expected[0]
        np.testing.assert_array_equal(actual[1], expected[1])
        assert actual[2:] == expected[2:]


def test_run_rng_capture_restore_replays_python_torch_and_private_pcg64():
    runtime = Runtime(config())
    with runtime.guard():
        runtime.seed_fresh(700)
        state = runtime.capture_run_rng_state()
        first = (random.random(), runtime.numpy_generator.random(3).tolist(), torch.rand(3).tolist())
        runtime.restore_run_rng_state(state)
        replay = (random.random(), runtime.numpy_generator.random(3).tolist(), torch.rand(3).tolist())
        assert replay == first


def test_nested_and_repeated_guards_restore_outer_run_state_and_private_generator():
    runtime = Runtime(config(threads=1, deterministic=True))
    caller = capture_rng_state()
    with runtime.guard():
        runtime.seed_fresh(1)
        outer_state = runtime.capture_run_rng_state()
        outer_global = capture_rng_state()
        with runtime.guard():
            runtime.apply_settings()
            runtime.seed_fresh(2)
            _ = (random.random(), np.random.random(), runtime.numpy_generator.random(), torch.rand(1))
        assert_rng_equal(capture_rng_state(), outer_global)
        restored_outer = runtime.capture_run_rng_state()
        assert restored_outer["python"] == outer_state["python"]
        assert restored_outer["numpy_pcg64"] == outer_state["numpy_pcg64"]
        assert torch.equal(restored_outer["torch_cpu"], outer_state["torch_cpu"])
        runtime.apply_settings()
    assert_rng_equal(capture_rng_state(), caller)
    with runtime.guard():
        runtime.seed_fresh(1)
        repeated_state = runtime.capture_run_rng_state()
    assert repeated_state["python"] == outer_state["python"]
    assert torch.equal(repeated_state["torch_cpu"], outer_state["torch_cpu"])


def test_runtime_settings_restore_after_normal_and_exceptional_exit():
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    runtime = Runtime(config(threads=1, deterministic=not old_deterministic))
    try:
        with pytest.raises(RuntimeError, match="after apply"):
            with runtime.guard():
                runtime.apply_settings()
                assert torch.get_num_threads() == 1
                assert torch.are_deterministic_algorithms_enabled() is (not old_deterministic)
                raise RuntimeError("after apply")
        assert torch.get_num_threads() == old_threads
        assert torch.are_deterministic_algorithms_enabled() is old_deterministic
        assert torch.is_deterministic_algorithms_warn_only_enabled() is old_warn_only
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)


def test_multiple_threads_with_determinism_warns_that_tier_zero_is_not_claimed():
    runtime = Runtime(config(threads=2, deterministic=True))
    with runtime.guard():
        with pytest.warns(RuntimeWarning, match="Tier 0 reproducibility is not claimed"):
            runtime.apply_settings()


def test_failed_runtime_setup_still_restores_settings(monkeypatch):
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    runtime = Runtime(config(threads=1, deterministic=True))
    original = torch.use_deterministic_algorithms
    calls = 0

    def fail_once(enabled, warn_only=False):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("injected setup failure")
        return original(enabled, warn_only=warn_only)

    monkeypatch.setattr(torch, "use_deterministic_algorithms", fail_once)
    with pytest.raises(RuntimeError, match="injected setup failure"):
        with runtime.guard():
            runtime.apply_settings()
    assert torch.get_num_threads() == old_threads
    assert torch.are_deterministic_algorithms_enabled() is old_deterministic


def test_guard_entry_failure_does_not_change_rng_or_runtime_settings(monkeypatch):
    import neuronforge.training.runtime as module

    runtime = Runtime(config(threads=1, deterministic=True))
    caller = capture_rng_state()
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()

    def fail_capture():
        raise RuntimeError("injected guard-entry failure")

    monkeypatch.setattr(module, "capture_rng_state", fail_capture)
    with pytest.raises(RuntimeError, match="guard-entry failure"):
        with runtime.guard():
            pass
    assert_rng_equal(capture_rng_state(), caller)
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() is deterministic


def test_guard_exit_restoration_runs_even_when_exit_hook_raises(monkeypatch):
    import neuronforge.training.runtime as module

    runtime = Runtime(config(threads=1, deterministic=True))
    caller = capture_rng_state()
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    real_restore = module.restore_rng_state

    def restore_then_raise(state):
        real_restore(state)
        raise RuntimeError("injected guard-exit failure")

    monkeypatch.setattr(module, "restore_rng_state", restore_then_raise)
    with pytest.raises(RuntimeError, match="guard-exit failure"):
        with runtime.guard():
            runtime.apply_settings()
            runtime.seed_fresh(55)
            random.random()
            np.random.random()
            torch.rand(1)
    assert_rng_equal(capture_rng_state(), caller)
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() is deterministic


def test_runtime_cuda_remains_uninitialized_before_and_after_all_operations():
    assert not torch.cuda.is_initialized()
    runtime = Runtime(config())
    state = capture_rng_state()
    restore_rng_state(state)
    with runtime.guard():
        runtime.apply_settings()
        runtime.seed_fresh(600)
        run_state = runtime.capture_run_rng_state()
        runtime.restore_run_rng_state(run_state)
        _ = (random.random(), np.random.random(), runtime.numpy_generator.random(), torch.rand(1))
    assert not torch.cuda.is_initialized()


def test_memory_query_returns_none_when_psutil_is_unavailable(monkeypatch):
    import builtins

    runtime = Runtime(config())
    original_import = builtins.__import__

    def block_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError("psutil blocked by test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_psutil)
    assert runtime.available_memory_bytes() is None


def test_m1_model_initialization_remains_isolated_and_cuda_is_not_initialized():
    from neuronforge.model import build

    random.seed(201)
    np.random.seed(202)
    torch.default_generator.manual_seed(203)
    caller = capture_rng_state()
    runtime = Runtime(config())
    with runtime.guard():
        model = build(SPEC)
        assert all(parameter.dtype is torch.float32 for parameter in model.parameters())
        runtime.seed_fresh(44)  # startup order seeds only after model initialization
    assert_rng_equal(capture_rng_state(), caller)
    assert not torch.cuda.is_initialized()
