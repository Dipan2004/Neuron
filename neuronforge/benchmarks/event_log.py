"""ADR-0009 evidence: event-log scan and event-write cost. Implementation-level results, not a language-speed comparison.

    cargo build --release --manifest-path tests/probes/eventlog-rs/Cargo.toml
    python benchmarks/event_log.py          # needs orjson; torch is optional
"""
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "tests/probes/eventlog-rs/target/release" / ("eventlog-probe.exe" if os.name == "nt" else "eventlog-probe")
N = 1_000_000

SCAN = """
import sys
sys.path.insert(0, sys.argv[3])
mode = sys.argv[2]
if mode == "orjson":
    from orjson import loads
elif mode == "strict":
    from tests.reference.strictjson import loads
else:
    from json import loads
last = att = 0
with open(sys.argv[1], "rb", buffering=1 << 20) as f:
    for line in f:
        e = loads(line)
        if e["seq"] != last + 1 or e["attempt"] < att: sys.exit("corrupt")
        last, att = e["seq"], e["attempt"]
print(last)
"""


def event(i):
    return {"v": 1, "run_id": "run_001", "attempt": 1, "seq": i, "ts": "2026-12-18T10:00:00.123456Z", "type": "training.metrics",
            "payload": {"step": i * 10, "epoch": 0, "train_loss": 4.21734 - i * 1e-6, "lr": 0.0003, "grad_norm": 0.8214, "tokens_per_s": 1200.5}}


def run(cmd):
    """Median seconds over 5 runs, and peak RSS in MiB where the OS reports it."""
    times, rss = [], None
    for _ in range(5):
        t = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
        if hasattr(os, "wait4"):
            _, status, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            rss = usage.ru_maxrss / (1024 if sys.platform != "darwin" else 1024 * 1024)
        else:
            p.wait()
        times.append(time.perf_counter() - t)
        if p.returncode:
            raise SystemExit(f"failed: {cmd}")
    return statistics.median(times), rss


def train_step_ms():
    try:
        import torch
    except ImportError:
        return None
    sys.path.insert(0, str(ROOT))
    from tests.probes.test_torch_assumptions import GPT, spec
    c = spec("milestone_1m")["config"]
    m = GPT(c).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    times = []
    for _ in range(12):
        ids = torch.randint(0, c["vocab_size"], (8, c["sequence_length"] + 1))
        t = time.perf_counter()
        loss = torch.nn.functional.cross_entropy(m(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        times.append(time.perf_counter() - t)
    return 1000 * statistics.median(times[2:])


def main():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "events.jsonl"
        t = time.perf_counter()
        with path.open("wb") as f:
            for i in range(1, N + 1):
                f.write(json.dumps(event(i), separators=(",", ":")).encode() + b"\n")
        write_us = (time.perf_counter() - t) / N * 1e6
        print(f"log: {N:,} events, {path.stat().st_size / 2**20:.0f} MiB")
        python = lambda mode: [sys.executable, "-c", SCAN, str(path), mode, str(ROOT)]
        rust = lambda mode: [str(EXE), "scan", mode, str(path)]
        # Compare rows only within one workload. Each does the same checks on the same objects.
        for work, rows in {
            "full parse": [("python json", python("json")), ("python orjson", python("orjson")), ("rust Value", rust("value"))],
            "strict parse": [("python json + hooks", python("strict")), ("rust visitor", rust("strict"))],
            "envelope only": [("rust IgnoredAny", rust("envelope"))],
        }.items():
            for label, cmd in rows:
                s, rss = run(cmd)
                print(f"{work:14} {label:20} {s:6.2f} s  {N / s / 1e6:5.2f} M events/s  peak {rss or float('nan'):.0f} MiB")
    print(f"write from python: {write_us:.1f} us per event")
    if step := train_step_ms():
        print(f"train step, 1.08M params, batch 8x256, CPU: {step:.0f} ms -> one event per step is {write_us / step / 10:.4f}% of it")


if __name__ == "__main__":
    main()
