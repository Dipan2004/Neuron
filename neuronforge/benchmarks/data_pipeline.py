"""ADR-0009/0011 evidence: tokenize-and-pack throughput of data.prepare on real local text.

Corpus: the running interpreter's standard-library .py files (real text, already on disk, no download),
concatenated in sorted path order up to --mb megabytes and read as paragraph documents.

    python benchmarks/data_pipeline.py                                   # byte tokenizer
    python benchmarks/data_pipeline.py --tokenizer path/to/tokenizer.json --eos "<|endoftext|>"
"""
import argparse
import platform
import shutil
import statistics
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

from neuronforge.data import open_dataset, prepare


def corpus(path, limit):
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    written = 0
    with open(path, "wb") as out:
        for f in sorted(stdlib.rglob("*.py")):
            if "site-packages" in f.parts:
                continue
            try:
                data = f.read_bytes()
                data.decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            out.write(data + b"\n\n")
            written += len(data) + 2
            if written >= limit:
                break
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=32)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tokenizer")
    ap.add_argument("--eos", default="<|endoftext|>")
    args = ap.parse_args()
    work = Path(tempfile.mkdtemp(prefix="nf-bench-"))
    try:
        src = work / "corpus.txt"
        size = corpus(src, int(args.mb * 1_000_000))
        tok = {"type": "byte"}
        if args.tokenizer:
            shutil.copy(args.tokenizer, work / "tokenizer.json")
            tok = {"type": "huggingface", "path": "tokenizer.json", "eos_token": args.eos}
        cfg = {"v": 1, "sources": [{"format": "text", "path": "corpus.txt", "document": "paragraph"}],
               "normalize": {"unicode": "nfc", "newlines": "lf", "strip": True}, "blank_documents": "skip",
               "malformed_records": "error", "tokenizer": tok, "split": {"validation_fraction": 0.01, "seed": 1337}}
        times, manifest = [], None
        for r in range(args.runs):
            out = work / f"ds{r}"
            t = time.perf_counter()
            manifest = prepare(cfg, out, root=work)
            times.append(time.perf_counter() - t)
        tokens = sum(s["tokens"] for s in manifest["splits"].values())
        docs = sum(s["documents"] for s in manifest["splits"].values())
        opened = {}
        for mode in ("metadata", "full"):
            t = time.perf_counter()
            open_dataset(work / "ds0", verify=mode)
            opened[mode] = time.perf_counter() - t
        med = statistics.median(times)
        name = manifest["tokenizer"]["type"] + (f" (vocab {manifest['tokenizer']['vocab_size']}, tokenizers {manifest['tokenizer']['library']['version']})" if args.tokenizer else "")
        print(f"python {platform.python_version()} on {platform.system()} {platform.machine()}, {platform.processor()}")
        print(f"corpus: {size / 1e6:.1f} MB stdlib source, {docs} documents; tokenizer: {name}; {args.runs} runs")
        print(f"prepare median {med:.2f} s (min {min(times):.2f}, max {max(times):.2f}): {size / 1e6 / med:.1f} MB/s, "
              f"{tokens / med / 1e6:.2f} M tokens/s, {tokens / size:.3f} tokens/byte, dtype {manifest['splits']['train']['dtype']}")
        print(f"open_dataset: metadata {opened['metadata'] * 1000:.1f} ms, full {opened['full'] * 1000:.1f} ms")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
