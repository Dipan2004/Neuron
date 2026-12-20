# Status: M2 dataset engine complete, Kaggle mounts implemented but not verified on Kaggle, M1 complete; macOS not run
Updated 19 December 2026. **GitHub Actions has never run on this repository.** The owner waived the M0 CI gate for M1 development only. macOS is not required at this stage and was not run.

| Platform | Environment | Result |
|---|---|---|
| Windows 11 | Python 3.14.4, PyTorch 2.13.0+cpu, NumPy 2.5.1, tokenizers 0.22.2 (not an ADR-0008 matrix cell) | **558 passed, 6 skipped** (3 need symlink rights, 3 need Linux or POSIX) |
| Linux: Ubuntu 22.04 on WSL2, kernel 6.18, x86-64 | Python 3.13.15, PyTorch 2.14.1+cpu, NumPy 2.4.6, tokenizers 0.23.3 (the ADR-0008 "cloud" cell) | **564 passed, 0 skipped** |

On Linux: fixture regeneration leaves no diff and no untracked files. A wheel built with `uv build` and installed alone (no NumPy, Tokenizers or torch) loads its packaged schemas, runs `validate_spec`, `prepare` and `open_dataset(verify="full")`. Byte-tokenizer datasets have identical fingerprints and token-file hashes on Windows and Linux. A Hugging Face dataset (Whisper tiny.en GPT-2 BPE on LICENSE) has identical token files and, since the tokenizers version left the fingerprint, an identical fingerprint under tokenizers 0.22.2 (Windows) and 0.23.3 (Linux): `sha256:66e494a5…`. The same wheel also discovers, previews and prepares a CSV from a fake Kaggle mount.

## Test results by suite (Windows; Linux equal except as noted)
| Suite | Command | Result |
|---|---|---|
| M0 contracts and crash recovery (now including the 2 dataset schemas and 34 fixture documents) | `pytest tests/test_contracts.py tests/test_crash_recovery.py` | 260 passed, 1 skipped (Linux: 261 passed) |
| M1 spec and compiler | `pytest tests/test_spec.py` | 123 passed |
| M1 PyTorch model | `pytest tests/test_model.py` | 41 passed |
| Torch and process probes | `pytest tests/probes` | 6 passed |
| M2 sources | `pytest tests/test_data_sources.py` | 21 passed |
| M2 tokenizers | `pytest tests/test_tokenizers.py` | 13 passed |
| M2 pipeline, storage, packing, splitting, fingerprints, streaming | `pytest tests/test_data_pipeline.py` | 43 passed |
| Kaggle mounts | `pytest tests/test_kaggle.py` | 51 passed, 5 skipped (Linux: 56 passed) |
| **Combined** | `pytest` | **558 passed, 6 skipped** (Linux: 564 passed) |
| Generated files | `tools/build_fixtures.py`, `build_control_vectors.py`, `bundle_openapi.py` | Byte-identical on rerun |

## M2: dataset engine (ADR-0011). Implemented and tested on Windows and Linux.
| Item | Evidence |
|---|---|
| `dataset-config.v1` and `dataset-manifest.v1` (additive; no paths or producer version in the manifest) | 2 schemas, 4 valid and 30 invalid documents in `tests/fixtures/documents` |
| Sources: `text` (`file`, `line`, `paragraph`), `jsonl` (`field`), `csv` (`column`, `delimiter`); every line terminator, BOM, quoting, multi-line CSV fields, documents over 2 MB; invalid UTF-8 and structural CSV errors are hard errors | `tests/test_data_sources.py` |
| Blank-document and malformed-record policies (`skip` counts and keeps 10 examples, `error` stops) | `tests/test_data_pipeline.py` |
| Normalization (Unicode form, newlines, strip) in that order | Checked against `unicodedata` |
| Split by SHA-256 of normalized text, seed and fraction: deterministic, order-independent, duplicates never straddle, monotonic in the fraction | Re-implemented oracle; fails when the seed is ignored |
| Byte tokenizer (0–255 bytes, 256 EOS, vocabulary 257) needs neither NumPy nor Tokenizers; `prepare` needs neither (and no torch) | Subprocess checks with those modules blocked |
| Hugging Face `tokenizer.json`, local only; no special tokens added; identity is content (sha256), not path; load, EOS and encode failures are `DataError` | Tokenizers built in code (byte-level BPE, empty merges); ids predicted independently |
| Storage: raw little-endian `uint16` or `uint32` with dtype, endianness, tokens, size, sha256 and documents in the manifest | Byte-exact against an independent stream; `uint32` with a 70,258-token vocabulary |
| Fingerprint stable across moves and renames and across reruns (byte-identical outputs); changes with content and each processing option | `tests/test_data_pipeline.py` |
| Tokenizers library version is provenance only: three mocked version pairs give identical bins and fingerprints but different recorded versions; a different tokenizer file, different content or different token output still changes the fingerprint; editing only `tokenizer.library` in a stored manifest passes `open_dataset`, editing sha256, vocab size, EOS token or EOS id fails; byte fingerprint pinned to a golden value | `tests/test_data_pipeline.py` |
| Publishing: temporary directory, verify, manifest last, rename; refuses existing outputs; failure leaves nothing behind | `tests/test_data_pipeline.py` |
| `open_dataset` `metadata` (does not read token bytes) and `full` (re-hashes); tampered, re-fingerprinted, schema-invalid, non-strict and missing files rejected | `tests/test_data_pipeline.py` |
| Read-time windows: `(N−1)//T` windows of T+1 tokens, first token never a target, tail recorded, every other token a target exactly once, documents cross EOS boundaries | `tests/test_data_pipeline.py` |
| Streaming: a 24 MB file prepared with Python heap peak under 64 MB; token count checked independently. Linux: a 100 MB file (90.0 M tokens) peaked at 29.6 MB RSS, against 17.3 MB for importing the package | `tracemalloc`; `/usr/bin/time -v` |
| Throughput on 32.1 MB of standard-library source: byte 7.0 MB/s (6.68 M tokens/s); Hugging Face GPT-2 BPE 3.0 MB/s (1.38 M tokens/s) | `benchmarks/data_pipeline.py`; numbers and profile in ADR-0011 |

**Not in M2:** shuffling, epochs, dataloader state and workers (M3); a dataset catalog (M5); tokenizer training; padding; a replacement mode for invalid UTF-8. The `hf-tokenizers` extra is bounded to `tokenizers>=0.21,<1`: tokenizers 1.0.0 (PyPI, 15 December 2026, described by its own metadata as reworked bindings "not for release yet") removed `encode_batch`, `token_to_id`, `get_vocab` and `decode`. With 1.0 installed, loading a Hugging Face tokenizer raises a `DataError` saying which version to install; checked against the real 1.0.0 on Linux. Run with 0.22.2 (Windows) and 0.23.3 (Linux).

## Kaggle mounted datasets (ADR-0012). Implemented, not verified on Kaggle.
Tested only on fake mounts in temporary folders. The mount layouts and the environment variable come from public reports. The owner's check in a real notebook (`docs/guides/kaggle.md`) is still to do.

| Item | Evidence (`tests/test_kaggle.py`) |
|---|---|
| Detection from `KAGGLE_KERNEL_RUN_TYPE` and `/kaggle/working`; three mount layouts; ambiguous names; no credentials read; not loaded by `import neuronforge.data` | Specification tests 1 to 12 |
| Listing opens no file; symlinks, special files, unreadable folders, undecodable names and archive metadata skipped with a reason; limits | 13 to 18 |
| Path checks: traversal, absolute paths, drives, NUL, symlinks, swap after selection, FIFO | 19 to 22 |
| Preview reads at most `max_bytes` (5 GB sparse file on Linux) and shows only complete JSONL and CSV records, for every cut position tried | 23 to 28 |
| Output: default folder, overlap with the input, existing output, unwritable folder, failure midway | 29 to 34 |
| Same file gives identical bins, manifest and fingerprint locally and from all three layouts; input tree unchanged; no owner name or mount path in the manifest; a 24 MB file stays under a 20 MB Python heap peak | 35 to 39 |
| Guards are effective: 15 of 15 deliberate breakages made a test fail | Run by hand on Linux |

## M1: model engine (ADR-0010). Complete.
| Item | Evidence |
|---|---|
| Config validation, no defaults, field paths for `E_CONFIG_INVALID` | `tests/test_spec.py`, 21 invalid cases |
| Compiler reproduces all 3 ModelSpec fixtures (structure: everything except `compiler` and `fingerprint`) | `tests/test_spec.py` |
| Output passes the JSON Schema and `tests/reference/modelspec.py` rules; fingerprint checked independently | 30-config option grid |
| `validate_spec`: object check, explicit integer `schema_version`, full JSON Schema validation (compiler, init, fingerprint included), init policy and seed, fingerprint, then structure against `compile_spec(config)`. Malformed input raises only `SpecError` | 52 adversarial cases, each also re-fingerprinted; fixtures accepted as written |
| `spec.py` never imports torch | Subprocess check |
| PyTorch model: exact names, shapes, count, `state_dict` keys; tied weights are one `Parameter` | `tests/test_model.py` |
| Forward `[B, T, vocab]`, finite, backward reaches every parameter | 24-config grid: attention impl × norm × tying × bias |
| Causality, SDPA and explicit (perturbation and gradient) | Fails when the mask is removed |
| SDPA equals explicit attention; dropout off in eval and on in train | `tests/test_model.py` |
| `neuron_gpt_v1` init: deterministic, seeded, statistics per role, tied tensor drawn once, global RNG untouched | Fails when residual scaling is removed |
| `check()` rejects broken ties, extra parameters, wrong shapes, wrong component types | `tests/test_model.py` |
| `milestone_1m` (2048 vocab, 144 hidden, 3 layers, 4 heads, 256 tokens, tied): **1,079,280 parameters**; forward and backward at batch 8 × 256 | Integration test |
| Wheel ships `schemas/` (force-include) and `LICENSE`; `validate_spec` works from an installed wheel | Built and installed by hand |

CPU timing for `milestone_1m` (Intel family 6 model 154, 10 threads, median of 10): forward in eval 52 ms, forward and backward 253 ms at batch 8 × 256. Build is about 26 ms. The first `validate_spec` in a process costs about 110 ms (jsonschema import and validator build, cached); later calls take about 15 ms. One machine; this is not a baseline.

**Supported:** `rmsnorm` and `layernorm` (with or without affine and bias); `sdpa` and `explicit` attention; independent attention, MLP and head biases; tied or untied embeddings; three dropout rates; GELU; learned positions.
**Not supported** (the schema enums allow nothing else): other activations, RoPE or other position schemes, other init policies, devices other than CPU (untested), dtypes other than fp32.

## M0: contracts
The only commit (`b11af1d`, same as `origin/main`) held an incomplete M0. It was mostly the older `neuronforge-M0.zip` with `neuronforge-M0-fixed-files.zip` applied, so files that existed only in `neuronforge-M0-final.zip` were missing. The complete baseline (final plus the fixed-files patch) has now been restored in the working tree, without committing:

- **Restored byte-identical:** `LICENSE`, `schemas/ws-frame.v1.json`, `tests/fixtures/documents/ws-frame.json`, `tools/bundle_openapi.py`, `tests/probes/codegen/use.ts`, `tests/reference/eventwriter.py`, `schemas/control-command.v1.json` (one schema per command), `schemas/openapi.yaml` (URN `$ref`), `tests/reference/strictjson.py`, `tests/test_contracts.py`, CI, `.gitignore`, `benchmarks/event_log.py`, the Rust probe (moved to `tests/probes/eventlog-rs/src/main.rs`; the old root `main.rs` is deleted), ADR-0007, 0008 and 0009, `docs/formats/run-directory.md`, `docs/testing.md`.
- **Kept from the commit because it is newer than the baseline:** `tests/reference/eventlog.py` and ADR-0004 step 3. Both fsync the log during recovery even when nothing was cut.
- **Merged:** `pyproject.toml` (baseline licence metadata and `hatchling>=1.27`, plus the M1 runtime dependencies), `README.md` (baseline text with the M1 state line), `tests/reference/control.py` (`"step": st["step"]` in the one shared `ack()`, as in the baseline).
- **Test changes, no contract changes:** the `*.v1.json` glob in `test_contracts.py` is the baseline's own line. `test_strict_json` gained short parameter ids, because the 100,000-deep case's id exceeded Windows' environment-variable limit, which pytest's `PYTEST_CURRENT_TEST` hits. All 7 inputs remain.
- **Generator side effect explained:** `build_fixtures.py` writes `ws-frame.json`. Its schema was missing before; both are now present, and regeneration creates no untracked file.
- `modelspec.v1.json` and the ModelSpec fixtures are identical in the commit and in the baseline.

| Item | Evidence |
|---|---|
| 11 JSON Schemas (`*.v1.json`) with valid and invalid examples | `tests/test_contracts.py` |
| OpenAPI and WebSocket v1 drafts; bundle is current and self-contained | `tests/test_contracts.py`; the TypeScript codegen job is CI-only, not run |
| SQL migration, control vectors, command-journal crash recovery, hostile checkpoints | M0 suite, Windows |
| Benchmark with equal workloads | ADR-0009 |

| Platform item | Linux | Windows | macOS |
|---|---|---|---|
| Event log repair, writer failure, process death | Passed (WSL2) | Passed | Not run |
| Detached process survives its parent | Passed (WSL2) | Passed | Not run |
| Bit-identical resume (torch probes) | Passed on 2.14.1 (WSL2); earlier claim for 2.10.0 and 2.16.0 not rerun | Passed on 2.13.0 | Not run |
| Rust event-log probe, TypeScript codegen | Claimed passed | Not run | Not run |
| CI workflow | Linted | Not run | Not run |

## Decisions
- **Accepted:** ADR-0001, 0002, 0005, 0009 (including the roadmap: `neurond` in Rust at M5), 0010, 0011.
- **Proposed:** ADR-0012, awaiting owner review and the notebook check.
- **Conditionally approved:** ADR-0003, 0004 and 0006 wait for Windows and macOS CI. ADR-0007 waits for the helper at M5. ADR-0008 waits for CI and a Kaggle version check.

## Dependencies
Runtime: `rfc8785` (fingerprints) and `jsonschema` (`validate_spec` and the dataset schemas). Neither needs torch. Extras: `torch`; `data` (NumPy, memory-mapped reading); `hf-tokenizers` (Hugging Face Tokenizers). Torch is never reinstalled.

## Not started
M3 to M7+: training, checkpoints, CLI, daemon, Studio.

## Known gaps
- No CI run. No macOS run. Linux was WSL2, not a native Ubuntu host. Of the ADR-0008 cells, only "cloud" (Python 3.13, PyTorch 2.14.1) was run.
- The restored M0 files are in the working tree only; the owner commits.
- `train_config.json` gets its schema in M3.
- Versions inside Kaggle's image are unconfirmed.
- The name `neuronforge` is provisional until a final availability and trademark check.
