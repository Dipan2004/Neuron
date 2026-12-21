# NEURON M3: Training Engine, final specification

**Status:** final, for implementation after M3-0. Written 19 December 2026. Nothing is implemented. Save it as `docs/specs/M3-training-engine.md`.

## 0. How to read this document

- **Tags.** Every requirement is **[MUST]**, **[OPTIONAL]** or **[DEFERRED]**. Only [MUST] items block acceptance. [OPTIONAL] items are built only if cheap and must not delay M3. [DEFERRED] items must not be built in M3.
- **Verification status.** I have no access to your repository. I have verified nothing in M1 or M2. Every statement about their interfaces is an assumption marked **[M3-0]**, and IDE Claude must confirm it before coding. M0 contracts (schemas, ADR-0001 to 0009, fixtures, reference models) come from what we built in this conversation. I could not re-inspect those files either. Compare them with the repository in M3-0 as well.
- **Claims from memory.** PyTorch and OS behaviours stated from memory are labelled and each is checked by a spike in M3-0 (section 19.3).
- **Hardware.** I reasoned about your i7-1255U laptop from the specs you gave. I recall it as 2 performance and 8 efficiency cores, 12 threads; M3-0 confirms.

### What changed since the review draft

| # | Review draft | Final |
|---|---|---|
| 1 | `runtime.device` enum was `cpu` or `cuda`, with code rejecting `cuda` | Schema accepts **`cpu` only** (your decision 4) |
| 2 | `TrainConfig.from_yaml` | Dropped. JSON is guaranteed; YAML only if PyYAML is already a runtime dependency |
| 3 | Settings restored after `fit()`, RNG seeded with `torch.manual_seed` | Full RNG isolation (section 9). `torch.manual_seed` is **not** used |
| 4 | Sampler transient memory "about 1 GB" at the limit | Corrected to about 2 GB (section 7.4) |
| 5 | Rule that checkpoint interval must be a multiple of the logging interval | Removed. It was obsolete once `train_loss` became per-step, and it contradicted time-based checkpoints |
| 6 | NumPy RNG described loosely | The NumPy legacy global generator is explicitly outside the resume guarantee (section 9.3) |
| 7 | `psutil` for general monitoring | Limited to the worker reporting itself. Daemon-side resource monitoring belongs to Rust in M5 |
| 8 | No Rust-facing surface | Section 2.3 lists what Rust will read, with a test |
| 9 | `Trainer.run()` convenience | Removed. `fit()` and `resume()` are the only entry points |

## 1. Scope

### 1.1 In scope

| Capability | Tag |
|---|---|
| Autoregressive next-token training of an M1 model on an M2 dataset, **CPU, FP32** | MUST |
| AdamW and SGD (optional momentum, optional Nesterov) | MUST |
| Constant and linear-warmup-plus-cosine schedules | MUST |
| Gradient clipping | MUST |
| Gradient accumulation | MUST |
| Validation loop (`val_loss`) | MUST |
| Deterministic sampler, resumable by `(epoch, cursor)` | MUST |
| Resumable checkpoints, atomic save, verified load | MUST |
| Weights-only loader `load_model` | MUST |
| Exact resume equivalence under Tier 0 conditions | MUST |
| RNG isolation: caller's global RNG states untouched | MUST |
| Events through the existing M0 contracts, durable single writer | MUST |
| Log repair and command-journal recovery at startup | MUST |
| In-process stop and `checkpoint_now`, plus Ctrl+C as stop | MUST |
| `run.lock`, attempts, run creation | MUST |
| Failure handling (section 12) | MUST |
| `compute.metrics` self-reporting with `psutil` | OPTIONAL |
| Checkpoint retention (`keep_last`) | MUST (default keeps everything) |
| Device and runtime abstraction that does not hard-code CPU (section 13) | MUST |
| YAML config reading, only if PyYAML is already a runtime dependency | OPTIONAL |
| CPU benchmark and report | MUST |

### 1.2 Non-goals

| Not in M3 | Tag | Where |
|---|---|---|
| CUDA or any GPU path, including schema acceptance of `cuda` | DEFERRED | Future GPU milestone |
| Mixed precision, `torch.compile`, multi-process data loading | DEFERRED | Only with measured need |
| Studio, Rust training code, SQLite, server, API | DEFERRED | M5 |
| File-based control, pause/resume, heartbeat, detached workers, CLI, exit-code mapping | DEFERRED | M4 |
| `training.stats` per-layer statistics, inspection | DEFERRED | M6 |
| Rewinding or forking a run into a new run; extending a finished run; restarting a run in place | DEFERRED | A future new-run operation; M3 runs are linear |
| Distributed or multi-GPU training, LoRA, adapters, cloud training | DEFERRED | Out of roadmap |
| Model export to a registry or Hugging Face format | DEFERRED | Registry milestone |
| Any new event type, checkpoint format or run-directory file | DEFERRED | Contracts stay frozen |

## 2. Strategy

### 2.1 Hardware (your decision 1)
- **M3 V1 trains on CPU in FP32 only.** Intel Iris Xe is not a training target, and M3 mentions no GPU backend. No documentation, error message or schema value promises GPU capability.
- **The architecture stays extensible.** All device-dependent behaviour passes through one small runtime module (section 13). Adding CUDA later is a change to that module, to one schema enum and to tests, not a redesign.
- **Your friend's GPU laptop** is for a future milestone. M3 acceptance needs no GPU. The future test requirements are recorded in 13.3 so they are not forgotten.

### 2.2 Languages (your decision 2)

| Rust (M5 and later) owns | Python in M3 owns |
|---|---|
| Daemon, job orchestration, process supervision | PyTorch model construction (M1) |
| API and WebSocket server | Autograd, optimization, the training loop |
| Event indexing and replay, SQLite, run registry | Dataset and tokenizer integration (M2) |
| Resource monitoring, file management | Checkpoint writing and verification |
| | Evaluation, and (later) inspection and future GPU work |

M3 contains no Rust code. Rust will start Python as a separate process and read files; PyTorch performs all neural-network computation. Nothing is rewritten in Rust for consistency.

### 2.3 What Rust will consume (the contract surface)
Nothing here is new; M3 must simply honour it.

| Artifact | Consumer use | Verified by |
|---|---|---|
| `events.jsonl` (`event.v1`, contiguous `seq`, attempts) | Tail, index, replay | F9: the existing Rust probe reads a real M3 log as clean |
| `checkpoints/step_N/manifest.json` | Discover resumable state | C2, C3 |
| `run.lock` | Know a worker is alive; refuse a second | G3 |
| `metadata.json`, `spec.json`, `train_config.json` | Registry data | Document tests |
| `run.failed.error_code` and the error table (12.2) | Display, supervision decisions | F-tests |
| Worker needs only a run directory | Spawn without Python imports | G1 (resume in a fresh process) |

## 3. Architecture

```text
 create_run(spec, dataset, config) ──► runs/run_001/  metadata.json  spec.json  train_config.json   (immutable)
                                                │
 Trainer(run).fit() / .resume()                 │
        ▼                                       ▼
  [process Trainer guard] ─ [RNG guard] ─ run.lock ─ repair/read log ─ calculate recovery ─ preflight
       ─ (verify latest checkpoint; restore or initialize) ─ run.started ─ recovered completions
        │
        ▼
 ┌──────────────────── training loop, one thread ────────────────────┐
 │ poll control → lr(step) → A × (batch → forward → loss/A → backward)
 │      → clip → finite check → optimizer.step → events / eval / checkpoint
 └─────────────────────────────────────────────────────────────────────┘
        │ metrics (coalescing)           │ critical (fsynced)
        ▼                                ▼
  EventWriter thread ──────────► events.jsonl            checkpoints/step_000200/…
```

### 3.1 Startup and shutdown order (every step depends on the previous)
1. Validate the call and the Trainer's single-use state. Caller misuse (section 6.1) writes no event and establishes no attempt.
2. Acquire the process-wide Trainer guard (section 9.6), then enter the RNG guard (section 9). Failure to acquire the Trainer guard is immediate and writes no event.
3. Acquire `run.lock`, non-blocking. Failure is `E_RUN_LOCKED`, no event. No run-directory recovery or cleanup occurs before the lock is held.
4. Repair `events.jsonl` using ADR-0004. Mid-file corruption is `E_EVENT_LOG_CORRUPT`, with no event and no change to the corrupt log.
5. Read the repaired event history. Under the lock, remove only the checkpoint orphans allowed by section 10.3, then inspect checkpoint candidates. Calculate pending command-journal reconciliations from the repaired events and complete checkpoint steps. Do not append reconciliation events or move command files yet.
6. Perform preflight (12.1), including full verification of the latest checkpoint candidate for `resume()`. A resume call with no candidate is caller misuse and is rejected without an attempt. If preflight fails, establish the new attempt only to write `run.failed` as its first event, close the writer, and defer checkpoint-event and command-journal reconciliation. No `run.started` is written.
7. On successful preflight, establish attempt = last attempt + 1 and start the EventWriter. Apply runtime settings while inside the RNG guard.
8. **Fresh run:** build and validate through M1, then seed the run RNG. **Resume:** verify the latest candidate before model-state mutation; build model, optimizer and sampler, then restore checkpoint state and run RNG.
9. Emit `run.started` as the first event for the successful attempt, followed by any required `resume.env_mismatch` event.
10. Append buffered recovered `control.completed` events after `run.started`, preserving each original `cmd_id` and setting `reconciled: true`. Do not re-execute an acknowledged command. Only after reconciliation may the loop process new controls. Move acknowledged command files only after the completion events are durable, where file-backed control applies; M3 does not implement file-based command reading or movement.
11. Run training. Coalesce checkpoint triggers at each optimizer-step boundary (10.3), evaluate and emit metrics according to sections 8 and 11.
12. Handle terminal control effects, final validation and any required final checkpoint. Emit the terminal event last, except for a `control.completed` explicitly required by ADR-0003.
13. Flush and close the writer. Restore the signal handler, runtime settings and caller RNG state, release `run.lock`, then release the process-wide Trainer guard. Cleanup runs on every exit path.

The preflight-failure path opens an EventWriter only to write `run.failed`; it never writes `run.started` or recovered completions. Failures before an event writer can be opened are reported as best effort under section 11.1. Event sequence numbers continue from the repaired log across attempts.

## 4. Module and file structure [MUST]

```text
python/neuronforge/
├── training/
│   ├── __init__.py     public API: TrainConfig, Trainer, RunResult, create_run, open_run, train, InProcessControl, errors
│   ├── config.py       TrainConfig, load and dump (JSON), validation, cross-field rules, fingerprint, for_epochs()
│   ├── trainer.py      Trainer: orchestration only; owns the startup order and the loop skeleton
│   ├── step.py         train_step() and evaluate(): pure compute, no I/O
│   ├── optim.py        build_optimizer() with parameter groups; LRSchedule
│   ├── sampler.py      WindowSampler and the hash permutation
│   ├── control.py      command state machine (ADR-0003); InProcessControl
│   ├── runtime.py      Runtime: device, dtype, thread and determinism settings, RNG guard, memory query
│   └── errors.py       TrainingError family with error_code and exit_code
├── checkpoint/
│   ├── __init__.py     verify(), load_model(), latest(), list()
│   ├── save.py         atomic save and retention; all file operations go through one small I/O seam
│   ├── load.py         verified load into model, optimizer, RNG
│   └── rng.py          capture and restore of Python, NumPy (trainer generator) and torch CPU RNG
├── events/
│   ├── writer.py       EventWriter (ADR-0004)
│   └── recovery.py     log repair, journal recovery
└── runs/
    ├── create.py       create_run(), open_run()
    └── lock.py         run.lock using fcntl or msvcrt (standard library only)

schemas/train-config.v1.json                       NEW (additive)
tests/fixtures/documents/train-config.json         NEW (valid and invalid examples)
tests/unit/{training,checkpoint,events,runs}/      NEW
tests/integration/training/                        NEW
benchmarks/train_cpu.py                            NEW
docs/adr/…  docs/guides/training.md                NEW
```

Rules: `trainer.py` may call everything; `step.py` and `sampler.py` do no file or event I/O; nothing outside `runtime.py` names a device (section 13). If M1 or M2 already provide a helper (run-id generator, project layout, canonical-JSON hashing), reuse it **[M3-0]**.

## 5. TrainConfig [MUST]

`train_config.json` is the **resolved** snapshot, immutable after `create_run`. JSON is the guaranteed format.

### 5.1 Example
```json
{
  "schema_version": 1,
  "dataset": {"path": "datasets/tiny", "fingerprint": "sha256:…64 hex…"},
  "seed": 1337,
  "batch": {"micro_batch_size": 8, "grad_accum_steps": 1},
  "length": {"max_steps": 1000},
  "optimizer": {"type": "adamw", "lr": 0.0003, "beta1": 0.9, "beta2": 0.95, "eps": 1e-08, "weight_decay": 0.1},
  "scheduler": {"type": "linear_warmup_cosine", "warmup_steps": 100, "min_lr_ratio": 0.1},
  "grad_clip": {"max_norm": 1.0},
  "eval": {"every_steps": 100, "batches": 20},
  "logging": {"every_steps": 10},
  "checkpoint": {"every_steps": 200, "every_minutes": 0, "keep_last": null},
  "runtime": {"device": "cpu", "dtype": "fp32", "num_threads": null, "deterministic": true}
}
```

### 5.2 Schema: `schemas/train-config.v1.json`
Closed, versioned like the other M0 schemas.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "urn:neuronforge:schema:train-config:1",
  "title": "TrainConfig v1",
  "description": "Resolved, immutable training configuration (train_config.json). train_config_fingerprint is sha256 of the RFC 8785 canonical JSON of this document without dataset.path. Cross-field rules are enforced by the loader.",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version", "dataset", "seed", "batch", "length", "optimizer", "scheduler", "grad_clip", "eval", "logging", "checkpoint", "runtime"],
  "properties": {
    "schema_version": {"const": 1},
    "dataset": {"type": "object", "additionalProperties": false, "required": ["path", "fingerprint"],
      "properties": {"path": {"type": "string", "minLength": 1, "maxLength": 1024},
                     "fingerprint": {"$ref": "urn:neuronforge:schema:common:1#/$defs/fingerprint"}}},
    "seed": {"type": "integer", "minimum": 0, "maximum": 9007199254740991},
    "batch": {"type": "object", "additionalProperties": false, "required": ["micro_batch_size", "grad_accum_steps"],
      "properties": {"micro_batch_size": {"type": "integer", "minimum": 1}, "grad_accum_steps": {"type": "integer", "minimum": 1}}},
    "length": {"type": "object", "additionalProperties": false, "required": ["max_steps"],
      "properties": {"max_steps": {"type": "integer", "minimum": 1}}},
    "optimizer": {"oneOf": [{"$ref": "#/$defs/adamw"}, {"$ref": "#/$defs/sgd"}]},
    "scheduler": {"oneOf": [{"$ref": "#/$defs/constant"}, {"$ref": "#/$defs/linear_warmup_cosine"}]},
    "grad_clip": {"type": "object", "additionalProperties": false, "required": ["max_norm"],
      "properties": {"max_norm": {"type": ["number", "null"], "exclusiveMinimum": 0}}},
    "eval": {"type": "object", "additionalProperties": false, "required": ["every_steps", "batches"],
      "properties": {"every_steps": {"type": "integer", "minimum": 0}, "batches": {"type": ["integer", "null"], "minimum": 1}}},
    "logging": {"type": "object", "additionalProperties": false, "required": ["every_steps"],
      "properties": {"every_steps": {"type": "integer", "minimum": 1}}},
    "checkpoint": {"type": "object", "additionalProperties": false, "required": ["every_steps", "every_minutes", "keep_last"],
      "properties": {"every_steps": {"type": "integer", "minimum": 0}, "every_minutes": {"type": "number", "minimum": 0},
                     "keep_last": {"type": ["integer", "null"], "minimum": 1}}},
    "runtime": {"type": "object", "additionalProperties": false, "required": ["device", "dtype", "num_threads", "deterministic"],
      "properties": {"device": {"enum": ["cpu"]}, "dtype": {"enum": ["fp32"]},
                     "num_threads": {"type": ["integer", "null"], "minimum": 1}, "deterministic": {"type": "boolean"}}}
  },
  "$defs": {
    "adamw": {"type": "object", "additionalProperties": false, "required": ["type", "lr", "beta1", "beta2", "eps", "weight_decay"],
      "properties": {"type": {"const": "adamw"}, "lr": {"type": "number", "exclusiveMinimum": 0},
        "beta1": {"type": "number", "minimum": 0, "exclusiveMaximum": 1}, "beta2": {"type": "number", "minimum": 0, "exclusiveMaximum": 1},
        "eps": {"type": "number", "exclusiveMinimum": 0}, "weight_decay": {"type": "number", "minimum": 0}}},
    "sgd": {"type": "object", "additionalProperties": false, "required": ["type", "lr", "momentum", "nesterov", "weight_decay"],
      "properties": {"type": {"const": "sgd"}, "lr": {"type": "number", "exclusiveMinimum": 0},
        "momentum": {"type": "number", "minimum": 0, "exclusiveMaximum": 1}, "nesterov": {"type": "boolean"}, "weight_decay": {"type": "number", "minimum": 0}}},
    "constant": {"type": "object", "additionalProperties": false, "required": ["type"], "properties": {"type": {"const": "constant"}}},
    "linear_warmup_cosine": {"type": "object", "additionalProperties": false, "required": ["type", "warmup_steps", "min_lr_ratio"],
      "properties": {"type": {"const": "linear_warmup_cosine"}, "warmup_steps": {"type": "integer", "minimum": 0}, "min_lr_ratio": {"type": "number", "minimum": 0, "maximum": 1}}}
  }
}
```

### 5.3 Rules

| Item | Rule |
|---|---|
| `runtime.device` / `dtype` | The enums contain only `cpu` and `fp32`. A document naming anything else fails schema validation. The error message names the supported values and says nothing more |
| Widening the enum later | Not done in M3. Whether it is a v1 amendment or `train-config.v2` is open decision R-1 |
| `dataset.path` | Locator, not identity. Relative paths resolve against the project root (parent of the `runs` folder). Absolute paths allowed. Excluded from the fingerprint |
| `seed` | Training seed (data order, dropout, Python RNG, trainer NumPy generator). Independent of `spec.init.seed` |
| `eval.every_steps` | 0 disables periodic validation. A final validation always runs. `batches: null` means the full validation split |
| `grad_clip.max_norm` | `null` disables clipping |
| `checkpoint.every_steps` / `every_minutes` | 0 disables each. A final checkpoint is always written when training completes. `every_minutes` uses monotonic time and affects only *when* a checkpoint is taken, never the training result. No alignment with the logging interval is required |
| `checkpoint.keep_last` | `null` keeps all. The newest and the final checkpoint are never deleted |
| `runtime.num_threads` | `null` keeps PyTorch's default. Tier 0 requires 1 |
| `runtime.deterministic` | Applies `torch.use_deterministic_algorithms(True)` strictly. Default true |
| Cross-field (code, not schema) | `warmup_steps < max_steps`; `nesterov` requires `momentum > 0`; dataset large enough (7.5); `micro_batch_size × grad_accum_steps` windows fit one epoch |
| Fingerprint | `sha256:` plus the hash of RFC 8785 canonical JSON of the document minus `dataset.path`, with M0's canonicalization |
| Defaults the SDK fills | AdamW, lr 3e-4, betas 0.9 and 0.95, `eps=1e-8`, weight decay 0.1; `warmup_steps = max_steps // 20` (floor division, so it is 0 for 1–19 steps and 1 at 20), `min_lr_ratio` 0.1; clip 1.0; logging every 10 steps. These are conventional choices, not measured |
| Checkpoint defaults | `checkpoint.every_steps=0` and `checkpoint.every_minutes=0` each disable that periodic trigger; `checkpoint.keep_last=null` retains all checkpoints |
| Epochs | `TrainConfig.for_epochs(n, dataset, sequence_length)` resolves to `max_steps = n × ⌊windows ÷ (micro_batch × accum)⌋`. `sequence_length` is required because the M2 Dataset does not store the M1 model's sequence length. The snapshot stores only `max_steps` |
| File reading | `.json` only. A `.yaml` path raises a clear error. YAML is optional only if PyYAML is an existing runtime dependency. |

`validate_config(document, *, dataset=None, sequence_length=None)` always performs schema and static cross-field validation. Dataset-size validation requires `dataset` and `sequence_length` together; supplying only one is an error. It reads train and validation token counts from the M2 dataset manifest and calls the M2 window-count helper; it does not call `Dataset.tokens()` or read/map token bytes. `TrainConfig.validate_for(spec, dataset)` obtains the sequence length from the actual M1 ModelSpec (`spec["dims"]["seq_len"]`), checks it equals `spec["config"]["sequence_length"]`, and performs the paired dataset validation. `load(path, *, dataset, spec)` requires both runtime objects and validates the loaded JSON this way. Any later training entry point accepting an in-memory TrainConfig must call `validate_for` before training; schema-only validation is not sufficient to start a run.

## 6. Public API [MUST]

Names are proposals, subject to M3-0.

```python
from neuronforge.training import TrainConfig, Trainer, create_run, open_run, train, InProcessControl
from neuronforge import checkpoint

# one call (notebooks): creates a new run and trains it
result = train(spec, prepared, TrainConfig(...), runs_dir="runs", name="tiny")

# the same, in steps
run     = create_run("runs", spec=spec, dataset=prepared, config=cfg, name="tiny", tags=())
control = InProcessControl()
result  = Trainer(run, control=control, dataset_dir=None).fit()          # new run only
result  = Trainer(open_run("runs/run_001")).resume()                      # newest verified checkpoint

control.request_stop(checkpoint=True)   -> cmd_id
control.request_checkpoint(max_age_steps=0) -> cmd_id

checkpoint.verify(path)                 -> Manifest        # raises E_CHECKPOINT_CORRUPT and friends
model, spec = checkpoint.load_model(path, device=None)     # weights only; device defaults to the runtime's
```

### 6.1 Behaviour
- **`create_run`** creates `runs/run_NNN/` with an exclusive `mkdir` (retrying the next number on collision) and writes `metadata.json` (`trust: "local"`, `parent` omitted), `spec.json` and `train_config.json`. Run ids match `^run_[0-9a-z]{3,32}$`.
- **Public signatures:** `Trainer(run, control=None, dataset_dir=None)`, `Trainer.fit() -> RunResult`, `Trainer.resume() -> RunResult`, and `train(spec, prepared, config, *, runs_dir="runs", name)`. `name` is required. `resume()` has no checkpoint-selection argument.
- **Single-use Trainer:** one instance may call exactly one of `fit()` or `resume()`. A second call is caller misuse, rejected before acquiring `run.lock` or opening an EventWriter, with no event or attempt.
- **Freshness:** `fit()` requires no `run.started` in repaired history and no complete, verified checkpoint. A preflight `run.failed` alone does not make a run non-fresh. Incomplete/orphan checkpoint directories are not valid checkpoints and are cleaned only while holding `run.lock`. If the history has no `run.started` but contains events other than preflight `run.failed` records, reject it as not fresh; do not discard those records. A complete checkpoint makes the run not fresh. If `fit()` encounters a manifest-bearing but invalid checkpoint candidate, fail preflight with its specific checkpoint error rather than treating it as valid, ignoring it, or overwriting its step directory. Otherwise raise `E_RUN_NOT_FRESH` with the message "create a new run, or call resume()".
- **`resume()`** selects the latest checkpoint candidate and fully verifies it. It never silently falls back. No candidate is caller misuse: `E_CHECKPOINT_NOT_FOUND`, no event and no attempt. A corrupt or incompatible candidate is a preflight failure: emit `run.failed` and raise the specific checkpoint error. A completed run is caller misuse: `E_RUN_COMPLETED`, no event and no attempt.
- **`RunResult`** is frozen and contains `run_dir`, `run_id`, `attempt`, `state` (`"COMPLETED"` or `"STOPPED"`), `step`, `final_checkpoint`, `last_metrics`, and `warnings`. Completed results always have `final_checkpoint`. A stopped result has a checkpoint when the stop policy requested or reused one; it may be `None` when checkpointing was disabled.
- **`train()`** creates a run through `create_run`, constructs one Trainer, calls `fit()`, and returns its `RunResult`. Training exceptions carry `run_dir` and `run_id` once the run has been allocated.
- **Errors:** `fit()` and `resume()` write `run.failed` (when allowed by 3.1), close the writer, then raise a `TrainingError` subclass. Ctrl+C and `request_stop` are not errors: they return `STOPPED`.
- **`InProcessControl`** accepts only stop and checkpoint. `pause` and `resume` commands are not part of this API.
- **Imports:** `import neuronforge` must not import torch, NumPy or the training package. Importing `neuronforge.training` without the `torch` extra raises one clear message naming the extra.
- **Contract with the caller:** `fit()` and `resume()` leave the caller's global RNG states and the global torch thread and determinism settings exactly as they were (section 9).

## 7. Data loading [MUST]

**Assumed M2 interface [M3-0]:** a prepared-dataset object exposing read-only 1-D `numpy.memmap` token arrays for the training and validation splits (`uint16` or `uint32`), a vocabulary size, a fingerprint, and a verification function. Documents are joined by EOS in one stream. If M2 instead stores fixed-length blocks, a window is one block, and sections 7.2 to 7.5 apply with `N = number of blocks`. The rest of M3 is unaffected.

### 7.1 Windows, inputs and targets
- `T = spec.dims.seq_len`. A window holds `T + 1` tokens. `x = window[:-1]`, `y = window[1:]`, both `int64`.
- Window `i` starts at token `i × T`. Every token is a target exactly once, and neighbouring windows share one token.
- `N = (n_tokens − 1) // T` windows per split.
- Windows may cross document boundaries, and there is no attention mask across documents (adopted default D-4).
- Loss: `cross_entropy(logits.reshape(−1, V), y.reshape(−1))`, mean over tokens.

### 7.2 Order: a pure function of `(seed, epoch, cursor)`
All arithmetic is unsigned 64-bit with wraparound. The scalar part is computed with Python integers masked to 64 bits (avoids NumPy scalar overflow warnings); the vector part uses `uint64` arrays.

```text
mix(x):  x += 0x9E3779B97F4A7C15
         x  = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9
         x  = (x ^ (x >> 27)) * 0x94D049BB133111EB
         return x ^ (x >> 31)
base  = mix(mix(seed) ^ epoch)                 scalar
keys  = mix(base ^ arange(N))                  vector
order = argsort(keys, kind="stable")           window indices for this epoch
```
This is the public splitmix64 finalizer. The data order depends only on integer arithmetic, so it is identical on every platform and library version. I recall that NumPy does not promise `Generator` streams stay unchanged across releases (unverified), which is why `Generator.permutation` is not used.

### 7.3 Epochs and cursor
- `cursor` counts windows consumed in the current epoch. One optimizer step consumes `micro_batch × accum` windows and advances `cursor` by that.
- If fewer windows remain than a step needs, the remainder is dropped: `epoch += 1`, `cursor = 0`, and the order is recomputed. Loss per epoch is under one step.
- Micro-batch `j` of a step takes `order[cursor + j×B : cursor + (j+1)×B]`.
- `dataloader.json` stores `{epoch, cursor, seed, sequence_length}`. On resume the order is recomputed from `(seed, epoch)`.

### 7.4 Size limit and memory guard (your decision 3.1)
- **Limit:** `N > 2^26` (67,108,864) windows is `E_DATASET_TOO_LARGE`. `N == 2^26` is allowed. The limit is documented in the guide and in the ADR.
- **The guard runs before any allocation.** `N` is computed from the memmap length alone. A test patches the allocating calls and asserts none is made when the guard trips.
- **Memory contract (estimate, measured by the benchmark):** transient peak up to about 32 bytes per window while sorting (≈2 GB at the limit); resident during the epoch about 8 bytes per window (≈0.5 GB), or half that if the order is stored as `uint32`, which is permitted. On a 16 GB machine, and in WSL2 under its default memory cap (I recall half of RAM; M3-0 checks), the limit is workable but heavy. Real laptop datasets are orders of magnitude smaller.

### 7.5 Dataset size rules
Training split must give `N ≥ micro_batch × accum`, else `E_DATASET_TOO_SMALL`. The validation split must give at least one window.

### 7.6 Validation windows
The first `eval.batches × micro_batch` windows of the validation split in storage order (all windows when `batches` is null), identical at every evaluation so `val_loss` is comparable over time.

### 7.7 Memory and performance
Only touched pages are read. A batch is gathered with a NumPy copy of at most `B × (T+1) × 8` bytes, then converted with `torch.from_numpy`. No worker processes, threads or prefetching. The benchmark reports the data-loading share of step time; multi-process loading is considered only if that share is large.

## 8. Training semantics [MUST]

### 8.1 One optimizer step
```text
lr = schedule(step)                              set on every parameter group
for j in range(A):                               A = grad_accum_steps
    x, y   = next micro-batch
    loss_j = cross_entropy(model(x), y)
    (loss_j / A).backward()
step_loss = sum(loss_j) / A
grad_norm = clip_grad_norm_(params, max_norm or inf)    returns the norm before clipping
if step_loss or grad_norm is not finite → fail (8.6) before touching parameters
optimizer.step(); optimizer.zero_grad(set_to_none=True)
step += 1;  tokens_seen += micro_batch × A × T
```
All micro-batches hold the same token count, so the mean of micro-batch means equals the mean over all tokens. The model is in `train()` mode; dropout comes from the spec.

### 8.2 Optimizers
- Built over `model.named_parameters()`, which lists tied weights once, matching ModelSpec canonical names.
- Two parameter groups: `ndim ≥ 2` parameters get weight decay; norm weights and biases get 0. Embeddings are decayed (default D-6).
- `foreach=False`, `fused=False`. The learning rate is written from the schedule at the start of every step.
- Supported: AdamW and SGD only. Others are rejected, never guessed.

### 8.3 Schedule
A pure function of `step` (completed optimizer steps), with no PyTorch scheduler object:
- constant: `lr(s) = lr`.
- warmup plus cosine: for `s < warmup`, `lr × (s+1)/warmup`; otherwise `lr × (m + (1−m) × ½ × (1 + cos(π × (s−warmup)/(max_steps−warmup))))` with `m = min_lr_ratio`.

`scheduler.json` stores `{type, config: {lr, warmup_steps, max_steps, min_lr_ratio}, last_step}`.

### 8.4 Accumulation
Included because it lets an i7-class CPU with 16 GB reach a larger effective batch than one micro-batch fits, costs a few lines, and adds no resume state (checkpoints happen only at optimizer-step boundaries, ADR-0002). Stop and checkpoint requests are honoured only after a completed step, so latency is at most one optimizer step.

### 8.5 Metrics semantics
- `train_loss`, `grad_norm` and `lr` describe **that single optimizer step** (pre-clip norm; the lr used). Smoothing is for clients. A per-window average would need extra checkpoint state, which the closed schemas do not allow.
- `tokens_per_s`: tokens trained since the previous metrics event divided by wall time, excluding evaluation and checkpoint time.
- `tokens_seen = step × micro_batch × A × T`, exactly. `epoch` is the current epoch.
- Metrics events are written when `step % logging.every_steps == 0`, at the final step, and at every evaluation step.

### 8.6 Non-finite values
If loss or gradient norm is NaN or infinite: nothing is applied, a `training.metrics` event with `nonfinite: true` and `null` values is written, then the run fails with `E_NONFINITE`. No checkpoint is written. There is no skip-step mode.

### 8.7 Validation
`model.eval()` and `torch.no_grad()`, then restore the previous modes. It must not change parameters, gradients, optimizer state or any RNG state. The result is token-weighted: summed negative log-likelihood divided by total tokens. A periodic evaluation runs after the optimizer step at `step % eval.every_steps == 0`, and a final one when training ends.

A non-finite validation loss is a training failure: emit the applicable `training.metrics` event with `nonfinite: true` and `val_loss: null`, then emit `run.failed` with `E_NONFINITE`. Do not emit `run.completed` or write a checkpoint after this failure. A run must not complete with invalid validation loss.

## 9. RNG isolation and reproducibility [MUST]

### 9.1 Guarantee (your decision 4)
`fit()` and `resume()` do not permanently alter the caller's global **Python** `random`, **NumPy legacy global** (`numpy.random.*`) or **PyTorch CPU** generator state, on success, exception, stop or Ctrl+C. Concretely, the next values the caller draws are exactly what they would have drawn if training had never run.

### 9.2 Mechanism
- **Guard.** On entry (3.1 step 2), capture the three global states. On exit, in a `finally`, restore them. This also covers M1's model initialization and any plugin code that draws from them.
- **Run states.** During the run, the global Python generator and the global torch CPU generator *are* the run's generators:
  - **Fresh run:** after M1 initialization, seed the Python generator with `seed`, seed torch with `torch.default_generator.manual_seed(seed)`, and create the trainer's private NumPy `Generator(PCG64)` from `SeedSequence([seed])`.
  - **Resume:** restore all three from `rng.json`.
- **No `torch.manual_seed`.** I recall that it also seeds CUDA and other backends, and that an uninitialized CUDA can queue that seed for later (unverified, spike S1). That would leak a side effect into the caller's later GPU use. Only the CPU generator is touched.
- **CUDA.** M3 never initializes CUDA. A test asserts `torch.cuda.is_initialized()` is false after a run.
- **Checkpoint capture.** At checkpoint time, the global Python and torch CPU states and the trainer's PCG64 state are written to `rng.json`. `torch_cuda` is `[]`.

### 9.3 What the guarantee does not cover
- **NumPy's legacy global generator** is captured and restored by the guard, but it is *not part of the run state*: `rng.json` stores only a PCG64 generator, so the legacy state cannot be saved. Code that draws from it inside a run is not covered by resume. M3 itself never does.
- **Other threads** drawing from global generators while `fit()` runs are unsupported, and their draws are lost at restore.
- **`torch.initial_seed()`** may report a different value afterwards. Only generator *state* is promised unless spike S1 shows more.

### 9.4 Reproducibility tiers

| Tier | Conditions | Claim | Gate |
|---|---|---|---|
| **0** | Same machine and installation; fp32; CPU; `num_threads = 1`; `deterministic = true`; no compile or AMP; same data and config | Resumed run equals uninterrupted run: weights, optimizer state, RNG states, sampler state and per-step losses are **bit-identical**; the same run repeated is bit-identical | **CI gate, mandatory** |
| 1 | Same machine, other thread count or `deterministic = false` | Correct continuation; losses close, with a tolerance measured in M3-8 and recorded | Measured, not promised |
| none | Other torch version, OS or CPU architecture | Correct continuation; `resume.env_mismatch` lists differences. No equivalence claim | Event only |
| Data order | Any platform and version | Identical (section 7.2) | Golden vectors |

Not claimed: bit-identity across hardware or library versions, or on GPU.

### 9.5 Other settings
- `torch.use_deterministic_algorithms(True)` strictly when `deterministic` (an operation without a deterministic variant raises; opt out with `deterministic: false`). `num_threads` is applied when set. Using more than one thread with `deterministic: true` logs a notice that Tier 0 is not claimed.
- Previous determinism flag and thread count are restored on exit, even on error.
- The i7-1255U has performance and efficiency cores (from memory). A single-threaded process may migrate between them. If Tier 0 tests prove flaky on this machine, pin CPU affinity in the tests; this is a risk to observe (R-4), not an expectation.

### 9.6 Process-wide Trainer guard
The RNG generators, PyTorch thread count, deterministic-algorithm settings and main-thread SIGINT handler are process-global. `run.lock` protects only one run across processes and does not serialize Trainers operating on different runs in the same process. M3-8 therefore uses one process-wide, non-blocking Trainer lifecycle guard:
- Only one Trainer lifecycle may be active per Python process. A concurrent second Trainer fails immediately before entering `Runtime.guard()` or acquiring a run lock.
- Acquire the guard before entering `Runtime.guard()`. Release it only after writer closure, signal-handler restoration, runtime/RNG restoration and run-lock release.
- Nested `Runtime.guard()` usage remains supported. Other threads drawing from process-global RNGs during a Trainer lifecycle remain unsupported, as in 9.3.

## 10. Checkpoints and resume [MUST]

### 10.1 Resumable checkpoint versus weights-only

| | Resumable checkpoint | Weights-only |
|---|---|---|
| Files | The nine files of `checkpoint-manifest.v1` plus `manifest.json` | `model.safetensors` and `spec.json` |
| Can resume? | Yes | **No**: `E_CHECKPOINT_NOT_RESUMABLE` |
| Loader | `verify` plus full load | `load_model` |

They are not interchangeable. `model.safetensors` inside a checkpoint is, by definition, the model-only format (canonical names, tied weights stored once). Packaging it for a registry or Hugging Face is deferred.

### 10.2 Layout and content (M0 contracts, unchanged)
`checkpoints/step_<step, zero-padded to ≥6 digits>/`. Sort by parsed integer, never by string.

| File | Content |
|---|---|
| `model.safetensors` | `named_parameters()` canonical names |
| `optimizer.safetensors` | `<param name>/<slot>` tensors (`exp_avg`, `exp_avg_sq`, `momentum_buffer`). SGD without momentum gives a valid empty file and `slots: []` |
| `optimizer.json` | Type, groups (parameter names and hyper-parameters), per-parameter `step` |
| `scheduler.json` | Section 8.3 |
| `scaler.json` | Always `{"enabled": false, "scale": null, "growth_tracker": null}` |
| `rng.json` | Python (version 3, 625 integers, `gauss_next`), PCG64 (state and increment as decimal strings), torch CPU (base64), `torch_cuda: []` |
| `dataloader.json` | `{epoch, cursor, seed, sequence_length}` |
| `spec.json`, `train_config.json` | Byte copies of the run's immutable files |
| `manifest.json` | `format_version`, `run_id`, `attempt`, `step`, `epoch`, `tokens_seen`, `created_at`, three fingerprints, `environment` (Python, torch, platform, machine, `device`, `dtype`, the **actual** thread count, `deterministic`), per-file `sha256` and `size` |

### 10.3 Atomic save (ADR-0002)
1. Write every file into `step_N.tmp/`, fsync each (reopen and fsync, because `safetensors` writes by path).
2. Rename the directory to `step_N`; on Windows retry for up to 5 s (ADR-0006). On POSIX, fsync the parent directory. Windows cannot fsync a directory (from memory, spike S5).
3. Write `manifest.json` through a temporary file and `os.replace`.
4. Append `checkpoint.saved` as a critical event (`reason` is `interval`, `time`, `command`, `stop` or `final`). If a crash loses this step, the next attempt appends it with `reconciled: true`.

A directory without a valid manifest is not a checkpoint. All file operations go through one small I/O module so tests can fail or kill at every point.

**When saved:** every `checkpoint.every_steps`, every `every_minutes` of monotonic time, on stop, on `checkpoint_now`, and at the end. **Never after a failure**, because the state may be half-updated.

At each optimizer-step boundary, coalesce all due triggers into at most one save call. When several triggers require a save at one step, use this deterministic event `reason` precedence: `stop`, `command`, `final`, `interval`, then `time`. A periodic trigger coinciding with the final step therefore causes one save with reason `final`. A stop immediately after a checkpoint at the same step reuses that verified checkpoint. Multiple `checkpoint_now` requests in one batch follow ADR-0003 coalescing. Identify an existing checkpoint by step, path and manifest hash: reuse a verified exact-step checkpoint; never overwrite an invalid existing step directory. If an invalid manifest-bearing directory remains, fail explicitly. Manifest-less and `.tmp` orphan cleanup is permitted only under `run.lock` and follows the rules above.

`checkpoint.save()` emits `checkpoint.saved` internally after manifest publication and before retention. M3-8 passes it a narrow Trainer-owned adapter that captures the event. An ordinary successful checkpoint emits the captured event exactly once. A successful `checkpoint_now` submits the captured `checkpoint.saved` and corresponding `control.completed` together, in that order, through `EventWriter.critical(*events)`. This batch is ordered and durable but not crash-atomic; ADR-0003 recovery remains authoritative.

If publication fails before manifest publication, no successful `checkpoint.saved` is emitted. If publication succeeds but the EventWriter fails, the checkpoint remains valid; report telemetry failure and reconcile the missing event on a later attempt. If publication succeeds but retention fails, preserve the captured `checkpoint.saved` event, report the original checkpoint failure, and do not report the command as done. For a command-caused retention failure, append the saved event, then `run.failed` with the command ID and `control.completed` with outcome `failed`, as required by ADR-0003. No event or exception may label the checkpoint itself corrupt merely because retention failed. An exception alone does not prove publication failed.

**Retention:** after a new checkpoint is complete, delete older ones beyond `keep_last`. Delete `manifest.json` first, then the files, so a crash mid-deletion leaves something that does not exist to readers. The newest and the final checkpoint are never deleted.

### 10.4 Verification before resume (hostile input)
`checkpoint.verify` applies everything in `tests/reference/checkpoint.py` (closed file names, no symlinks, size and SHA-256, bounded safetensors header, schema-checked JSON, names, shapes and dtypes against ModelSpec before allocation), plus:

| Check | Failure |
|---|---|
| Manifest `spec_fingerprint` equals the run's spec and the checkpoint's `spec.json` | `E_SPEC_MISMATCH` |
| Manifest `dataset_fingerprint` equals the config's and the current dataset's (message shows both) | `E_DATASET_MISMATCH` |
| `train_config.json` bytes and fingerprint equal the run's | `E_CONFIG_MISMATCH` |
| Optimizer groups recomputed from spec and config have the same membership | `E_CHECKPOINT_MISMATCH` |
| `dataloader.json` seed and sequence length equal config and spec | `E_CHECKPOINT_MISMATCH` |
| `step ≤ max_steps` | `E_CHECKPOINT_MISMATCH` |
| Unknown `format_version` | `E_CHECKPOINT_UNSUPPORTED` |

**Latest-only resume; no rewind.** `resume()` selects the latest checkpoint candidate, then fully verifies it. If that candidate is corrupt or incompatible, resume fails with the checkpoint path and relevant reason; it never falls back to an older candidate. The caller may explicitly quarantine or delete the corrupt candidate and retry. M3 does not implement checkpoint archive management or in-place rewind. Rewinding belongs to a future fork operation that creates a new run referencing a parent checkpoint; M3 does not change the run metadata schema or implement fork support.

**Checkpoint event reconciliation.** After event-log repair, compare complete, verified checkpoint manifests with durable `checkpoint.saved` events. A matching event is identified by run identity, checkpoint path/step and manifest hash. For each verified checkpoint without a matching durable event, append one `checkpoint.saved` with `reconciled: true`. This reconciliation is idempotent. On a successful attempt it happens after `run.started`; a preflight failure defers it. No new event fields, event types or checkpoint files are introduced.

**Optimizer restore:** build a complete `state_dict` in memory from the safetensors and JSON files, with parameter indices defined by our own group order, then call `optimizer.load_state_dict`. The CI matrix (torch 2.10, 2.14, 2.16) proves it holds across versions (test C10).

### 10.5 Resume guarantees
- Tier 0: bit-identical, as in 9.4. This is mandatory and CI-gated.
- After a hard crash, at most the steps since the last checkpoint are recomputed, on the same data in the same order.
- Resume is allowed across environment differences. It emits `resume.env_mismatch` and claims nothing.
- **Chart rule (for M5):** events written after the last checkpoint remain in the log. A new attempt starts at `resumed_from_step`. Readers must let the newest attempt override steps at or above that value.

## 11. Telemetry [MUST]

M3 adds no event types, fields or files.

| Need | Event |
|---|---|
| Training started | `run.started`: `spec_fingerprint`, `resumed_from_step` (null if fresh), `worker_pid`, `device` |
| Metrics | `training.metrics`: `step`, `epoch`, `train_loss`, `val_loss` (when evaluated), `lr`, `grad_norm`, `tokens_per_s`, `tokens_seen`, `nonfinite` |
| Validation | `val_loss` on that step's `training.metrics` (a separate validation-only event cannot exist: `train_loss` and `lr` are required) |
| Checkpoint | `checkpoint.saved` |
| Stop | `run.stopping`, then `run.stopped` (with `final_checkpoint`) |
| Completion / failure | `run.completed` / `run.failed` |
| Control | `control.ack`, `control.completed` (stop, `checkpoint_now`) |
| Memory | `compute.metrics` (`rss_bytes`, `cpu_percent`, `ram_percent`; GPU fields null). **[OPTIONAL]**, only if `psutil` is installed |
| Environment change | `resume.env_mismatch` |
| Lost samples | `telemetry.dropped` |

Not available from M0 and therefore not produced: a per-step event, steps per second (derive from step and timestamp deltas), memory inside metrics. Not emitted in M3: `run.paused`, `run.resumed`, `training.stats`, `inspection.*`.

### 11.1 Writer rules (ADR-0004)
- One writer thread owns `seq` and the file. Bounded queue; flush to the OS every 250 ms; fsync for critical events. Metrics coalesce when the queue is full and are counted in `telemetry.dropped`. Deadline of 10 s for critical events and for any stuck write. After a failed write, never append again.
- **Critical (fsynced):** `run.*`, `checkpoint.saved`, `control.*`, `resume.env_mismatch`, and any `training.metrics` carrying `val_loss`. The last item clarifies ADR-0004 so validation results are never dropped.
- Inside one append, the effect's event comes first and `control.completed` second (journal order, `tests/reference/journal.py`).
- Every attempt begins with `run.started`, except an attempt that fails preflight, which begins with `run.failed`.
- Inside that journal batch, `checkpoint.saved` precedes its command's `control.completed`. The shared append is ordered and durable, not crash-atomic; recovery follows ADR-0003.
- Recovered `control.completed` events follow `run.started` and precede newly read/processed controls. Do not move an acknowledged command file before its reconciliation append is durable.
- A command checkpoint-publication failure has no successful `checkpoint.saved` event. As ADR-0003 requires, report `run.failed` with that command's ID, then `control.completed` with outcome `failed`. This is not a successful/done completion. For unrelated failures, `cmd_id` remains null.
- Timestamps UTC with `Z`. Non-finite values are `null` with `nonfinite: true`.
- **Library mode** (this milestone): a writer failure or stall makes `fit()` raise `E_TELEMETRY_WRITE` within the deadline. It must **not** call `os._exit` (that would kill a notebook kernel) and does not join the stuck thread. The hard-exit timer from ADR-0004 belongs to the M4 worker entry.
- `psutil` is used only for the worker's own `compute.metrics` and the preflight memory warning. Training works identically without it (J-tests). Daemon-side resource monitoring is Rust, M5.

## 12. Failure handling and control

### 12.1 Preflight [MUST]
Metadata, spec and config validate; M1's validation passes **[M3-0]**; dataset exists and verifies; dataset fingerprint matches the config; `model.vocab_size ≥ dataset.vocab_size` (default D-8); window counts satisfy 7.5; `device` is `cpu`; if `psutil` is present, warn when weights + gradients + optimizer state (from the ModelSpec estimates) exceed about 80% of available RAM. Activation memory is not estimated in M3; the benchmark measures it.

### 12.2 Errors

| Code | Cause | Exit code (for M4) | Event |
|---|---|---|---|
| `E_RUN_LOCKED` | Another process holds the run | 40 | None |
| `E_EVENT_LOG_CORRUPT` | Mid-file damage, sequence gap or regression | 21 | None |
| `E_RUN_NOT_FRESH`, `E_RUN_COMPLETED`, `E_CHECKPOINT_NOT_FOUND` when resume has no candidate | API misuse before attempt establishment | 2 | None |
| `E_CONFIG_INVALID`, `E_SPEC_INVALID` | Invalid run files (before the log opens) or failed M1 validation (after) | 2 | After step 4 only |
| `E_SPEC_MISMATCH`, `E_CONFIG_MISMATCH`, `E_DATASET_MISMATCH` | Section 10.4 | 2 | `run.failed` |
| `E_DATASET_MISSING`, `E_DATASET_TOO_SMALL`, `E_DATASET_TOO_LARGE` | Preflight | 2 | `run.failed` |
| `E_CHECKPOINT_NOT_RESUMABLE`, `E_CHECKPOINT_UNSUPPORTED`, `E_CHECKPOINT_MISMATCH`, `E_CHECKPOINT_CORRUPT` for an existing candidate | Latest-candidate verification/preflight (section 10); message identifies candidate and reason | 30 | `run.failed` |
| `E_CHECKPOINT_WRITE` | Disk full or I/O error while saving; temp folder removed; `cmd_id` set if a command caused it | 30 | `run.failed` |
| `E_NONFINITE` | 8.6 | 1 | metrics (`nonfinite`), `run.failed` |
| `E_OUT_OF_MEMORY` | `MemoryError`, or a torch allocation `RuntimeError` recognised by its message (a heuristic). The message advises a smaller batch | 1 | `run.failed` |
| `E_TRAINING` | Any other exception in a step | 1 | `run.failed` (traceback up to 64 KB) |
| `E_TELEMETRY_WRITE` | 11.1 | 20 | Attempted once, best effort |

`run.failed.cmd_id` is set only when carrying out that command is what failed. Failures in any other situation use `null`.

### 12.3 Recovery
- **Process killed:** the next attempt repairs the log, closes open promises (ADR-0003 rules, including proof of success or failure), removes orphan temp folders and resumes from the newest verified checkpoint.
- After repair, the next successful attempt reconciles every verified checkpoint whose matching `checkpoint.saved` event is absent, after `run.started`. Reconciliation is keyed by run identity, path/step and manifest hash and is idempotent. A preflight failure defers reconciliation.
- **Interrupted checkpoint write:** a temp or manifest-less directory is ignored and cleaned. The previous checkpoint stays valid.
- **Partial event log:** the torn tail is kept in `events.torn-<attempt>.bin` and cut (ADR-0004).
- **Missing dataset:** `E_DATASET_MISSING` tells the user to pass `dataset_dir=`, or move the dataset to the stored path.

### 12.4 In-process control
- `control.py` implements ADR-0003's classification, ordering and conflict rules for all four commands and must pass all 20 control vectors. Only stop and `checkpoint_now` are reachable in M3 (pause and resume are wired in M4).
- Stop sequence: `control.ack` → `run.stopping` → leave the loop → checkpoint if requested (reusing a verified checkpoint at the same step) → `checkpoint.saved` if newly published → `run.stopped` plus `control.completed` in one append, in that order. If the stop checkpoint fails, use ADR-0003's `run.failed` with `cmd_id` then failed `control.completed`. A requested `checkpoint_now` with a newly published checkpoint submits `checkpoint.saved` then `control.completed` together via `EventWriter.critical(*events)`. If it reuses a recent checkpoint or is coalesced, apply ADR-0003's no-op ack semantics; do not save twice.
- **Final optimizer-step boundary:** after completing `length.max_steps`, perform one final control drain before terminal completion. Treat the control state as `COMPLETED` for this drain, so observed commands receive the M0 `control.ack` result `rejected` before `run.completed`; do not apply them as `RUNNING` or label them no-ops. They have no `control.completed` because they were not applied. Completion wins and no control-triggered save occurs; the required final checkpoint is reused or saved once by the normal final-checkpoint rule. Commands arriving after this final drain remain unacknowledged in M3's in-process queue. No ordinary event follows `run.completed`.
- **SIGINT:** while `fit()` or `resume()` runs on the main thread, a handler sets a stop flag and is removed afterwards. The loop stops at the next step boundary with `cmd_id: null` and no `control.ack`; the call returns `STOPPED`. A second Ctrl+C restores the previous handler and raises `KeyboardInterrupt` at once with no checkpoint (the guard still restores RNG and settings; log recovery covers the rest). Off the main thread, no handler is installed; use `InProcessControl`.
- No `heartbeat.json` in M3.

## 13. Device abstraction and future GPU support

### 13.1 What M3 builds [MUST]
A small `Runtime` (in `runtime.py`) owns: the device (always CPU), dtype (fp32), thread and determinism settings with restoration, the RNG guard, and a memory query. All code that moves tensors or models uses it. The rules:

- In M3-owned product code, no device or training dtype string literal appears outside `runtime.py`. Existing M1 code and ModelSpec declarations retain their current CPU, fp32, and integer-input contracts and are exempt.
- Checkpoints load to CPU first and then move through `Runtime`.
- `manifest.environment.device` and `run.started.device` come from `Runtime`.
- `rng.json` keeps the empty CUDA list. M3 never initializes CUDA.
- No class hierarchy of "backends". Nothing speculative beyond this.

### 13.2 What M3 must not do
No `cuda` value in schemas, documentation, CLI help or error text beyond "supported devices: cpu". No GPU benchmarks or claims. No dependency on Intel graphics.

### 13.3 Requirements for the future GPU milestone (recorded, not built)
That milestone is complete only when tests cover, on real hardware (your friend's laptop):
1. training, validation and gradient clipping on the device, with device placement of the model, optimizer state and every batch;
2. checkpoint save and load, including loading a checkpoint written on one device onto another;
3. resume, with the CUDA RNG states restored through `rng.json`;
4. reproducibility: a defined Tier 0 equivalent, with its required settings recorded, and a statement of what is not guaranteed;
5. RNG isolation including the CUDA generators and the lazy-seeding behaviour in 9.2;
6. out-of-memory handling and the widening of the `runtime.device` enum (R-1).

## 14. Test plan

All tests use temporary directories, the tiny fixture spec (7,760 parameters) unless stated, and run CPU-only (`CUDA_VISIBLE_DEVICES=""`) on Linux and Windows. "Tier 0" means the conditions in 9.4. Thresholds for loss are set empirically and recorded.

### A. Training correctness
| ID | Test | Expected |
|---|---|---|
| A1 | `x[i] == tokens[s+i]`, `y[i] == tokens[s+i+1]` for several windows | Exact |
| A2 | Train on i.i.d. random tokens for less than one epoch | Loss stays near `ln V`; an off-by-one leak would collapse it |
| A3 | Learnable task: repeating "next = previous + 1" cycle | Loss falls below the recorded threshold; predictions correct |
| A4 | Validation: parameters, gradients, optimizer state, every RNG state, mode and grad flag before and after | Unchanged |
| A5 | Validation with unequal final batch | Equals an independent token-weighted mean |
| A6 | `A=4,B=2` against `A=1,B=8` on identical windows | Loss and gradients equal within 1e-5 |
| A7 | Clipping: large gradients, below-threshold gradients | Post-clip norm equals `max_norm`; reported norm is the pre-clip value; unchanged below the threshold |
| A8 | Ten hand-computed schedule values, including warmup edge and last step | Equal |
| A9 | Parameter groups: tied weight once; decay split by `ndim` | As specified |
| A10 | Injected NaN loss and infinite gradient | No update, `nonfinite` metrics, `run.failed`, no checkpoint; earlier checkpoint resumable |
| A11 | Injected non-finite validation loss | `val_loss: null`, `nonfinite: true`, `run.failed` with `E_NONFINITE`; no `run.completed` or checkpoint |

### B. Sampler
| ID | Test | Expected |
|---|---|---|
| B1 | NumPy implementation against a pure-Python big-integer implementation | Same order |
| B2 | Golden vectors for fixed `(seed, epoch, N)` | Pinned |
| B3 | Result is a permutation; differs by seed and epoch; first-position spread over many epochs is roughly uniform | Pass |
| B4 | Epoch rollover with dropped remainder; `N` too small; `N` above the limit | 7.3 and 7.5 |
| B5 | Memmap length above the limit with allocation calls patched to fail | `E_DATASET_TOO_LARGE`, no allocation |
| B6 | Resume at several `(epoch, cursor)` values | Next batches equal the uninterrupted run |

### C. Checkpoints
| ID | Test | Expected |
|---|---|---|
| C1 | Save, verify, load: weights, optimizer, scheduler, RNG, sampler | Equal |
| C2 | Product `verify` and the reference `checkpoint.violations` on all existing hostile fixtures | Same verdicts |
| C3 | New hostile cases: swapped parameter names, wrong seed, `step > max_steps`, config bytes differ, spec or dataset mismatch | Right code each |
| C4 | RNG round trip (Python 625 integers, PCG64 big integers as strings, torch bytes) | Next draws equal |
| C5 | Weights-only folder to `resume()` | `E_CHECKPOINT_NOT_RESUMABLE` |
| C6 | Orphan `.tmp` and manifest-less directories | Ignored and cleaned |
| C7 | Failure injected at every I/O step of a save | Previous checkpoint usable; nothing half-visible |
| C8 | Retention; crash mid-deletion | Never zero valid checkpoints |
| C9 | Altered manifest environment | `resume.env_mismatch` lists fields; resume proceeds |
| C10 | Optimizer restore on every cell of the version matrix | Identical updates after restore |
| C11 | SGD with and without momentum; empty optimizer file | Round trip |

### D. Tier 0 equivalence (mandatory)
| ID | Test | Expected |
|---|---|---|
| D1 | Uninterrupted N steps (A) against k steps, graceful stop, `resume()` to N (B): weights (`torch.equal`), optimizer state, RNG states, sampler state, per-step losses at `logging.every_steps = 1` | Bit-identical |
| D2 | D1 with dropout above 0; accumulation 2; k exactly on an epoch boundary; k inside warmup; clipping active; momentum SGD | Bit-identical each |
| D3 | D1 with a hard kill after one interval checkpoint (`kill -9`; Windows `Popen.kill`), then `resume()` | Bit-identical to A |
| D4 | Two successive kills and resumes | Bit-identical |
| D5 | The same run twice | Bit-identical |

### E. RNG isolation (mandatory)
| ID | Test | Expected |
|---|---|---|
| E1 | Capture caller states, `fit()` succeeds, compare | Python, NumPy legacy, torch CPU states equal; the next 100 draws equal those of an untouched twin process |
| E2 | Same, with failure injected in preflight, mid-step, and during a checkpoint write | Equal |
| E3 | Same, with a stop request, Ctrl+C, and a second Ctrl+C | Equal |
| E4 | Same around `resume()` | Equal |
| E5 | Run twice from different caller RNG states | Identical training results (the caller's state never leaks in) |
| E6 | Spy: `torch.manual_seed` never called; `torch.cuda.is_initialized()` false afterwards | Pass |
| E7 | Two consecutive runs in one process | Neither affects the other or the caller |
| E8 | Checkpointed RNG equals an uninterrupted run's state at that step | Equal |
| E9 | Caller threading and determinism settings before and after | Equal |
| E10 | Concurrent Trainers on different runs in one process | Second lifecycle fails immediately; process globals are restored by the first |

### F. Events and control
| ID | Test | Expected |
|---|---|---|
| F1 | Every line of a full log validates against `event.v1`; `seq` contiguous; steps increase within an attempt; metrics on the right steps | Pass |
| F2 | `checkpoint.saved` appears after its files and the SHA-256 matches; terminal event last except `control.completed` | Pass |
| F3 | After resume: new attempt starts with `run.started` and the right `resumed_from_step` | Pass |
| F4 | Product writer against all ADR-0004 fixtures, writer-failure modes and kill tests | Same results as the reference |
| F5 | Product control code against the 20 control vectors | Pass |
| F6 | Stop, `checkpoint_now` and Ctrl+C sequences against `journal-vectors.json`, including crashes between records | Same outcomes |
| F7 | Writer failure in library mode | `fit()` raises `E_TELEMETRY_WRITE`; the test process survives |
| F8 | Metrics with `val_loss` survive a full queue | Never dropped |
| F9 | The Rust probe (`eventlog-probe scan strict`) on a real M3 log | `clean`, same last seq (skipped without cargo) |
| F10 | Recovery completions after preflight and after `run.started`; preflight failure defers them | Ordering and retry match ADR-0003; no duplicate completion |
| F11 | Missing checkpoint event after publication, then restart; repeated reconciliation | One matching `checkpoint.saved` with `reconciled: true`; idempotent by run/path/step/manifest hash |
| F12 | `checkpoint_now` event batch and injected publication, writer and retention failures | Saved/completed order and failure outcome match sections 10.3 and 12.2; published checkpoint remains valid |
| F13 | Periodic/final/stop/command triggers at one step and existing exact-step checkpoint | At most one save; verified checkpoint reused; invalid checkpoint never overwritten |
| F14 | Commands in the final-step drain and commands arriving after it | Observed commands are rejected before `run.completed`; later in-process commands remain unacknowledged |

### G. Process and failure
| ID | Test | Expected |
|---|---|---|
| G1 | `resume()` in a fresh process using only the run directory | Works |
| G2 | SIGINT to a subprocess (POSIX); `CTRL_BREAK_EVENT` (Windows) | `STOPPED`, final checkpoint, resumable. Skip with stated reason if Windows cannot do it |
| G3 | Two processes on one run; kill the holder | Second gets `E_RUN_LOCKED`; the lock is free after the kill |
| G4 | Missing dataset, fingerprint mismatch, invalid spec, `device` other than `cpu` | Right errors and event rules |
| G5 | Simulated out-of-memory | `E_OUT_OF_MEMORY` |
| G6 | Corrupt latest checkpoint candidate | `E_CHECKPOINT_CORRUPT` identifies the candidate; no fallback; after the caller quarantines/deletes it, a fresh `resume()` selects and verifies the latest remaining candidate |
| G7 | Disk full during a stop checkpoint | `run.failed` with the command's `cmd_id` |
| G8 | Event log with torn tail, then a corrupt log | Repaired; refused |
| G9 | No checkpoint candidate; completed run; reused Trainer; fresh run after preflight failure | Caller errors write no event/attempt; preflight failure leaves `fit()` retryable |

### H. Device and extensibility
| ID | Test | Expected |
|---|---|---|
| H1 | Schema rejects `cuda`, `mps`, `auto`; accepts `cpu` | Pass |
| H2 | Scan M3-owned product code: no device or training dtype literals outside `training/runtime.py`. Existing M1 code and ModelSpec declarations retain their current CPU, fp32, and integer-input contracts and are exempt. M3 code must use the runtime module for device and training dtype behavior | Pass |
| H3 | `manifest.environment.device` and `run.started.device` equal the runtime's | Pass |
| H4 | Full suite with `CUDA_VISIBLE_DEVICES=""` | Pass |

### I. Regression, packaging, optional dependency
| ID | Test | Expected |
|---|---|---|
| I1 | All existing M0, M1, M2 tests, unmodified | Pass |
| I2 | Hash check over the protected files (section 20); bundled OpenAPI regenerates with no diff | Pass |
| I3 | `import neuronforge` works without torch; `neuronforge.training` without it raises the one clear message | Pass |
| J1 | `psutil` import blocked: training, resume, and all D-tests | Pass; no `compute.metrics` |
| J2 | `psutil` present | `compute.metrics` at metrics steps |

## 15. Benchmark methodology [MUST]

**Purpose:** measure, not assume. No claim that Rust is needed is made without these numbers (ADR-0009).

**Target machine:** your i7-1255U laptop with 16 GB RAM. Run on native Windows and WSL2 and compare only within one environment.

**Workloads:** `milestone_1m` (1,079,280 parameters) at batch 8 and 16, `T=256`; one ~9M-parameter spec built through M1 at batch 4 and 8; a deterministic synthetic text corpus of about 20 MB prepared through M2 with the byte tokenizer. Sizes are chosen to fit 16 GB with margin.

**Protocol:** a fresh process per configuration; 2 warm-up steps, 50 timed steps, 5 repetitions with configurations interleaved; median and inter-quartile range. Laptop-specific controls: plugged in, a fixed power plan, other applications closed, temperature noted. The CPU has performance and efficiency cores and may throttle (U-series, from memory), so thread counts 1, 4 and the PyTorch default are all reported, and the first repetition is reported but not discarded silently.

| Measure | Method |
|---|---|
| Step time and tokens per second | `perf_counter` around the whole step |
| Data-loading overhead | Separate timers for sampling and batch gather; share of step time |
| Event overhead | Null sink against the real writer at `log_every` 1 and 10; queue hand-off p50 and p99; flush and fsync time per critical event |
| Checkpoint save and load | 1M and 9M parameters; total, fsync share, bytes on disk |
| Validation time | Per `eval.batches` |
| Peak memory | Windows peak working set, or POSIX `ru_maxrss` |
| Sampler memory | At about 2^20 and 2^22 windows, extrapolated to the limit |
| Environment record | CPU, cores, RAM, OS, WSL2 memory cap, Python, torch, NumPy versions |

**Decision rule (ADR-0009).** The report states each component's share of step time. A port out of Python is discussed only for our own code that is a significant share and cannot be fixed in Python. Tensor math stays in PyTorch, and checkpoint time is dominated by the disk, which no language change fixes. My proposed bar for keeping the Python event writer: telemetry under 1% of step time at `log_every=10`. That figure is a suggestion, and you decide it from the first measurements.

## 16. ADRs to write (numbers assigned at writing time)
1. Training state and resume boundary (boundary-only checkpoints, per-step metrics, drop-last epochs, attempts, chart rule, no fork).
2. Deterministic data order (hash permutation, golden vectors, size limit).
3. TrainConfig v1 (resolved snapshot, path excluded from fingerprint, CPU-only enums, JSON-only).
4. Library and worker split (no `os._exit` in the library, SIGINT policy, in-process control, pause deferred; the ADR-0004 clarification that `val_loss` metrics are critical).
5. RNG isolation and reproducibility tiers.
6. Telemetry mapping onto `event.v1`.
7. Device abstraction and the future GPU requirements.
8. CPU training loop language decision (after the benchmark).

## 17. Implementation sequence

| Step | Work | Exit criteria |
|---|---|---|
| **M3-0** | Inspection and spikes, no product code (section 19) | Report delivered; blockers resolved |
| M3-1 | `train-config.v1.json`, fixtures, `TrainConfig`, fingerprint | Document tests; contract suite green |
| M3-2 | Sampler and dataset access | A1, B1–B6 |
| M3-3 | Event writer, log repair, journal recovery, control state machine | F4–F6, F8 |
| M3-4 | `runs`: create, open, lock, attempt | G3 and part of G4 |
| M3-5 | `runtime.py` with the RNG guard and settings restoration | E-tests that need no trainer; H2 |
| M3-6 | Optimizer, schedule, step, evaluation, without events or checkpoints | A2–A10, D5 |
| M3-7 | Checkpoint save, verify, load, RNG | C1–C11 |
| M3-8 | `Trainer`: single-use lifecycle, latest-only resume, checkpoint/event reconciliation, stop, failure, process-wide guard | D1–D4, E1–E10, F1–F14, G1, G4–G9 |
| M3-9 | Process-level tests; Tier 1 tolerance; Windows and Linux runs | D3, D4, G2, G3 |
| M3-10 | Benchmark, report, final ADR, guide, `STATUS.md` | Section 15 report committed |

## 18. Requirements and acceptance checklist

| ID | Requirement | Tag | Verified by |
|---|---|---|---|
| R01 | CPU FP32 training of an M1 model on an M2 dataset | MUST | A2, A3, D5 |
| R02 | Schema accepts only `cpu` and `fp32` | MUST | H1 |
| R03 | No device or training dtype literals in M3-owned code outside `runtime.py`; no GPU advertising | MUST | H2, H3, document review |
| R04 | Input and target alignment | MUST | A1, A2 |
| R05 | Deterministic sampler, platform-independent order | MUST | B1–B3 |
| R06 | 2^26-window limit with a guard before allocation | MUST | B4, B5 |
| R07 | AdamW, SGD; two parameter groups; tied weights once | MUST | A9, C10, C11 |
| R08 | Schedules, clipping, accumulation | MUST | A6–A8 |
| R09 | Validation has no side effects and is token-weighted | MUST | A4, A5 |
| R10 | Non-finite training or validation values fail the run cleanly | MUST | A10, A11 |
| R11 | Atomic checkpoint save; manifest last; orphan cleanup | MUST | C6, C7 |
| R12 | Hostile-input verification; latest-only resume with no silent fallback | MUST | C2, C3, G6 |
| R13 | Resumable versus weights-only distinction | MUST | C5 |
| R14 | Tier 0 bit-identical resume | MUST | D1–D5 |
| R15 | Caller RNG untouched on every exit path; one Trainer lifecycle per process | MUST | E1–E10 |
| R16 | Events only through M0 contracts; single durable writer; idempotent checkpoint and journal reconciliation | MUST | F1–F4, F8, F10–F12 |
| R17 | Log repair and deferred journal recovery at startup | MUST | F6, F10, G8 |
| R18 | In-process stop, `checkpoint_now`, Ctrl+C; control vectors pass | MUST | F5, F6, G2 |
| R19 | Failure table implemented with codes and events | MUST | A11, G4–G7, G9 |
| R20 | `run.lock` prevents two workers | MUST | G3 |
| R21 | Library mode never hard-exits the process | MUST | F7 |
| R22 | Core training works without `psutil` | MUST | J1 |
| R23 | `compute.metrics` when `psutil` present | OPTIONAL | J2 |
| R24 | YAML config reading | OPTIONAL | Only if PyYAML already a runtime dependency |
| R25 | Rust can read a real M3 run | MUST | F9, G1 |
| R26 | No change to M0/M1/M2 contracts; additive schema only | MUST | I1, I2 |
| R27 | Benchmark report with the section 15 measurements | MUST | Report in repository |
| R28 | `import neuronforge` free of torch; clear message otherwise | MUST | I3 |
| R29 | ADRs, guide and `STATUS.md` updated | MUST | Review |
| R30 | CUDA, AMP, compile, multi-process loading, pause/resume, CLI, rewind/fork, export | DEFERRED | Absence from the diff |

**Acceptance.** M3 is accepted when: M3-0 is reported and no blocker remains; every MUST requirement is verified; tests pass on Linux (WSL2) and native Windows on this laptop, plus the version matrix for D, C10 and E; the earlier suites pass with no edits to them; no new core dependency was added; and you have reviewed the ADRs. Until the GitHub Actions matrix is green, describe M3 as "implemented, verified locally". I don't know the current state of CI for M0.

## 19. M3-0 inspection checklist (for IDE Claude)

Do this before writing code. Report each answer; stop and ask if any answer in "If different" is a blocker.

### 19.1 M1 interfaces
| # | Question | If different |
|---|---|---|
| 1 | Exact names and signatures of compile, build, initialize and validate | Adapt names; keep the sequence |
| 2 | Does `DecoderLM.forward(ids)` return logits shaped `(B, T, V)`? In this repository, attention implementation is selected by `spec["config"]["attention_impl"]` during `build(spec)`; `forward` accepts only `ids` and has no explicit-attention argument. | Adapt the training step to this API without changing M1. |
| 3 | Does `initialize` use the global torch RNG or its own generator? | Order stays: initialize, then seed |
| 4 | Any non-persistent buffers? Are tied weights tied by `build` or by `initialize`? | Spec says which |
| 5 | Is the model `forward` safe under strict deterministic algorithms on CPU (SDPA and explicit)? | Blocker (spike S2) |
| 6 | M1 exposes dictionary-based config functions (`validate_config(c)` and `compile_spec(config)`); it has no config class. PyYAML is a development dependency only, not a runtime dependency. | M3 defines its own `TrainConfig`; JSON is required and YAML remains optional only if PyYAML becomes an existing runtime dependency. |

### 19.2 M2 interfaces
| # | Question | If different |
|---|---|---|
| 7 | Prepared-dataset object: how to get train and validation memmaps, dtype, vocabulary size, fingerprint | Adapt section 7 |
| 8 | Flat stream or fixed blocks? EOS handling? | Use the block variant in 7 |
| 9 | Does the fingerprint exclude paths and times, and cover tokens, tokenizer and split? Cost of verifying? | **Blocker** if it contains a path |
| 10 | Byte tokenizer vocabulary (257) against model `vocab_size` rule | Adjust D-8 |
| 11 | Is NumPy declared as a dependency, and where? | M3 needs the `torch` extra complete |

### 19.3 Repository and M0
| # | Question | If different |
|---|---|---|
| 12 | Are the M0 schemas, reference models and fixtures present? Run `pytest --collect-only -q tests/test_contracts.py tests/test_crash_recovery.py` and report the collected count and actual test result. The current repository collects 261 tests; `docs/STATUS.md` reports 260 passed, 1 skipped. | Report differences; this spec assumes them |
| 13 | Project layout: where do `runs/` and run-id generation live? | Reuse |
| 14 | Where do canonical-JSON hashing and ULID generation live? | Reuse |
| 15 | Is there a protected-file list or hash test for M0–M2? | Create one for I2 |
| 16 | State of GitHub Actions for the repository | Required before acceptance |

### 19.4 Spikes (throw-away scripts under `tests/probes`, from-memory claims)
| # | Claim to confirm | Method | If false |
|---|---|---|---|
| S1 | `torch.default_generator.manual_seed` seeds only CPU; `torch.manual_seed` would seed CUDA lazily; get/set state restores draws; what `initial_seed()` reports | Small script, with CUDA absent and mocked | Adjust 9.2 |
| S2 | Strict deterministic mode passes with the real M1 model forward and backward on Windows and WSL2 | Run 20 steps | Blocker or `deterministic` caveats |
| S3 | `optimizer.load_state_dict` from our rebuilt state equals continued training, torch 2.10, 2.14, 2.16 | Compare 10 steps | Fall back to direct state assignment |
| S4 | `safetensors` save and load of an empty tensor dict | Try it | Use a placeholder rule |
| S5 | Windows: directory rename with retry; directory fsync raises; `os.replace` over a file a reader has open; `msvcrt.locking` released on kill | Scripts | Adjust 10.3 and lock |
| S6 | Windows: `CTRL_BREAK_EVENT` reaches a Python SIGBREAK handler in a new process group | Script | Skip G2 on Windows with reason |
| S7 | `clip_grad_norm_(params, inf)` returns the unclipped norm and does not scale | Test | Compute norm separately |
| S8 | `numpy.argsort(kind="stable")` on `uint64` matches a pure-Python stable sort on both OSes; no overflow warnings in the vector path | Test | Adjust 7.2 |
| S9 | WSL2 default memory cap on this laptop; peak memory sorting 2^24 windows (extrapolate to 2^26) | Measure | Revisit 7.4 wording |
| S10 | CPU model, core layout and thread behaviour on the i7-1255U; is Tier 0 repeatable with and without pinned affinity? | Run D5 20 times | Add affinity pinning to tests (R-4) |

## 20. Contracts that must not change
- All eleven M0 schemas: `common`, `modelspec`, `event`, `control-command`, `heartbeat`, `run-meta`, `checkpoint-manifest`, `checkpoint-state`, `inspection`, `compile-rpc`, `ws-frame`. Also `openapi.yaml`, the bundled OpenAPI file and `sql/0001_init.sql`.
- ADR-0001 to 0009 text. M3 clarifications go in new ADRs.
- `tests/reference/*`, the fixtures (event streams, control and journal vectors, checkpoint, modelspec, documents) and the golden fingerprint.
- The run-directory layout and file ownership; the checkpoint layout and write order.
- M1: ModelSpec behaviour and public API. M2: dataset format, manifest, fingerprint rules, byte tokenizer (vocabulary 257), the Kaggle feature.
- Core dependencies (`pyproject.toml` runtime list) and the Python 3.12 minimum.
- **Additive only:** `schemas/train-config.v1.json`, its fixtures, and the `train_config.json` row in `docs/formats/run-directory.md`.

## 21. Unresolved risks and decisions

### 21.1 Decisions still open (each has a default; I'll keep it unless you say otherwise)

| ID | Decision | Default |
|---|---|---|
| R-1 | When CUDA ships, widen the `runtime.device` enum within `train-config` v1 (valid v1 documents stay valid) or issue v2 | Widen within v1 while pre-release; v2 after the first public release. Record in the GPU ADR |
| D-2 | `deterministic` default true, `num_threads` unset | Yes. Tier 0 needs 1 thread |
| D-3 | Retention default | Keep all |
| D-4 | Windows span documents, no cross-document mask | Yes |
| D-6 | Weight decay on embeddings | Yes |
| D-7 | Dataset path in `train_config.json`, outside the fingerprint | Yes; the M4 worker may need an override and could amend ADR-0006 |
| D-8 | `model.vocab_size ≥ dataset.vocab_size` allowed (padding) | Yes |
| D-9 | Resume across different torch versions | Allowed with a `resume.env_mismatch` event |

### 21.2 Technical risks

| ID | Risk | Mitigation |
|---|---|---|
| R-2 | M1 or M2 interfaces differ from the assumptions, especially a path-dependent dataset fingerprint | M3-0; blocker rule |
| R-3 | A from-memory PyTorch or OS behaviour is wrong | Spikes S1–S10 |
| R-4 | Tier 0 is flaky on a hybrid-core CPU | Spike S10; pin affinity in tests; Tier 0 is still stated only for same-machine runs |
| R-5 | Strict deterministic mode fails for some M1 operation | Spike S2; `deterministic: false` remains available |
| R-6 | The NumPy legacy global generator is outside the resume guarantee | Documented; M3 never uses it |
| R-7 | Windows file semantics (rename, locking, signals) | Spikes S5, S6; local Windows runs; CI when available |
| R-8 | GitHub Actions state unknown to me | Required before acceptance |
| R-9 | Tier 1 tolerance unknown | Measured in M3-9, then recorded |
| R-10 | Sampler memory at the limit on a 16 GB machine | Guard, benchmark extrapolation, optional `uint32` storage |
| R-11 | Closed event schemas prevent steps/s and memory in metrics | Derived client-side; `compute.metrics` optional; no schema change |
| R-12 | Python event writer overhead is unmeasured | Benchmark decides (ADR 8) |
| R-13 | Time-based checkpoints and heavy checkpoint I/O on laptop storage | Benchmark; `every_minutes` default 0 |
| R-14 | Cross-document attention in windows may bias small-corpus training | Documented default; masking is a later feature |
| R-15 | Future GPU determinism and RNG behaviour are untested | Recorded requirements in 13.3; no claims now |

Nothing here needs an answer before M3-0 starts. The one item I'd settle early is R-1, because it decides how the GPU milestone touches the config schema.
