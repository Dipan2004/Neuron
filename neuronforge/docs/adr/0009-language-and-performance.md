# ADR-0009: Native-performance-first, language-neutral
Status: approved (owner, 18 December 2026), including the roadmap below.

NEURON is a polyglot application, not a Python application with a Rust wrapper. Rust owns the infrastructure. Python is the ML integration layer. Files and schemas are the boundary, so either side can be replaced alone.

## Who owns what
| Component | Language | Reason |
|---|---|---|
| Daemon `neurond`: supervision, job queue, resource monitoring, background services | Rust | Long-lived, concurrent, must outlive the CLI |
| HTTP and WebSocket API | Rust | Many live streams next to file tailing |
| Event-log tailing, indexing, replay; SQLite | Rust | Part of the long-lived concurrent daemon. Selective parsing helps, see below |
| Run-directory scan, import, export, hashing, validation | Rust | Large files and untrusted input |
| Dataset packing and fingerprinting | Python first, then measure in M2 | Tokenizing is already Rust (Hugging Face Tokenizers). Port if our own code is the limit |
| Model construction, training, optimizers, inspection | Python on PyTorch | The work runs in PyTorch's native code |
| Event writer, checkpoint writer, heartbeat | Python, inside the worker, **provisional** | Runs next to live tensors. M3 decides |
| ModelSpec compiler | Python | Extended by Python plugins. One source of truth (ADR-0007) |
| SDK and plugins | Python | The ecosystem is the point |
| CLI | Python (approved in round 2) | Short-lived, thin. Calls the daemon for infrastructure work |
| Tensor kernels | PyTorch and CUDA | Not rewritten |

**C++** only for a native extension or existing library with a measured advantage that Rust bindings cannot give. **Java or another runtime:** no component needs one today, and each would add an install and a toolchain for every user.

## Rule for performance-sensitive subsystems
1. Profile a real workload and name the bottleneck.
2. Benchmark the current implementation.
3. Benchmark the alternative on the same machine and fixtures.
4. Weigh memory, latency, concurrency, maintenance and integration cost.
5. Record the choice and the numbers in an ADR.
6. Keep the interface. The replacement passes the existing fixtures unchanged.

Rust is the default for new infrastructure, so steps 2 and 3 decide *ports*, not first versions.

## Evidence so far
`benchmarks/event_log.py`, 2-core Xeon 2.1 GHz, Linux, Python 3.13, PyTorch 2.14.1, median of 5 runs. Log of 1,000,000 events, 216 MiB. **These are results for specific implementations, not a comparison of language speed.** Compare rows only within one workload.

| Workload | Implementation | Time |
|---|---|---|
| Build every object, check `seq` and `attempt` | Python, standard `json` | 4.25 s |
| | Python, `orjson` (native parser) | 1.29 s |
| | Rust, `serde_json::Value` | 1.42 s |
| Same, and reject duplicate keys at any depth | Python, `json` with hooks | 6.34 s |
| | Rust, custom visitor | 1.35 s |
| Read the envelope, skip payload contents | Rust, `IgnoredAny` | 0.39 s |

Peak memory is 15 to 16 MiB in every row, because all of them stream.

- **For equal work, Rust has no advantage over Python with a native parser.** An earlier version of this ADR credited Rust with a 3.4 times lead. That compared skipping with parsing.
- **The gain comes from doing less work.** Typed, selective parsing is about 3.6 times faster than building everything. It applies to log recovery and the offset index. Metrics rows still need their payload.
- **Strict validation favours Rust here,** about 4.7 times, because Python runs a callback per object.
- Indexing goes to Rust because it lives in the daemon, not because of this table.

Encoding and buffered writing of one event from Python takes 5.2 µs, 0.004% of a 143 ms training step (1.08M parameters, batch 8 x 256, CPU). That leaves out everything likely to matter, so the writer's language stays provisional until M3 measures queue hand-off, buffering, fsync, checkpoint writes and total training overhead.

The Rust probe passes all 11 event-log fixtures unmodified, so the contracts are usable from a second language.

## Roadmap
| Milestone | Scope |
|---|---|
| M1 | Python model engine |
| M2 | Dataset and tokenizer engine |
| M3 | Training engine and checkpoints |
| M4 | CLI and detached workers |
| M5 | Rust daemon, API, WebSockets, Studio integration |
| M6 | Model inspection and visualization |
| M7+ | Advanced research capabilities |

There is no Python server and no later replacement gate. M1 to M4 do not need a Rust toolchain.

**Before any M5 server code:** an API conformance suite that runs against a URL, frozen v1 OpenAPI and WebSocket contracts, and the compile helper working against its documented protocol.

**Before M5 is done:**

- The conformance suite passes against `neurond` on all three OSes.
- The server and compile helper work in an environment where PyTorch is not installed.
- Wheels containing `neurond` are built, installed and started on each supported platform in CI.

## Benchmarks to come
| Metric | Milestone |
|---|---|
| Tokenize and pack throughput | M2 |
| Event writer: queue hand-off, buffering, fsync | M3 |
| Training step with telemetry on and off; checkpoint save and load at 1M and 9M parameters | M3 |
| Compile preview p50 and p95; event replay to many clients | M5 |

Thresholds are set from the first measurement, then guarded against regression on the same machine.
