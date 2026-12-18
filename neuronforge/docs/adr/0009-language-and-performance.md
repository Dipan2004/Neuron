# ADR-0009: Native-performance-first, language-neutral
Status: policy accepted (owner, 18 December 2026). The roadmap change at the end is **proposed**.

NEURON is a polyglot application, not a Python application with a Rust wrapper. Rust owns the infrastructure. Python is the ML integration layer. Files and schemas are the boundary, so either side can be replaced alone.

## Who owns what
| Component | Language | Reason |
|---|---|---|
| Daemon `neurond`: supervision, job queue, resource monitoring, background services | Rust | Long-lived, concurrent, must outlive the CLI |
| HTTP and WebSocket API | Rust | Many live streams next to file tailing |
| Event-log tailing, indexing, replay; SQLite | Rust | Measured below |
| Run-directory scan, import, export, hashing, validation | Rust | Large files and untrusted input |
| Dataset packing and fingerprinting | Python first, then measure in M2 | Tokenizing is already Rust (Hugging Face Tokenizers). Port if our own code is the limit |
| Model construction, training, optimizers, inspection | Python on PyTorch | The work runs in PyTorch's native code |
| Event writer, checkpoint writer, heartbeat | Python, inside the worker | Needs live tensors; cost measured below |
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
`benchmarks/event_log.py`, 2-core Xeon 2.1 GHz, Linux, Python 3.13, PyTorch 2.14.1, median of 5 runs. Log of 1,000,000 events, 216 MiB.

| Scan and check the log | Time | Peak memory |
|---|---|---|
| Python, standard `json` | 4.03 s | 15 MiB |
| Python, `orjson` (native parser) | 1.27 s | 16 MiB |
| Rust, `serde_json` | 0.37 s | 15 MiB |

Rust is about 11 times faster than plain Python and 3.4 times faster than Python's native-backed parser. Part of that is design: Rust skips payload contents it does not need, while Python builds every object. Memory is equal because all three stream.

| Write one event from Python | 5.2 µs |
|---|---|
| Training step, 1.08M parameters, batch 8 x 256, CPU | 133 ms |
| Share of the step | 0.004% |

**Conclusions.** Indexing belongs in Rust. Moving the event writer would gain nothing measurable. The write figure covers encoding and buffered writing, not fsync or thread hand-off, which M3 measures.

The Rust probe also passes all 11 event-log fixtures unmodified, which is the first proof that the contracts are language-neutral.

## Proposed roadmap change
The approved plan builds a Python server in M5 and replaces it with Rust at the M7 gate. Under this policy that server would be written to be thrown away.

**Proposal: build `neurond` in Rust directly at M5 and drop the Python server and the M7 gate.**

- It does not delay ML work. M1 to M4 stay Python, and the worker runs without a server.
- The contracts it needs exist already.
- Cost: M5 gets larger, contributors need a Rust toolchain, and wheels must be built per platform from M5.
- Kaggle and Colab are unaffected. They use the worker and CLI without a daemon.
- If approved, ADR-0007 changes in one place: `neurond` is the compile helper's first client.

Until this is approved, the M5 and M7 plan from round 2 stands.

## Benchmarks to come
| Metric | Milestone |
|---|---|
| Tokenize and pack throughput | M2 |
| Training step with telemetry on and off; checkpoint save and load at 1M and 9M parameters | M3 |
| Compile preview p50 and p95; event replay to many clients | M5 |

Thresholds are set from the first measurement, then guarded against regression on the same machine.