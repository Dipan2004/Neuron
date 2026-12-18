# Status: M0, awaiting final review
Updated 18 December 2026. **GitHub Actions has never run on this repository.** "Tested" below means Linux x86-64 on one development machine.

## Implemented and tested
Platform-independent contracts and models.

| Item | Evidence |
|---|---|
| 11 JSON Schemas with valid and invalid examples | `tests/test_contracts.py` |
| OpenAPI and WebSocket v1 drafts, bundled for code generators | Strict TypeScript compiles against the generated types |
| SQL migration | Contract suite |
| Command ordering and conflicts | 20 vectors and an exhaustive small-batch check |
| Command-journal crash recovery, including proof of success and of failure (fixed in this revision) | 27 vectors; model crashed at every byte and between all actions |
| Hostile checkpoint rejection | 11 cases |
| Benchmark with equal workloads | ADR-0009 |
| Apache-2.0 licence | `LICENSE` |

"Models" are small reference programs in `tests/reference`. They test the design. The product code does not exist yet.

## Implemented but not tested on all platforms
Behaviour here depends on the OS. Only Linux has been run.

| Item | Linux | Windows | macOS |
|---|---|---|---|
| Event log repair, writer failure, process death between a terminal event and `control.completed` | Passed | Not run | Not run |
| Detached process survives its parent | Passed | Not run | Not run |
| Bit-identical resume, PyTorch 2.10.0, 2.14.1, 2.16.0 | Passed | Not run | Not run |
| Rust event-log probe | Passed | Not run | Not run |
| CI workflow | Linted; Linux steps run by hand | Not run | Not run |

## Proposed
| Item | Waiting for |
|---|---|
| ADR-0003, 0004, 0006, 0008 (conditionally approved) | Windows and macOS CI, then owner review |
| ADR-0007 (conditionally approved) | The helper, at the start of M5 |
| API contracts | Frozen at the start of M5 |

Approved: ADR-0009. Accepted earlier: ADR-0001, 0002, 0005.

## Not started
M1 to M7+: model engine, data, training, CLI, daemon, Studio. `python/neuronforge` holds only a version string.

## Before M1 can start
1. Push, and confirm every job in GitHub Actions is green.
2. Owner's final review of the ADRs.

## Known gaps
- `train_config.json` gets its schema in M3.
- Versions inside Kaggle's image are unconfirmed.
- The name `neuronforge` is provisional until a final availability and trademark check.
