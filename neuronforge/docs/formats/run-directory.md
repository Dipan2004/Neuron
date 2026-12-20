# Run directory, `run_format: 1`
```text
runs/run_001/
├── metadata.json            run-meta.v1           immutable
├── spec.json                modelspec.v1          immutable
├── train_config.json        schema arrives in M3  immutable
├── run.lock                 OS lock, no content
├── events.jsonl             event.v1 per line     append-only
├── heartbeat.json           heartbeat.v1          replaced every 2 s
├── control/{tmp,commands,done}/<cmd_id>.json      control-command.v1
├── checkpoints/step_000100/                       checkpoint-manifest.v1 + checkpoint-state.v1
├── inspections/insp_001/{request,result}.json     inspection.v1
└── logs/worker.log
```
| Path | Only writer |
|---|---|
| metadata, spec, train config | Whoever creates the run |
| events, heartbeat, checkpoints, lock, `control/done` | Training worker |
| `control/tmp`, `control/commands` | Clients. The worker moves files out |
| `inspections/<id>/request.json` / `result.json` | Server / inspection worker |

**JSON rules.** UTF-8, LF, no NaN or Infinity (encode as `null` with `nonfinite: true`), no duplicate keys, UTC timestamps ending in `Z`. Integers above 2^53 are decimal strings.

**Compatibility.** Event readers ignore unknown types and members. Writers must match the schema exactly. Every other document is closed: a new member means a new version. Unknown major versions are refused, not guessed.

**Fingerprint.** `sha256` of the RFC 8785 canonical JSON without the `fingerprint` member. Plain `json.dumps` is not equivalent: Python writes `1e-05` where RFC 8785 requires `0.00001`.

**Importing a zip.** Reject absolute paths, `..`, symlinks and oversized archives. Set `trust: imported`. Never install a plugin an imported config names.
