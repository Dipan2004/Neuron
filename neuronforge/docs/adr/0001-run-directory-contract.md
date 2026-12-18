# ADR-0001: The run directory is the interchange contract
Status: accepted (round 2)

**Decision.** Workers write files. Anything can supervise them, index them, or copy them between machines. SQLite is an index that can be rebuilt from run directories.

- `metadata.json` is written once and never changes. Live state is derived from `events.jsonl` and `heartbeat.json`.
- Each file has exactly one writer. See the table in [run-directory.md](../formats/run-directory.md).
- `CRASHED` and `LOST` are conclusions drawn by a supervisor. They live in SQLite and the API, never in the run directory, because a dead worker cannot write and nobody else may.

**Consequence.** Kaggle support is "zip the directory, import it". A Rust daemon needs no knowledge of Python objects.
