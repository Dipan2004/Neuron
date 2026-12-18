# ADR-0007: Compile-preview helper
Status: proposed (question 4)

**Decision.** The server, Python or Rust, starts `python -m neuronforge.compile_helper` and talks JSON lines over stdin and stdout (`compile-rpc.v1.json`). Methods: `hello`, `compile`, `shutdown`.

**How duplication is avoided.** The server owns transport only. It validates the RPC envelope, then forwards `spec` **as the original bytes** (in Rust, `serde_json::value::RawValue`). It never computes counts, estimates, defaults or fingerprints. If it needs a number, it reads a field from `estimates`.

- **The Python server uses the helper too, from M5.** The seam is then exercised long before Rust, and component plugins never run inside the server.
- `hello` returns protocol, compiler and ModelSpec versions. A mismatch is a clear error, not a guess.
- One request at a time. While one runs, the server keeps only the newest waiting config, since a preview is worthless once the slider has moved.
- Timeout 5 s, then kill and restart with backoff. Three failures in a row turn previews off with a visible error; training is unaffected.
- The helper duplicates the real stdout for replies and points `sys.stdout` at stderr, so a plugin's `print` cannot corrupt the stream.
- Invalid configs are normal results: `E_CONFIG_INVALID` with a path per field.
- No torch import, which keeps start-up fast. Timings are unmeasured.

**Rejected.** PyO3 (puts plugin crashes and the GIL in the daemon), a Rust port of the compiler (two sources of truth), one process per request (interpreter start-up on every slider move).
