# ADR-0007: Compile-preview helper
Status: **conditionally approved** (18 December 2026). Final approval waits on the helper itself, built and tested at the start of M5.

**Decision.** The Rust daemon `neurond` starts `python -m neuronforge.compile_helper` and talks JSON lines over stdin and stdout (`compile-rpc.v1.json`). Methods: `hello`, `compile`, `shutdown`.

**How duplication is avoided.** The server owns transport only. It validates the RPC envelope, then forwards `spec` **as the original bytes** (`serde_json::value::RawValue`). It never computes counts, estimates, defaults or fingerprints. If it needs a number, it reads a field from `estimates`.

- Component plugins run in the helper, never inside the daemon.
- `hello` returns protocol, compiler and ModelSpec versions. A mismatch is a clear error, not a guess.
- One request at a time. While one runs, the server keeps only the newest waiting config, since a preview is worthless once the slider has moved.
- Timeout 5 s, then kill and restart with backoff. Three failures in a row turn previews off with a visible error; training is unaffected.
- The helper duplicates the real stdout for replies and points `sys.stdout` at stderr, so a plugin's `print` cannot corrupt the stream.
- Invalid configs are normal results: `E_CONFIG_INVALID` with a path per field.
- No torch import, which keeps start-up fast. Timings are unmeasured.

## Wire protocol, version 1
One JSON object per line, UTF-8, ended by LF, at most 8 MiB. `>` is the daemon, `<` is the helper.

```text
> {"v":1,"id":1,"method":"hello","params":{}}
< {"v":1,"id":1,"result":{"protocol":1,"compiler_version":"0.1.0","modelspec_version":1}}
> {"v":1,"id":2,"method":"compile","params":{"config":{"hidden_size":256,"num_heads":3}}}
< {"v":1,"id":2,"error":{"code":"E_CONFIG_INVALID","message":"...","fields":[{"path":"num_heads","message":"3 does not divide 256"}]}}
> {"v":1,"id":3,"method":"shutdown","params":{}}
< {"v":1,"id":3,"result":{"bye":true}}
```

- `hello` comes first. The helper answers every request once, in order, with the same `id`.
- A line that cannot be parsed gets `id: null` and `E_PARSE`. An oversized line gets `E_FRAME_TOO_LARGE`, and the helper then exits, because it has lost its place in the stream.
- End of input means shut down. Any other exit is a crash.
- Schema: `schemas/compile-rpc.v1.json`. Examples: `tests/fixtures/documents/compile-rpc.json`.

**Rejected.** PyO3 (puts plugin crashes and the GIL in the daemon), a Rust port of the compiler (two sources of truth), one process per request (interpreter start-up on every slider move).
