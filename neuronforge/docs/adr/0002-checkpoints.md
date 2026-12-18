# ADR-0002: Checkpoints are safetensors plus validated JSON
Status: accepted, with amendment C

**Decision.** No pickle in the standard path. PyTorch optimizer state may be read in memory, then is written as `optimizer.safetensors` entries named `<canonical param name>/<slot>` plus `optimizer.json`. V1 supports AdamW and SGD and rejects anything else.

**Write order.** Write all files to `checkpoints/step_N.tmp/`, fsync each, rename the directory, then write `manifest.json` through a temp file and rename. A directory without a valid manifest does not exist to any reader. The `checkpoint.saved` event follows the manifest. If a crash loses that event, the next attempt emits it with `reconciled: true`.

**Loading.** Treat every checkpoint as hostile: closed set of file names, no symlinks, size and sha256 checks, bounded safetensors header, then names, shapes and dtypes checked against ModelSpec before anything is allocated. Hashes prove integrity, not who made the file.

**Resume guarantee.** Bit-identical resume is a CI gate for one environment (fp32, CPU, 1 thread, deterministic algorithms, no AMP or compile). It is not a product promise.

**Evidence.** `tests/probes/test_torch_assumptions.py` passes on torch 2.10.0, 2.14.1 and 2.16.0 (Linux x86-64): resume with dropout is bit-identical using only safetensors and JSON, and safetensors refuses a tied `state_dict`, so canonical names are required. `tests/test_contracts.py` covers 11 corrupted or hostile checkpoints.
