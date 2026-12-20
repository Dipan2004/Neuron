# ADR-0010: Model engine (M1)
Status: accepted (owner approved the M1.0 report, 18 December 2026).

**Pipeline.** Config → `spec.validate_config` → `spec.compile_spec` → ModelSpec → `model.build` (validate spec, construct, initialize, check) → forward. `spec.py` imports no torch (ADR-0007). `model.py` needs the `torch` extra.

**Decisions.**
- **No compiler defaults.** Every `config` field of `modelspec.v1.json` is required. Presets belong outside the compiler (UI, CLI).
- **Rules beyond the schema** (`E_CONFIG_INVALID`, dotted paths relative to `config`): `num_heads` divides `hidden_size`; RMSNorm has no bias; LayerNorm `bias=true` requires `elementwise_affine=true`. Field names are the schema's; nothing was added.
- **Closed component registry.** `spec.COMPONENTS` declares the parameters of each component, and `model.MODULES` maps each graph node type to its torch class. The topology is fixed (pre-norm GPT). No generated code, no plugins yet.
- **A spec is accepted only if it is a valid document and this compiler would emit it.** `validate_spec` runs these checks in order:
  1. The spec is an object, and `schema_version` is the integer 1 (`true` is rejected).
  2. The whole document validates against `modelspec.v1.json`, including `compiler`, `init` and `fingerprint`.
  3. `init.policy` is known and `init.seed` equals `config.seed`.
  4. The fingerprint is recomputed and must match.
  5. `structure(spec) == structure(compile_spec(spec.config))`, where `structure` drops `compiler` and `fingerprint`.

  A correct fingerprint proves nothing alone, because anyone can re-hash a malformed document. Compiler metadata is validated but not compared, so other conforming producers are accepted. Every failure is a `SpecError`. The schemas ship inside the wheel (`neuronforge/schemas`), which makes `jsonschema` a runtime dependency. The validator is built lazily, so `compile_spec` never imports it.
- **`check(model, spec)` after every build:** parameter names in spec order, shapes, dtype fp32, trainable flags, aliases are the same `Parameter` object, no unregistered parameters, `state_dict` keys, buffers (none), module type at every module node.
- **Tied embeddings:** `lm_head.weight` *is* `tok_emb.weight`. It appears once in `params` (as an alias) and once in `param_count`.
- **Dropout:** after the embedding sum, on attention weights, and on each residual branch. Attention dropout is passed to SDPA as 0 outside training.

**Initialization policy `neuron_gpt_v1`.** GPT-2 style. It is a reasonable default for small decoders, not a claim of optimality.

| init_role | Value |
|---|---|
| embedding, linear | N(0, 0.02) |
| linear_residual_out | N(0, 0.02 / √(2 · num_layers)). Each block adds two branches to the residual stream; scaling their output projections keeps its variance from growing with depth |
| bias | 0 |
| norm_weight | 1 |

Draws come from a local `torch.Generator` seeded with `init.seed`, one tensor at a time in ModelSpec `params` order. Aliases are not entries, so a tied tensor is drawn once. Module construction runs under `torch.random.fork_rng`, so `build` does not consume the caller's global RNG. Results are bit-identical for one seed on one PyTorch version. They are not promised across versions.

**Not decided here.** Other positional encodings, activations and init policies need a ModelSpec schema change (enums, and a way to choose `init.policy`, which the compile RPC cannot yet carry).
