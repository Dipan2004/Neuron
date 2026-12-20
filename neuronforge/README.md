# NEURON
Build models. Train models. Understand models.

A local-first visual LLM engineering framework. **Current state: M2. Models compile and run forward and backward passes; local text, JSONL and CSV become tokenized datasets. Nothing trains yet.** See [docs/STATUS.md](docs/STATUS.md).

```bash
pip install -e ".[dev]"      # add ,torch to also run the PyTorch probes
pytest
```
- `schemas/`: the language-neutral contracts
- `docs/adr/`: decisions and the evidence for them
- `tests/fixtures/`: what any implementation, in any language, must accept or reject

After editing schemas or generators: `python tools/build_fixtures.py && python tools/build_control_vectors.py && python tools/bundle_openapi.py`

Generate API clients from `schemas/openapi.bundled.json`, not from `openapi.yaml`. Generated types do not replace schema validation.

Licensed under [Apache-2.0](LICENSE).
