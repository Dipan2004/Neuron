# NEURON
Build models. Train models. Understand models.

A local-first visual LLM engineering framework. **Current state: M0, contracts and design only. Nothing trains yet.** See [docs/STATUS.md](docs/STATUS.md).

```bash
pip install -e ".[dev]"      # add ,torch to also run the PyTorch probes
pytest
```
- `schemas/`: the language-neutral contracts
- `docs/adr/`: decisions and the evidence for them
- `tests/fixtures/`: what any implementation, in any language, must accept or reject

After editing the generators: `python tools/build_fixtures.py && python tools/build_control_vectors.py`
