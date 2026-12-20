# ADR-0008: Supported versions
Status: **conditionally approved** (18 December 2026). Final approval waits on Windows and macOS CI, and a version check inside Kaggle.

`requires-python = ">=3.12"`, `torch>=2.10`, `numpy>=2.0.2`.

| Cell | Python | PyTorch | NumPy | Why |
|---|---|---|---|---|
| floor | 3.12 | 2.10.0 | 2.0.2 | Colab 2026.04 runtime |
| cloud | 3.13 | 2.14.1 | 2.4.6 | Colab's current published package list |
| latest | 3.14 | 2.16.0 | 2.5.5 | Newest on PyPI |

All three pass the full M0 suite on Linux x86-64 CPU with safetensors 0.8.0. CI adds Windows and macOS.

**Why not 3.10 or 3.11.** PyTorch stopped shipping 3.10 wheels with 2.15, and Python 3.10 is past end of life. 3.11 still works with PyTorch, but every Colab runtime listed today (2026.01 onward) is 3.12 or 3.13, so it would be a CI cell with no target environment. Lowering the floor later is easy; raising it breaks users.

**Kaggle.** Its Dockerfile builds on a Colab image dated 27 October 2026. Python and torch inside the Kaggle image were not read directly. Run `python -V; pip show torch` in a notebook to confirm.

**Not supported:** Intel Macs (no PyTorch wheels in this range), free-threaded Python, 32-bit.

**Rules.** Torch is an extra and is never reinstalled when present. Revisit the matrix with each PyTorch minor release. GPU is untested until the CUDA milestone.
