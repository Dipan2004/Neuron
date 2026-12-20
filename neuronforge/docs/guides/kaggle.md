# Use an attached Kaggle dataset
Status: implemented, not verified on Kaggle. Design: [ADR-0012](../adr/0012-mounted-sources.md).

Attach a dataset or competition to the notebook with **Add Input**. NEURON reads what is attached; it downloads nothing and needs no Kaggle credentials.

## Find a file
```python
from neuronforge.data import kaggle, prepare, open_dataset

for ds in kaggle.datasets():
    print(ds.ref, ds.kind)

ds = kaggle.dataset("someone/movie-reviews")   # or "movie-reviews" if only one dataset has that name
listing = ds.files()
for f in listing.files:
    print(f.relative_path, f.format, f.size)
print(listing.unsupported, listing.skipped, listing.truncated)
```
Only `.txt`, `.jsonl` and `.csv` files are listed. Other files are counted in `unsupported`.

## Look inside
```python
f = ds.file("train/reviews.csv")
print(f.fields())                                  # ['id', 'review', 'label']
print(f.preview(3, text_field="review").records)   # before normalization, each cut to 500 characters
```

## Prepare
```python
config = {
    "v": 1,
    "sources": [f.source(text_field="review")],
    "normalize": {"unicode": "nfc", "newlines": "lf", "strip": True},
    "blank_documents": "skip",
    "malformed_records": "error",
    "tokenizer": {"type": "byte"},
    "split": {"validation_fraction": 0.1, "seed": 1337},
}
manifest = prepare(config, name="reviews")
dataset = open_dataset("/kaggle/working/neuron-datasets/reviews", verify="full")
```
- **Text files** need a document mode instead: `f.source(document="line")`, `"paragraph"` or `"file"`. With `"file"` the whole file is one document and is held in memory.
- **Other CSV delimiters:** `f.source(text_field="review", delimiter="\t")`.
- **Another folder:** `prepare(config, "/kaggle/working/my-folder")`. Its parent must exist.
- **A new version** needs a new name. Nothing is overwritten, and output inside `/kaggle/input` is refused.

The same file with the same options gives the same fingerprint on Kaggle and on your own machine.

## Keep the result
Files in `/kaggle/working` are kept when you save a version of the notebook. They then appear in that version's output.

## Outside Kaggle
Use an ordinary local path in the config. To read a folder laid out like `/kaggle/input`, use `kaggle.datasets(root=folder)`, and pass `input_root=folder` to `prepare` so that it refuses to write there.

## Owner's check in a real notebook
Attach one dataset and one competition, then run this interactively and again as a saved version. It prints only the one variable.
```python
import os, sys
from pathlib import Path
print("run type:", repr(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")), "python:", sys.version)
root = Path("/kaggle/input")
for pattern in ("*", "*/*", "*/*/*"):
    for p in sorted(root.glob(pattern))[:50]:
        print(p, "->", p.resolve() if p.is_symlink() else "", "dir" if p.is_dir() else "file")
import torch; print("torch:", torch.__version__)
```
Then list, preview and prepare a small CSV as above, with `verify="full"`. Record the results in ADR-0012.
