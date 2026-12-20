"""open_dataset(path): validated access to a prepared dataset (ADR-0011). Token access needs the `data` extra (NumPy)."""
import hashlib
from pathlib import Path

from neuronforge.contracts import fingerprint, loads_strict, schema_errors
from neuronforge.data.sources import DataError

ITEMSIZE = {"uint16": 2, "uint32": 4}


def dataset_fingerprint(manifest):
    """RFC 8785 sha256 of the manifest without 'fingerprint' and without tokenizer.library. The library version is
    provenance, not identity: compatible versions that produce identical token files give the same fingerprint, while
    different token output still changes it through the split file hashes (ADR-0011)."""
    body = {k: v for k, v in manifest.items() if k != "fingerprint"}
    if isinstance(body.get("tokenizer"), dict):
        body["tokenizer"] = {k: v for k, v in body["tokenizer"].items() if k != "library"}
    return fingerprint(body)


def open_dataset(path, verify="metadata"):
    """verify="metadata": strict JSON, schema, fingerprint, files present with size == tokens * itemsize (cost does not
    grow with the data). verify="full": also re-hash every token file against the manifest."""
    if verify not in ("metadata", "full"):
        raise ValueError("verify must be 'metadata' or 'full'")
    path = Path(path)
    try:
        manifest = loads_strict((path / "manifest.json").read_bytes().decode("utf-8"))
    except OSError as e:
        raise DataError(f"cannot read {path / 'manifest.json'}: {e.strerror}") from None
    except ValueError as e:  # includes UnicodeDecodeError
        raise DataError(f"manifest.json is not strict UTF-8 JSON: {e}") from None
    if errors := schema_errors("dataset-manifest", manifest):
        raise DataError(f"manifest.json: schema: {errors[0][0] or '<root>'}: {errors[0][1]}")
    if manifest["fingerprint"] != dataset_fingerprint(manifest):
        raise DataError("manifest.json: fingerprint mismatch")
    for name, s in manifest["splits"].items():
        f = path / s["file"]
        if f.is_symlink() or not f.is_file():
            raise DataError(f"{s['file']} is missing or not a regular file")
        size = f.stat().st_size
        if size != s["size"] or size != s["tokens"] * ITEMSIZE[s["dtype"]]:
            raise DataError(f"{s['file']} is {size} bytes; manifest says {s['size']} for {s['tokens']} {s['dtype']} tokens")
        if verify == "full":
            with open(f, "rb") as fh:
                if hashlib.file_digest(fh, "sha256").hexdigest() != s["sha256"]:
                    raise DataError(f"{s['file']} sha256 does not match the manifest")
    return Dataset(path, manifest)


class Dataset:
    def __init__(self, path, manifest):
        self.path, self.manifest = Path(path), manifest

    @property
    def fingerprint(self):
        return self.manifest["fingerprint"]

    def tokens(self, split):
        """Read-only little-endian memmap of one split's token stream."""
        try:
            import numpy as np
        except ImportError:
            raise DataError("reading tokens needs: pip install 'neuronforge[data]'") from None
        s = self.manifest["splits"][split]
        dtype = np.dtype(s["dtype"]).newbyteorder("<")
        if s["tokens"] == 0:
            return np.zeros(0, dtype=dtype)  # numpy cannot memmap an empty file
        return np.memmap(self.path / s["file"], dtype=dtype, mode="r", shape=(s["tokens"],))

    def windows(self, split, sequence_length):
        return Windows(self.tokens(split), sequence_length)

    def summary(self, sequence_length=None):
        """Statistics from the manifest; with sequence_length, also window counts and unusable tail tokens."""
        out = {"fingerprint": self.fingerprint, "tokenizer": self.manifest["tokenizer"], "stats": self.manifest["stats"], "splits": {}}
        for name, s in self.manifest["splits"].items():
            entry = {"documents": s["documents"], "tokens": s["tokens"], "max_document_tokens": s["max_document_tokens"]}
            if sequence_length is not None:
                n, tail = window_counts(s["tokens"], sequence_length)
                entry |= {"windows": n, "tail_tokens": tail}
            out["splits"][name] = entry
        return out


def window_counts(tokens, sequence_length):
    """(windows, tail_tokens) for N tokens: window i = tokens[i*T : i*T+T+1]. Token 0 is never a target (no BOS);
    the last N-1-windows*T tokens cannot complete a window and are never targets."""
    if type(sequence_length) is not int or sequence_length < 1:
        raise ValueError("sequence_length must be a positive integer")
    if tokens == 0:
        return 0, 0
    n = (tokens - 1) // sequence_length
    return n, tokens - 1 - n * sequence_length


class Windows:
    """Fixed-length next-token windows over one split, chosen at read time. Adjacent windows share one token,
    so every token after the first is a target exactly once, except the recorded tail. Windows span document
    boundaries: a document's tokens can attend to the previous document across its EOS."""

    def __init__(self, tokens, sequence_length):
        self.tokens, self.sequence_length = tokens, sequence_length
        self.count, self.tail_tokens = window_counts(len(tokens), sequence_length)

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        """Tokens of window i: T + 1 of them; inputs are [:-1], targets [1:]."""
        if type(i) is not int or not 0 <= i < self.count:
            raise IndexError(f"window {i!r} outside [0, {self.count})")
        start = i * self.sequence_length
        return self.tokens[start:start + self.sequence_length + 1]
