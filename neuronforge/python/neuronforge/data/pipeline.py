"""prepare(config, output): dataset-config.v1 -> published dataset directory (ADR-0011).

Per document: normalize -> blank check -> split (SHA-256 of the normalized text) -> tokenize -> append EOS.
Standard library only: the byte tokenizer path needs neither NumPy nor Hugging Face Tokenizers.
"""
import contextlib
import copy
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unicodedata
import warnings
from array import array
from pathlib import Path

from neuronforge.contracts import schema_errors
from neuronforge.data.sources import DataError, SourceReader
from neuronforge.data.store import dataset_fingerprint
from neuronforge.data.tokenizers import load_tokenizer

SPLITS = ("train", "validation")
FLUSH_CHARS, FLUSH_DOCS = 4_000_000, 4096  # bounds memory per batch regardless of document sizes
TYPECODE = {"uint16": "H", "uint32": next(t for t in "IL" if array(t).itemsize == 4)}
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,98}")  # common.v1 safe_basename
DEFAULT_FOLDER = "neuron-datasets"


def normalize(text, opts):
    if opts["unicode"] != "none":
        text = unicodedata.normalize(opts["unicode"].upper(), text)
    if opts["newlines"] == "lf":
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip() if opts["strip"] else text


def split_of(text, split):
    """Deterministic, order-independent, leak-proof for exact duplicates; raising the fraction only moves docs to validation."""
    digest = hashlib.sha256(b"neuronforge-split-v1\0" + str(split["seed"]).encode() + b"\0" + text.encode("utf-8")).digest()
    return "validation" if int.from_bytes(digest[:8], "big") / 2**64 < split["validation_fraction"] else "train"


class _SplitWriter:
    def __init__(self, path, dtype):
        self.path, self.dtype, self.f = path, dtype, open(path, "wb")
        self.sha, self.tokens, self.documents, self.max_document_tokens = hashlib.sha256(), 0, 0, 0

    def write(self, docs, eos_id, vocab_size):
        out = array(TYPECODE[self.dtype])
        for ids in docs:
            try:
                out.extend(ids)
            except OverflowError:
                raise DataError(f"tokenizer produced an id outside {self.dtype}") from None
            out.append(eos_id)
            self.max_document_tokens = max(self.max_document_tokens, len(ids) + 1)
        if out and max(out) >= vocab_size:
            raise DataError(f"tokenizer produced id {max(out)} >= vocab_size {vocab_size}")
        if sys.byteorder == "big":
            out.byteswap()
        data = out.tobytes()
        self.f.write(data)
        self.sha.update(data)
        self.tokens += len(out)
        self.documents += len(docs)

    def close(self):
        if not self.f.closed:
            self.f.flush()
            os.fsync(self.f.fileno())
            self.f.close()

    def entry(self):
        return {"file": self.path.name, "dtype": self.dtype, "endianness": "little", "tokens": self.tokens,
                "size": self.tokens * array(TYPECODE[self.dtype]).itemsize, "sha256": self.sha.hexdigest(),
                "documents": self.documents, "max_document_tokens": self.max_document_tokens}


def _sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _fsync_dir(path):
    try:  # POSIX makes renames durable this way; Windows cannot open a directory
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _output(output, name, input_root):
    """(output path, input roots it must not overlap). Explicit output, or in a Kaggle notebook
    <working>/neuron-datasets/<name>. Protected: input_root, and the Kaggle input root whenever a notebook is detected."""
    from neuronforge.data import kaggle  # only for the default folder and input root; importing this module does not import it
    env = kaggle.detect()
    inputs = ([env.input_root] if env else []) + ([Path(input_root)] if input_root is not None else [])
    if (output is None) == (name is None):
        raise DataError("give exactly one of output (a path) or name (a folder under the Kaggle working directory)")
    if output is not None:
        return Path(output), inputs
    if not isinstance(name, str) or not SAFE_NAME.fullmatch(name) or ".." in name:
        raise DataError(f"name {name!r} must match {SAFE_NAME.pattern} without '..'", code="E_PATH_INVALID")
    if env is None:
        raise DataError("name= needs a Kaggle notebook; pass output= elsewhere", code="E_KAGGLE_NOT_DETECTED")
    return env.working_root / DEFAULT_FOLDER / name, inputs


def prepare(config, output=None, root=".", *, name=None, input_root=None):
    """Builds the dataset at output (which must not exist) and returns its manifest. Source and tokenizer
    paths in config resolve against root. In a Kaggle notebook, name= instead writes to
    /kaggle/working/neuron-datasets/<name>. Output checks run before any input is read (ADR-0012);
    output may not overlap the Kaggle input folder, nor input_root (pass what you gave kaggle.datasets(root=)).
    Raises DataError; on any failure nothing is published."""
    if errors := schema_errors("dataset-config", config):
        raise DataError("invalid dataset config: " + "; ".join(f"{p or '<root>'}: {m}" for p, m in errors[:5]))
    root = Path(root)
    out, inputs = _output(output, name, input_root)
    real = out.resolve()
    for r in map(Path.resolve, inputs):
        if real.is_relative_to(r) or r.is_relative_to(real):
            raise DataError(f"{out} overlaps the read-only input {r}; choose another folder", code="E_OUTPUT_IN_INPUT")
    if out.exists() or out.is_symlink():
        raise DataError(f"{out} already exists; refusing to overwrite; choose a new name", code="E_OUTPUT_EXISTS")
    if name is not None:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise DataError(f"cannot create {out.parent}: {e.strerror}", code="E_OUTPUT_NOT_WRITABLE") from None
    if not out.parent.is_dir():
        raise DataError(f"parent directory {out.parent} does not exist", code="E_OUTPUT_NOT_WRITABLE")
    try:  # the build folder doubles as the write probe
        tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", suffix=".tmp", dir=out.parent))
    except OSError as e:
        raise DataError(f"cannot write in {out.parent}: {e.strerror}", code="E_OUTPUT_NOT_WRITABLE") from None
    blank, malformed = config["blank_documents"], config["malformed_records"]
    stats = {"documents_read": 0, "blank_skipped": 0, "malformed_skipped": 0, "malformed_examples": []}
    try:
        tok = load_tokenizer(config["tokenizer"], root)
        dtype = "uint16" if tok.vocab_size <= 2**16 else "uint32"
        norm, split = copy.deepcopy(config["normalize"]), copy.deepcopy(config["split"])
        need = 0
        for src in config["sources"]:
            with contextlib.suppress(OSError):  # a missing source is reported when it is opened
                need += os.path.getsize(root / src["path"]) * array(TYPECODE[dtype]).itemsize  # rough: 1 token per byte
        if (free := shutil.disk_usage(out.parent).free) < need:
            warnings.warn(f"{out.parent} has {free} bytes free; the dataset may need about {need}", stacklevel=2)
        with contextlib.ExitStack() as stack:
            writers = {s: _SplitWriter(tmp / f"{s}.bin", dtype) for s in SPLITS}
            for w in writers.values():
                stack.callback(w.close)
            pending, chars = {s: [] for s in SPLITS}, 0

            def flush():
                for s in SPLITS:
                    if pending[s]:
                        writers[s].write(tok.encode_batch(pending[s]), tok.eos_id, tok.vocab_size)
                        pending[s] = []

            sources = []
            for i, src in enumerate(config["sources"]):
                reader = SourceReader(src, root / src["path"])
                with contextlib.closing(reader.records()) as records:
                    for line, text, reason in records:
                        stats["documents_read"] += 1
                        if reason is not None:
                            if malformed == "error":
                                raise DataError(f"source {i} ({src['path']}) line {line}: {reason}")
                            stats["malformed_skipped"] += 1
                            if len(stats["malformed_examples"]) < 10:
                                stats["malformed_examples"].append({"source": i, "line": line, "reason": reason})
                            continue
                        text = normalize(text, norm)
                        if not text.strip():
                            if blank == "error":
                                raise DataError(f"source {i} ({src['path']}) line {line}: blank document")
                            stats["blank_skipped"] += 1
                            continue
                        pending[split_of(text, split)].append(text)
                        chars += len(text)
                        if chars >= FLUSH_CHARS or len(pending["train"]) + len(pending["validation"]) >= FLUSH_DOCS:
                            flush()
                            chars = 0
                sources.append({**{k: v for k, v in src.items() if k != "path"},  # identity is content, never location
                                "sha256": reader.sha256, "size": reader.size, "documents": reader.documents})
            flush()
        entries = {s: w.entry() for s, w in writers.items()}
        if entries["train"]["documents"] == 0:
            raise DataError("no documents in the train split")
        if split["validation_fraction"] > 0 and entries["validation"]["documents"] == 0:
            raise DataError("no documents in the validation split; raise validation_fraction or add documents")
        for s, e in entries.items():  # verify what reached the disk before publishing
            path = tmp / e["file"]
            if path.stat().st_size != e["size"] or _sha256_file(path) != e["sha256"]:
                raise DataError(f"{e['file']} does not match what was written")
        manifest = {"format_version": 1, "kind": "token_dataset", "sources": sources,
                    "processing": {"normalize": norm, "blank_documents": blank, "malformed_records": malformed, "split": split},
                    "tokenizer": tok.identity(), "layout": "eos_terminated_documents", "splits": entries, "stats": stats}
        manifest["fingerprint"] = dataset_fingerprint(manifest)
        if errors := schema_errors("dataset-manifest", manifest):
            raise DataError(f"internal error: manifest violates its schema: {errors[0]}")
        with open(tmp / "manifest.json", "wb") as f:  # written last
            f.write((json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        _fsync_dir(tmp)
        if out.exists() or out.is_symlink():
            raise DataError(f"{out} appeared while preparing; refusing to overwrite")
        os.rename(tmp, out)  # ponytail: exists-check + rename is not one atomic step; see ADR-0011
        _fsync_dir(out.parent)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return manifest
