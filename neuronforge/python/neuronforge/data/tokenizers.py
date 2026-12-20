"""Tokenizers (ADR-0011). Interface: encode_batch(texts) -> list[list[int]], decode(ids), eos_id, vocab_size,
identity() -> the manifest's tokenizer object. Encoding never adds special tokens; prepare appends EOS itself."""
import hashlib
from pathlib import Path

from neuronforge.data.sources import DataError


class ByteTokenizer:
    """IDs 0-255 are UTF-8 bytes, 256 is EOS. Vocabulary 257. Not byte-level BPE: no merges, no dependencies."""

    vocab_size, eos_id = 257, 256

    def encode_batch(self, texts):
        return [list(t.encode("utf-8")) for t in texts]

    def decode(self, ids):
        return bytes(i for i in ids if i != self.eos_id).decode("utf-8", errors="replace")

    def identity(self):
        return {"type": "byte", "vocab_size": 257, "eos_id": 256}


class HuggingFaceTokenizer:
    """A local tokenizer.json, read from disk only: nothing is ever downloaded."""

    def __init__(self, path, eos_token):
        try:
            import tokenizers
        except ImportError:
            raise DataError("huggingface tokenizers need: pip install 'neuronforge[hf-tokenizers]'") from None
        if not all(hasattr(tokenizers.Tokenizer, m) for m in ("encode_batch", "token_to_id", "get_vocab", "decode")):
            # tokenizers 1.0 reworked its Python bindings and dropped these methods
            raise DataError(f"tokenizers {tokenizers.__version__} is not supported; install 'tokenizers>=0.21,<1'")
        path = Path(path)
        try:
            data = path.read_bytes()
        except OSError as e:
            raise DataError(f"cannot read tokenizer {path}: {e.strerror}") from None
        try:
            self._tok = tokenizers.Tokenizer.from_str(data.decode("utf-8"))
        except Exception as e:  # tokenizers raises a bare Exception for malformed files
            raise DataError(f"cannot load tokenizer {path}: {str(e)[:200]}") from None
        eos_id = self._tok.token_to_id(eos_token)
        if eos_id is None:
            raise DataError(f"tokenizer {path} has no token {eos_token!r}")
        self.eos_id = eos_id
        self.vocab_size = max(self._tok.get_vocab(with_added_tokens=True).values()) + 1  # ids need not be contiguous
        self._identity = {"type": "huggingface", "sha256": hashlib.sha256(data).hexdigest(), "vocab_size": self.vocab_size,
                          "eos_token": eos_token, "eos_id": eos_id, "library": {"name": "tokenizers", "version": tokenizers.__version__}}

    def encode_batch(self, texts):
        try:
            return [e.ids for e in self._tok.encode_batch(texts, add_special_tokens=False)]
        except Exception as e:
            raise DataError(f"tokenizer failed: {str(e)[:200]}") from None

    def decode(self, ids):
        return self._tok.decode(list(ids), skip_special_tokens=False)

    def identity(self):
        return dict(self._identity)


def load_tokenizer(config, root="."):
    """config: the dataset config's tokenizer object. Relative paths resolve against root."""
    if config["type"] == "byte":
        return ByteTokenizer()
    return HuggingFaceTokenizer(Path(root) / config["path"], config["eos_token"])
