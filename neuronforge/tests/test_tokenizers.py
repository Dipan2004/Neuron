"""M2 tokenizers. Hugging Face tokenizers are built in code (no download, no training): byte-level BPE with an
empty merge list, so each UTF-8 byte is one token and expected ids can be derived independently."""
import hashlib
import shutil
import subprocess
import sys

import pytest

from neuronforge.data import ByteTokenizer, DataError, HuggingFaceTokenizer, load_tokenizer

EOS = "<|endoftext|>"


def write_hf(path, extra_vocab=0, bos_template=False):
    tk = pytest.importorskip("tokenizers")
    from tokenizers import decoders, models, pre_tokenizers, processors

    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab.update({f"<extra_{j}>": 256 + j for j in range(extra_vocab)})
    tok = tk.Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([EOS, "<s>"])
    if bos_template:
        tok.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", tok.token_to_id("<s>"))])
    tok.save(str(path))
    return path


def gpt2_byte_chars():
    """Independent GPT-2 bytes_to_unicode, to predict ids without asking the library."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    chars, n = {}, 0
    for b in range(256):
        if b in keep:
            chars[b] = chr(b)
        else:
            chars[b] = chr(256 + n)
            n += 1
    return chars


TEXTS = ["hello world", "naïve café", "日本語 🙂", "", "tabs\tand\nnewlines\r\n"]


def test_byte_tokenizer_ids_are_utf8_bytes_and_round_trip():
    t = ByteTokenizer()
    assert (t.vocab_size, t.eos_id) == (257, 256)
    assert t.encode_batch(TEXTS) == [list(s.encode("utf-8")) for s in TEXTS]
    for s in TEXTS:
        assert t.decode(t.encode_batch([s])[0] + [256]) == s
    assert t.identity() == {"type": "byte", "vocab_size": 257, "eos_id": 256}


def test_byte_tokenizer_needs_neither_numpy_nor_tokenizers():
    code = ("import sys; sys.modules['numpy'] = None; sys.modules['tokenizers'] = None\n"
            "from neuronforge.data import load_tokenizer\n"
            "t = load_tokenizer({'type': 'byte'}); assert t.encode_batch(['é']) == [[195, 169]]")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_huggingface_local_file_encodes_without_special_tokens(tmp_path):
    t = HuggingFaceTokenizer(write_hf(tmp_path / "tokenizer.json", bos_template=True), EOS)
    vocab = {c: i for i, c in enumerate(sorted(gpt2_byte_chars().values()))}
    chars = gpt2_byte_chars()
    expected = [[vocab[chars[b]] for b in s.encode("utf-8")] for s in TEXTS]
    assert t.encode_batch(TEXTS) == expected  # the <s> template is not applied: NEURON adds EOS itself
    assert (t.eos_id, t.vocab_size) == (256, 258)
    for s in TEXTS:
        assert t.decode(t.encode_batch([s])[0]) == s


def test_huggingface_identity_is_content_not_location(tmp_path):
    a = write_hf(tmp_path / "tokenizer.json")
    moved = tmp_path / "elsewhere" / "renamed.json"
    moved.parent.mkdir()
    shutil.copy(a, moved)
    ida, idb = HuggingFaceTokenizer(a, EOS).identity(), HuggingFaceTokenizer(moved, EOS).identity()
    assert ida == idb
    assert ida["sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()
    import tokenizers
    assert ida["library"] == {"name": "tokenizers", "version": tokenizers.__version__}
    other = write_hf(tmp_path / "other.json", extra_vocab=3)
    assert HuggingFaceTokenizer(other, EOS).identity()["sha256"] != ida["sha256"]


def test_load_tokenizer_resolves_against_root(tmp_path):
    write_hf(tmp_path / "tokenizer.json")
    t = load_tokenizer({"type": "huggingface", "path": "tokenizer.json", "eos_token": EOS}, root=tmp_path)
    assert t.eos_id == 256


@pytest.mark.parametrize("setup,match", [
    (lambda p: None, "cannot read tokenizer"),
    (lambda p: p.write_text("{not json", "utf-8"), "cannot load tokenizer"),
    (lambda p: p.write_text('{"version": "1.0"}', "utf-8"), "cannot load tokenizer"),
    (lambda p: p.write_bytes(b"\xff\xfe"), "cannot load tokenizer"),
])
def test_huggingface_load_failures(tmp_path, setup, match):
    pytest.importorskip("tokenizers")
    p = tmp_path / "tokenizer.json"
    setup(p)
    with pytest.raises(DataError, match=match):
        HuggingFaceTokenizer(p, EOS)


def test_huggingface_missing_eos_token(tmp_path):
    with pytest.raises(DataError, match="has no token '<eos>'"):
        HuggingFaceTokenizer(write_hf(tmp_path / "t.json"), "<eos>")


def test_huggingface_without_library_gives_install_hint(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    with pytest.raises(DataError, match=r"neuronforge\[hf-tokenizers\]"):
        HuggingFaceTokenizer(tmp_path / "t.json", EOS)


def test_unsupported_tokenizers_api_is_a_clear_data_error(tmp_path, monkeypatch):
    """tokenizers 1.0 reworked its bindings: Tokenizer lost encode_batch, token_to_id, get_vocab and decode."""
    import types
    reworked = types.ModuleType("tokenizers")
    reworked.__version__ = "1.0.0"
    reworked.Tokenizer = type("Tokenizer", (), {"from_str": staticmethod(lambda s: None), "save": lambda self, p: None})
    monkeypatch.setitem(sys.modules, "tokenizers", reworked)
    with pytest.raises(DataError, match=r"tokenizers 1\.0\.0 is not supported; install 'tokenizers>=0\.21,<1'"):
        HuggingFaceTokenizer(tmp_path / "t.json", EOS)


def test_huggingface_encode_failure_is_a_data_error(tmp_path):
    t = HuggingFaceTokenizer(write_hf(tmp_path / "t.json"), EOS)
    with pytest.raises(DataError, match="tokenizer failed"):
        t.encode_batch([None])
