"""M2 end to end: prepare -> publish -> open -> windows. The oracle is independent of the product: byte-tokenizer
streams are the UTF-8 bytes of each document plus 256, assigned by a re-implemented SHA-256 split rule."""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tracemalloc
import unicodedata

import pytest

from neuronforge.data import DataError, open_dataset, prepare, window_counts
from tests.test_contracts import validate
from tests.test_tokenizers import EOS, write_hf

np = pytest.importorskip("numpy")


def config(*sources, tokenizer=None, fraction=0.3, seed=7, unicode="nfc", newlines="lf", strip=True, blank="skip", malformed="error"):
    return {"v": 1, "sources": list(sources), "normalize": {"unicode": unicode, "newlines": newlines, "strip": strip},
            "blank_documents": blank, "malformed_records": malformed, "tokenizer": tokenizer or {"type": "byte"},
            "split": {"validation_fraction": fraction, "seed": seed}}


def lines_source(tmp_path, lines, name="corpus.txt"):
    p = tmp_path / name
    p.write_bytes("\n".join(lines).encode("utf-8"))
    return {"format": "text", "path": str(p), "document": "line"}


def oracle_split(text, seed, fraction):
    d = hashlib.sha256(b"neuronforge-split-v1\0" + str(seed).encode() + b"\0" + text.encode("utf-8")).digest()
    return "validation" if int.from_bytes(d[:8], "big") / 2**64 < fraction else "train"


def oracle_stream(docs, seed, fraction, split):
    out = []
    for d in docs:
        if oracle_split(d, seed, fraction) == split:
            out += list(d.encode("utf-8")) + [256]
    return out


DOCS = [f"document {i}: {'naïve café 日本 🙂 ' * (i % 5)}line" for i in range(60)]


def test_byte_dataset_matches_independent_oracle(tmp_path):
    m = prepare(config(lines_source(tmp_path, DOCS)), tmp_path / "ds")
    validate("dataset-manifest", m)
    d = open_dataset(tmp_path / "ds", verify="full")
    for split in ("train", "validation"):
        want = oracle_stream(DOCS, 7, 0.3, split)
        got = d.tokens(split)
        assert got.dtype == np.dtype("<u2") and got.tolist() == want
        raw = (tmp_path / "ds" / f"{split}.bin").read_bytes()
        assert raw == np.array(want, dtype="<u2").tobytes()
        e = m["splits"][split]
        assert (e["tokens"], e["size"], e["sha256"]) == (len(want), 2 * len(want), hashlib.sha256(raw).hexdigest())
        assert e["documents"] == sum(oracle_split(x, 7, 0.3) == split for x in DOCS)
    assert m["splits"]["train"]["documents"] + m["splits"]["validation"]["documents"] == 60
    assert m["stats"] == {"documents_read": 60, "blank_skipped": 0, "malformed_skipped": 0, "malformed_examples": []}
    assert sorted(os.listdir(tmp_path / "ds")) == ["manifest.json", "train.bin", "validation.bin"]
    assert json.loads((tmp_path / "ds/manifest.json").read_text("utf-8")) == m


def test_split_is_deterministic_leak_proof_and_monotonic(tmp_path):
    docs = DOCS + DOCS[:20]  # exact duplicates
    small = prepare(config(lines_source(tmp_path, docs), fraction=0.2), tmp_path / "a")
    again = prepare(config(lines_source(tmp_path, list(reversed(docs)), "rev.txt"), fraction=0.2), tmp_path / "b")
    big = prepare(config(lines_source(tmp_path, docs, "big.txt"), fraction=0.5), tmp_path / "c")

    def assignment(path):
        d = open_dataset(path)
        out = {}
        for s in ("train", "validation"):
            ids = d.tokens(s).tolist()
            cur = []
            for i in ids:
                if i == 256:
                    out.setdefault(s, set()).add(bytes(cur).decode("utf-8"))
                    cur = []
                else:
                    cur.append(i)
        return out

    a, b, c = assignment(tmp_path / "a"), assignment(tmp_path / "b"), assignment(tmp_path / "c")
    assert a == b  # order-independent
    assert not a["train"] & a["validation"]  # duplicates never straddle the split
    assert a["validation"] <= c["validation"] and c["train"] <= a["train"]  # raising the fraction only moves train -> validation
    assert small["splits"]["validation"]["documents"] == sum(oracle_split(x, 7, 0.2) == "validation" for x in docs)
    assert again["fingerprint"] != small["fingerprint"]  # same documents, different stream order and source bytes


def test_fraction_zero_has_empty_validation_split(tmp_path):
    m = prepare(config(lines_source(tmp_path, DOCS), fraction=0), tmp_path / "ds")
    assert m["splits"]["validation"]["tokens"] == 0 and m["splits"]["validation"]["documents"] == 0
    d = open_dataset(tmp_path / "ds", verify="full")
    assert d.tokens("validation").shape == (0,) and len(d.windows("validation", 8)) == 0


@pytest.mark.parametrize("docs,fraction,match", [
    (["only one document"], 0.3, "no documents in the (validation|train) split"),
    (["", "  ", "\t"], 0, "no documents in the train split"),
])
def test_empty_splits_are_errors(tmp_path, docs, fraction, match):
    with pytest.raises(DataError, match=match):
        prepare(config(lines_source(tmp_path, docs), fraction=fraction, seed=1), tmp_path / "ds")
    assert not (tmp_path / "ds").exists() and [p.name for p in tmp_path.iterdir()] == ["corpus.txt"]


def test_fingerprint_is_content_not_location(tmp_path):
    a = prepare(config(lines_source(tmp_path, DOCS)), tmp_path / "a")
    moved = tmp_path / "moved" / "renamed.txt"
    moved.parent.mkdir()
    shutil.copy(tmp_path / "corpus.txt", moved)
    b = prepare(config({"format": "text", "path": "renamed.txt", "document": "line"}), tmp_path / "b", root=moved.parent)
    assert a["fingerprint"] == b["fingerprint"] and a == b
    assert "path" not in json.dumps(a["sources"])


@pytest.mark.parametrize("change", [
    lambda c: c["split"].update(seed=8),
    lambda c: c["split"].update(validation_fraction=0.31),
    lambda c: c["normalize"].update(strip=False),
    lambda c: c["normalize"].update(unicode="nfkc"),
    lambda c: c.update(malformed_records="skip"),
    lambda c: c["sources"][0].update(document="paragraph"),
])
def test_fingerprint_changes_with_processing(tmp_path, change):
    with_blanks = [x for i, d in enumerate(DOCS) for x in ((d, "") if i % 3 == 2 else (d,))]  # paragraph mode needs separators
    base = config(lines_source(tmp_path, with_blanks + [" ﬁ ligature "]))
    other = copy.deepcopy(base)
    change(other)
    assert prepare(base, tmp_path / "a")["fingerprint"] != prepare(other, tmp_path / "b")["fingerprint"]


def test_fingerprint_changes_with_content_and_is_reproducible(tmp_path):
    a = prepare(config(lines_source(tmp_path, DOCS)), tmp_path / "a")
    a2 = prepare(config(lines_source(tmp_path, DOCS)), tmp_path / "a2")
    b = prepare(config(lines_source(tmp_path, DOCS[:-1] + [DOCS[-1] + "!"], "b.txt")), tmp_path / "b")
    assert a == a2 and a["fingerprint"] != b["fingerprint"]
    for f in ("train.bin", "validation.bin", "manifest.json"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "a2" / f).read_bytes()


def test_normalization_options(tmp_path):
    src = tmp_path / "n.txt"
    src.write_bytes("  Cafe\u0301 \ufb01ne\r\nnext\rline  ".encode())
    s = {"format": "text", "path": str(src), "document": "file"}

    runs = []

    def stream(**kw):
        out = tmp_path / f"out{len(runs)}"
        runs.append(prepare(config(s, fraction=0, **kw), out))
        return bytes(open_dataset(out).tokens("train").tolist()[:-1]).decode()

    raw = "  Cafe\u0301 \ufb01ne\r\nnext\rline  "
    assert stream(unicode="none", newlines="keep", strip=False) == raw
    assert stream(unicode="nfc", newlines="keep", strip=False) == unicodedata.normalize("NFC", raw)
    assert stream(unicode="nfkc", newlines="lf", strip=True) == "Café fine\nnext\nline"


def test_blank_and_malformed_policies(tmp_path):
    jl = tmp_path / "r.jsonl"
    jl.write_bytes(b'{"t": "good one"}\n{"t": "   "}\nnot json\n{"x": 1}\n{"t": "good two"}\n')
    src = {"format": "jsonl", "path": str(jl), "field": "t"}
    m = prepare(config(src, fraction=0, malformed="skip"), tmp_path / "ok")
    assert m["stats"] == {"documents_read": 5, "blank_skipped": 1, "malformed_skipped": 2, "malformed_examples": [
        {"source": 0, "line": 3, "reason": m["stats"]["malformed_examples"][0]["reason"]},
        {"source": 0, "line": 4, "reason": "missing field 't'"}]}
    assert m["stats"]["malformed_examples"][0]["reason"].startswith("invalid JSON")
    assert m["splits"]["train"]["documents"] == 2 and m["sources"][0]["documents"] == 5
    with pytest.raises(DataError, match="line 3: invalid JSON"):
        prepare(config(src, fraction=0, malformed="error"), tmp_path / "e1")
    with pytest.raises(DataError, match="line 2: blank document"):
        prepare(config(src, fraction=0, malformed="skip", blank="error"), tmp_path / "e2")


def test_malformed_examples_are_capped_at_ten(tmp_path):
    jl = tmp_path / "r.jsonl"
    jl.write_bytes(b"bad\n" * 25 + b'{"t": "fine"}\n')
    m = prepare(config({"format": "jsonl", "path": str(jl), "field": "t"}, fraction=0, malformed="skip"), tmp_path / "ds")
    assert m["stats"]["malformed_skipped"] == 25 and len(m["stats"]["malformed_examples"]) == 10


def test_all_three_formats_in_one_dataset(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"para one\nstill one\n\npara two\n")
    (tmp_path / "b.jsonl").write_bytes('{"body": "from jsonl 🙂"}\n'.encode())
    (tmp_path / "c.csv").write_bytes(b'id|review\n1|"from csv"\n')
    srcs = [{"format": "text", "path": "a.txt", "document": "paragraph"}, {"format": "jsonl", "path": "b.jsonl", "field": "body"},
            {"format": "csv", "path": "c.csv", "column": "review", "delimiter": "|"}]
    m = prepare(config(*srcs, fraction=0), tmp_path / "ds", root=tmp_path)
    docs = ["para one\nstill one", "para two", "from jsonl 🙂", "from csv"]
    assert open_dataset(tmp_path / "ds").tokens("train").tolist() == oracle_stream(docs, 7, 0, "train")
    assert [s["documents"] for s in m["sources"]] == [2, 1, 1]
    assert [s["sha256"] for s in m["sources"]] == [hashlib.sha256((tmp_path / p).read_bytes()).hexdigest() for p in ("a.txt", "b.jsonl", "c.csv")]


def test_huggingface_dataset_and_uint32_storage(tmp_path):
    write_hf(tmp_path / "small.json")
    write_hf(tmp_path / "big.json", extra_vocab=70_000)
    src = lines_source(tmp_path, DOCS)
    small = prepare(config(src, tokenizer={"type": "huggingface", "path": "small.json", "eos_token": EOS}, fraction=0), tmp_path / "s", root=tmp_path)
    big = prepare(config(src, tokenizer={"type": "huggingface", "path": "big.json", "eos_token": EOS}, fraction=0), tmp_path / "b", root=tmp_path)
    assert small["splits"]["train"]["dtype"] == "uint16" and big["splits"]["train"]["dtype"] == "uint32"
    assert small["tokenizer"]["eos_id"] == 256 and big["tokenizer"]["eos_id"] == 70_256 and big["tokenizer"]["vocab_size"] == 70_258
    s, b = open_dataset(tmp_path / "s").tokens("train"), open_dataset(tmp_path / "b", verify="full").tokens("train")
    assert b.dtype == np.dtype("<u4") and (b == 70_256).sum() == 60 and (s == 256).sum() == 60
    assert np.array_equal(s[s != 256], b[b != 70_256])  # same byte ids, only EOS differs
    assert big["splits"]["train"]["size"] == 4 * big["splits"]["train"]["tokens"]


def test_tokenizer_out_of_range_ids_are_rejected(tmp_path, monkeypatch):
    from neuronforge.data.tokenizers import ByteTokenizer
    monkeypatch.setattr(ByteTokenizer, "encode_batch", lambda self, texts: [[300] for _ in texts])
    with pytest.raises(DataError, match="id 300 >= vocab_size 257"):
        prepare(config(lines_source(tmp_path, DOCS), fraction=0), tmp_path / "ds")
    assert not (tmp_path / "ds").exists()


# ---- fingerprint: tokenizers library version is provenance, not identity (ADR-0011)
def hf_config(tmp_path, docs=DOCS, tok="tok.json"):
    return config(lines_source(tmp_path, docs), tokenizer={"type": "huggingface", "path": tok, "eos_token": EOS})


@pytest.mark.parametrize("versions", [("0.21.0", "0.23.9"), ("0.22.2", "0.23.3"), ("0.21.4", "0.99.0rc1")])
def test_fingerprint_ignores_tokenizers_library_version(tmp_path, monkeypatch, versions):
    tk = pytest.importorskip("tokenizers")
    write_hf(tmp_path / "tok.json")
    made = []
    for i, v in enumerate(versions):
        monkeypatch.setattr(tk, "__version__", v)  # same tokenizer file, same output, different installed version
        made.append(prepare(hf_config(tmp_path), tmp_path / f"ds{i}", root=tmp_path))
    a, b = made
    assert [a["tokenizer"]["library"]["version"], b["tokenizer"]["library"]["version"]] == list(versions)
    assert a["fingerprint"] == b["fingerprint"]
    for f in ("train.bin", "validation.bin"):
        assert (tmp_path / "ds0" / f).read_bytes() == (tmp_path / "ds1" / f).read_bytes()
    for i in range(2):
        open_dataset(tmp_path / f"ds{i}", verify="full")


def test_fingerprint_still_tracks_tokenizer_and_output(tmp_path, monkeypatch):
    tk = pytest.importorskip("tokenizers")
    write_hf(tmp_path / "tok.json")
    write_hf(tmp_path / "big.json", extra_vocab=10)  # different file, vocab size and EOS id
    monkeypatch.setattr(tk, "__version__", "0.21.0")
    base = prepare(hf_config(tmp_path), tmp_path / "a", root=tmp_path)["fingerprint"]
    monkeypatch.setattr(tk, "__version__", "0.23.9")
    assert prepare(hf_config(tmp_path, tok="big.json"), tmp_path / "b", root=tmp_path)["fingerprint"] != base
    assert prepare(hf_config(tmp_path, docs=DOCS[:-1]), tmp_path / "c", root=tmp_path)["fingerprint"] != base
    # a compatible-looking version that tokenizes differently: different bins -> different fingerprint
    from neuronforge.data.tokenizers import HuggingFaceTokenizer
    real = HuggingFaceTokenizer.encode_batch
    monkeypatch.setattr(HuggingFaceTokenizer, "encode_batch", lambda self, texts: [ids[::-1] for ids in real(self, texts)])
    assert prepare(hf_config(tmp_path), tmp_path / "d", root=tmp_path)["fingerprint"] != base


def test_stored_library_version_is_not_verified_but_identity_is(tmp_path):
    pytest.importorskip("tokenizers")
    write_hf(tmp_path / "tok.json")
    prepare(hf_config(tmp_path), tmp_path / "ds", root=tmp_path)
    mpath = tmp_path / "ds" / "manifest.json"
    good = json.loads(mpath.read_text("utf-8"))
    edited = copy.deepcopy(good)
    edited["tokenizer"]["library"]["version"] = "0.21.0"
    mpath.write_bytes(json.dumps(edited).encode())
    assert open_dataset(tmp_path / "ds", verify="full").manifest["tokenizer"]["library"]["version"] == "0.21.0"
    for key, value in [("sha256", "0" * 64), ("vocab_size", 999), ("eos_id", 1), ("eos_token", "<s>")]:
        bad = copy.deepcopy(good)
        bad["tokenizer"][key] = value
        mpath.write_bytes(json.dumps(bad).encode())
        with pytest.raises(DataError, match="fingerprint mismatch"):
            open_dataset(tmp_path / "ds")


def test_byte_fingerprint_is_pinned(tmp_path):
    # Golden value: guards the identity rule against accidental change on any platform or library version.
    m = prepare(config(lines_source(tmp_path, DOCS)), tmp_path / "ds")
    assert m["fingerprint"] == GOLDEN_BYTE_FINGERPRINT


GOLDEN_BYTE_FINGERPRINT = "sha256:ed04f2f009ff14894c065a943668cc25ed7f527ce59178093afc9bad5d1c3d9e"


# ---- packing at read time
@pytest.mark.parametrize("n,t,windows,tail", [(0, 4, 0, 0), (1, 4, 0, 0), (4, 4, 0, 3), (5, 4, 1, 0), (6, 4, 1, 1), (9, 4, 2, 0), (10, 1, 9, 0), (12, 5, 2, 1)])
def test_window_counts(n, t, windows, tail):
    assert window_counts(n, t) == (windows, tail)
    if n:
        assert 1 + windows * t + tail == n  # first token (never a target) + targets + tail


def test_windows_cover_every_target_once(tmp_path):
    m = prepare(config(lines_source(tmp_path, DOCS), fraction=0), tmp_path / "ds")
    d = open_dataset(tmp_path / "ds")
    tokens = d.tokens("train")
    for T in (1, 7, 64, 256, m["splits"]["train"]["tokens"] - 1, m["splits"]["train"]["tokens"] + 5):
        w = d.windows("train", T)
        targets = []
        for i in range(len(w)):
            win = w[i]
            assert len(win) == T + 1 and np.array_equal(win, tokens[i * T:i * T + T + 1])
            targets += win[1:].tolist()
        assert targets == tokens[1:1 + len(w) * T].tolist() and len(targets) + w.tail_tokens + 1 == len(tokens)
        s = d.summary(T)["splits"]["train"]
        assert (s["windows"], s["tail_tokens"]) == (len(w), w.tail_tokens)
    w = d.windows("train", 64)
    for bad in (-1, len(w), 1.0, True):
        with pytest.raises(IndexError):
            w[bad]
    with pytest.raises(ValueError):
        d.windows("train", 0)


def test_windows_cross_document_boundaries(tmp_path):
    prepare(config(lines_source(tmp_path, ["ab", "cd"]), fraction=0), tmp_path / "ds")
    w = open_dataset(tmp_path / "ds").windows("train", 5)
    assert w[0].tolist() == [97, 98, 256, 99, 100, 256]  # EOS separates; attention may look across it


# ---- publishing and integrity
def test_refuses_to_overwrite_and_needs_a_parent(tmp_path):
    src = lines_source(tmp_path, DOCS)
    (tmp_path / "ds").mkdir()
    with pytest.raises(DataError, match="already exists"):
        prepare(config(src), tmp_path / "ds")
    (tmp_path / "file").write_text("x")
    with pytest.raises(DataError, match="already exists"):
        prepare(config(src), tmp_path / "file")
    with pytest.raises(DataError, match="parent directory"):
        prepare(config(src), tmp_path / "missing" / "ds")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["corpus.txt", "ds", "file"]


def test_failure_midway_leaves_nothing(tmp_path):
    p = tmp_path / "corpus.txt"
    p.write_bytes("\n".join(DOCS).encode() + b"\n\xff\n")
    with pytest.raises(DataError, match="invalid UTF-8"):
        prepare(config({"format": "text", "path": str(p), "document": "line"}), tmp_path / "ds")
    assert [x.name for x in tmp_path.iterdir()] == ["corpus.txt"]


def test_invalid_config_is_rejected_before_any_work(tmp_path):
    bad = config(lines_source(tmp_path, DOCS))
    bad["sequence_length"] = 256
    with pytest.raises(DataError, match="invalid dataset config"):
        prepare(bad, tmp_path / "ds")
    with pytest.raises(DataError, match="cannot read tokenizer"):
        prepare(config(lines_source(tmp_path, DOCS), tokenizer={"type": "huggingface", "path": "nope.json", "eos_token": EOS}), tmp_path / "ds")
    assert not (tmp_path / "ds").exists()


def test_open_dataset_verification_modes(tmp_path):
    prepare(config(lines_source(tmp_path, DOCS)), tmp_path / "ds")
    ds = tmp_path / "ds"
    train = ds / "train.bin"
    data = bytearray(train.read_bytes())
    data[10] ^= 0x01  # same size, different content
    train.write_bytes(bytes(data))
    open_dataset(ds, verify="metadata")  # by design: metadata mode does not read token bytes
    with pytest.raises(DataError, match="sha256"):
        open_dataset(ds, verify="full")
    train.write_bytes(bytes(data[:-2]))
    with pytest.raises(DataError, match="bytes; manifest says"):
        open_dataset(ds)
    train.unlink()
    with pytest.raises(DataError, match="missing"):
        open_dataset(ds)
    with pytest.raises(ValueError):
        open_dataset(ds, verify="quick")


def test_open_dataset_rejects_bad_manifests(tmp_path):
    prepare(config(lines_source(tmp_path, DOCS)), tmp_path / "ds")
    mpath = tmp_path / "ds" / "manifest.json"
    good = json.loads(mpath.read_text("utf-8"))

    def attempt(doc_or_bytes, match):
        mpath.write_bytes(doc_or_bytes if isinstance(doc_or_bytes, bytes) else json.dumps(doc_or_bytes).encode())
        with pytest.raises(DataError, match=match):
            open_dataset(tmp_path / "ds")

    from neuronforge.data.store import dataset_fingerprint as fingerprint
    lying = copy.deepcopy(good)
    lying["splits"]["train"]["tokens"] += 1
    attempt(lying, "fingerprint mismatch")
    lying["fingerprint"] = fingerprint(lying)  # consistent hash, but the file no longer matches
    attempt(lying, "bytes; manifest says")
    with_path = copy.deepcopy(good)
    with_path["sources"][0]["path"] = "/x"
    with_path["fingerprint"] = fingerprint(with_path)
    attempt(with_path, "schema")
    attempt(b'{"format_version": 1, "format_version": 1}', "not strict")
    attempt(b"\xff", "not strict")
    attempt(json.dumps(good).replace('"documents_read": 60', '"documents_read": NaN').encode(), "not strict")
    mpath.unlink()
    with pytest.raises(DataError, match="cannot read"):
        open_dataset(tmp_path / "ds")


def test_reading_tokens_without_numpy_says_which_extra(tmp_path):
    prepare(config(lines_source(tmp_path, DOCS)), tmp_path / "ds")
    code = ("import sys; sys.modules['numpy'] = None\n"
            "from neuronforge.data import open_dataset, DataError\n"
            f"d = open_dataset({str(tmp_path / 'ds')!r}, verify='full')\n"
            "try:\n    d.tokens('train')\nexcept DataError as e:\n    assert 'neuronforge[data]' in str(e)\nelse:\n    raise SystemExit(1)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_prepare_runs_without_numpy_tokenizers_or_torch(tmp_path):
    src = lines_source(tmp_path, DOCS)
    code = ("import sys; sys.modules['numpy'] = None; sys.modules['tokenizers'] = None; sys.modules['torch'] = None\n"
            "from neuronforge.data import prepare\n"
            f"cfg = {config(src)!r}\n"
            f"prepare(cfg, {str(tmp_path / 'ds')!r})")
    subprocess.run([sys.executable, "-c", code], check=True)
    assert open_dataset(tmp_path / "ds", verify="full").tokens("train").tolist() == oracle_stream(DOCS, 7, 0.3, "train")


# ---- streaming
def test_large_file_streams_with_bounded_memory(tmp_path):
    """~24 MB of real text (the repository's LICENSE, repeated): Python heap growth must stay far below the file size."""
    from pathlib import Path
    licence = (Path(__file__).resolve().parents[1] / "LICENSE").read_text("utf-8")
    big = tmp_path / "big.txt"
    with open(big, "w", encoding="utf-8", newline="\n") as f:
        for i in range(2000):
            f.write(f"copy {i}\n{licence}\n")
    size = big.stat().st_size
    assert size > 20_000_000
    tracemalloc.start()
    try:
        m = prepare(config({"format": "text", "path": str(big), "document": "line"}, fraction=0.01), tmp_path / "ds")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 64_000_000 and peak < size * 3, f"peak {peak} for a {size}-byte file"
    expected_tokens = expected_docs = 0
    with open(big, "rb") as f:  # independent count: ASCII text, NFC is a no-op, strip=True, blank lines skipped
        for line in f:
            body = line.rstrip(b"\n").strip()
            if body:
                expected_tokens += len(body) + 1
                expected_docs += 1
    assert m["splits"]["train"]["tokens"] + m["splits"]["validation"]["tokens"] == expected_tokens
    assert m["splits"]["train"]["documents"] + m["splits"]["validation"]["documents"] == expected_docs
    open_dataset(tmp_path / "ds", verify="full")
