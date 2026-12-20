"""Kaggle mounted datasets (ADR-0012): detection, discovery, paths, preview, output and full preparation.

Numbers in comments are the spec's test numbers. Every mount is a tmp_path tree: nothing here touches the real
/kaggle or the network. Symlink and FIFO tests skip where the OS does not allow them; they must run on Linux.
"""
import builtins
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from neuronforge.data import DataError, kaggle, open_dataset, pipeline, prepare, preview
from neuronforge.data.sources import SourceReader
from tests.test_data_pipeline import config

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def outside(tmp_path, monkeypatch):
    """Default: not a notebook, and never the real /kaggle."""
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(kaggle, "INPUT_ROOT", tmp_path / "kaggle" / "input")
    monkeypatch.setattr(kaggle, "WORKING_ROOT", tmp_path / "kaggle" / "working")


@pytest.fixture
def mount(monkeypatch):
    """A detected notebook; returns the input root."""
    kaggle.INPUT_ROOT.mkdir(parents=True)
    kaggle.WORKING_ROOT.mkdir()
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    return kaggle.INPUT_ROOT


def put(path, data=b"x\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


def symlink(target, link):
    try:
        os.symlink(target, link, target_is_directory=Path(target).is_dir())
    except OSError:
        if os.name != "nt":
            raise
        pytest.skip("creating symlinks on Windows needs extra rights")


def fails(code, call, *args, **kwargs):
    with pytest.raises(DataError) as e:
        call(*args, **kwargs)
    assert e.value.code == code and str(e.value).startswith(code + ": "), str(e.value)
    return str(e.value)


def snapshot(root):
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None)
            for p in sorted(root.rglob("*"))}


TEXTS = [f"review {i}: naïve 日本 " + "word " * (i % 7) + "end" for i in range(40)]
FILES = {
    "a.txt": "\n".join(TEXTS) + "\n",
    "b.jsonl": "".join(json.dumps({"id": i, "review": t}) + "\n" for i, t in enumerate(TEXTS)),
    "c.csv": "id,review\n" + "".join(f'{i},"{t}"\n' for i, t in enumerate(TEXTS)),
}
OPTIONS = {"a.txt": {"document": "line"}, "b.jsonl": {"text_field": "review"}, "c.csv": {"text_field": "review"}}


# ---- detection
@pytest.mark.parametrize("value", ["Interactive", "Batch", "SomethingNew"])  # 1
def test_detected_for_any_run_type(mount, monkeypatch, value):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", value)
    env = kaggle.detect()
    assert (env.run_type, env.input_root, env.working_root) == (value, kaggle.INPUT_ROOT, kaggle.WORKING_ROOT)


def test_not_detected(mount, monkeypatch):  # 2, 3
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE")
    assert kaggle.detect() is None
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "")
    assert kaggle.detect() is None
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    kaggle.WORKING_ROOT.rmdir()
    assert kaggle.detect() is None


def test_nothing_attached(mount):  # 4
    assert kaggle.datasets() == []
    mount.rmdir()
    assert kaggle.datasets() == []


def test_outside_kaggle_needs_a_root(tmp_path):  # 5, 6
    assert "root=" in fails("E_KAGGLE_NOT_DETECTED", kaggle.datasets)
    fails("E_KAGGLE_NOT_DETECTED", kaggle.dataset, "x")
    put(tmp_path / "m" / "reviews" / "a.txt")
    assert [d.ref for d in kaggle.datasets(root=tmp_path / "m")] == ["reviews"]
    assert kaggle.dataset("reviews", root=tmp_path / "m").file("a.txt").size == 2
    fails("E_SOURCE_NOT_FOUND", kaggle.datasets, root=tmp_path / "missing")


def test_import_does_not_load_kaggle():  # 7
    code = "import sys, neuronforge, neuronforge.data; assert 'neuronforge.data.kaggle' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_kaggle_secrets_never_appear(mount, monkeypatch):  # 8
    for name in ("KAGGLE_KEY", "KAGGLE_USERNAME", "KAGGLE_USER_SECRETS_TOKEN"):
        monkeypatch.setenv(name, "s3cr3t-token")
    put(mount / "datasets" / "o" / "reviews" / "a.txt", FILES["a.txt"])
    ds = kaggle.dataset("reviews")
    f = ds.file("a.txt")
    seen = [repr(kaggle.detect()), repr(ds), repr(ds.files()), repr(f), fails("E_DATASET_NOT_FOUND", kaggle.dataset, "nope"),
            fails("E_SOURCE_NOT_FOUND", ds.file, "nope.txt"), json.dumps(prepare(config(f.source(document="line")), name="r"))]
    assert "s3cr3t-token" not in "".join(seen)


# ---- discovery
def test_three_layouts(mount):  # 9
    put(mount / "datasets" / "alice" / "reviews" / "a.csv")
    put(mount / "competitions" / "titanic" / "train.csv")
    put(mount / "flat" / "x.txt")
    put(mount / "stray.txt")
    assert [(d.ref, d.kind) for d in kaggle.datasets()] == [("alice/reviews", "dataset"), ("competitions/titanic", "competition"), ("flat", "unknown")]
    assert kaggle.dataset("reviews").ref == "alice/reviews" and kaggle.dataset("titanic").kind == "competition"


@pytest.mark.parametrize("group, file", [("datasets", "x.txt"), ("datasets", "train/x.txt"), ("competitions", "x.txt")])  # 10
def test_flat_dataset_named_like_a_group(mount, group, file):
    put(mount / group / file)
    put(mount / group / "deep" / "er" / "y.txt")
    assert [(d.ref, d.kind) for d in kaggle.datasets()] == [(group, "unknown")]
    assert [f.relative_path for f in kaggle.dataset(group).files().files] == sorted([file, "deep/er/y.txt"])


def test_ambiguous_slug(mount):  # 11
    put(mount / "datasets" / "a" / "news" / "x.txt")
    put(mount / "datasets" / "b" / "news" / "x.txt")
    message = fails("E_DATASET_AMBIGUOUS", kaggle.dataset, "news")
    assert "a/news" in message and "b/news" in message
    assert kaggle.dataset("b/news").ref == "b/news"
    assert "a/news" in fails("E_DATASET_NOT_FOUND", kaggle.dataset, "c/news")


def test_symlinked_datasets(mount, tmp_path):  # 12
    put(mount / "datasets" / "alice" / "reviews" / "a.txt")
    put(tmp_path / "outside" / "secret.txt")
    symlink(mount / "datasets" / "alice" / "reviews", mount / "reviews")
    symlink(tmp_path / "outside", mount / "escape")
    assert [d.ref for d in kaggle.datasets()] == ["alice/reviews"]


def test_listing_is_sorted_with_sizes(mount):  # 13, 15
    put(mount / "d" / "z.TXT", b"12345")
    put(mount / "d" / "sub" / "b.Jsonl", b"{}")
    put(mount / "d" / "sub" / "deep" / "c.CSV", b"")
    (mount / "empty").mkdir()
    listing = kaggle.dataset("d").files()
    assert [(f.relative_path, f.format, f.size) for f in listing.files] == [("sub/b.Jsonl", "jsonl", 2), ("sub/deep/c.CSV", "csv", 0), ("z.TXT", "text", 5)]
    assert not listing.truncated
    empty = kaggle.dataset("empty").files()
    assert (empty.files, empty.unsupported, empty.skipped_count, empty.truncated) == ((), {}, 0, False)


def test_unsupported_and_archive_metadata(mount):  # 14
    for name in ("1.png", "2.PNG", "data.csv.gz", "README", "__MACOSX/x.csv", "._x.csv"):
        put(mount / "d" / name)
    listing = kaggle.dataset("d").files()
    assert listing.files == () and listing.unsupported == {".png": 2, ".gz": 1, "": 1}
    assert sorted((s.relative_path, s.reason) for s in listing.skipped) == [("._x.csv", "archive_metadata"), ("__MACOSX", "archive_metadata")]
    fails("E_FORMAT_UNSUPPORTED", kaggle.dataset("d").file, "data.csv.gz")


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux file systems store arbitrary bytes as names")
def test_undecodable_name(mount):
    put(mount / "d" / "ok.txt")
    with open(os.fsencode(mount / "d") + b"/bad\xff.txt", "wb"):
        pass
    listing = kaggle.dataset("d").files()
    assert [f.relative_path for f in listing.files] == ["ok.txt"] and listing.skipped[0].reason == "undecodable_name"
    listing.skipped[0].relative_path.encode("utf-8")  # printable


def test_unreadable_folder_is_skipped(mount, monkeypatch):  # 16
    put(mount / "d" / "locked" / "x.txt")
    put(mount / "d" / "ok.txt")
    ds, real = kaggle.dataset("d"), os.scandir

    def scandir(path):
        if Path(path).name == "locked":
            raise PermissionError(13, "Permission denied")
        return real(path)
    monkeypatch.setattr(os, "scandir", scandir)
    listing = ds.files()
    assert [f.relative_path for f in listing.files] == ["ok.txt"]
    assert [(s.relative_path, s.reason) for s in listing.skipped] == [("locked", "unreadable")]


def test_limits(mount):  # 17
    for name in ("a.txt", "b.png", "c.txt", "s1/x.txt", "s2/y.txt", "s2/deep/z.txt"):
        put(mount / "d" / name)
    ds = kaggle.dataset("d")
    two = ds.files(max_entries=2)
    assert two.truncated and len(two.files) + sum(two.unsupported.values()) <= 2
    assert not ds.files(max_entries=9).truncated  # 6 files and 3 folders
    assert ds.files(max_entries=8).truncated
    shallow = ds.files(max_depth=2)  # siblings of a folder that is too deep are still listed
    assert shallow.truncated and [f.relative_path for f in shallow.files] == ["a.txt", "c.txt", "s1/x.txt", "s2/y.txt"]
    assert not ds.files(max_depth=3).truncated


def test_listing_opens_no_file(mount, monkeypatch):  # 18
    put(mount / "d" / "sub" / "a.txt")

    def refuse(*a, **k):
        raise AssertionError("opened a file")
    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(io, "open", refuse)
    monkeypatch.setattr(os, "open", refuse)
    files = kaggle.dataset("d").files().files
    monkeypatch.undo()
    assert len(files) == 1


# ---- paths
@pytest.mark.parametrize("bad", ["../x", "a/../../x", "a\\..\\x", "/etc/passwd", "C:\\x", "C:x", "", ".", "a\0b", None])  # 19
def test_invalid_paths(mount, bad):
    put(mount / "d" / "a.txt")
    fails("E_PATH_INVALID", kaggle.dataset("d").file, bad)


def test_sibling_with_a_shared_prefix(mount, monkeypatch):  # 20
    put(mount / "data" / "a.txt")
    evil = put(mount / "data-evil" / "a.txt")
    ds = kaggle.dataset("data")
    fails("E_PATH_INVALID", ds.file, "../data-evil/a.txt")
    real = Path.resolve  # an indirection lstat cannot see, e.g. a bind mount: the final containment check must hold
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: real(evil) if self.name == "a.txt" else real(self, strict))
    fails("E_PATH_INVALID", ds.file, "a.txt")


def test_missing_and_folder(mount):
    put(mount / "d" / "dir.txt" / "a.txt")
    ds = kaggle.dataset("d")
    for path in ("nope.txt", "dir.txt", "dir.txt/a.txt/b.txt"):
        fails("E_SOURCE_NOT_FOUND", ds.file, path)


def test_symlinks_inside_a_dataset(mount, tmp_path):  # 21
    put(mount / "d" / "real" / "a.csv", FILES["c.csv"])
    secret = put(tmp_path / "secret.csv", FILES["c.csv"])
    symlink(secret, mount / "d" / "link.csv")
    symlink(mount / "d" / "real", mount / "d" / "linked")
    ds = kaggle.dataset("d")
    listing = ds.files()
    assert [f.relative_path for f in listing.files] == ["real/a.csv"]
    assert sorted((s.relative_path, s.reason) for s in listing.skipped) == [("link.csv", "symlink"), ("linked", "symlink")]
    fails("E_SOURCE_NOT_FOUND", ds.file, "link.csv")
    fails("E_SOURCE_NOT_FOUND", ds.file, "linked/a.csv")
    f = ds.file("real/a.csv")
    f.path.unlink()
    symlink(secret, f.path)  # swapped after selection
    for use in (f.fields, lambda: f.preview(text_field="review"), lambda: f.source(text_field="review")):
        fails("E_SOURCE_NOT_FOUND", use)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs are POSIX only")
def test_fifo_does_not_block(mount):  # 22
    (mount / "d").mkdir()
    os.mkfifo(mount / "d" / "p.txt")
    ds = kaggle.dataset("d")
    assert [s.reason for s in ds.files().skipped] == ["not_regular_file"]
    fails("E_SOURCE_NOT_FOUND", ds.file, "p.txt")


# ---- preview and fields
def test_preview_reads_at_most_max_bytes(mount, monkeypatch):  # 23
    path = put(mount / "d" / "big.txt", b"hello\nworld\n")
    with open(path, "r+b") as f:  # sparse on Linux; smaller elsewhere, where the size may be allocated
        f.truncate(5 * 2**30 if sys.platform == "linux" else 64 * 2**20)
    read = 0

    class Counting(io.FileIO):
        def read(self, size=-1):
            nonlocal read
            data = super().read(size)
            read += len(data)
            return data

        def readinto(self, b):
            raise AssertionError("uncounted read")
        readall = readinto
    monkeypatch.setattr(preview, "open", lambda p, mode: Counting(p, "rb"), raising=False)
    f = kaggle.dataset("d").file("big.txt")
    shown = f.preview(2, max_bytes=10_000)
    assert shown.records == ("hello", "world") and shown.truncated and 0 < read <= 10_000
    whole = f.preview(1, document="file", max_bytes=10_000)  # one document is the entire file
    assert len(whole.records[0]) == 500 and whole.truncated
    assert f.fields() == []


def test_preview_cut_shows_only_complete_records(mount):  # 24
    rows = [f"line one {i}\nline, two {i}\nend {i}" for i in range(50)]
    put(mount / "d" / "q.csv", "id,body\n" + "".join(f'{i},"{r}"\n' for i, r in enumerate(rows)))
    put(mount / "d" / "q.jsonl", "".join(json.dumps({"body": r}) + "\n" for r in rows))
    ds = kaggle.dataset("d")
    for name in ("q.csv", "q.jsonl"):
        counts = set()
        for limit in range(60, 200):  # every cut position over several records, inside and outside quotes
            shown = ds.file(name).preview(100, text_field="body", max_bytes=limit)
            assert shown.truncated and list(shown.records) == rows[:len(shown.records)]
            counts.add(len(shown.records))
        assert len(counts) > 2
        everything = ds.file(name).preview(100, text_field="body")
        assert list(everything.records) == rows and not everything.truncated


def test_record_above_the_limit(mount):  # 25
    put(mount / "d" / "a.jsonl", json.dumps({"t": "x" * 5000}) + "\n" + json.dumps({"t": "y"}) + "\n")
    put(mount / "d" / "a.csv", 't\n"' + "x\n" * 5000 + '"\ny\n')
    put(mount / "d" / "h.csv", '"' + "x\n" * 5000 + '",t\n1,2\n')
    ds = kaggle.dataset("d")
    for name in ("a.jsonl", "a.csv"):
        fails("E_RECORD_TOO_LARGE", ds.file(name).preview, text_field="t", max_bytes=1000)
        assert len(ds.file(name).preview(text_field="t").records) == 2
    fails("E_RECORD_TOO_LARGE", ds.file("h.csv").fields, max_bytes=1000)


def test_preview_does_not_hide_real_errors_behind_the_limit(mount):
    put(mount / "d" / "dup.csv", "t,t\n" + "1,2\n" * 1000)
    put(mount / "d" / "bad.txt", b"ok\n\xff\n" + b"x\n" * 1000)
    ds = kaggle.dataset("d")
    with pytest.raises(DataError, match="2 columns named"):
        ds.file("dup.csv").preview(text_field="t", max_bytes=100)
    with pytest.raises(DataError, match="invalid UTF-8"):
        ds.file("bad.txt").preview(max_bytes=100)
    put(mount / "d" / "none.csv", "")
    with pytest.raises(DataError, match="no header"):
        ds.file("none.csv").fields()


def test_fields_and_text_field(mount):  # 26
    put(mount / "d" / "a.csv", "\ufeffid,review,label\n1,x,y\n")
    put(mount / "d" / "a.jsonl", '{"id": 1, "review": "x"}\nnot json\n[1]\n{"title": "t", "review": null}\n')
    put(mount / "d" / "a.txt")
    ds = kaggle.dataset("d")
    assert ds.file("a.csv").fields() == ["id", "review", "label"]
    assert ds.file("a.jsonl").fields() == ["review", "title"]
    for name in ("a.csv", "a.jsonl"):
        f = ds.file(name)
        for use in (f.preview, f.source):
            for field in (None, "nope"):
                assert "review" in fails("E_FIELD_NOT_FOUND", use, text_field=field)
    with pytest.raises(DataError, match="document="):
        ds.file("a.txt").source()
    for n in (0, 101, True):
        with pytest.raises(DataError, match="1 to 100"):
            ds.file("a.txt").preview(n)


@pytest.mark.parametrize("name", FILES)  # 27
def test_preview_matches_the_reader(mount, name):
    long = "z" * 800
    extra = {"a.txt": long + "\n", "b.jsonl": json.dumps({"review": long}) + "\n", "c.csv": f"99,{long}\n"}[name]
    head, sep, tail = FILES[name].partition("\n")
    put(mount / "d" / name, head + sep + extra + tail)
    f = kaggle.dataset("d").file(name)
    src = f.source(**OPTIONS[name])
    want = [text for _, text, _ in SourceReader(src, src["path"]).records()]
    assert long in want
    assert list(f.preview(10, **OPTIONS[name]).records) == [t[:500] for t in want[:10]]


def test_text_cut_inside_a_character(mount):  # 28
    text = "a日本🙂" * 100
    put(mount / "d" / "a.txt", text)
    f = kaggle.dataset("d").file("a.txt")
    for limit in range(1, 40):
        shown = f.preview(1, max_bytes=limit)
        assert shown.truncated and text.startswith("".join(shown.records))


# ---- output
def source_of(mount):
    put(mount / "datasets" / "owner" / "reviews" / "a.txt", FILES["a.txt"])
    return config(kaggle.dataset("owner/reviews").file("a.txt").source(document="line"))


def test_default_and_explicit_output(mount, tmp_path):  # 29, 30
    cfg = source_of(mount)
    m = prepare(cfg, name="reviews")
    assert open_dataset(kaggle.WORKING_ROOT / "neuron-datasets" / "reviews", verify="full").manifest == m
    assert prepare(cfg, tmp_path / "mine") == m and (tmp_path / "mine" / "manifest.json").is_file()


def test_output_arguments(mount, tmp_path, monkeypatch):
    cfg = source_of(mount)
    for bad in ("../x", "a/b", "a..b", "", ".hidden", "x" * 100, 3):
        fails("E_PATH_INVALID", prepare, cfg, name=bad)
    for kwargs in ({}, {"output": tmp_path / "o", "name": "n"}):
        with pytest.raises(DataError, match="exactly one"):
            prepare(cfg, **kwargs)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE")
    fails("E_KAGGLE_NOT_DETECTED", prepare, cfg, name="n")


def test_output_may_not_overlap_the_input(mount, tmp_path, monkeypatch):  # 31
    cfg = source_of(mount)
    for out in (mount, mount / "new", mount / "datasets" / "owner" / "reviews" / "out", mount.parent):
        fails("E_OUTPUT_IN_INPUT", prepare, cfg, out)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE")
    fails("E_OUTPUT_IN_INPUT", prepare, cfg, mount / "new", input_root=mount)  # the explicit root= case
    assert sorted(p.name for p in mount.iterdir()) == ["datasets"]


def test_output_may_not_reach_the_input_through_a_symlink(mount, tmp_path):  # 31
    cfg = source_of(mount)
    symlink(mount, tmp_path / "alias")
    fails("E_OUTPUT_IN_INPUT", prepare, cfg, tmp_path / "alias" / "new")


def test_existing_output_is_untouched(mount):  # 32
    cfg = source_of(mount)
    prepare(cfg, name="reviews")
    before = snapshot(kaggle.WORKING_ROOT)
    fails("E_OUTPUT_EXISTS", prepare, cfg, name="reviews")
    assert snapshot(kaggle.WORKING_ROOT) == before


def test_unwritable_output_reads_no_input(mount, monkeypatch):  # 33
    cfg = source_of(mount)

    def denied(*a, **k):
        raise PermissionError(13, "Permission denied")

    def read(*a, **k):
        raise AssertionError("input was read")
    monkeypatch.setattr(tempfile, "mkdtemp", denied)
    monkeypatch.setattr(pipeline, "SourceReader", read)
    monkeypatch.setattr(pipeline, "load_tokenizer", read)
    fails("E_OUTPUT_NOT_WRITABLE", prepare, cfg, name="reviews")


def test_failure_midway_leaves_nothing(mount, monkeypatch):  # 34
    bad = put(mount / "d" / "a.jsonl", '{"t": "x"}\n' * 5000 + "not json\n")
    good = config(kaggle.dataset("d").file("a.jsonl").source(text_field="t"))
    with pytest.raises(DataError, match="line 5001"):
        prepare(good, name="x")
    with pytest.raises(DataError):  # tokenizer failure, after the build folder exists
        prepare({**good, "tokenizer": {"type": "huggingface", "path": str(bad.parent / "nope.json"), "eos_token": "x"}}, name="x")
    assert list((kaggle.WORKING_ROOT / "neuron-datasets").iterdir()) == []


def test_low_disk_space_only_warns(mount, monkeypatch):
    cfg = source_of(mount)
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda p: type("U", (), {"free": 10}))
    with pytest.warns(UserWarning, match="10 bytes free"):
        prepare(cfg, name="reviews")


# ---- integration
def test_all_formats_prepare_and_leave_the_input_untouched(mount):  # 35, 37, 38
    for name, data in FILES.items():
        put(mount / "datasets" / "secretowner" / "reviews" / name, data)
    before = snapshot(mount)
    ds = kaggle.dataset("reviews")
    ds.files()
    tokens = []
    for name in FILES:
        f = ds.file(name)
        f.fields(), f.preview(3, **OPTIONS[name])
        out = "ds-" + f.format
        m = prepare(config(f.source(**OPTIONS[name])), name=out)
        folder = kaggle.WORKING_ROOT / "neuron-datasets" / out
        assert open_dataset(folder, verify="full").manifest == m
        assert m["stats"]["documents_read"] == 40
        tokens.append([(folder / f"{s}.bin").read_bytes() for s in ("train", "validation")])
        raw = (folder / "manifest.json").read_text("utf-8")
        assert "secretowner" not in raw and "kaggle" not in raw and str(mount) not in raw
    assert tokens[0] == tokens[1] == tokens[2]  # the same documents, whatever the container
    assert snapshot(mount) == before


@pytest.mark.parametrize("name", FILES)  # 36
def test_identity_does_not_depend_on_the_mount(mount, tmp_path, name):
    refs = {"b/x": "datasets/b/x", "competitions/y": "competitions/y", "z": "z"}
    made = []
    for i, (ref, folder) in enumerate(refs.items()):
        put(mount / folder / name, FILES[name])
        made.append((prepare(config(kaggle.dataset(ref).file(name).source(**OPTIONS[name])), tmp_path / f"k{i}"), tmp_path / f"k{i}"))
    put(tmp_path / "local" / name, FILES[name])
    local = {"a.txt": {"format": "text", "document": "line"}, "b.jsonl": {"format": "jsonl", "field": "review"},
             "c.csv": {"format": "csv", "column": "review", "delimiter": ","}}[name]
    made.append((prepare(config({**local, "path": name}), tmp_path / "l", root=tmp_path / "local"), tmp_path / "l"))
    assert len({m["fingerprint"] for m, _ in made}) == 1
    for file in ("train.bin", "validation.bin", "manifest.json"):
        assert len({(folder / file).read_bytes() for _, folder in made}) == 1


def test_memory_is_bounded(mount, tmp_path):  # 39
    """A 24 MB file in a fresh process: the Python heap must stay below the file's size."""
    licence = (REPO / "LICENSE").read_text("utf-8")
    big = put(mount / "d" / "big.txt", "".join(f"copy {i}\n{licence}\n" for i in range(2100)))
    cfg = config(kaggle.dataset("d").file("big.txt").source(document="line"), fraction=0.01)
    code = ("import tracemalloc; from neuronforge.data import prepare; tracemalloc.start()\n"
            f"prepare({cfg!r}, {str(tmp_path / 'ds')!r}); print(tracemalloc.get_traced_memory()[1])")
    peak = int(subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout)
    assert peak < 20_000_000 < big.stat().st_size
