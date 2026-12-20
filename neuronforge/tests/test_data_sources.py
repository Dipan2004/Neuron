"""M2 sources: real files on disk; expected records written by hand."""
import hashlib

import pytest

from neuronforge.data import DataError
from neuronforge.data.sources import SourceReader


def read(tmp_path, raw, **source):
    p = tmp_path / "src"
    p.write_bytes(raw)
    r = SourceReader(source, p)
    records = list(r.records())
    assert r.sha256 == hashlib.sha256(raw).hexdigest() and r.size == len(raw) and r.documents == len(records)
    return records


def docs(records):
    return [t for _, t, reason in records if reason is None]


# ---- text
def test_text_file_mode_keeps_everything(tmp_path):
    raw = b"line one\r\nline two\n\nend"
    assert read(tmp_path, raw, format="text", document="file") == [(1, "line one\r\nline two\n\nend", None)]


def test_text_line_mode_handles_every_terminator_and_bom(tmp_path):
    raw = "﻿a\r\nb\rc\n\nd".encode()
    assert read(tmp_path, raw, format="text", document="line") == [(1, "a", None), (2, "b", None), (3, "c", None), (4, "", None), (5, "d", None)]


def test_text_line_mode_trailing_newline_makes_no_extra_document(tmp_path):
    assert docs(read(tmp_path, b"a\nb\n", format="text", document="line")) == ["a", "b"]


def test_text_paragraphs_split_on_whitespace_only_lines(tmp_path):
    raw = b"p1 l1\np1 l2\n \t \n\n\np2\r\n\r\np3 l1\np3 l2"
    assert read(tmp_path, raw, format="text", document="paragraph") == [
        (1, "p1 l1\np1 l2", None), (6, "p2", None), (8, "p3 l1\np3 l2", None)]


def test_text_empty_file(tmp_path):
    assert read(tmp_path, b"", format="text", document="line") == []
    assert read(tmp_path, b"", format="text", document="paragraph") == []
    assert read(tmp_path, b"", format="text", document="file") == [(1, "", None)]


def test_unicode_survives(tmp_path):
    text = "naïve café — 日本語 🙂 𝔘𝔫𝔦𝔠𝔬𝔡𝔢"
    assert docs(read(tmp_path, text.encode(), format="text", document="file")) == [text]


@pytest.mark.parametrize("fmt", [{"format": "text", "document": "line"}, {"format": "jsonl", "field": "t"},
                                 {"format": "csv", "column": "t", "delimiter": ","}])
def test_invalid_utf8_is_an_error_naming_the_source(tmp_path, fmt):
    p = tmp_path / "bad"
    p.write_bytes(b't\n"ok"\n\xff\xfe broken\n')
    with pytest.raises(DataError, match="invalid UTF-8") as e:
        list(SourceReader(fmt, p).records())
    assert str(p) in str(e.value)


def test_missing_file(tmp_path):
    with pytest.raises(DataError, match="cannot open source"):
        list(SourceReader({"format": "text", "document": "line"}, tmp_path / "nope.txt").records())


# ---- jsonl
def test_jsonl_records_blank_lines_and_malformed(tmp_path):
    raw = "\n".join([
        '{"t": "first", "x": 1}',
        "",
        "   ",
        '{"t": "naïve \\u00e9 \\ud83d\\ude42"}',
        "not json",
        "[1, 2]",
        '{"other": "x"}',
        '{"t": 5}',
        '{"t": NaN}',
        '{"t": "a", "t": "b"}',
        '{"t": "\\ud800"}',
        '{"t": "last"}\r',
    ]).encode()
    rec = read(tmp_path, raw, format="jsonl", field="t")
    assert docs(rec) == ["first", "naïve é 🙂", "last"]
    reasons = {line: reason for line, _, reason in rec if reason}
    assert reasons[5].startswith("invalid JSON") and reasons[6] == "not a JSON object"
    assert reasons[7] == "missing field 't'" and reasons[8] == "field 't' is not a string"
    assert reasons[9].startswith("invalid JSON") and "duplicate key" in reasons[10] and "lone surrogate" in reasons[11]
    assert [line for line, _, r in rec if r is None] == [1, 4, 12]


def test_jsonl_raw_carriage_return_does_not_split_records(tmp_path):
    assert docs(read(tmp_path, b'{"t": "a"}\r{"t": "b"}\n{"t": "c"}', format="jsonl", field="t")) == ["c"]


# ---- csv
def test_csv_column_delimiter_quoting_and_multiline(tmp_path):
    raw = 'id;text;note\n1;hello;x\n2;"multi\nline; with delimiter";y\n\n3;"quote ""inside""";z\n'.encode()
    rec = read(tmp_path, raw, format="csv", column="text", delimiter=";")
    assert docs(rec) == ["hello", "multi\nline; with delimiter", 'quote "inside"']
    assert [line for line, _, _ in rec] == [2, 4, 6]  # line where each record ends


def test_csv_wrong_field_count_is_malformed(tmp_path):
    rec = read(tmp_path, b"a,text\n1,ok\n2\n3,x,extra\n", format="csv", column="text", delimiter=",")
    assert docs(rec) == ["ok"]
    assert [r for _, _, r in rec if r] == ["row has 1 fields, header has 2", "row has 3 fields, header has 2"]


@pytest.mark.parametrize("raw,match", [
    (b"", "no header"),
    (b"a,b\n1,2\n", "0 columns named 'text'"),
    (b"text,text\n1,2\n", "2 columns named 'text'"),
    (b'text\n"unterminated\n', "CSV line"),
])
def test_csv_structural_errors(tmp_path, raw, match):
    p = tmp_path / "c.csv"
    p.write_bytes(raw)
    with pytest.raises(DataError, match=match):
        list(SourceReader({"format": "csv", "column": "text", "delimiter": ","}, p).records())


def test_csv_header_only_has_no_records(tmp_path):
    assert read(tmp_path, b"text\n", format="csv", column="text", delimiter=",") == []


def test_long_inputs(tmp_path):
    long = "x" * 2_000_000  # beyond csv's default 131072-character field limit
    assert docs(read(tmp_path, f"text\n{long}\n".encode(), format="csv", column="text", delimiter=",")) == [long]
    assert docs(read(tmp_path, f'{{"t": "{long}"}}\n'.encode(), format="jsonl", field="t")) == [long]
    assert docs(read(tmp_path, long.encode(), format="text", document="line")) == [long]


def test_csv_field_limit_is_restored(tmp_path):
    import csv
    before = csv.field_size_limit()
    read(tmp_path, b"text\nx\n", format="csv", column="text", delimiter=",")
    assert csv.field_size_limit() == before
