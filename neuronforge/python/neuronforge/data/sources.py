"""Dataset sources (ADR-0011): stream documents from local text, JSONL and CSV files.

Every source is UTF-8 (a leading BOM is ignored); invalid UTF-8 is an error. Raw bytes are hashed while read,
so each file is read once. Records come out as (line, text, reason): reason is None for a document and a
short explanation for a malformed record, which the caller handles by policy.
"""
import csv
import hashlib
import io
from pathlib import Path

from neuronforge.contracts import loads_strict

CSV_FIELD_LIMIT = 2**31 - 1  # csv's default 131072 chars would reject long documents; C long on Windows caps this


class DataError(ValueError):
    """Invalid dataset input, config, tokenizer or stored dataset. code is an E_... string where one applies (ADR-0012)."""

    def __init__(self, message, code=None):
        super().__init__(f"{code}: {message}" if code else message)
        self.code = code


class _Hashing(io.RawIOBase):
    def __init__(self, raw):
        self.raw, self.sha, self.size = raw, hashlib.sha256(), 0

    def readable(self):
        return True

    def readinto(self, buffer):
        n = self.raw.readinto(buffer)
        if n:
            self.sha.update(memoryview(buffer)[:n])
            self.size += n
        return n


def _chomp(line):
    if line.endswith("\r\n"):
        return line[:-2]
    return line[:-1] if line.endswith(("\n", "\r")) else line


def _text(f, source):
    mode = source["document"]
    if mode == "file":
        yield 1, f.read(), None
    elif mode == "line":
        for n, line in enumerate(f, 1):
            yield n, _chomp(line), None
    else:  # paragraph: runs of lines separated by blank (whitespace-only) lines
        buf, start = [], 0
        for n, line in enumerate(f, 1):
            if line.strip():
                if not buf:
                    start = n
                buf.append(line)
            elif buf:
                yield start, _chomp("".join(buf)), None
                buf = []
        if buf:
            yield start, _chomp("".join(buf)), None


def _jsonl(f, source):
    field = source["field"]
    for n, line in enumerate(f, 1):
        if not line.strip():
            continue  # not a record
        try:
            obj = loads_strict(line)
        except ValueError as e:
            yield n, None, f"invalid JSON: {e}"[:200]
            continue
        if not isinstance(obj, dict):
            yield n, None, "not a JSON object"
        elif field not in obj:
            yield n, None, f"missing field {field!r}"[:200]
        elif not isinstance(obj[field], str):
            yield n, None, f"field {field!r} is not a string"[:200]
        else:
            try:
                obj[field].encode("utf-8")
            except UnicodeEncodeError:  # "\ud800" escapes decode to lone surrogates
                yield n, None, f"field {field!r} contains a lone surrogate"[:200]
                continue
            yield n, obj[field], None


def csv_header(reader):
    header = next(reader, None)
    if header is None:
        raise DataError("CSV has no header row")
    return header


def _csv(f, source):
    reader = csv.reader(f, delimiter=source["delimiter"], strict=True)
    try:
        header = csv_header(reader)
        if header.count(source["column"]) != 1:
            raise DataError(f"CSV header has {header.count(source['column'])} columns named {source['column']!r}, need exactly 1")
        index = header.index(source["column"])
        for row in reader:
            if not row:
                continue  # empty line: not a record
            if len(row) != len(header):
                yield reader.line_num, None, f"row has {len(row)} fields, header has {len(header)}"
            else:
                yield reader.line_num, row[index], None
    except csv.Error as e:  # broken quoting: the reader cannot resynchronize reliably
        raise DataError(f"CSV line {reader.line_num}: {e}") from None


READERS = {"text": (_text, ""), "jsonl": (_jsonl, "\n"), "csv": (_csv, "")}  # format -> (reader, newline mode)
SUFFIXES = {".txt": "text", ".jsonl": "jsonl", ".csv": "csv"}  # the one suffix -> format registry (discovery)


def text_stream(raw, fmt):
    """The decoding every reader uses: UTF-8, BOM ignored, invalid bytes are an error."""
    return io.TextIOWrapper(io.BufferedReader(raw), encoding="utf-8-sig", errors="strict", newline=READERS[fmt][1])


class SourceReader:
    """One source. Iterate records(); once exhausted, sha256, size and documents describe what was read."""

    def __init__(self, source, path, stream=None):
        self.source, self.path, self.stream = source, Path(path), stream  # stream: an open binary file used instead of path
        self.sha256 = self.size = None
        self.documents = 0

    def records(self):
        read = READERS[self.source["format"]][0]
        try:
            raw = self.stream if self.stream is not None else open(self.path, "rb")
        except OSError as e:
            raise DataError(f"cannot open source {self.path}: {e.strerror}") from None
        hashing = _Hashing(raw)
        limit = csv.field_size_limit(CSV_FIELD_LIMIT)
        try:
            with raw:
                text = text_stream(hashing, self.source["format"])
                for record in read(text, self.source):
                    self.documents += 1
                    yield record
                while hashing.readinto(bytearray(1 << 16)):  # hash any bytes a reader did not need
                    pass
        except UnicodeDecodeError as e:
            raise DataError(f"source {self.path}: invalid UTF-8 within the first {hashing.size} bytes ({e.reason})") from None
        except DataError as e:
            raise DataError(f"source {self.path}: {e}") from None
        finally:
            csv.field_size_limit(limit)
        self.sha256, self.size = hashing.sha.hexdigest(), hashing.size
