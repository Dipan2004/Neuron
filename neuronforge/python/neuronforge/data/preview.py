"""Bounded preview and field listing for any local text, JSONL or CSV source (ADR-0012).

Reads at most max_bytes, whatever the record size, and hands that prefix to the ordinary readers, so decoding,
the CSV dialect and the JSON rules are the ones preparation uses.
"""
import codecs
import contextlib
import csv
import io
import os
from dataclasses import dataclass

from neuronforge.contracts import loads_strict
from neuronforge.data.sources import CSV_FIELD_LIMIT, DataError, SourceReader, csv_header, text_stream

PREVIEW_CHARS = 500
FIELD_OBJECTS = 20
CUT_QUOTE = "unexpected end of data"  # csv strict mode: the input ended inside a quoted field


@dataclass(frozen=True)
class Preview:
    records: tuple  # raw text before normalization, each cut to PREVIEW_CHARS characters
    truncated: bool  # the file continues past what was shown


def _prefix(path, fmt, max_bytes):
    """At most max_bytes from the start, cut so a reader sees whole records: JSONL and CSV end at the last newline
    (a CSV record still open there fails in the reader and is dropped), text drops an incomplete final character."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        data = f.read(max_bytes)
    truncated = size > len(data)
    if truncated and fmt == "text":
        with contextlib.suppress(UnicodeDecodeError):  # invalid UTF-8 is reported by the reader
            data = data[:len(codecs.getincrementaldecoder("utf-8")().decode(data).encode("utf-8"))]
    elif truncated:
        end = data.rfind(b"\n")
        if end < 0:
            raise DataError(f"{path}: no complete record within {max_bytes} bytes; raise max_bytes", code="E_RECORD_TOO_LARGE")
        data = data[:end + 1]
    return data, truncated


def fields(path, fmt, *, delimiter=",", max_bytes=1_048_576):
    """CSV: the header. JSONL: keys whose value is a string in any of the first 20 objects, in first-seen order."""
    if fmt == "text":
        return []
    data, truncated = _prefix(path, fmt, max_bytes)
    f = text_stream(io.BytesIO(data), fmt)
    limit = csv.field_size_limit(CSV_FIELD_LIMIT)
    try:
        if fmt == "csv":
            return csv_header(csv.reader(f, delimiter=delimiter, strict=True))
        names, objects = [], 0
        for line in f:
            if not line.strip():
                continue
            try:
                obj = loads_strict(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                names += [k for k, v in obj.items() if isinstance(v, str) and k not in names]
                objects += 1
                if objects == FIELD_OBJECTS:
                    break
        return names
    except UnicodeDecodeError as e:
        raise DataError(f"{path}: invalid UTF-8 ({e.reason})") from None
    except (csv.Error, DataError) as e:
        if truncated and CUT_QUOTE in str(e):
            raise DataError(f"{path}: no complete CSV header within {max_bytes} bytes; raise max_bytes", code="E_RECORD_TOO_LARGE") from None
        raise DataError(f"{path}: {e}") from None
    finally:
        csv.field_size_limit(limit)


def preview(source, n=5, *, max_bytes=1_048_576):
    """Up to n records of a dataset-config source, before normalization, from at most max_bytes of its file."""
    if type(n) is not int or not 1 <= n <= 100:
        raise DataError(f"n must be an integer from 1 to 100, got {n!r}")
    data, truncated = _prefix(source["path"], source["format"], max_bytes)
    records, seen, stopped = [], False, False
    try:
        with contextlib.closing(SourceReader(source, source["path"], stream=io.BytesIO(data)).records()) as it:
            for _, text, reason in it:
                seen = True
                if reason is None:
                    if len(records) == n:
                        stopped = True
                        break
                    records.append(text[:PREVIEW_CHARS])
    except DataError as e:
        if not (truncated and CUT_QUOTE in str(e)):
            raise  # else the prefix ended inside a quoted CSV field: the records before it are complete
    if truncated and not seen and source["format"] != "text":
        raise DataError(f"{source['path']}: no complete record within {max_bytes} bytes; raise max_bytes", code="E_RECORD_TOO_LARGE")
    return Preview(tuple(records), truncated or stopped)
