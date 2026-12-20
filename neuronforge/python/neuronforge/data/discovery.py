"""Provider-neutral discovery of local files under a read-only mount (ADR-0012).

Listing uses os.scandir and lstat only: it never opens a file and never follows a symlink. A chosen file ends as
an ordinary dataset-config source dict, so preparation cannot tell a mounted file from a local one.
"""
import os
import stat
from dataclasses import dataclass
from itertools import islice
from pathlib import Path, PurePosixPath, PureWindowsPath

from neuronforge.data.sources import SUFFIXES, DataError

MAX_SKIPPED = 1000


def format_of(name):
    return SUFFIXES.get(os.path.splitext(name)[1].lower())


def _decodable(name):
    try:
        name.encode("utf-8")  # undecodable bytes arrive as lone surrogates (surrogateescape)
        return True
    except UnicodeEncodeError:
        return False


def _is_link(path, st):
    return stat.S_ISLNK(st.st_mode) or os.path.isjunction(path)


def checked_file(base, relative_path):
    """base: a resolved dataset folder. Returns (path, size, format) or raises; never opens the file."""
    rel = relative_path
    if not isinstance(rel, str) or not rel or "\0" in rel or PureWindowsPath(rel).drive or PureWindowsPath(rel).root \
            or PurePosixPath(rel).is_absolute() or ".." in rel.replace("\\", "/").split("/") or not Path(rel).parts:
        raise DataError(f"invalid path {rel!r}: give a relative path inside the dataset", code="E_PATH_INVALID")
    p = base
    for part in Path(rel).parts:
        p = p / part
        try:
            st = os.lstat(p)
        except OSError:
            raise DataError(f"{rel}: not found in {base}; list files() to see what exists", code="E_SOURCE_NOT_FOUND") from None
        if _is_link(p, st):
            raise DataError(f"{rel}: {p.name} is a symlink, which is never followed", code="E_SOURCE_NOT_FOUND")
    if not p.resolve().is_relative_to(base):
        raise DataError(f"{rel}: leaves the dataset folder", code="E_PATH_INVALID")
    if not stat.S_ISREG(st.st_mode):
        raise DataError(f"{rel}: not a regular file", code="E_SOURCE_NOT_FOUND")
    if (fmt := format_of(p.name)) is None:
        raise DataError(f"{rel}: suffix not one of {', '.join(SUFFIXES)}", code="E_FORMAT_UNSUPPORTED")
    return p, st.st_size, fmt


@dataclass(frozen=True)
class SkippedEntry:
    relative_path: str
    reason: str  # symlink | not_regular_file | unreadable | undecodable_name | archive_metadata


@dataclass(frozen=True)
class FileListing:
    files: tuple
    unsupported: dict  # lower-case suffix -> count
    skipped: tuple  # at most MAX_SKIPPED
    skipped_count: int
    truncated: bool  # a limit was reached; which files were reached may then vary between runs


@dataclass(frozen=True)
class MountedFile:
    dataset_ref: str
    relative_path: str  # POSIX form
    size: int
    format: str  # "text" | "jsonl" | "csv", the dataset-config format names
    path: Path
    root: Path  # the resolved dataset folder; every use re-checks the path against it

    def _recheck(self):
        return checked_file(self.root, self.relative_path)[0]

    def fields(self, *, max_bytes=1_048_576):
        """CSV header, or the JSONL keys holding a string in any of the first 20 objects; [] for text."""
        from neuronforge.data import preview
        return preview.fields(self._recheck(), self.format, max_bytes=max_bytes)

    def source(self, *, text_field=None, document=None, delimiter=",", max_bytes=1_048_576):
        """The dataset-config source for this file. text_field names the JSONL field or CSV column; document is the
        text mode (line, paragraph or file). Nothing guesses: a missing field, or one fields() does not list, is an
        error. max_bytes bounds that check; raise it when the first record is larger."""
        path = self._recheck()
        src = {"format": self.format, "path": str(path)}
        if self.format == "text":
            if document not in ("line", "paragraph", "file"):
                raise DataError(f"{self.relative_path}: text sources need document='line', 'paragraph' or 'file'")
            return {**src, "document": document}
        from neuronforge.data import preview
        names = preview.fields(path, self.format, delimiter=delimiter, max_bytes=max_bytes)
        if text_field not in names:
            raise DataError(f"{self.relative_path}: text_field {text_field!r} not found; available: {names}", code="E_FIELD_NOT_FOUND")
        return {**src, "field": text_field} if self.format == "jsonl" else {**src, "column": text_field, "delimiter": delimiter}

    def preview(self, n=5, *, text_field=None, document="line", delimiter=",", max_bytes=1_048_576):
        """Up to n raw records, before normalization, from at most max_bytes of the file."""
        from neuronforge.data import preview
        source = self.source(text_field=text_field, document=document, delimiter=delimiter, max_bytes=max_bytes)
        return preview.preview(source, n, max_bytes=max_bytes)


@dataclass(frozen=True)
class MountedDataset:
    ref: str  # "owner/slug", "competitions/slug" or "slug"
    kind: str  # "dataset" | "competition" | "unknown"
    path: Path  # resolved

    def file(self, relative_path):
        path, size, fmt = checked_file(self.path, relative_path)
        return MountedFile(self.ref, Path(relative_path).as_posix(), size, fmt, path, self.path)

    def files(self, *, max_entries=100_000, max_depth=32):
        """Walks the dataset when called. Every entry counts towards max_entries; folders deeper than max_depth
        components are not entered. Either limit sets truncated; which files were reached may then vary."""
        files, unsupported, skipped = [], {}, []
        count = entries = 0
        full = truncated = False

        def skip(rel, reason):
            nonlocal count
            count += 1
            if len(skipped) < MAX_SKIPPED:
                skipped.append(SkippedEntry(rel, reason))

        stack = [(self.path, "", 0)]
        while stack and not full:
            folder, rel, depth = stack.pop()
            try:
                with os.scandir(folder) as it:
                    children = sorted(islice(it, max_entries - entries + 1), key=lambda e: e.name)
            except OSError:
                skip(rel or ".", "unreadable")
                continue
            for e in children:
                if entries >= max_entries:
                    full = truncated = True
                    break
                entries += 1
                r = f"{rel}/{e.name}" if rel else e.name
                if not _decodable(e.name):
                    skip(r.encode("utf-8", "backslashreplace").decode(), "undecodable_name")
                    continue
                if e.name == "__MACOSX" or e.name.startswith("._"):
                    skip(r, "archive_metadata")
                    continue
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    skip(r, "unreadable")
                    continue
                if _is_link(e.path, st):
                    skip(r, "symlink")
                elif stat.S_ISDIR(st.st_mode):
                    if depth + 1 < max_depth:
                        stack.append((Path(e.path), r, depth + 1))
                    else:
                        truncated = True
                elif not stat.S_ISREG(st.st_mode):
                    skip(r, "not_regular_file")
                elif fmt := format_of(e.name):
                    files.append(MountedFile(self.ref, r, st.st_size, fmt, Path(e.path), self.path))
                else:
                    suffix = os.path.splitext(e.name)[1].lower()
                    unsupported[suffix] = unsupported.get(suffix, 0) + 1
        return FileListing(tuple(sorted(files, key=lambda f: f.relative_path)), unsupported, tuple(skipped), count, truncated)
