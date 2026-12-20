"""Kaggle notebooks: find datasets the user already attached under /kaggle/input (ADR-0012).

No network, no Kaggle API, no credentials. Only KAGGLE_KERNEL_RUN_TYPE is read; no other KAGGLE_* variable is
read, logged or stored. Detection runs on every call, never at import.
"""
import os
from dataclasses import dataclass
from pathlib import Path

from neuronforge.data.discovery import MountedDataset, _decodable
from neuronforge.data.sources import DataError

RUN_TYPE_VARIABLE = "KAGGLE_KERNEL_RUN_TYPE"
INPUT_ROOT = Path("/kaggle/input")
WORKING_ROOT = Path("/kaggle/working")
SPECIFIC = {"unknown": 0, "dataset": 1, "competition": 1}


@dataclass(frozen=True)
class KaggleEnvironment:
    run_type: str  # raw value, e.g. "Interactive" or "Batch"; informational only
    input_root: Path  # may not exist when nothing is attached
    working_root: Path


def detect():
    """A KaggleEnvironment if KAGGLE_KERNEL_RUN_TYPE is non-empty and /kaggle/working is a folder, else None.
    /kaggle/input is never evidence: kagglehub uses the same path for its Colab cache."""
    run_type = os.environ.get(RUN_TYPE_VARIABLE)
    if run_type and WORKING_ROOT.is_dir():
        return KaggleEnvironment(run_type, INPUT_ROOT, WORKING_ROOT)
    return None


def _children(folder):
    """(name, path, is_dir, is_regular_file) for decodable entries; is_dir follows symlinks, is_file does not."""
    out = []
    with os.scandir(folder) as it:
        for e in it:
            if _decodable(e.name):
                try:
                    out.append((e.name, Path(e.path), e.is_dir(), e.is_file(follow_symlinks=False)))
                except OSError:
                    continue
    return sorted(out)


def _is_group(folder, owners=False):
    """datasets/ and competitions/ are groups only if they hold no regular files; for datasets/ that also holds one
    level down. Otherwise they are flat datasets with that slug."""
    try:
        children = _children(folder)
    except OSError:
        return False
    if any(is_file for *_, is_file in children):
        return False
    if owners:
        for _, path, is_dir, _ in children:
            try:
                if is_dir and any(is_file for *_, is_file in _children(path)):
                    return False
            except OSError:
                continue  # an unreadable owner is skipped later
    return True


def datasets(*, root=None):
    """Attached datasets, sorted by ref. root= skips detection (tests, Kaggle's image run locally)."""
    if root is None:
        env = detect()
        if env is None:
            raise DataError("not in a Kaggle notebook: use a local path, or pass root=", code="E_KAGGLE_NOT_DETECTED")
        if not env.input_root.is_dir():
            return []  # in Kaggle, nothing attached
        root = env.input_root
    try:
        base = Path(root).resolve(strict=True)
        top = _children(base)
    except OSError as e:
        raise DataError(f"cannot list {root}: {e.strerror}", code="E_SOURCE_NOT_FOUND") from None
    found = {}

    def add(ref, kind, path):
        try:
            real = path.resolve(strict=True)
        except OSError:
            return
        if real == base or not real.is_relative_to(base) or not real.is_dir():
            return  # a symlink leaving the root is not a dataset
        if real not in found or SPECIFIC[kind] > SPECIFIC[found[real].kind]:
            found[real] = MountedDataset(ref, kind, real)

    def subdirs(folder):
        try:
            return [(n, p) for n, p, d, _ in _children(folder) if d]
        except OSError:
            return []  # an unreadable child is skipped

    for name, path, is_dir, _ in top:
        if not is_dir:
            continue  # files directly in the root are ignored
        if name == "datasets" and _is_group(path, owners=True):
            for owner, opath in subdirs(path):
                for slug, spath in subdirs(opath):
                    add(f"{owner}/{slug}", "dataset", spath)
        elif name == "competitions" and _is_group(path):
            for slug, spath in subdirs(path):
                add(f"competitions/{slug}", "competition", spath)
        else:
            add(name, "unknown", path)
    return sorted(found.values(), key=lambda d: d.ref)


def dataset(ref, *, root=None):
    """By full ref, else by bare slug when exactly one dataset has it."""
    all_ = datasets(root=root)
    if exact := [d for d in all_ if d.ref == ref]:
        return exact[0]
    by_slug = [d for d in all_ if d.ref.rsplit("/", 1)[-1] == ref]
    if len(by_slug) == 1:
        return by_slug[0]
    if by_slug:
        raise DataError(f"{ref!r} matches {[d.ref for d in by_slug]}; use the full ref", code="E_DATASET_AMBIGUOUS")
    raise DataError(f"no dataset {ref!r}; available: {[d.ref for d in all_]}", code="E_DATASET_NOT_FOUND")
