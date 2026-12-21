"""Small, patchable filesystem seam for checkpoint durability and recovery."""
from __future__ import annotations

import hashlib
import os
import shutil
import time
from pathlib import Path


def mkdir(path, *, exist_ok=False):
    Path(path).mkdir(exist_ok=exist_ok)


def exists(path):
    return Path(path).exists()


def is_dir(path):
    return Path(path).is_dir()


def is_file(path):
    return Path(path).is_file()


def is_symlink(path):
    return Path(path).is_symlink()


def iterdir(path):
    return Path(path).iterdir()


def read_bytes(path):
    return Path(path).read_bytes()


def file_size(path):
    return Path(path).stat().st_size


def open_file(path, mode):
    return open(path, mode)


def write_new(path, data):
    """Create one file exclusively, write all bytes, and fsync its contents."""
    path = Path(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("write returned zero bytes")
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def sync_file(path):
    """Reopen and fsync a file written by a library such as safetensors."""
    # Windows rejects fsync on a read-only descriptor; r+b does not alter file contents.
    with open(path, "r+b") as stream:
        os.fsync(stream.fileno())


def sync_directory(path):
    """Sync a directory entry on POSIX; Windows does not support directory fsync."""
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def rename_directory(source, target, *, timeout=5.0):
    """Publish a sibling directory, retrying Windows sharing violations for five seconds."""
    source, target = Path(source), Path(target)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    deadline = time.monotonic() + (timeout if os.name == "nt" else 0.0)
    while True:
        try:
            os.rename(source, target)
            return
        except OSError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def replace_file(source, target):
    os.replace(source, target)


def unlink(path):
    Path(path).unlink(missing_ok=True)


def rmdir(path):
    Path(path).rmdir()


def save_tensors(path, tensors):
    try:
        from safetensors.torch import save_file
    except ImportError:
        raise ImportError("checkpoint I/O needs the safetensors package") from None
    save_file(tensors, str(path))


def load_tensors(path, *, device):
    try:
        from safetensors.torch import load_file
    except ImportError:
        raise ImportError("checkpoint I/O needs the safetensors package") from None
    return load_file(str(path), device=str(device))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remove_tree(path):
    path = Path(path)
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.exists():
        shutil.rmtree(path)
