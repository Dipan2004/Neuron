"""Cross-platform, non-blocking OS lock for a run's stable ``run.lock`` path."""
from __future__ import annotations

import os
from pathlib import Path

from neuronforge.training.errors import RunLockedError, RunValidationError


class RunLock:
    """Hold an advisory OS lock; the leftover file itself never denotes ownership."""

    def __init__(self, run_dir):
        self.path = Path(run_dir) / "run.lock"
        self._file = None

    def acquire(self):
        if self._file is not None:
            raise RunValidationError("run lock is already held by this object")
        if not self.path.parent.is_dir() or self.path.parent.is_symlink():
            raise RunValidationError(f"run directory is missing or not a regular directory: {self.path.parent}")
        try:
            file = open(self.path, "a+b", buffering=0)
        except OSError as exc:
            raise RunValidationError(f"cannot open run.lock: {exc}") from exc
        try:
            if os.name == "nt":
                import msvcrt

                file.seek(0)
                try:
                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise RunLockedError("another process holds this run's lock") from exc
            else:
                import fcntl

                try:
                    fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise RunLockedError("another process holds this run's lock") from exc
            self._file = file
            return self
        except BaseException:
            file.close()
            raise

    def release(self):
        file, self._file = self._file, None
        if file is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(file.fileno(), fcntl.LOCK_UN)
        finally:
            file.close()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False
