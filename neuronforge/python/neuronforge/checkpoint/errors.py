"""Stable errors raised by M3 checkpoint operations."""

from neuronforge.training.errors import TrainingError


class CheckpointError(TrainingError):
    """Checkpoint failure with the M3 error code used by run orchestration."""

    def __init__(self, message, *, error_code="E_CHECKPOINT_CORRUPT"):
        super().__init__(message, error_code=error_code, exit_code=30)
