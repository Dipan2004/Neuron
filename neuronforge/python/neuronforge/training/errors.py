"""Stable errors shared by the M3 training API."""


class TrainingError(RuntimeError):
    """Base for public training/run errors with stable machine-readable codes."""

    error_code = "E_TRAINING"
    exit_code = 1

    def __init__(self, message, *, error_code=None, exit_code=None):
        super().__init__(message)
        if error_code is not None:
            self.error_code = error_code
        if exit_code is not None:
            self.exit_code = exit_code


class RunError(TrainingError):
    error_code = "E_RUN_INVALID"
    exit_code = 2


class RunNotFoundError(RunError):
    error_code = "E_RUN_NOT_FOUND"


class RunLockedError(RunError):
    error_code = "E_RUN_LOCKED"
    exit_code = 40


class RunValidationError(RunError):
    """A run's metadata, model spec, training config, or dataset is inconsistent."""


class RunCreationError(RunError):
    """A run could not be initialized without overwriting an existing run."""

    def __init__(self, message, *, run_id=None, run_dir=None):
        super().__init__(message)
        self.run_id = run_id
        self.run_dir = run_dir

