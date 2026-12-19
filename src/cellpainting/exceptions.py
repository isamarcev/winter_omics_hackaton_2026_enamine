"""Domain errors raised by the pipeline.

Every failure that a user can cause (bad config, broken input table, impossible
split) is reported as one of these. The CLI maps them to readable messages;
unexpected errors keep their traceback on purpose.
"""


class CellPaintingError(Exception):
    """Base class for every error raised by this package."""


class ConfigError(CellPaintingError):
    """The YAML configuration is missing a key, has an unknown key or an invalid value."""


class DataContractError(CellPaintingError):
    """The input table violates the profile contract described in docs/data_contract.md."""


class PreprocessingError(CellPaintingError):
    """Feature selection or normalization cannot be fitted or applied."""


class EvaluationError(CellPaintingError):
    """A split, metric or retrieval request cannot be satisfied by the data."""


class WorkflowError(CellPaintingError):
    """A workflow was asked to do something its inputs do not support."""
