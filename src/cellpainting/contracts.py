"""Typed containers that travel between pipeline stages.

One rule holds the pipeline together: a stage receives a :class:`ProfileTable`
and returns either another :class:`ProfileTable` or a plain frame of numbers.
Identifiers, annotations and targets never enter a model by accident, because
they are stored apart from ``features``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import pandas as pd

from cellpainting.exceptions import DataContractError

ProfileLevel = Literal["cell", "image", "well", "consensus"]
PROFILE_LEVELS: tuple[str, ...] = get_args(ProfileLevel)

#: Column names the pipeline understands without being told.
KNOWN_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "sample_id",
        "compound_id",
        "condition_id",
        "plate_id",
        "well_id",
        "batch_id",
        "replicate_id",
        "control_type",
        "dose",
        "dose_unit",
        "cell_line",
        "timepoint",
        "cell_id",
        "image_id",
        "moa",
        "smiles",
        "cell_count",
        "image_count",
    }
)


@dataclass(frozen=True)
class ProfileTable:
    """Morphological profiles at a single observational level.

    Attributes:
        frame: one row per observation, identifiers and features side by side.
        features: numeric columns a model may see, in a fixed order.
        level: the observational unit the rows describe.
        targets: label columns, present during training and absent at inference.
    """

    frame: pd.DataFrame
    features: list[str]
    level: ProfileLevel
    targets: list[str]

    def __post_init__(self) -> None:
        missing = set(self.features) - set(self.frame.columns)
        if missing:
            raise DataContractError(f"Features missing from the frame: {sorted(missing)}")
        if self.level not in PROFILE_LEVELS:
            raise DataContractError(f"Unknown profile level {self.level!r}")

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def metadata_columns(self) -> list[str]:
        """Every column that is neither a feature nor a target."""
        return self.frame.columns.difference(self.features + self.targets, sort=False).tolist()

    @property
    def feature_matrix(self) -> pd.DataFrame:
        """The feature columns only, in their declared order."""
        return self.frame[self.features]

    @property
    def metadata(self) -> pd.DataFrame:
        """The identifier and annotation columns only."""
        return self.frame[self.metadata_columns]

    def subset(self, mask: pd.Series) -> ProfileTable:
        """Return the rows selected by a boolean mask, with a fresh index."""
        return ProfileTable(
            self.frame.loc[mask].reset_index(drop=True), self.features, self.level, self.targets
        )

    def replace_frame(self, frame: pd.DataFrame, level: ProfileLevel | None = None) -> ProfileTable:
        """Return the same contract wrapped around a different frame."""
        return ProfileTable(frame, self.features, level or self.level, self.targets)

    def has(self, column: str) -> bool:
        """Whether a metadata column is available in this table."""
        return column in self.frame.columns


@dataclass(frozen=True)
class QCReport:
    """Dataset-level quality summary produced before any fitting.

    Attributes:
        summary: small scalars worth putting in a report or a log line.
        feature_stats: one row per feature with missingness and variance.
        failed_rows: sample identifiers whose features are entirely missing.
        flagged_rows: sample identifiers far away from the pooled median.
        distributions: value counts for the annotations worth eyeballing.
    """

    summary: dict[str, object]
    feature_stats: pd.DataFrame
    failed_rows: list[str]
    flagged_rows: list[str]
    distributions: dict[str, dict[str, int]]

    def to_dict(self) -> dict[str, object]:
        """A JSON-serializable view, without the per-feature table."""
        return {
            **self.summary,
            "failed_rows": self.failed_rows,
            "flagged_rows": self.flagged_rows,
            "distributions": self.distributions,
        }
