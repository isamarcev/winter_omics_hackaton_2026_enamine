"""Feature selection and normalization as one fitted object.

A workflow fits this once on an explicit reference set and applies it
everywhere else. Keeping both steps together is what makes a run reproducible:
one file on disk holds the surviving feature list and the statistics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from cellpainting.config import PreprocessingConfig
from cellpainting.contracts import ProfileTable
from cellpainting.exceptions import PreprocessingError
from cellpainting.preprocessing.normalize import FittedNormalizer, Normalizer
from cellpainting.preprocessing.select import FeatureSelector, SelectedFeatures

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FittedPreprocessor:
    """Selection plus normalization, ready to apply to any compatible table."""

    selection: SelectedFeatures
    normalizer: FittedNormalizer

    @property
    def features(self) -> list[str]:
        """The features that survive and are produced by :meth:`apply`."""
        return self.selection.kept

    def apply(self, table: ProfileTable) -> pd.DataFrame:
        """Return normalized features for a table, aligned to its row index."""
        return self.normalizer.apply(table)

    def summary(self) -> dict[str, object]:
        """What the run report says about preprocessing."""
        return {
            "strategy": self.normalizer.strategy,
            "level": self.normalizer.level,
            **self.selection.summary(),
        }

    def save(self, path: str | Path) -> Path:
        """Persist to a local joblib file."""
        destination = Path(path)
        joblib.dump(self, destination)
        return destination

    @staticmethod
    def load(path: str | Path) -> FittedPreprocessor:
        """Load a preprocessor produced by an earlier run.

        Only load files this team produced: joblib executes pickled objects.
        """
        loaded = joblib.load(path)
        if not isinstance(loaded, FittedPreprocessor):
            raise PreprocessingError(f"{path} does not contain a fitted preprocessor")
        return loaded


class Preprocessor:
    """Fits :class:`FittedPreprocessor` according to the configuration."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def fit(self, reference: ProfileTable) -> FittedPreprocessor:
        """Fit selection and normalization on an explicit reference table.

        The caller decides what the reference is — negative controls, training
        rows, or the whole dataset for exploration. This object never guesses,
        because that choice is exactly where leakage creeps in.
        """
        selection = FeatureSelector(self.config.selection).fit(reference)
        normalizer = Normalizer(self.config.normalization).fit(reference, selection.kept)
        return FittedPreprocessor(selection, normalizer)


def reference_rows(table: ProfileTable, config: PreprocessingConfig) -> ProfileTable:
    """Pick the rows a transform should be fitted on.

    ``scope: controls`` uses the negative controls, which is what you want when
    a downstream comparison must not see treated wells. ``scope: all`` uses
    everything and is for exploration only.

    Raises:
        PreprocessingError: controls were requested but none are present.
    """
    if config.normalization.scope == "all":
        return table
    label = config.normalization.negative_control
    if not table.has("control_type"):
        raise PreprocessingError(
            "scope 'controls' needs a control_type column; set normalization.scope to 'all'"
        )
    controls = table.frame.control_type.eq(label)
    if not controls.any():
        raise PreprocessingError(f"No rows with control_type == {label!r}")
    logger.info("fitting on %d control rows", int(controls.sum()))
    return table.subset(controls)


def treatment_rows(table: ProfileTable, config: PreprocessingConfig) -> ProfileTable:
    """The treated rows, or the whole table when controls are not annotated."""
    if not table.has("control_type"):
        return table
    treated = table.frame.control_type.eq(config.normalization.treatment_label)
    if not treated.any():
        raise PreprocessingError(
            f"No rows with control_type == {config.normalization.treatment_label!r}"
        )
    return table.subset(treated)
