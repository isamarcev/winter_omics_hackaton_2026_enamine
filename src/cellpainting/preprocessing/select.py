"""Feature selection.

Selection is deliberately separate from normalization: which columns survive is
a property of the reference set, and the team needs to see that list on its own.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cellpainting.config import SelectionConfig
from cellpainting.contracts import ProfileTable
from cellpainting.exceptions import PreprocessingError

logger = logging.getLogger(__name__)

MISSING = "missing"
LOW_VARIANCE = "low variance"
CORRELATED = "correlated"


@dataclass(frozen=True)
class SelectedFeatures:
    """The outcome of fitting :class:`FeatureSelector`.

    Attributes:
        kept: surviving feature names, in input order.
        dropped: every removed feature with the reason it was removed.
    """

    kept: list[str]
    dropped: dict[str, str]

    def __len__(self) -> int:
        return len(self.kept)

    def summary(self) -> dict[str, object]:
        """Counts per reason, for the run report."""
        reasons: dict[str, int] = {}
        for reason in self.dropped.values():
            reasons[reason] = reasons.get(reason, 0) + 1
        return {"kept": len(self.kept), "dropped": reasons}


class FeatureSelector:
    """Drops incomplete, constant and redundant features.

    The reference table decides what survives: fit it on controls (or on the
    training rows) and apply the same list everywhere else.
    """

    def __init__(self, config: SelectionConfig | None = None) -> None:
        self.config = config or SelectionConfig()

    def fit(self, table: ProfileTable) -> SelectedFeatures:
        """Choose features on a reference table.

        Args:
            table: the reference rows, for example negative controls.

        Returns:
            The surviving feature list with the reason for every removal.

        Raises:
            PreprocessingError: no feature survived the thresholds.
        """
        features = table.feature_matrix
        dropped: dict[str, str] = {}
        usable = [name for name in features.columns if self._keep(features[name], name, dropped)]
        kept = self._drop_correlated(features[usable], dropped)
        if not kept:
            raise PreprocessingError(
                "No features survived selection; relax selection.max_missing or .correlation"
            )
        logger.info("selected %d of %d features", len(kept), len(features.columns))
        return SelectedFeatures(kept, dropped)

    def _keep(self, column: pd.Series, name: str, dropped: dict[str, str]) -> bool:
        """Whether one feature passes the missingness and variance thresholds."""
        if column.isna().mean() > self.config.max_missing or column.count() == 0:
            dropped[name] = MISSING
            return False
        if column.var(ddof=0) <= self.config.min_variance:
            dropped[name] = LOW_VARIANCE
            return False
        return True

    def _drop_correlated(self, features: pd.DataFrame, dropped: dict[str, str]) -> list[str]:
        """Greedily keep the first feature of each correlated group.

        Works on a NumPy matrix rather than per-cell DataFrame lookups, which
        matters once a real screen brings a few thousand features.
        """
        if features.empty:
            return []
        filled = features.fillna(features.median())
        correlation = np.abs(np.corrcoef(filled.to_numpy(dtype=float), rowvar=False))
        correlation = np.nan_to_num(correlation, nan=0.0)
        if correlation.ndim == 0:  # a single feature
            return list(features.columns)
        names = list(features.columns)
        selected: list[int] = []
        for index, name in enumerate(names):
            if selected and (correlation[index, selected] > self.config.correlation).any():
                dropped[name] = CORRELATED
            else:
                selected.append(index)
        return [names[index] for index in selected]
