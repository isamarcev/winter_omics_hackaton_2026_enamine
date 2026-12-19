"""Normalization against an explicit reference.

Fitting returns a frozen :class:`FittedNormalizer`: every statistic the
transform learned is a declared field, so nothing is attached invisibly during
``fit`` and a saved object can be inspected.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from cellpainting.config import NormalizationConfig
from cellpainting.contracts import ProfileLevel, ProfileTable
from cellpainting.exceptions import PreprocessingError

logger = logging.getLogger(__name__)

PlateStatistics = dict[str, tuple[pd.Series, pd.Series]]


@dataclass(frozen=True)
class FittedNormalizer:
    """Centre and scale learned from a reference table.

    Attributes:
        strategy: the strategy that produced these statistics.
        features: the feature order this normalizer expects.
        level: the profile level it was fitted on; applying it to another level
            is refused, because well and cell statistics are not interchangeable.
        fill: per-feature reference medians used for missing values.
        center: global centre, unused by ``control_mad``.
        scale: global scale, unused by ``control_mad``.
        plate_statistics: per-plate centre and scale for ``control_mad``.
    """

    strategy: str
    features: list[str]
    level: ProfileLevel
    fill: pd.Series
    center: pd.Series | float = 0.0
    scale: pd.Series | float = 1.0
    plate_statistics: PlateStatistics = field(default_factory=dict)

    def apply(self, table: ProfileTable) -> pd.DataFrame:
        """Normalize a table with the statistics learned at fit time.

        Returns:
            A frame of normalized features, aligned to ``table.frame.index``.

        Raises:
            PreprocessingError: the level differs, a feature is missing, or a
                plate was never seen by a plate-wise fit.
        """
        if self.level != table.level:
            raise PreprocessingError(
                f"Normalizer was fitted on {self.level} profiles, got {table.level}"
            )
        missing = set(self.features) - set(table.features)
        if missing:
            raise PreprocessingError(f"Input lacks fitted features: {sorted(missing)}")
        values = table.frame[self.features].astype(float).fillna(self.fill).copy()
        if self.strategy != "control_mad":
            return (values - self.center) / self.scale
        return self._apply_per_plate(values, table.frame)

    def _apply_per_plate(self, values: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply plate-specific control statistics."""
        if "plate_id" not in frame or frame.plate_id.isna().any():
            raise PreprocessingError("control_mad normalization requires a complete plate_id")
        for plate, rows in frame.groupby("plate_id"):
            plate = str(plate)
            if plate not in self.plate_statistics:
                raise PreprocessingError(f"No control statistics for plate {plate!r}")
            center, scale = self.plate_statistics[plate]
            values.loc[rows.index] = (values.loc[rows.index] - center) / scale
        return values


class Normalizer:
    """Learns centre and scale from a reference table."""

    def __init__(self, config: NormalizationConfig | None = None) -> None:
        self.config = config or NormalizationConfig()

    def fit(self, table: ProfileTable, features: list[str]) -> FittedNormalizer:
        """Learn normalization statistics on the reference rows.

        Args:
            table: the reference table, already restricted to whatever scope
                the workflow decided (controls, training rows, everything).
            features: the surviving feature names from feature selection.
        """
        values = table.frame[features]
        fill = values.median()
        filled = values.fillna(fill)
        strategy = self.config.strategy
        if strategy == "control_mad":
            statistics = self._plate_statistics(table, features)
            return FittedNormalizer(
                strategy, features, table.level, fill, plate_statistics=statistics
            )
        center, scale = self._global_statistics(filled, strategy)
        logger.info("fitted %s normalizer on %d reference rows", strategy, len(table))
        return FittedNormalizer(strategy, features, table.level, fill, center, scale)

    def _global_statistics(
        self, values: pd.DataFrame, strategy: str
    ) -> tuple[pd.Series | float, pd.Series | float]:
        """Centre and scale shared by every row."""
        if strategy == "standard":
            return values.mean(), values.std(ddof=self.config.ddof).replace(0, 1.0)
        if strategy == "robust":
            spread = (values.quantile(0.75) - values.quantile(0.25)).replace(0, 1.0)
            return values.median(), spread
        if strategy == "none":
            return 0.0, 1.0
        raise PreprocessingError(f"Unknown normalization strategy {strategy!r}")

    def _plate_statistics(self, table: ProfileTable, features: list[str]) -> PlateStatistics:
        """Median and MAD of the negative controls on each plate."""
        frame = table.frame
        if "control_type" not in frame or "plate_id" not in frame:
            raise PreprocessingError("control_mad normalization needs control_type and plate_id")
        statistics: PlateStatistics = {}
        for plate, rows in frame.groupby("plate_id"):
            controls = rows.loc[rows.control_type.eq(self.config.negative_control), features]
            if (controls.count() < self.config.min_controls).any():
                raise PreprocessingError(
                    f"Plate {plate!r} has fewer than {self.config.min_controls} usable controls"
                )
            center = controls.median()
            scale = (controls - center).abs().median()
            if scale.le(0).any():
                raise PreprocessingError(f"Plate {plate!r} has a zero control MAD")
            statistics[str(plate)] = (center, scale)
        logger.info("fitted control_mad statistics for %d plates", len(statistics))
        return statistics
