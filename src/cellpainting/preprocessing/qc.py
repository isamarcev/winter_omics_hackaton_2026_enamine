"""Dataset quality control.

QC runs on the raw table before anything is fitted. It never changes the data
and never drops a row: flags are information for the team, not a filter.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from cellpainting.contracts import ProfileTable, QCReport

logger = logging.getLogger(__name__)

#: A row is flagged when a feature sits this many pooled MADs from its median.
OUTLIER_MAD_THRESHOLD = 8.0

#: Annotations whose balance is worth a quick look before modelling.
PROFILED_ANNOTATIONS: tuple[str, ...] = ("dose", "condition_id", "batch_id", "control_type")


def quality_report(table: ProfileTable) -> QCReport:
    """Summarize completeness, spread and balance of a profile table.

    Args:
        table: the table as loaded, before aggregation or normalization.

    Returns:
        A report with per-feature statistics kept out of the JSON summary, so
        that three thousand features do not drown the run directory.
    """
    features = table.feature_matrix
    frame = table.frame
    flagged = _flagged_rows(frame, features)
    report = QCReport(
        summary={
            "rows": len(frame),
            "columns": frame.shape[1],
            "level": table.level,
            "features": len(table.features),
            "missing_cells": int(features.isna().sum().sum()),
            "duplicate_sample_ids": int(frame.sample_id.duplicated().sum()),
            "replicate_counts": _replicate_counts(frame),
            "incomplete_identifiers": _incomplete_identifiers(frame),
            "controls_per_plate": _controls_per_plate(frame),
        },
        feature_stats=_feature_stats(features),
        failed_rows=frame.loc[features.isna().all(axis=1), "sample_id"].astype(str).tolist(),
        flagged_rows=flagged,
        distributions=_distributions(frame, table.targets),
    )
    logger.info(
        "qc rows=%d features=%d flagged=%d failed=%d",
        len(frame),
        len(table.features),
        len(report.flagged_rows),
        len(report.failed_rows),
    )
    return report


def _feature_stats(features: pd.DataFrame) -> pd.DataFrame:
    """Missingness and variance per feature, as a table rather than a blob."""
    return pd.DataFrame(
        {
            "feature": features.columns,
            "missing_fraction": features.isna().mean().to_numpy(),
            "variance": features.var().fillna(0.0).to_numpy(),
            "median": features.median().to_numpy(),
        }
    )


def _flagged_rows(frame: pd.DataFrame, features: pd.DataFrame) -> list[str]:
    """Sample identifiers with at least one extreme raw measurement."""
    median = features.median()
    spread = (features - median).abs().median().replace(0, np.nan)
    extreme = ((features - median).abs() > OUTLIER_MAD_THRESHOLD * spread).any(axis=1)
    return frame.loc[extreme, "sample_id"].astype(str).tolist()


def _replicate_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Independent replicates per condition, when both columns exist."""
    if not {"condition_id", "replicate_id"} <= set(frame.columns):
        return {}
    counts = frame.groupby("condition_id").replicate_id.nunique()
    return {str(key): int(value) for key, value in counts.items()}


def _incomplete_identifiers(frame: pd.DataFrame) -> dict[str, int]:
    """How many rows lack each grouping identifier."""
    keys = ("condition_id", "plate_id", "well_id", "batch_id", "compound_id")
    return {key: int(frame[key].isna().sum()) for key in keys if key in frame.columns}


def _controls_per_plate(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Control wells per plate, the first thing to check before plate-wise fitting."""
    if not {"control_type", "plate_id"} <= set(frame.columns):
        return {}
    counts = frame.groupby(["plate_id", "control_type"], dropna=False).size().unstack(fill_value=0)
    return {str(plate): row.astype(int).to_dict() for plate, row in counts.iterrows()}


def _distributions(frame: pd.DataFrame, targets: list[str]) -> dict[str, dict[str, int]]:
    """Value counts for the annotations and targets present in the table."""
    columns = [*PROFILED_ANNOTATIONS, *targets]
    return {
        column: {str(key): int(value) for key, value in frame[column].value_counts().items()}
        for column in dict.fromkeys(columns)
        if column in frame.columns
    }
