"""Collapse upstream profiles to wells, and wells to condition consensus."""

from __future__ import annotations

import logging

import pandas as pd

from cellpainting.contracts import ProfileTable
from cellpainting.exceptions import PreprocessingError

logger = logging.getLogger(__name__)

WELL_KEYS: list[str] = ["plate_id", "well_id"]
OBSERVATION_IDS: list[str] = ["sample_id", "cell_id", "image_id"]


def aggregate_to_wells(
    table: ProfileTable, method: str = "median", backend: str = "local"
) -> ProfileTable:
    """Aggregate cell- or image-level profiles to one row per well.

    Well-level input is returned unchanged, so a workflow can call this
    unconditionally.

    Args:
        table: cell, image or well profiles.
        method: ``median`` or ``mean``.
        backend: ``local`` for pandas, ``pycytominer`` when that optional
            package is installed and the team wants its exact behaviour.

    Raises:
        PreprocessingError: inconsistent metadata inside a well, missing well
            keys, or an unknown method or backend.
    """
    if table.level == "well":
        return table
    if table.level not in {"image", "cell"}:
        raise PreprocessingError(f"Cannot aggregate {table.level} profiles")
    if method not in {"mean", "median"}:
        raise PreprocessingError("Aggregation method must be mean or median")

    frame = table.frame
    if frame[WELL_KEYS].isna().any().any():
        raise PreprocessingError("Incomplete plate_id/well_id keys")
    groups = frame.groupby(WELL_KEYS, sort=False)
    static = frame.columns.difference(WELL_KEYS + table.features + OBSERVATION_IDS)
    if groups[static].nunique(dropna=False).gt(1).any().any():
        raise PreprocessingError("Metadata disagrees between observations of the same well")

    measurements = _aggregate_measurements(table, groups, method, backend)
    aggregated = groups[static].first().join(measurements).reset_index()
    aggregated["cell_count" if table.level == "cell" else "image_count"] = groups.size().to_numpy()
    aggregated["sample_id"] = [repr(key) for key in groups.size().index]
    logger.info("aggregated %d %s rows to %d wells", len(frame), table.level, len(aggregated))
    return ProfileTable(aggregated, table.features, "well", table.targets)


def _aggregate_measurements(table: ProfileTable, groups, method: str, backend: str) -> pd.DataFrame:
    """Aggregate feature columns with the requested backend."""
    if backend == "local":
        return groups[table.features].agg(method)
    if backend == "pycytominer":
        from pycytominer import aggregate as cytominer_aggregate

        return cytominer_aggregate(
            table.frame, strata=WELL_KEYS, features=table.features, operation=method
        ).set_index(WELL_KEYS)
    raise PreprocessingError(f"Unknown aggregation backend {backend!r}")


def consensus_profiles(
    table: ProfileTable, processed: pd.DataFrame, method: str = "median"
) -> pd.DataFrame:
    """Summarize independent wells into one profile per condition.

    Consensus happens after evaluation, never before a split: collapsing
    replicates first would hide how noisy a single well is.
    """
    if table.level != "well":
        raise PreprocessingError("Consensus expects well profiles")
    if method not in {"mean", "median"}:
        raise PreprocessingError("Consensus method must be mean or median")
    if not table.frame.index.equals(processed.index):
        raise PreprocessingError("Processed features are not aligned with the table")
    if "condition_id" not in table.frame or table.frame.condition_id.isna().any():
        raise PreprocessingError("Consensus requires a complete condition_id")
    grouped = processed.groupby(table.frame.condition_id, sort=False)
    return grouped.agg(method).assign(well_count=grouped.size()).reset_index()
