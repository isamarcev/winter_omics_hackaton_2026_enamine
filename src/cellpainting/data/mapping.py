"""Turn a raw table into a validated :class:`ProfileTable`.

This module is the only place that decides which column is a feature, which is
an identifier and which is a target. Everything downstream trusts that decision.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from cellpainting.config import SchemaConfig
from cellpainting.contracts import KNOWN_IDENTIFIERS, PROFILE_LEVELS, ProfileTable
from cellpainting.data.enamine import normalize_wells, well_id
from cellpainting.data.readers import read_table, read_tables
from cellpainting.exceptions import DataContractError

logger = logging.getLogger(__name__)

METADATA_PREFIX = "Metadata_"
POSITION_COLUMNS: tuple[str, ...] = ("row", "column")


def load_profiles(
    path: str | Path | Sequence[str | Path], schema: SchemaConfig
) -> ProfileTable:
    """Read one or more tables, join the plate map if any, and validate the contract.

    Args:
        path: a profile table, or several that share the same columns.
        schema: column mapping, identifier construction and level declaration.

    Returns:
        A validated profile table.
    """
    paths = [path] if isinstance(path, (str, Path)) else list(path)
    frame = read_tables(paths).rename(columns=schema.mapping)
    frame = _drop_ignored(frame, schema)
    frame = _canonical_wells(frame)
    frame = _build_sample_id(frame, schema)
    if schema.plate_map:
        frame = _join_plate_map(frame, schema)
    table = build_profile_table(frame, schema)
    logger.info(
        "loaded %s level=%s rows=%d features=%d",
        ", ".join(str(item) for item in paths),
        table.level,
        len(table),
        len(table.features),
    )
    return table


def _drop_ignored(frame: pd.DataFrame, schema: SchemaConfig) -> pd.DataFrame:
    """Remove column families the team decided not to use.

    Real CellProfiler exports carry whole blocks of numeric columns that are
    neither identifiers nor the features you want (``Image_*`` summaries, for
    instance). Dropping them explicitly is safer than widening the feature
    prefixes and silently modelling them.
    """
    if not schema.drop_prefixes:
        return frame
    prefixes = tuple(schema.drop_prefixes)
    dropped = [column for column in frame.columns if column.startswith(prefixes)]
    if dropped:
        logger.info("dropped %d columns matching %s", len(dropped), prefixes)
    return frame.drop(columns=dropped)


def _canonical_wells(frame: pd.DataFrame) -> pd.DataFrame:
    """Give every row a ``well_id`` in the one spelling the plate map uses.

    Sources write the same well as ``C2``, ``C02`` or ``C - 2``, and some give
    the row and the column separately. Joining on the wrong spelling matches
    nothing, so both sides of every join pass through here first.
    """
    if "well_id" in frame.columns:
        return frame.assign(well_id=normalize_wells(frame.well_id))
    if {"row", "column"} <= set(frame.columns):
        rows = frame["row"].astype(str).str.strip().str.upper()
        columns = pd.to_numeric(frame["column"], errors="raise").astype(int)
        wells = [well_id(row, column) for row, column in zip(rows, columns, strict=True)]
        logger.info("built well_id from row and column")
        return frame.assign(well_id=wells)
    return frame


def _build_sample_id(frame: pd.DataFrame, schema: SchemaConfig) -> pd.DataFrame:
    """Construct ``sample_id`` from identifier columns when the source lacks one.

    Public profile sets usually identify a well by plate and well position
    rather than by a single key. Joining those columns is the honest way to get
    a stable identifier, and it keeps the original columns intact.

    Raises:
        DataContractError: a source column is missing or has empty values.
    """
    if not schema.sample_id_from or "sample_id" in frame.columns:
        return frame
    missing = [column for column in schema.sample_id_from if column not in frame.columns]
    if missing:
        raise DataContractError(f"schema.sample_id_from names absent columns: {missing}")
    parts = frame[schema.sample_id_from]
    if parts.isna().any().any():
        raise DataContractError(f"Columns {schema.sample_id_from} have missing values")
    frame = frame.copy()
    frame.insert(0, "sample_id", parts.astype(str).agg("/".join, axis=1))
    logger.info("built sample_id from %s", schema.sample_id_from)
    return frame


def _join_plate_map(frame: pd.DataFrame, schema: SchemaConfig) -> pd.DataFrame:
    """Attach plate-map annotations, requiring a match for every observation."""
    keys = schema.join_keys
    labels = _canonical_wells(read_table(schema.plate_map).rename(columns=schema.mapping))
    # why: a table that already states row and column keeps its own; the plate
    # map would only repeat them, and repeating is not overwriting.
    position = [name for name in POSITION_COLUMNS if name in frame and name not in keys]
    labels = labels.drop(columns=position, errors="ignore")
    missing_keys = [key for key in keys if key not in frame or key not in labels]
    if missing_keys:
        raise DataContractError(f"Plate-map keys missing from one side: {missing_keys}")
    if frame[keys].isna().any().any() or labels[keys].isna().any().any():
        raise DataContractError("Plate-map keys contain missing values")
    conflicting = (set(frame.columns) & set(labels.columns)) - set(keys)
    if conflicting:
        raise DataContractError(f"Plate map would overwrite columns: {sorted(conflicting)}")
    merged = frame.merge(labels, on=keys, how="left", validate="many_to_one", indicator=True)
    unmatched = merged.pop("_merge").ne("both")
    if unmatched.any() and not schema.drop_unmapped:
        raise DataContractError("Some observations have no plate-map row")
    if unmatched.any():
        logger.info("dropped %d observations absent from the plate map", int(unmatched.sum()))
        merged = merged.loc[~unmatched].reset_index(drop=True)
    return merged


def build_profile_table(frame: pd.DataFrame, schema: SchemaConfig) -> ProfileTable:
    """Validate a frame against the profile contract.

    Checks, in order: the declared level, unique non-missing ``sample_id``, a
    usable feature selection, numeric features without infinities, and unique
    well positions for well-level input.

    Raises:
        DataContractError: whenever one of those conditions fails.
    """
    if schema.level not in PROFILE_LEVELS:
        raise DataContractError(f"Unknown level {schema.level!r}")
    if frame.empty or not frame.columns.is_unique:
        raise DataContractError("Input is empty or has duplicate column names")
    frame = _build_sample_id(frame, schema)
    _check_sample_id(frame)

    targets = list(schema.targets)
    metadata = KNOWN_IDENTIFIERS | set(schema.metadata) | set(targets)
    features = _select_features(frame, schema, metadata)
    frame = _coerce_types(frame, features, metadata)
    _check_well_positions(frame, schema.level)
    return ProfileTable(
        frame.reset_index(drop=True),
        features,
        schema.level,  # type: ignore[arg-type]
        [column for column in targets if column in frame.columns],
    )


def _check_sample_id(frame: pd.DataFrame) -> None:
    """Every observation needs a stable, unique identifier."""
    if "sample_id" not in frame.columns:
        raise DataContractError(
            "Expected a sample_id column: map one with schema.mapping, "
            "or build one with schema.sample_id_from"
        )
    if frame.sample_id.isna().any():
        raise DataContractError("sample_id has missing values")
    if frame.sample_id.astype(str).duplicated().any():
        raise DataContractError("sample_id is not unique")


def _select_features(frame: pd.DataFrame, schema: SchemaConfig, metadata: set[str]) -> list[str]:
    """Use the declared feature list, or fall back to the configured prefixes."""
    prefixes = tuple(schema.prefixes)
    features = (
        list(schema.features)
        if schema.features is not None
        else [column for column in frame.columns if column.startswith(prefixes)]
    )
    if not features:
        raise DataContractError(
            f"No feature columns found. Declare schema.features or adjust prefixes {prefixes}"
        )
    if len(set(features)) != len(features):
        raise DataContractError("Duplicate feature names")
    unknown = set(features) - set(frame.columns)
    if unknown:
        raise DataContractError(f"Declared features are absent: {sorted(unknown)}")
    overlap = set(features) & metadata
    if overlap:
        raise DataContractError(f"These columns are both feature and metadata: {sorted(overlap)}")
    if any(column.startswith(METADATA_PREFIX) for column in features):
        raise DataContractError(f"A {METADATA_PREFIX}* column cannot be a feature")
    return features


def _coerce_types(frame: pd.DataFrame, features: list[str], metadata: set[str]) -> pd.DataFrame:
    """Cast features to float and refuse ambiguous unmapped numeric columns."""
    frame = frame.copy()
    for column in frame.columns:
        if column in features:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        elif (
            column not in metadata
            and not column.startswith(METADATA_PREFIX)
            and pd.to_numeric(frame[column].dropna(), errors="coerce").notna().any()
        ):
            raise DataContractError(
                f"Column {column!r} is numeric but unmapped. "
                "Declare it under schema.features or schema.metadata"
            )
    if np.isinf(frame[features].to_numpy(dtype=float)).any():
        raise DataContractError("Infinite values in morphology features")
    return frame


def _check_well_positions(frame: pd.DataFrame, level: str) -> None:
    """A physical well must appear once in a well-level table."""
    keys = ["plate_id", "well_id"]
    if level == "well" and set(keys) <= set(frame.columns) and frame.duplicated(keys).any():
        raise DataContractError("Duplicate plate_id/well_id in well-level input")


def suggest_mapping(frame: pd.DataFrame, prefixes: tuple[str, ...] = ()) -> dict[str, object]:
    """Describe an unfamiliar table so a schema can be written quickly.

    Used by ``cellpainting inspect`` on data nobody has mapped yet: it reports
    which columns look like features, which look like identifiers, and which
    canonical names are still unmapped.

    Args:
        frame: a raw table straight off disk.
        prefixes: feature prefixes to test in addition to the usual ones.

    Returns:
        Candidate features, candidate identifiers and the required names that
        are still missing.
    """
    tested = tuple(prefixes) + ("Cells_", "Nuclei_", "Cytoplasm_", "Feature_", "emb_")
    columns = list(frame.columns)
    by_prefix = {
        prefix: sum(column.startswith(prefix) for column in columns)
        for prefix in tested
        if any(column.startswith(prefix) for column in columns)
    }
    numeric = [
        column
        for column in columns
        if pd.to_numeric(frame[column].dropna().head(200), errors="coerce").notna().all()
    ]
    identifiers = {
        column: frame[column].nunique(dropna=True)
        for column in columns
        if column not in numeric or frame[column].nunique(dropna=True) <= max(2, len(frame) // 10)
    }
    return {
        "rows": len(frame),
        "columns": len(columns),
        "feature_prefixes": by_prefix,
        "candidate_identifiers": dict(sorted(identifiers.items(), key=lambda item: item[1])[:40]),
        "missing_canonical": sorted(KNOWN_IDENTIFIERS - set(columns)),
    }
