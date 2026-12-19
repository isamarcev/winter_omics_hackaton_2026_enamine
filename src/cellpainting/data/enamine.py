"""The Enamine plate layouts, written down once.

The main plate has a trap in it: row K is empty and EC20 of Cmpd 2 sits in row
O, not where a loop over consecutive rows would put it. That fact lives here
and nowhere else — every other module asks for a plate map instead of deriving
one from row order.

Well identifiers are emitted zero padded (``C02``), because that is how plate
readers usually write them. ``pad=False`` gives ``C2`` for sources that do not.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from cellpainting.exceptions import DataContractError

logger = logging.getLogger(__name__)

DMSO = "DMSO"
NEGATIVE_CONTROL = "negative"
TREATMENT = "treatment"
CONTROL_DOSE = "control"

#: Main plate (4T1): row letter to compound and dose. Row K is intentionally
#: absent — it is empty on the plate.
MAIN_ROWS: dict[str, tuple[str, str]] = {
    "B": (DMSO, CONTROL_DOSE),
    "C": ("Piperine", "EC90"),
    "D": ("Piperine", "EC50"),
    "E": ("Piperine", "EC20"),
    "F": ("Cmpd 1", "EC90"),
    "G": ("Cmpd 1", "EC50"),
    "H": ("Cmpd 1", "EC20"),
    "I": ("Cmpd 2", "EC90"),
    "J": ("Cmpd 2", "EC50"),
    "O": ("Cmpd 2", "EC20"),  # why: not row K — the plate skips it
    "L": ("Cmpd 3", "EC90"),
    "M": ("Cmpd 3", "EC50"),
    "N": ("Cmpd 3", "EC20"),
}

#: Columns used by the main plate: four adjacent wells are four replicates.
MAIN_COLUMNS: tuple[int, ...] = (2, 3, 4, 5)

#: Bonus plate (MDA-MB-231): compound X occupies three rows by three columns.
BONUS_COMPOUND = "Cmpd X"
BONUS_ROWS: tuple[str, ...] = ("I", "J", "K")
BONUS_DOSE_COLUMNS: dict[int, str] = {15: "EC80", 16: "EC50", 17: "EC20"}
#: Everything else in the H14–L17 block is DMSO: column 14 of I/J/K plus rows H and L.
BONUS_BLOCK_ROWS: tuple[str, ...] = ("H", "I", "J", "K", "L")
BONUS_BLOCK_COLUMNS: tuple[int, ...] = (14, 15, 16, 17)

#: A well as plate software writes it: ``C2``, ``C02``, ``c - 2``, ``C_02``.
WELL_PATTERN = re.compile(r"\s*([A-Za-z])\s*[-_ ]?\s*(\d{1,2})\s*")

PLATE_MAP_COLUMNS: list[str] = [
    "well_id",
    "row",
    "column",
    "compound_id",
    "dose",
    "condition_id",
    "control_type",
    "replicate_id",
]


def well_id(row: str, column: int, pad: bool = True) -> str:
    """Compose a well identifier from a row letter and a column number."""
    return f"{row}{column:02d}" if pad else f"{row}{column}"


def normalize_well(value: str, pad: bool = True) -> str:
    """Rewrite a well identifier into the padded or unpadded convention.

    Sources disagree on ``C2`` versus ``C02``; a join on the wrong one silently
    matches nothing, so both sides are normalized before merging.

    Raises:
        DataContractError: the value is not a row letter followed by a column
            number, with an optional space, dash or underscore between them.
    """
    match = WELL_PATTERN.fullmatch(str(value))
    if match is None:
        raise DataContractError(f"{value!r} is not a well identifier like C02")
    return well_id(match.group(1).upper(), int(match.group(2)), pad)


def normalize_wells(values: pd.Series, pad: bool = True) -> pd.Series:
    """Normalize a column of well identifiers, leaving foreign formats alone.

    A value that does not look like a 384-well position (a 1536-well ``AA01``,
    a free-text label) is returned unchanged: this is a convenience for
    joining, and a join that then finds no partner reports it loudly.
    """

    def convert(value: object) -> object:
        match = WELL_PATTERN.fullmatch(str(value))
        return value if match is None else well_id(match.group(1).upper(), int(match.group(2)), pad)

    return values.map(convert)


def main_plate_map(pad: bool = True) -> pd.DataFrame:
    """The 52 wells of the 4T1 plate: 12 compound × dose conditions plus DMSO.

    Returns:
        One row per well with compound, dose, condition and control annotation.
    """
    rows = [
        _well_row(row, column, compound, dose, index, pad)
        for row, (compound, dose) in MAIN_ROWS.items()
        for index, column in enumerate(MAIN_COLUMNS, start=1)
    ]
    return _frame(rows)


def bonus_plate_map(pad: bool = True) -> pd.DataFrame:
    """The 20 wells of the MDA-MB-231 block: 9 compound X wells and 11 DMSO."""
    rows = []
    counters: dict[str, int] = {}
    for row in BONUS_BLOCK_ROWS:
        for column in BONUS_BLOCK_COLUMNS:
            treated = row in BONUS_ROWS and column in BONUS_DOSE_COLUMNS
            compound = BONUS_COMPOUND if treated else DMSO
            dose = BONUS_DOSE_COLUMNS[column] if treated else CONTROL_DOSE
            condition = f"{compound} {dose}" if treated else DMSO
            counters[condition] = counters.get(condition, 0) + 1
            rows.append(_well_row(row, column, compound, dose, counters[condition], pad))
    return _frame(rows)


def _well_row(row: str, column: int, compound: str, dose: str, replicate: int, pad: bool) -> tuple:
    """One plate-map record."""
    condition = DMSO if compound == DMSO else f"{compound} {dose}"
    control = NEGATIVE_CONTROL if compound == DMSO else TREATMENT
    return (
        well_id(row, column, pad),
        row,
        column,
        compound,
        dose,
        condition,
        control,
        f"R{replicate}",
    )


def _frame(rows: list[tuple]) -> pd.DataFrame:
    """Validate and wrap plate-map records."""
    frame = pd.DataFrame(rows, columns=PLATE_MAP_COLUMNS)
    if frame.well_id.duplicated().any():
        raise DataContractError("Plate map assigns the same well twice")
    return frame


def write_plate_map(path: str | Path, plate: str = "main", pad: bool = True) -> Path:
    """Write a plate map to CSV for use as ``schema.plate_map``.

    Args:
        path: destination CSV.
        plate: ``main`` or ``bonus``.
        pad: emit ``C02`` rather than ``C2``.

    Raises:
        DataContractError: the plate name is unknown.
    """
    builders = {"main": main_plate_map, "bonus": bonus_plate_map}
    if plate not in builders:
        raise DataContractError(f"Unknown plate {plate!r}. Available: {sorted(builders)}")
    frame = builders[plate](pad)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    logger.info("wrote %s plate map with %d wells to %s", plate, len(frame), destination)
    return destination
