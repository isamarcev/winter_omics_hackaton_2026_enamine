"""An offline stand-in for the Enamine plates.

Same shape as the real thing — 52 wells by 238 IN Carta-style features, or the
20-well bonus block by 19 features — so the whole warm-up can be written,
tested and reviewed before the data arrives. On Friday only the input path
changes.

The effects are inserted by hand. A result on this fixture says the code
works, never that the biology works.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from cellpainting.data.enamine import DMSO, bonus_plate_map, main_plate_map
from cellpainting.exceptions import DataContractError

logger = logging.getLogger(__name__)

MAIN_FEATURES = 238
BONUS_FEATURES = 19
MAIN_PLATE_ID = "4T1-P1"
BONUS_PLATE_ID = "MDAMB231-P1"
COUNT_FEATURE = "Nuclei Count wv1"
CONTROL_COUNT = 3000.0

#: Object and channel combinations IN Carta reports for the 4T1 plate.
MAIN_OBJECT_CHANNELS: tuple[tuple[str, str], ...] = (
    *(("Nuclei", channel) for channel in ("wv1", "wv2", "wv3", "wv5")),
    *(("Cells", channel) for channel in ("wv2", "wv3", "wv4", "wv5")),
    ("Organelles", "wv4"),
)
#: The bonus plate has no ER channel and no texture features.
BONUS_OBJECT_CHANNELS: tuple[tuple[str, str], ...] = (
    *(("Nuclei", channel) for channel in ("wv1", "wv3", "wv5")),
    *(("Cells", channel) for channel in ("wv3", "wv4", "wv5")),
    ("Organelles", "wv4"),
)

MORPHOMETRY: tuple[str, ...] = (
    "Area",
    "Perimeter",
    "Elongation",
    "Compactness",
    "Form Factor",
    "Major Axis",
    "Minor Axis",
    "Roundness",
    "Diameter",
    "Solidity",
    "Extent",
)
INTENSITY: tuple[str, ...] = (
    "Mean Intensity",
    "Total Intensity",
    "Max Intensity",
    "Intensity SD",
    "Integrated Intensity",
    "Min Intensity",
    "Median Intensity",
)
TEXTURE: tuple[str, ...] = (
    "Entropy",
    "Energy",
    "GLNU",
    "Run Length Emphasis",
    "Contrast",
    "Homogeneity",
    "SRE",
    "LRE",
    "Haralick Correlation",
)

#: Relative cell count left at each dose, as a fraction of the control.
DOSE_SURVIVAL: dict[str, float] = {
    "control": 1.0,
    "EC20": 0.85,
    "EC50": 0.55,
    "EC80": 0.2,
    "EC90": 0.13,
}
#: How far the morphological profile moves at each dose.
DOSE_STRENGTH: dict[str, float] = {
    "control": 0.0,
    "EC20": 0.3,
    "EC50": 0.8,
    "EC80": 1.3,
    "EC90": 1.6,
}

WELL_NOISE = 0.25
MISSING_RATE = 0.002


def feature_names(
    count: int, object_channels: tuple[tuple[str, str], ...], texture: bool = True
) -> list[str]:
    """Build a deterministic catalogue of ``Object Measurement wvN`` names.

    Args:
        count: how many names to return.
        object_channels: the object and channel pairs that exist.
        texture: whether this plate carries texture features.

    Returns:
        Exactly ``count`` names, starting with the nuclei count.

    Raises:
        DataContractError: the catalogue cannot produce that many names.
    """
    measurements = _interleave(MORPHOMETRY, INTENSITY, *(TEXTURE,) if texture else ())
    names = [COUNT_FEATURE]
    names += [
        f"{obj} {measurement} {channel}"
        for measurement in measurements
        for obj, channel in object_channels
        if f"{obj} {measurement} {channel}" != COUNT_FEATURE
    ]
    if len(names) < count:
        raise DataContractError(f"The catalogue yields {len(names)} names, {count} were requested")
    return names[:count]


def _interleave(*families: tuple[str, ...]) -> list[str]:
    """Take measurements family by family in turn.

    Why: a plate with fewer features must still span intensity, shape and
    texture, which a plain concatenation would not — it would hand the bonus
    fixture nineteen shape features and nothing else.
    """
    ordered: list[str] = []
    for index in range(max(len(family) for family in families)):
        ordered += [family[index] for family in families if index < len(family)]
    return ordered


def generate_enamine(
    seed: int = 42, plate: str = "main", column_gradient: float = 0.0
) -> pd.DataFrame:
    """Build a well-level table shaped like the Enamine export.

    Args:
        seed: random seed.
        plate: ``main`` for the 4T1 plate, ``bonus`` for the MDA-MB-231 block.
        column_gradient: strength of a technical gradient across the plate
            columns, in units of the per-feature spread. Zero by default; set
            it to see the position check in ``compare`` fire on a plate that
            really has an edge effect.

    Returns:
        One row per well: plate-map identifiers followed by the features.

    Raises:
        DataContractError: the plate name is unknown.
    """
    if plate == "main":
        layout, plate_id = main_plate_map(), MAIN_PLATE_ID
        names = feature_names(MAIN_FEATURES, MAIN_OBJECT_CHANNELS, texture=True)
    elif plate == "bonus":
        layout, plate_id = bonus_plate_map(), BONUS_PLATE_ID
        names = feature_names(BONUS_FEATURES, BONUS_OBJECT_CHANNELS, texture=False)
    else:
        raise DataContractError(f"Unknown plate {plate!r}; expected 'main' or 'bonus'")

    rng = np.random.default_rng(seed)
    values = _measurements(rng, layout, names, column_gradient)
    frame = layout.assign(plate_id=plate_id)
    frame.insert(0, "sample_id", frame.plate_id + "/" + frame.well_id)
    logger.info("generated %s fixture: %d wells, %d features", plate, len(frame), len(names))
    return frame.join(values)


def _measurements(
    rng: np.random.Generator,
    layout: pd.DataFrame,
    names: list[str],
    column_gradient: float = 0.0,
) -> pd.DataFrame:
    """Baseline, per-compound direction, dose scaling and technical noise.

    The optional column gradient is added to every well in the same column,
    whatever the compound — which is exactly what makes it estimable.
    """
    baseline = rng.uniform(50.0, 500.0, size=len(names))
    spread = baseline * rng.uniform(0.05, 0.2, size=len(names))
    compounds = sorted(set(layout.compound_id) - {DMSO})
    directions = {
        compound: rng.normal(size=len(names)) * rng.binomial(1, 0.35, size=len(names))
        for compound in compounds
    }

    columns = sorted(layout.column.unique())
    gradient = {
        column: column_gradient * index / max(len(columns) - 1, 1) * rng.normal(size=len(names))
        for index, column in enumerate(columns)
    }
    rows = []
    for record in layout.itertuples():
        strength = DOSE_STRENGTH[record.dose]
        shift = directions.get(record.compound_id, np.zeros(len(names))) * strength
        well = baseline + spread * (
            shift + gradient[record.column] + rng.normal(scale=WELL_NOISE, size=len(names))
        )
        rows.append(well)

    values = pd.DataFrame(np.array(rows), columns=names, index=layout.index)
    values[COUNT_FEATURE] = [
        CONTROL_COUNT * DOSE_SURVIVAL[dose] * rng.normal(1.0, 0.08) for dose in layout.dose
    ]
    return _degenerate(rng, values, names)


def _degenerate(rng: np.random.Generator, values: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Plant the features warm-up selection is supposed to remove.

    Without them a passing run would prove nothing about step 2.
    """
    values[names[-1]] = 1.0  # a constant feature: zero variance
    values[names[-2]] = values[names[1]]  # a perfect duplicate: |r| = 1
    values[names[-3]] = 100.0 + rng.normal(scale=1e-6, size=len(values))  # no CV in control
    mask = rng.random(values.shape) < MISSING_RATE
    mask[:, list(values.columns).index(COUNT_FEATURE)] = False
    return values.mask(pd.DataFrame(mask, index=values.index, columns=values.columns))
