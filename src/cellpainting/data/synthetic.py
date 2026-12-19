"""A synthetic plate generator used to exercise the pipeline offline.

The effects are inserted by hand, so results on this fixture say that the code
works, never that the biology works.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cellpainting.exceptions import DataContractError

logger = logging.getLogger(__name__)

WELLS_PER_PLATE = 384
COLUMNS_PER_PLATE = 24
OUTLIER_RATE = 0.001
MISSING_RATE = 0.008
OUTLIER_SHIFT = 8.0


def generate_synthetic(
    seed: int = 42,
    compounds: int = 100,
    classes: int = 5,
    batches: int = 4,
    repeats: int = 3,
    controls: int = 20,
    features: int = 200,
) -> pd.DataFrame:
    """Build a well-level table with batch effects, replicates and controls.

    The last two feature columns are deliberately degenerate: one duplicates
    another feature and one is constant, so feature selection has something to
    remove.

    Args:
        seed: random seed.
        compounds: distinct treatments.
        classes: artificial mechanism classes shared across compounds.
        batches: independent batches, each with its own offset.
        repeats: wells per compound per batch.
        controls: negative-control wells per batch.
        features: morphology columns to emit.

    Returns:
        A frame ready for :func:`cellpainting.data.mapping.build_profile_table`.
    """
    _check_dimensions(compounds, classes, batches, repeats, controls, features)
    rng = np.random.default_rng(seed)
    class_effects = rng.normal(size=(classes, features))
    compound_effects = rng.normal(size=(compounds, features))

    rows: list[tuple] = []
    values: list[np.ndarray] = []
    for batch in range(batches):
        treatments = np.tile(np.arange(compounds), repeats)
        rng.shuffle(treatments)
        plates = int(np.ceil((len(treatments) + controls) / WELLS_PER_PLATE))
        if plates > controls:
            raise DataContractError("Need at least one negative control per plate")
        batch_effect = rng.normal(size=features)
        for plate_index in range(plates):
            plate = f"B{batch}-P{plate_index}"
            offset = batch_effect + rng.normal(scale=0.4, size=features)
            well_ids = _plate_layout(treatments, controls, plate_index, plates)
            rng.shuffle(well_ids)
            for position, compound in enumerate(well_ids):
                rows.append(_well_metadata(batch, plate, position, compound, classes))
                values.append(
                    offset
                    + rng.normal(size=features)
                    + (
                        class_effects[compound % classes] + compound_effects[compound]
                        if compound >= 0
                        else 0
                    )
                )
    return _assemble(rng, rows, np.array(values), features)


def _check_dimensions(
    compounds: int, classes: int, batches: int, repeats: int, controls: int, features: int
) -> None:
    """Reject generator settings that cannot produce a usable plate."""
    if compounds < classes or min(classes, batches, repeats, controls) < 1 or features < 5:
        raise DataContractError("Insufficient generator dimensions")


def _plate_layout(
    treatments: np.ndarray, controls: int, plate_index: int, plates: int
) -> np.ndarray:
    """Deal treatments and controls across the plates of one batch."""
    control_count = len(range((plate_index - len(treatments)) % plates, controls, plates))
    return np.r_[treatments[plate_index::plates], np.full(control_count, -1)]


def _well_metadata(batch: int, plate: str, position: int, compound: int, classes: int) -> tuple:
    """Identifiers for one well; a negative compound index marks a control."""
    treated = compound >= 0
    well = f"{chr(65 + position // COLUMNS_PER_PLATE)}{position % COLUMNS_PER_PLATE + 1:02}"
    sample = f"{plate}/{well}"
    return (
        sample,
        plate,
        well,
        f"B{batch}",
        f"C{compound}" if treated else None,
        f"C{compound}" if treated else "vehicle",
        sample,
        "treatment" if treated else "negative",
        f"L{compound % classes}" if treated else None,
    )


def _assemble(
    rng: np.random.Generator, rows: list[tuple], values: np.ndarray, features: int
) -> pd.DataFrame:
    """Add technical artefacts and join metadata to the measurement matrix."""
    values[rng.random(values.shape) < OUTLIER_RATE] += OUTLIER_SHIFT
    values[:, -2] = values[:, 0]  # a perfectly correlated feature
    values[:, -1] = 1.0  # a constant feature
    values[rng.random(values.shape) < MISSING_RATE] = np.nan
    metadata = pd.DataFrame(
        rows,
        columns=[
            "sample_id",
            "plate_id",
            "well_id",
            "batch_id",
            "compound_id",
            "condition_id",
            "replicate_id",
            "control_type",
            "moa",
        ],
    )
    measurements = pd.DataFrame(values, columns=[f"Cells_F{i}" for i in range(features)])
    return metadata.join(measurements)


def _enamine_fixture(seed: int = 42, plate: str = "main") -> pd.DataFrame:
    """The Enamine-shaped fixture, imported lazily to keep this module light."""
    from cellpainting.data.synthetic_enamine import generate_enamine

    return generate_enamine(seed=seed, plate=plate)


#: ``generator.kind`` in a config chooses one of these.
GENERATORS = {"random": generate_synthetic, "enamine": _enamine_fixture}


def write_fixture(path: str | Path, params: dict[str, object]) -> Path:
    """Write a synthetic dataset and the parameters that produced it.

    Args:
        path: destination ``.parquet``.
        params: generator arguments; ``kind`` selects the generator and
            defaults to the random plate.

    Refuses to overwrite: a fixture that silently changes invalidates every
    result recorded against it.
    """
    settings = dict(params)
    kind = str(settings.pop("kind", "random"))
    if kind not in GENERATORS:
        raise DataContractError(f"Unknown generator {kind!r}. Available: {sorted(GENERATORS)}")
    destination = Path(path)
    if destination.suffix != ".parquet":
        raise DataContractError("Expected a .parquet destination")
    if destination.exists():
        raise DataContractError(f"{destination} already exists; choose a new path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    GENERATORS[kind](**settings).to_parquet(destination, index=False)  # type: ignore[arg-type]
    destination.with_suffix(".generator.json").write_text(json.dumps(params, indent=2))
    logger.info("wrote synthetic fixture %s", destination)
    return destination
