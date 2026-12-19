"""Quantities the bonus plate does not report, built from the ones it does.

Nineteen features leave out the two that separate the candidate classes best:
the total DNA of a nucleus and anything normalized to cell size. Both can be
approximated from well means — area times mean intensity, a count divided by
the cell area — and which features go into which quantity is declared in
``configs/moa_classes.yaml``, next to the expectations they inform.

These are estimates from well means, not measurements: a product of two means
is not the mean of the product, there is no distribution over cells, and
multinucleation is invisible. They are read feature by feature, as the task
asks, and never folded into a profile correlation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cellpainting.analysis.pooled_scale import pooled_within_sd
from cellpainting.bonus.moa_evidence import DOWN, UNCHANGED, UP
from cellpainting.exceptions import ConfigError

logger = logging.getLogger(__name__)

PERCENT = 100.0
DEFAULT_THRESHOLD = 3.0
AGREES, OPPOSES, NEUTRAL = "agrees", "opposes", "neutral"
REFERENCE_COLUMNS: frozenset[str] = frozenset(
    {"class_id", "class_label", "observation", "direction", "share_up", "share_down"}
)


@dataclass(frozen=True)
class DerivedQuantity:
    """One quantity as a product of features over a product of features.

    Attributes:
        id: short key.
        label: human wording for tables and figures.
        numerator: features multiplied together.
        denominator: features the product is divided by; may be empty.
        reference: id of the reference observation with the same meaning, if any.
    """

    id: str
    label: str
    numerator: list[str]
    denominator: list[str] = field(default_factory=list)
    reference: str | None = None

    @property
    def features(self) -> list[str]:
        """Every feature this quantity is computed from."""
        return [*self.numerator, *self.denominator]


@dataclass(frozen=True)
class DerivedSpec:
    """The declared quantities and the |z| above which one counts as changed."""

    threshold: float
    quantities: list[DerivedQuantity]


def load_derived_spec(path: str | Path) -> DerivedSpec:
    """Read the ``derived`` section of the class file; absent means no quantities.

    Raises:
        ConfigError: the file is malformed or a quantity has no numerator.
    """
    parsed = yaml.safe_load(Path(path).read_text())
    if not isinstance(parsed, dict):
        raise ConfigError(f"{path} does not contain a YAML mapping")
    section = parsed.get("derived") or {}
    try:
        quantities = [DerivedQuantity(**item) for item in section.get("quantities", [])]
    except TypeError as error:
        raise ConfigError(f"Malformed derived quantity in {path}: {error}") from error
    if any(not quantity.numerator for quantity in quantities):
        raise ConfigError(f"Every derived quantity in {path} needs a numerator")
    return DerivedSpec(float(section.get("threshold", DEFAULT_THRESHOLD)), quantities)


def derived_values(frame: pd.DataFrame, spec: DerivedSpec) -> pd.DataFrame:
    """Compute every quantity whose features are all present, one column each.

    A quantity with a missing feature is skipped and logged: an absent
    feature is not a zero.
    """
    columns = {}
    for quantity in spec.quantities:
        missing = [name for name in quantity.features if name not in frame.columns]
        if missing:
            logger.info("derived quantity %s skipped; no %s", quantity.id, missing)
            continue
        value = frame[quantity.numerator].astype(float).prod(axis=1)
        if quantity.denominator:
            value = value / frame[quantity.denominator].astype(float).prod(axis=1)
        columns[quantity.id] = value
    return pd.DataFrame(columns, index=frame.index)


def well_changes(values: pd.DataFrame, conditions: pd.Series, control: str) -> pd.DataFrame:
    """Every well as a percentage change from the control mean, in long form."""
    reference = values[conditions.eq(control).to_numpy()].mean()
    percent = PERCENT * (values / reference - 1.0)
    long = percent.assign(condition_id=conditions.to_numpy()).melt(
        id_vars="condition_id", var_name="quantity", value_name="percent_of_control"
    )
    return long


def summarize_changes(
    values: pd.DataFrame, conditions: pd.Series, control: str, spec: DerivedSpec
) -> pd.DataFrame:
    """Change of every quantity in every condition, with its spread and verdict.

    The z-score divides the difference of means by the replicate spread pooled
    over all conditions, so three treated wells are judged against the noise of
    the whole plate and not of themselves.

    Returns:
        One row per condition and quantity: mean change in percent, the lowest
        and highest well, the z-score and ``up`` / ``down`` / ``unchanged``.
    """
    labels = {quantity.id: quantity.label for quantity in spec.quantities}
    spread = pooled_within_sd(values, conditions)
    wells = well_changes(values, conditions, control)
    grouped = wells.groupby(["condition_id", "quantity"], sort=False).percent_of_control
    summary = grouped.agg(percent_change="mean", percent_min="min", percent_max="max")
    means = values.groupby(conditions.to_numpy(), sort=False).mean()
    z = ((means - means.loc[control]) / spread).stack().rename("z_pooled")
    summary = summary.join(z.rename_axis(["condition_id", "quantity"])).reset_index()
    summary.insert(2, "label", summary.quantity.map(labels))
    summary["state"] = np.select(
        [summary.z_pooled >= spec.threshold, summary.z_pooled <= -spec.threshold],
        [UP, DOWN],
        default=UNCHANGED,
    )
    return summary


def read_reference_directions(path: str | Path) -> pd.DataFrame:
    """The class directions written by a ``moa_reference`` run.

    Raises:
        ConfigError: the file is absent or is not that table.
    """
    if not Path(path).is_file():
        raise ConfigError(f"No reference directions at {path}; run the moa_reference task first")
    directions = pd.read_csv(path)
    missing = REFERENCE_COLUMNS - set(directions.columns)
    if missing:
        raise ConfigError(f"{path} lacks the columns {sorted(missing)}")
    return directions


def match_reference(
    summary: pd.DataFrame, directions: pd.DataFrame, spec: DerivedSpec
) -> pd.DataFrame:
    """Put each observed direction next to what a reference class typically does.

    Same direction agrees, up against down opposes, anything else is neutral:
    a class whose members disagree among themselves predicts nothing.

    Returns:
        One row per condition, class and shared observation.
    """
    lookup = {quantity.id: quantity.reference for quantity in spec.quantities if quantity.reference}
    observed = summary[summary.quantity.isin(lookup)].assign(
        observation=lambda frame: frame.quantity.map(lookup)
    )
    merged = observed.merge(directions, on="observation", suffixes=("", "_reference"))
    merged = merged.rename(columns={"state": "observed", "direction": "reference"})
    opposite = merged[["observed", "reference"]].apply(set, axis=1).eq({UP, DOWN})
    merged["verdict"] = np.select(
        [merged.observed == merged.reference, opposite], [AGREES, OPPOSES], default=NEUTRAL
    )
    keep = ["condition_id", "class_id", "class_label", "observation", "observed", "reference"]
    return merged[[*keep, "share_up", "share_down", "verdict"]]


def reference_agreement(matches: pd.DataFrame) -> pd.DataFrame:
    """Agreements minus oppositions per condition and class, best first.

    A compatibility count over a handful of dependent observations — not a
    probability of the class.
    """
    counts = (
        matches.groupby(["condition_id", "class_id", "class_label", "verdict"], sort=False)
        .size()
        .unstack("verdict", fill_value=0)
        .reindex(columns=[AGREES, OPPOSES, NEUTRAL], fill_value=0)
        .reset_index()
    )
    counts["score"] = counts[AGREES] - counts[OPPOSES]
    counts["observations"] = counts[[AGREES, OPPOSES, NEUTRAL]].sum(axis=1)
    return counts.sort_values(
        ["condition_id", "score"], ascending=[True, False], kind="stable"
    ).reset_index(drop=True)
