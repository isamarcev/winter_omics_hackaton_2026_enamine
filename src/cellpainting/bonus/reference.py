"""What does a mechanism-of-action class do, according to a public reference?

The bonus is argued from expectations — "an HDAC inhibitor enlarges the
nucleus" — and an expectation taken from memory is a guess. This module reads
the same statements off annotated reference profiles: for every class, how
many of its compounds move each observation, and which way.

The reference was made on another cell line with other software, so only the
*direction* of a named measurement is carried over, never a profile vector.
Every class is shown next to two baselines, the control wells and the whole
library, because a direction that most of the library shares says nothing
about one class.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from cellpainting.exceptions import ConfigError, EvaluationError

logger = logging.getLogger(__name__)

UP, DOWN, MIXED, UNCHANGED = "up", "down", "mixed", "unchanged"
#: Baseline rows reported next to the classes.
LIBRARY, CONTROL = "library", "control"
AGREES, CONFLICTS, NOT_SEEN, NOT_COVERED = "agrees", "conflicts", "not seen", "not covered"


@dataclass(frozen=True)
class ReferenceClass:
    """A mechanism class as the reference annotates it.

    Attributes:
        id: the class key shared with the evidence book.
        label: human wording for the tables.
        pattern: a regular expression matched against the reference's
            mechanism annotation.
    """

    id: str
    label: str
    pattern: str


@dataclass(frozen=True)
class ReferenceObservation:
    """An observation and the reference features that carry the same meaning."""

    id: str
    label: str
    features: list[str]


@dataclass(frozen=True)
class ReferenceSpec:
    """How the reference is read: who is in a class and what counts as a change."""

    threshold: float
    agreement: float
    minimum_dose: float
    moa_column: str
    control: str
    classes: list[ReferenceClass]
    observations: list[ReferenceObservation]
    names: dict[str, str] | None = None

    @property
    def features(self) -> list[str]:
        """Every reference feature the observations need, without repeats."""
        ordered = [name for item in self.observations for name in item.features]
        return list(dict.fromkeys(ordered))


def load_reference_spec(path: str | Path) -> ReferenceSpec:
    """Read the reference definition the biologists maintain.

    Raises:
        ConfigError: the file is malformed or a threshold is out of range.
    """
    parsed = yaml.safe_load(Path(path).read_text())
    if not isinstance(parsed, dict):
        raise ConfigError(f"{path} does not contain a YAML mapping")
    try:
        spec = ReferenceSpec(
            threshold=float(parsed["threshold"]),
            agreement=float(parsed["agreement"]),
            minimum_dose=float(parsed["minimum_dose"]),
            moa_column=str(parsed["moa_column"]),
            control=str(parsed["control"]),
            classes=[ReferenceClass(**item) for item in parsed["classes"]],
            observations=[ReferenceObservation(**item) for item in parsed["observations"]],
            names=parsed.get("names"),
        )
    except (KeyError, TypeError) as error:
        raise ConfigError(f"{path} is not a valid reference definition: {error}") from error
    if not 0.5 < spec.agreement <= 1.0:
        raise ConfigError("agreement must be above 0.5: a direction needs a majority")
    if spec.threshold <= 0 or not spec.classes or not spec.observations:
        raise ConfigError(f"{path} needs a positive threshold, classes and observations")
    return spec


def observation_values(frame: pd.DataFrame, spec: ReferenceSpec) -> pd.DataFrame:
    """One column per observation: the median of its reference features.

    Raises:
        EvaluationError: a declared feature is absent from the reference.
    """
    missing = [name for name in spec.features if name not in frame.columns]
    if missing:
        raise EvaluationError(f"The reference lacks declared features: {missing}")
    return pd.DataFrame(
        {item.id: frame[item.features].median(axis=1) for item in spec.observations},
        index=frame.index,
    )


def compound_effects(frame: pd.DataFrame, spec: ReferenceSpec) -> pd.DataFrame:
    """One row per compound: its observations at the doses worth reading.

    A compound is summarized by the median over its profiles at or above
    ``minimum_dose``. Control profiles carry no dose series, so each control
    well stays a row of its own — that is the noise the classes are judged
    against.

    Returns:
        ``compound_id``, the mechanism annotation, ``is_control`` and one
        column per observation.

    Raises:
        EvaluationError: a required column is absent or no profile qualifies.
    """
    for column in ("compound_id", "dose", spec.moa_column):
        if column not in frame.columns:
            raise EvaluationError(f"The reference has no {column!r} column")
    values = observation_values(frame, spec)
    is_control = frame.compound_id.eq(spec.control)
    strong = pd.to_numeric(frame.dose, errors="coerce").ge(spec.minimum_dose) & ~is_control
    if not strong.any():
        raise EvaluationError(f"No treated profile at dose >= {spec.minimum_dose}")
    treated = (
        values[strong]
        .groupby(frame.compound_id[strong])
        .median()
        .join(frame[strong].groupby("compound_id")[spec.moa_column].first())
        .reset_index()
        .assign(is_control=False)
    )
    controls = values[is_control].assign(
        compound_id=spec.control, is_control=True, **{spec.moa_column: spec.control}
    )
    return pd.concat([treated, controls], ignore_index=True)


def class_members(effects: pd.DataFrame, spec: ReferenceSpec) -> pd.DataFrame:
    """Compound effects once per class a compound belongs to, baselines included.

    A compound annotated with two mechanisms counts in both classes: the
    annotation does not say which one produced the phenotype.
    """
    treated = effects[~effects.is_control]
    annotation = treated[spec.moa_column].fillna("")
    groups = [
        treated[annotation.str.contains(item.pattern, case=False, regex=True)].assign(
            class_id=item.id, class_label=item.label
        )
        for item in spec.classes
    ]
    groups.append(treated.assign(class_id=LIBRARY, class_label="Уся бібліотека"))
    groups.append(
        effects[effects.is_control].assign(class_id=CONTROL, class_label="Контроль (DMSO)")
    )
    return pd.concat(groups, ignore_index=True)


def direction(share_up: float, share_down: float, agreement: float) -> str:
    """Name what a class does to one observation.

    ``mixed`` means most compounds change it but disagree on the sign — the
    evidence book writes that expectation as ``any``.
    """
    if share_up >= agreement:
        return UP
    if share_down >= agreement:
        return DOWN
    return MIXED if share_up + share_down >= agreement else UNCHANGED


def class_directions(members: pd.DataFrame, spec: ReferenceSpec) -> pd.DataFrame:
    """Per class and observation: how many compounds move it, and which way.

    Returns:
        One row per class (and baseline) and observation, with the number of
        compounds, the median and quartiles of their effect, the shares above
        and below the threshold, and the resulting direction.
    """
    records = []
    for (class_id, label), rows in members.groupby(["class_id", "class_label"], sort=False):
        for item in spec.observations:
            values = rows[item.id].dropna()
            share_up = float((values > spec.threshold).mean()) if len(values) else float("nan")
            share_down = float((values < -spec.threshold).mean()) if len(values) else float("nan")
            records.append(
                {
                    "class_id": class_id,
                    "class_label": label,
                    "observation": item.id,
                    "observation_label": item.label,
                    "compounds": int(len(values)),
                    "median_z": float(values.median()),
                    "q25": float(values.quantile(0.25)),
                    "q75": float(values.quantile(0.75)),
                    "share_up": share_up,
                    "share_down": share_down,
                    "direction": direction(share_up, share_down, spec.agreement),
                }
            )
    return pd.DataFrame(records)


def direction_matrix(directions: pd.DataFrame) -> pd.DataFrame:
    """Classes by observations, each cell a direction with its strongest share.

    The table for a slide: ``up 85%`` reads as "85 % of the class's compounds
    raise it beyond the threshold".
    """
    frame = directions.copy()
    share = frame[["share_up", "share_down"]].max(axis=1)
    moved = frame.share_up + frame.share_down
    shown = share.where(frame.direction.isin([UP, DOWN]), moved)
    frame["cell"] = frame.direction + " " + (shown * 100).round().astype(int).astype(str) + "%"
    matrix = frame.pivot(index="class_id", columns="observation", values="cell")
    return matrix.loc[frame.class_id.unique(), frame.observation.unique()]


def compare_with_expectations(directions: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """Put each written expectation next to what the reference shows.

    Args:
        directions: the output of :func:`class_directions`.
        expected: one row per ``class_id`` and ``observation`` with the
            ``direction`` the evidence book expects (``up``, ``down``, ``any``).

    Returns:
        The expectations with the reference direction and a verdict: the
        reference ``agrees``, ``conflicts``, does not show the change at all
        (``not seen``), or has no feature for the observation (``not covered``).
    """
    seen = directions.rename(columns={"direction": "reference"})[
        ["class_id", "observation", "reference", "compounds", "share_up", "share_down"]
    ]
    merged = expected.merge(seen, on=["class_id", "observation"], how="left")
    merged["verdict"] = [
        _verdict(wanted, found)
        for wanted, found in zip(merged.direction, merged.reference, strict=True)
    ]
    return merged.rename(columns={"direction": "expected"})


def _verdict(expected: str, reference: object) -> str:
    """Whether one reference direction bears out one expectation."""
    if not isinstance(reference, str):
        return NOT_COVERED
    if reference == UNCHANGED:
        return NOT_SEEN
    if expected == "any" or expected == reference:
        return AGREES
    return NOT_SEEN if reference == MIXED else CONFLICTS
