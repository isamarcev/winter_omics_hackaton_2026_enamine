"""Evidence-based ranking of mechanism-of-action classes.

Three steps, kept apart on purpose:

1. read observations off the profile — a median z-score over the features a
   biologist declared to be about one thing (nuclear area, RNA signal, …);
2. compare each observation with what a class predicts;
3. add the verdicts up into a ranking that shows its own working.

A class scores on what supports it *and* on what contradicts it, and a
missing measurement counts as neither. An absent feature is not evidence
against a hypothesis — with 19 features most of the evidence is simply
unavailable, and the ranking says so.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from cellpainting.exceptions import ConfigError, EvaluationError
from cellpainting.features import parse_features

logger = logging.getLogger(__name__)

UP, DOWN, ANY, UNCHANGED = "up", "down", "any", "unchanged"
SUPPORTS, CONTRADICTS, UNAVAILABLE = "supports", "contradicts", "unavailable"
DIRECTIONS: frozenset[str] = frozenset({UP, DOWN, ANY})


@dataclass(frozen=True)
class Observation:
    """A biologically meaningful quantity, defined as a filter over features.

    Attributes:
        id: short key used by the class expectations.
        label: human wording for the report.
        object: required segmented object, or ``None`` for any.
        stain: required channel stain (``DNA``, ``Mito``, …), or ``None``.
        family: required measurement family, or ``None``.
        measurement: substring the measurement must contain, or ``None``.
        threshold: absolute median z from which this observation counts as
            changed, or ``None`` to use the book's common value. An
            observation built from one feature is noisier than a median over
            three, so the thresholds differ.
    """

    id: str
    label: str
    object: str | None = None
    stain: str | None = None
    family: str | None = None
    measurement: str | None = None
    threshold: float | None = None

    def __post_init__(self) -> None:
        if self.threshold is not None and self.threshold <= 0:
            raise ConfigError(f"threshold of observation {self.id!r} must be positive")

    def matches(self, features: list[str]) -> list[str]:
        """The feature columns this observation is computed from."""
        return [
            parsed.raw
            for parsed in parse_features(features)
            if (self.object is None or parsed.object == self.object)
            and (self.stain is None or parsed.stain == self.stain)
            and (self.family is None or parsed.family == self.family)
            and (self.measurement is None or self.measurement in parsed.measurement)
        ]


@dataclass(frozen=True)
class Expectation:
    """What one class predicts for one observation."""

    observation: str
    direction: str
    weight: float = 1.0
    note: str = ""

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise ConfigError(f"direction must be one of {sorted(DIRECTIONS)}")


@dataclass(frozen=True)
class MoAClass:
    """One candidate mechanism with its expectations and literature examples."""

    id: str
    label: str
    examples: list[str] = field(default_factory=list)
    expects: list[Expectation] = field(default_factory=list)


@dataclass(frozen=True)
class EvidenceBook:
    """Everything the ranking is argued from."""

    threshold: float
    observations: list[Observation]
    classes: list[MoAClass]


def load_evidence_book(path: str | Path) -> EvidenceBook:
    """Read the class definitions the biologists maintain.

    Raises:
        ConfigError: the file is malformed or names an unknown observation.
    """
    parsed = yaml.safe_load(Path(path).read_text())
    if not isinstance(parsed, dict):
        raise ConfigError(f"{path} does not contain a YAML mapping")
    observations = [Observation(**item) for item in parsed.get("observations", [])]
    known = {observation.id for observation in observations}
    classes = [
        MoAClass(
            id=item["id"],
            label=item["label"],
            examples=list(item.get("examples", [])),
            expects=[_expectation(entry, known) for entry in item.get("expects", [])],
        )
        for item in parsed.get("classes", [])
    ]
    if not observations or not classes:
        raise ConfigError(f"{path} must define both observations and classes")
    return EvidenceBook(float(parsed.get("threshold", 1.0)), observations, classes)


def _expectation(entry: dict[str, Any], known: set[str]) -> Expectation:
    """Build one expectation, checking it refers to a declared observation."""
    expectation = Expectation(**entry)
    if expectation.observation not in known:
        raise ConfigError(f"Expectation refers to unknown observation {expectation.observation!r}")
    return expectation


def read_observations(profile: pd.Series, book: EvidenceBook) -> pd.DataFrame:
    """Score every declared observation against one condition profile.

    Args:
        profile: z-scores of one condition, indexed by feature name.
        book: the declared observations and their thresholds.

    Returns:
        One row per observation: how many features it covers, the median
        z-score, the threshold it was held against, and ``up`` / ``down`` /
        ``unchanged`` / ``unavailable``.
    """
    records = []
    for observation in book.observations:
        features = observation.matches(list(profile.index))
        values = profile[features].dropna() if features else pd.Series(dtype=float)
        median = float(values.median()) if not values.empty else float("nan")
        threshold = book.threshold if observation.threshold is None else observation.threshold
        records.append(
            {
                "observation": observation.id,
                "label": observation.label,
                "features": len(features),
                "median_z": median,
                "threshold": threshold,
                "state": _state(median, threshold, bool(features)),
            }
        )
    return pd.DataFrame(records)


def _state(median: float, threshold: float, available: bool) -> str:
    """Turn a median z-score into a direction, or say it is unavailable."""
    if not available or pd.isna(median):
        return UNAVAILABLE
    if abs(median) < threshold:
        return UNCHANGED
    return UP if median > 0 else DOWN


def evidence_matrix(observations: pd.DataFrame, book: EvidenceBook) -> pd.DataFrame:
    """Confront every class expectation with what was observed.

    Returns:
        One row per class and expectation, with the verdict and the note the
        biologist attached to it.
    """
    states = observations.set_index("observation").state.to_dict()
    records = []
    for moa in book.classes:
        for expectation in moa.expects:
            state = states.get(expectation.observation, UNAVAILABLE)
            records.append(
                {
                    "class_id": moa.id,
                    "class_label": moa.label,
                    "observation": expectation.observation,
                    "expected": expectation.direction,
                    "observed": state,
                    "verdict": _verdict(expectation.direction, state),
                    "weight": expectation.weight,
                    "note": expectation.note,
                }
            )
    if not records:
        raise EvaluationError("No expectations to evaluate")
    return pd.DataFrame(records)


def _verdict(expected: str, observed: str) -> str:
    """Does this observation support the expectation, contradict it, or neither?"""
    if observed == UNAVAILABLE:
        return UNAVAILABLE
    if observed == UNCHANGED:
        # why: every expectation predicts a change, so no change argues against it
        return CONTRADICTS
    if expected in (ANY, observed):
        return SUPPORTS
    return CONTRADICTS


def rank_classes(evidence: pd.DataFrame) -> pd.DataFrame:
    """Rank the classes by supporting minus contradicting weight.

    The score is a bookkeeping device, not a probability: it summarises a
    table of human expectations. Two classes within a hair of each other are
    not distinguishable by this data, and the counts next to the score are
    what a reader should judge.
    """
    weights = evidence.assign(
        support=evidence.weight.where(evidence.verdict.eq(SUPPORTS), 0.0),
        against=evidence.weight.where(evidence.verdict.eq(CONTRADICTS), 0.0),
    )
    ranking = weights.groupby(["class_id", "class_label"], sort=False).agg(
        supporting=("support", "sum"),
        contradicting=("against", "sum"),
        unavailable=("verdict", lambda column: int((column == UNAVAILABLE).sum())),
        expectations=("verdict", "size"),
    )
    ranking["score"] = ranking.supporting - ranking.contradicting
    ranking = ranking.sort_values("score", ascending=False).reset_index()
    ranking["rank"] = range(1, len(ranking) + 1)
    return ranking
