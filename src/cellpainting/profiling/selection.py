"""Warm-up feature selection, exactly as the organizers specified it.

Three rules, in this order: drop a feature with zero variance, drop a feature
whose coefficient of variation inside the control wells is below the
threshold, then keep one feature out of every pair correlated above 0.95.

This is deliberately not :class:`cellpainting.preprocessing.select.FeatureSelector`:
that one is ours and may change, this one must reproduce the official recipe
and is pinned by tests.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from cellpainting.exceptions import PreprocessingError
from cellpainting.features import parse_features
from cellpainting.preprocessing.select import CORRELATED, SelectedFeatures

logger = logging.getLogger(__name__)

ZERO_VARIANCE = "zero variance"
LOW_CONTROL_CV = "low CV in control"
MISSING_IN_CONTROL = "no usable control values"

#: Reason order used when a feature could be dropped by more than one rule.
REASONS: tuple[str, ...] = (ZERO_VARIANCE, MISSING_IN_CONTROL, LOW_CONTROL_CV, CORRELATED)


def warmup_selection(
    values: pd.DataFrame,
    control: pd.Series,
    cv_threshold: float = 0.001,
    correlation: float = 0.95,
    correlation_scope: str = "all",
    ddof: int = 0,
) -> SelectedFeatures:
    """Apply the three official rules to a well-level feature matrix.

    Args:
        values: wells by features, unnormalized.
        control: boolean mask selecting the control (DMSO) wells.
        cv_threshold: minimum coefficient of variation in the controls, as a
            fraction — 0.1 % is ``0.001``.
        correlation: absolute Pearson correlation above which a pair is
            considered redundant.
        correlation_scope: ``all`` to measure correlation across every well,
            ``control`` to measure it on the control wells only.
        ddof: delta degrees of freedom for the standard deviations.

    Returns:
        The surviving features and the reason each other feature was dropped.

    Raises:
        PreprocessingError: no control wells, an unknown scope, or nothing
            survives the thresholds.
    """
    if not control.any():
        raise PreprocessingError("Feature selection needs at least one control well")
    if correlation_scope not in {"all", "control"}:
        raise PreprocessingError("warmup.correlation_scope must be 'all' or 'control'")

    dropped: dict[str, str] = {}
    controls = values.loc[control.to_numpy()]
    survivors = [
        name
        for name in values.columns
        if _passes(values[name], controls[name], cv_threshold, ddof, dropped)
    ]
    scope = controls if correlation_scope == "control" else values
    kept = _drop_correlated(scope[survivors], correlation, dropped)
    if not kept:
        raise PreprocessingError("No features survived warm-up selection")
    logger.info("warm-up selection kept %d of %d features", len(kept), values.shape[1])
    return SelectedFeatures(kept, dropped)


def _passes(
    column: pd.Series, control: pd.Series, cv_threshold: float, ddof: int, dropped: dict[str, str]
) -> bool:
    """Whether one feature survives the variance and control-CV rules."""
    name = str(column.name)
    if column.count() == 0 or column.std(ddof=0) == 0:
        dropped[name] = ZERO_VARIANCE
        return False
    if control.count() == 0:
        dropped[name] = MISSING_IN_CONTROL
        return False
    if control_cv(control, ddof) < cv_threshold:
        dropped[name] = LOW_CONTROL_CV
        return False
    return True


def control_cv(control: pd.Series, ddof: int = 0) -> float:
    """Coefficient of variation of a feature inside the controls.

    A mean of zero makes the ratio undefined; the feature is then reported as
    having no variation to speak of, which is how the rule treats it anyway.
    """
    mean = control.mean()
    if mean == 0 or not np.isfinite(mean):
        return 0.0
    return float(abs(control.std(ddof=ddof) / mean))


def _drop_correlated(values: pd.DataFrame, threshold: float, dropped: dict[str, str]) -> list[str]:
    """Keep the first feature of every group correlated above the threshold.

    Which member of a pair to keep is not specified by the organizers; keeping
    the first in column order is deterministic and recorded in
    ``docs/challenge.md`` as an open question.
    """
    if values.empty or values.shape[1] == 0:
        return []
    filled = values.fillna(values.median())
    matrix = np.abs(np.corrcoef(filled.to_numpy(dtype=float), rowvar=False))
    matrix = np.nan_to_num(np.atleast_2d(matrix), nan=0.0)
    names = list(values.columns)
    selected: list[int] = []
    for index, name in enumerate(names):
        if selected and (matrix[index, selected] > threshold).any():
            dropped[name] = CORRELATED
        else:
            selected.append(index)
    return [names[index] for index in selected]


def selection_report(features: list[str], selection: SelectedFeatures) -> pd.DataFrame:
    """One row per input feature: kept or dropped, and why.

    The organizers ask for this report explicitly, and it is also the fastest
    way to see whether a rule removed a whole channel.
    """
    kept = set(selection.kept)
    parsed = parse_features(features)
    return pd.DataFrame(
        {
            "feature": [item.raw for item in parsed],
            "object": [item.object for item in parsed],
            "measurement": [item.measurement for item in parsed],
            "channel": [item.channel for item in parsed],
            "stain": [item.stain for item in parsed],
            "family": [item.family for item in parsed],
            "kept": [item.raw in kept for item in parsed],
            "reason": [selection.dropped.get(item.raw, "") for item in parsed],
        }
    )
