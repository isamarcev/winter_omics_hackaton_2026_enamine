"""Derived quantities of the bonus plate and their match to a reference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from cellpainting.bonus.derived import (
    AGREES,
    NEUTRAL,
    OPPOSES,
    derived_values,
    load_derived_spec,
    match_reference,
    read_reference_directions,
    reference_agreement,
    summarize_changes,
)
from cellpainting.exceptions import ConfigError

SPEC = {
    "derived": {
        "threshold": 3.0,
        "quantities": [
            {"id": "area", "label": "Area", "reference": "nuclear_area", "numerator": ["Area"]},
            {
                "id": "content",
                "label": "Content",
                "reference": "dna_content",
                "numerator": ["Area", "Intensity"],
            },
            {"id": "share", "label": "Share", "numerator": ["Area"], "denominator": ["Cell"]},
            {"id": "absent", "label": "Absent", "numerator": ["No such feature"]},
        ],
    }
}


@pytest.fixture
def spec(tmp_path):
    """The specification, written and read back the way a run does it."""
    path = tmp_path / "classes.yaml"
    path.write_text(yaml.safe_dump(SPEC))
    return load_derived_spec(path)


def wells() -> tuple[pd.DataFrame, pd.Series]:
    """Six control and three treated wells: area up by 10 %, intensity down to match."""
    rng = np.random.default_rng(0)
    conditions = pd.Series(["DMSO"] * 6 + ["X"] * 3)
    treated = conditions.eq("X").to_numpy()
    area = 100.0 * (1 + 0.005 * rng.normal(size=9)) * np.where(treated, 1.10, 1.0)
    intensity = 50.0 * (1 + 0.005 * rng.normal(size=9)) / np.where(treated, 1.10, 1.0)
    frame = pd.DataFrame({"Area": area, "Intensity": intensity, "Cell": 400.0})
    return frame, conditions


def test_a_quantity_with_a_missing_feature_is_skipped(spec):
    frame, _ = wells()
    values = derived_values(frame, spec)
    assert list(values.columns) == ["area", "content", "share"]
    assert np.allclose(values.content, frame.Area * frame.Intensity)
    assert np.allclose(values.share, frame.Area / frame.Cell)


def test_a_larger_nucleus_with_the_same_dna_reads_as_unchanged_content(spec):
    frame, conditions = wells()
    summary = summarize_changes(derived_values(frame, spec), conditions, "DMSO", spec)
    treated = summary[summary.condition_id == "X"].set_index("quantity")
    assert treated.loc["area", "state"] == "up"
    assert treated.loc["area", "percent_change"] == pytest.approx(10.0, abs=1.0)
    assert treated.loc["content", "state"] == "unchanged"
    assert (summary[summary.condition_id == "DMSO"].state == "unchanged").all()


def test_the_reference_match_counts_agreement_and_opposition(spec):
    frame, conditions = wells()
    summary = summarize_changes(derived_values(frame, spec), conditions, "DMSO", spec)
    directions = pd.DataFrame(
        {
            "class_id": ["P", "P", "Q", "Q"],
            "class_label": ["polyploid", "polyploid", "shrinking", "shrinking"],
            "observation": ["nuclear_area", "dna_content"] * 2,
            "direction": ["up", "up", "down", "mixed"],
            "share_up": [1.0, 1.0, 0.0, 0.4],
            "share_down": [0.0, 0.0, 0.9, 0.4],
        }
    )
    matches = match_reference(summary[summary.condition_id == "X"], directions, spec)
    verdicts = matches.set_index(["class_id", "observation"]).verdict
    assert verdicts["P", "nuclear_area"] == AGREES
    assert verdicts["P", "dna_content"] == NEUTRAL  # reference up, observed unchanged
    assert verdicts["Q", "nuclear_area"] == OPPOSES
    agreement = reference_agreement(matches).set_index("class_id")
    assert agreement.loc["P", "score"] == 1
    assert agreement.loc["Q", "score"] == -1
    assert list(agreement.index) == ["P", "Q"]  # best first


def test_a_file_without_a_derived_section_declares_nothing(tmp_path):
    path = tmp_path / "classes.yaml"
    path.write_text(yaml.safe_dump({"threshold": 1.0}))
    assert load_derived_spec(path).quantities == []


def test_malformed_inputs_are_readable_errors(tmp_path):
    path = tmp_path / "classes.yaml"
    path.write_text(yaml.safe_dump({"derived": {"quantities": [{"id": "x", "label": "X"}]}}))
    with pytest.raises(ConfigError):
        load_derived_spec(path)
    with pytest.raises(ConfigError):
        read_reference_directions(tmp_path / "missing.csv")
