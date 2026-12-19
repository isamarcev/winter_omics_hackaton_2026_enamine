"""Reference directions: class membership, the direction rule and the comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cellpainting.bonus.reference import (
    CONTROL,
    LIBRARY,
    class_directions,
    class_members,
    compare_with_expectations,
    compound_effects,
    direction,
    direction_matrix,
    load_reference_spec,
)
from cellpainting.config import Config
from cellpainting.exceptions import ConfigError, EvaluationError
from cellpainting.workflows.runner import execute

SPEC = {
    "threshold": 2.0,
    "agreement": 0.6,
    "minimum_dose": 5,
    "moa_column": "moa",
    "control": "DMSO",
    "classes": [
        {"id": "A", "label": "tubulin", "pattern": "tubulin inhibitor"},
        {"id": "B", "label": "HDAC", "pattern": "HDAC inhibitor"},
    ],
    "observations": [
        {"id": "nuclear_area", "label": "nuclear area", "features": ["Nuclei_Area"]},
        {"id": "rna_signal", "label": "RNA", "features": ["Cells_RNA", "Nuclei_RNA"]},
    ],
}
#: Class A enlarges the nucleus at high dose; class B lowers RNA; "other" does nothing.
PHENOTYPES = {
    "tubulin inhibitor": (8.0, 0.0),
    "HDAC inhibitor": (0.0, -6.0),
    "HDAC inhibitor|tubulin inhibitor": (8.0, -6.0),
    "other": (0.0, 0.0),
}


def reference_frame(seed: int = 0) -> pd.DataFrame:
    """Five compounds per annotation at doses 1–6, plus thirty control profiles."""
    generator = np.random.default_rng(seed)
    rows = []
    for group, (moa, (area, rna)) in enumerate(PHENOTYPES.items()):
        for index in range(5):
            for dose in range(1, 7):
                active = dose >= 5
                rows.append((f"c{group}-{index}", str(dose), moa, area * active, rna * active))
    rows += [("DMSO", "1", None, 0.0, 0.0)] * 30
    frame = pd.DataFrame(rows, columns=["compound_id", "dose", "moa", "Nuclei_Area", "Cells_RNA"])
    frame["Nuclei_RNA"] = frame.Cells_RNA
    features = ["Nuclei_Area", "Cells_RNA", "Nuclei_RNA"]
    frame[features] += generator.normal(scale=0.3, size=(len(frame), 3))
    return frame


@pytest.fixture
def spec(tmp_path: Path):
    """The reference definition, read back from YAML."""
    path = tmp_path / "reference.yaml"
    path.write_text(yaml.safe_dump(SPEC))
    return load_reference_spec(path)


def test_the_direction_rule_needs_a_majority():
    assert direction(0.7, 0.0, 0.6) == "up"
    assert direction(0.1, 0.65, 0.6) == "down"
    assert direction(0.35, 0.35, 0.6) == "mixed"
    assert direction(0.3, 0.2, 0.6) == "unchanged"


def test_low_doses_are_ignored_and_controls_stay_separate(spec):
    effects = compound_effects(reference_frame(), spec)
    assert (~effects.is_control).sum() == 20
    assert effects.is_control.sum() == 30
    tubulin = effects[effects.moa == "tubulin inhibitor"]
    assert (tubulin.nuclear_area > 6).all()  # a median over all doses would be near zero


def test_each_class_gets_its_direction_and_the_baselines_stay_flat(spec):
    members = class_members(compound_effects(reference_frame(), spec), spec)
    directions = class_directions(members, spec).set_index(["class_id", "observation"])
    assert directions.loc[("A", "nuclear_area"), "direction"] == "up"
    assert directions.loc[("A", "rna_signal"), "direction"] == "unchanged"
    assert directions.loc[("B", "rna_signal"), "direction"] == "down"
    assert directions.loc[("A", "nuclear_area"), "compounds"] == 10  # dual annotation counts
    assert directions.loc[(CONTROL, "nuclear_area"), "direction"] == "unchanged"
    assert directions.loc[(LIBRARY, "nuclear_area"), "share_up"] == pytest.approx(0.5)
    matrix = direction_matrix(directions.reset_index())
    assert matrix.loc["A", "nuclear_area"] == "up 100%"
    assert list(matrix.index) == ["A", "B", LIBRARY, CONTROL]


def test_expectations_are_checked_against_the_reference(spec):
    members = class_members(compound_effects(reference_frame(), spec), spec)
    expected = pd.DataFrame(
        [
            ("A", "nuclear_area", "up"),
            ("A", "rna_signal", "down"),
            ("B", "rna_signal", "up"),
            ("B", "nuclear_area", "any"),
            ("B", "mito_signal", "any"),
        ],
        columns=["class_id", "observation", "direction"],
    )
    checked = compare_with_expectations(class_directions(members, spec), expected)
    assert checked.verdict.tolist() == [
        "agrees",
        "not seen",
        "conflicts",
        "not seen",
        "not covered",
    ]


def test_a_broken_definition_or_reference_is_reported(tmp_path, spec):
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump({**SPEC, "agreement": 0.4}))
    with pytest.raises(ConfigError, match="majority"):
        load_reference_spec(path)
    path.write_text(yaml.safe_dump({"threshold": 1.0}))
    with pytest.raises(ConfigError, match="not a valid"):
        load_reference_spec(path)
    frame = reference_frame()
    with pytest.raises(EvaluationError, match="lacks declared features"):
        compound_effects(frame.drop(columns="Nuclei_RNA"), spec)
    with pytest.raises(EvaluationError, match="No treated profile"):
        compound_effects(frame[frame.dose.astype(int) < 5], spec)


def test_the_workflow_writes_the_four_tables(tmp_path):
    frame = reference_frame().fillna({"moa": "DMSO"})
    frame.insert(0, "sample_id", [f"s{index}" for index in range(len(frame))])
    source = tmp_path / "reference.parquet"
    frame.to_parquet(source, index=False)
    reference = tmp_path / "reference.yaml"
    reference.write_text(yaml.safe_dump(SPEC))
    config = Config.from_dict(
        {
            "task": "moa_reference",
            "input": str(source),
            "output": str(tmp_path / "runs"),
            "schema": {"prefixes": ["Nuclei_", "Cells_"], "targets": ["moa"]},
            "preprocessing": {"normalization": {"strategy": "none"}},
            "bonus": {"reference": str(reference)},
        }
    )
    run = execute(config)
    matrix = pd.read_csv(run / "tables" / "moa-reference-matrix.csv").set_index("class_id")
    assert matrix.loc["A", "nuclear_area"] == "up 100%"
    checked = pd.read_csv(run / "tables" / "moa-reference-vs-expectations.csv")
    assert set(checked.verdict) <= {"agrees", "conflicts", "not seen", "not covered"}
    assert (run / "tables" / "moa-reference-directions.csv").is_file()
    assert len(pd.read_csv(run / "tables" / "moa-reference-compounds.csv")) == 20
    processed = pd.read_parquet(run / "meta" / "processed.parquet")
    assert np.allclose(processed.Nuclei_Area, frame.Nuclei_Area)
