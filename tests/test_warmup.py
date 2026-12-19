"""The warm-up end to end on the Enamine-shaped fixture.

What this guards: the four deliverables exist, carry the right number of rows,
and no well was dropped along the way.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from cellpainting.config import Config
from cellpainting.data.synthetic_enamine import BONUS_FEATURES, MAIN_FEATURES, generate_enamine
from cellpainting.workflows.runner import execute

DELIVERABLES = (
    "warmup_metrics.csv",
    "condition_profiles.csv",
    "normalized_wells.csv",
    "feature_selection.csv",
)


def workspace(tmp_path: Path, plate: str, seed: int) -> Config:
    """A warm-up config pointing at a freshly generated fixture."""
    source = tmp_path / f"{plate}.parquet"
    generate_enamine(seed=seed, plate=plate).to_parquet(source, index=False)
    settings = {
        "task": "warmup",
        "source": f"enamine-{plate}",
        "input": str(source),
        "output": str(tmp_path / "runs"),
        "schema": {
            "level": "well",
            "prefixes": ["Nuclei ", "Cells ", "Organelles "],
            "metadata": ["row", "column"],
            "targets": [],
        },
    }
    path = tmp_path / f"{plate}.yaml"
    path.write_text(yaml.safe_dump(settings))
    return Config.from_yaml(path)


@pytest.fixture
def main_run(tmp_path: Path) -> Path:
    """One finished warm-up run on the 4T1 fixture."""
    return execute(workspace(tmp_path, "main", seed=7))


def test_the_four_deliverables_are_written(main_run):
    for name in DELIVERABLES:
        assert (main_run / "tables" / name).is_file(), name


def test_the_fingerprint_and_dose_figures_are_written(main_run):
    assert (main_run / "figures" / "morphological-profiles.png").is_file()
    assert (main_run / "figures" / "dose-response.png").is_file()


def test_thirteen_conditions_and_no_well_dropped(main_run):
    metrics = pd.read_csv(main_run / "tables" / "warmup_metrics.csv")
    wells = pd.read_csv(main_run / "tables" / "normalized_wells.csv")
    assert len(metrics) == 13
    assert metrics.wells.sum() == 52
    assert len(wells) == 52
    assert metrics.condition_id.iloc[0] == "DMSO"


def test_selection_report_covers_all_input_features(main_run):
    report = pd.read_csv(main_run / "tables" / "feature_selection.csv")
    assert len(report) == MAIN_FEATURES
    assert report.loc[~report.kept, "reason"].notna().all()
    assert 0 < report.kept.sum() < MAIN_FEATURES


def test_profiles_are_centred_on_the_control(main_run):
    profiles = pd.read_csv(main_run / "tables" / "condition_profiles.csv").set_index("condition_id")
    metrics = pd.read_csv(main_run / "tables" / "warmup_metrics.csv").set_index("condition_id")
    assert profiles.loc["DMSO"].abs().max() < 2.0
    assert metrics.loc["DMSO", "effect_rms"] < metrics.drop(index="DMSO").effect_rms.min()
    assert metrics.loc["DMSO", "count_percent_of_control"] == 100.0


def test_effect_grows_with_the_dose(main_run):
    metrics = pd.read_csv(main_run / "tables" / "warmup_metrics.csv")
    treated = metrics.loc[metrics.compound_id.ne("DMSO")]
    for _, doses in treated.groupby("compound_id"):
        ordered = doses.set_index("dose").effect_rms
        assert ordered["EC20"] < ordered["EC50"] < ordered["EC90"]


def test_the_bonus_plate_runs_through_the_same_workflow(tmp_path):
    run = execute(workspace(tmp_path, "bonus", seed=11))
    metrics = pd.read_csv(run / "tables" / "warmup_metrics.csv")
    report = pd.read_csv(run / "tables" / "feature_selection.csv")
    assert len(metrics) == 4
    assert metrics.wells.sum() == 20
    assert len(report) == BONUS_FEATURES
    assert metrics.loc[metrics.condition_id.ne("DMSO"), "wells"].eq(3).all()
