"""Where a run puts its files."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from cellpainting.reporting import artifacts
from cellpainting.reporting.artifacts import RunDir, safe_name

FROZEN = datetime(2026, 12, 19, 11, 21, 28)


@pytest.fixture
def frozen_clock(monkeypatch):
    """Make every run start in the same second."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return FROZEN

    monkeypatch.setattr(artifacts, "datetime", Clock)


def test_a_run_lives_under_source_then_task(tmp_path, frozen_clock):
    run = RunDir.create(tmp_path, "compare", "enamine-4t1")
    assert run.path == tmp_path / "enamine-4t1" / "compare" / "20261219-112128"
    assert run.name == "enamine-4t1/compare/20261219-112128"
    assert sorted(child.name for child in run.path.iterdir()) == ["figures", "meta", "tables"]


def test_every_kind_of_artifact_has_its_folder(tmp_path):
    run = RunDir.create(tmp_path, "compare", "fixture")
    frame = pd.DataFrame({"value": [1.0]})
    assert run.table("effects.csv", frame).parent.name == "tables"
    assert run.table("processed", frame).relative_to(run.path).as_posix() == (
        "meta/processed.parquet"
    )
    assert run.json("metrics", {"score": 1}).parent.name == "meta"
    assert run.model("preprocessor", {"fitted": True}).parent.name == "meta"
    assert run.text("report.md", "# report").parent == run.path
    figure = run.figure_path("exploratory PCA condition_id")
    assert figure.relative_to(run.path).as_posix() == "figures/exploratory-PCA-condition_id.png"
    assert run.listing() == {
        "tables": ["tables/effects.csv"],
        "figures": [],
        "meta": ["meta/metrics.json", "meta/preprocessor.joblib", "meta/processed.parquet"],
    }


def test_two_runs_in_one_second_do_not_collide(tmp_path, frozen_clock):
    names = [RunDir.create(tmp_path, "warmup", "fixture").path.name for _ in range(3)]
    assert names == ["20261219-112128", "20261219-112128-2", "20261219-112128-3"]
    assert sorted(names) == names


def test_latest_is_a_relative_link_to_the_newest_finished_run(tmp_path, frozen_clock):
    first = RunDir.create(tmp_path, "warmup", "fixture")
    first.mark_latest()
    second = RunDir.create(tmp_path, "warmup", "fixture")
    second.mark_latest()
    link = tmp_path / "fixture" / "warmup" / "latest"
    assert link.is_symlink()
    assert str(link.readlink()) == second.path.name
    assert link.resolve() == second.path.resolve()
    assert sorted(child.name for child in link.parent.iterdir()) == [
        "20261219-112128",
        "20261219-112128-2",
        "latest",
    ]


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("enamine-4t1", "enamine-4t1"),
        ("LINCS cpg0004 / A549", "LINCS-cpg0004-A549"),
        ("../escape", "escape"),
        ("   ", "unnamed"),
    ],
)
def test_a_source_becomes_one_safe_path_component(label, expected):
    assert safe_name(label) == expected
