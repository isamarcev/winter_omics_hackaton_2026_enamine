"""The comparison page across runs."""

from __future__ import annotations

import json

from cellpainting.reporting.index import build_index, write_index


def make_run(root, name, task, metrics, with_report=True):
    """Create a directory that looks like a finished run."""
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "metrics.json").write_text(json.dumps(metrics))
    (directory / "config.json").write_text(json.dumps({"task": task, "source": "synthetic"}))
    if with_report:
        (directory / "report.html").write_text("<html></html>")
    return directory


def test_runs_are_grouped_by_task_and_linked(tmp_path):
    make_run(tmp_path, "20261216-100000-retrieval", "retrieval", {"all": {"map": 0.5}})
    make_run(tmp_path, "20261216-110000-classification", "classification", {"macro_f1": 0.9})
    page = build_index(tmp_path)
    assert "<h2>retrieval</h2>" in page and "<h2>classification</h2>" in page
    assert "20261216-100000-retrieval/report.html" in page
    assert "all.map" in page and "macro_f1" in page


def test_newest_run_comes_first(tmp_path):
    make_run(tmp_path, "20261216-100000-preprocess", "preprocess", {"score": 1})
    make_run(tmp_path, "20261216-110000-preprocess", "preprocess", {"score": 2})
    page = build_index(tmp_path)
    assert page.index("110000") < page.index("100000")


def test_an_unreadable_run_is_skipped(tmp_path):
    make_run(tmp_path, "20261216-100000-preprocess", "preprocess", {"score": 1})
    broken = tmp_path / "20261216-090000-broken"
    broken.mkdir()
    (broken / "metrics.json").write_text("{not json")
    assert "broken" not in build_index(tmp_path)


def test_empty_directory_still_produces_a_page(tmp_path):
    path = write_index(tmp_path / "runs")
    assert path.is_file()
    assert "Жодного запуску ще немає" in path.read_text()


def test_the_index_shares_the_report_chrome(tmp_path):
    make_run(tmp_path, "20261216-100000-preprocess", "preprocess", {"score": 1})
    page = build_index(tmp_path)
    assert "Creators" in page and "<svg" in page
