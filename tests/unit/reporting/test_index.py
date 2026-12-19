"""The comparison page across runs."""

from __future__ import annotations

import json

from cellpainting.reporting.index import build_index, write_index


def make_run(root, stamp, task, metrics, with_report=True, source="synthetic"):
    """Create a directory that looks like a finished run."""
    directory = root / source / task / stamp
    (directory / "meta").mkdir(parents=True)
    (directory / "meta" / "metrics.json").write_text(json.dumps(metrics))
    if with_report:
        (directory / "report.html").write_text("<html></html>")
    return directory


def test_runs_are_grouped_by_source_then_task_and_linked(tmp_path):
    make_run(tmp_path, "20261216-100000", "retrieval", {"all": {"map": 0.5}})
    make_run(tmp_path, "20261216-110000", "classification", {"macro_f1": 0.9})
    make_run(tmp_path, "20261216-120000", "retrieval", {"all": {"map": 0.7}}, source="real")
    page = build_index(tmp_path)
    assert "<h2>synthetic</h2>" in page and "<h2>real</h2>" in page
    assert page.count("<h3>retrieval") == 2 and page.count("<h3>classification") == 1
    assert "href='synthetic/retrieval/20261216-100000/report.html'" in page
    assert "href='real/retrieval/20261216-120000/report.html'" in page
    assert "all.map" in page and "macro_f1" in page


def test_newest_run_comes_first(tmp_path):
    make_run(tmp_path, "20261216-100000", "preprocess", {"score": 1})
    make_run(tmp_path, "20261216-110000", "preprocess", {"score": 2})
    page = build_index(tmp_path)
    assert page.index("110000") < page.index("100000")


def test_an_unreadable_run_is_skipped(tmp_path):
    make_run(tmp_path, "20261216-100000", "preprocess", {"score": 1})
    broken = make_run(tmp_path, "20261216-090000", "preprocess", {})
    (broken / "meta" / "metrics.json").write_text("{not json")
    assert "090000" not in build_index(tmp_path)


def test_the_archive_and_stray_files_are_ignored(tmp_path):
    make_run(tmp_path, "20261216-100000", "preprocess", {"score": 1})
    make_run(tmp_path, "20261215-100000", "preprocess", {"score": 1}, source="_archive")
    (tmp_path / "report-biologists.html").write_text("<html></html>")
    page = build_index(tmp_path)
    assert "1 шт." in page
    assert "20261215" not in page and "_archive" not in page


def test_the_latest_link_is_offered_but_not_listed_as_a_run(tmp_path):
    run = make_run(tmp_path, "20261216-100000", "preprocess", {"score": 1})
    (run.parent / "latest").symlink_to(run.name, target_is_directory=True)
    page = build_index(tmp_path)
    assert "1 шт." in page
    assert "href='synthetic/preprocess/latest/report.html'" in page


def test_empty_directory_still_produces_a_page(tmp_path):
    path = write_index(tmp_path / "runs")
    assert path.is_file()
    assert "Жодного запуску ще немає" in path.read_text()


def test_the_index_shares_the_report_chrome(tmp_path):
    make_run(tmp_path, "20261216-100000", "preprocess", {"score": 1})
    page = build_index(tmp_path)
    assert "Creators" in page and "<svg" in page
