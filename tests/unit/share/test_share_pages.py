"""The dashboard's own pages and the widget injected into served reports."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

from conftest import get, make_run, post

from cellpainting.share.checks import checks_path, parse_test_counts, read_checks
from cellpainting.share.discovery import discover_runs, headlines, page_href, page_key
from cellpainting.share.pages import home_page
from cellpainting.share.widget import inject_widget


def test_a_served_report_gets_the_widget_and_the_file_stays_untouched(app, cookie):
    path = app.runs_root / "enamine-4t1" / "compare" / "latest" / "report.html"
    before = path.read_bytes()
    text = get(app, "/files/enamine-4t1/compare/latest/report.html", cookie).body.decode()
    assert '"page": "/files/enamine-4t1/compare/report.html"' in text
    assert '"run": "20261219-110000"' in text
    assert text.count("window.SHARE_PAGE =") == 1 and "shc-panel" in text
    assert text.index("window.SHARE_PAGE") < text.rindex("</body>")
    assert path.read_bytes() == before


def test_latest_and_timestamp_urls_share_one_page_key(runs_root):
    by_link = page_key(runs_root, "/files/enamine-4t1/compare/latest/report.html")
    by_name = page_key(runs_root, "/files/enamine-4t1/compare/20261219-100500/report.html")
    assert by_link[0] == by_name[0] == "/files/enamine-4t1/compare/report.html"
    assert (by_link[1], by_name[1]) == ("20261219-110000", "20261219-100500")
    assert page_href(runs_root, by_link[0]) == "/files/enamine-4t1/compare/latest/report.html"
    assert page_key(runs_root, "/files/report-biologists.html") == (
        "/files/report-biologists.html",
        None,
    )
    assert page_href(runs_root, "/d/main") == "/d/main"


def test_injection_cannot_break_out_of_the_script_element():
    page = inject_widget("<html><body>x</body></html>", "/files/</script><script>alert(1)")
    assert "</script><script>alert(1)" not in page
    assert inject_widget("no body tag", "/").startswith("no body tag<style>")


def test_home_shows_three_directions_real_data_first(app, cookie):
    text = get(app, "/", cookie).body.decode()
    for title in ("Warm-up", "Основне завдання", "Бонус"):
        assert title in text
    assert "data-ckey='card:warmup'" in text and "data-ckey='card:bonus'" in text
    assert "/files/report-biologists.html" in text
    # the warm-up card shows the real run (13 conditions), not the newer synthetic one (99)
    assert "<b>13</b>" in text and "<b>99</b>" not in text
    assert "Запусків ще немає" in text  # the bonus direction has no runs here
    assert "make checks" in text and "Інше" not in text


def test_home_renders_when_metrics_lack_the_headline_keys(app, cookie):
    # the newest compare run has an empty metrics.json
    text = get(app, "/", cookie).body.decode()
    assert "/files/enamine-4t1/compare/20261219-110000/report.html" in text
    assert "Усі запуски: 2" in text
    (run,) = [run for run in discover_runs(app.runs_root) if run.name == "20261219-110000"]
    assert headlines(run) == []


def test_an_unmapped_task_appears_under_other_with_fallback_numbers(app, cookie):
    make_run(app.runs_root, "enamine-4t1", "retrieval", "20261219-130000", {"map": 0.5, "n": 3})
    text = get(app, "/", cookie).body.decode()
    assert "Інше" in text and "<b>0.5</b>" in text
    assert "retrieval" in get(app, "/d/other", cookie).body.decode()
    assert get(app, "/d/unknown", cookie).status == 404


def test_the_direction_page_lists_runs_newest_first_and_marks_latest(app, cookie):
    text = get(app, "/d/main", cookie).body.decode()
    assert text.index("20261219-110000") < text.index("20261219-100500")
    assert text.count("<span class='badge ok'>latest</span>") == 1
    assert "/files/enamine-4t1/compare/20261219-100500/tables/" in text
    assert "умов вище шуму: 12" in text
    warmup = get(app, "/d/warmup", cookie).body.decode()
    assert warmup.index("enamine-4t1 ·") < warmup.index("enamine-4t1-synthetic ·")


def test_open_comment_counts_reach_the_home_page(app, cookie):
    payload = {
        "page": "/files/enamine-4t1/compare/report.html",
        "element": "h:Звіт",
        "kind": "remark",
        "text": "див.",
    }
    post(app, "/api/comments", payload, cookie)
    text = get(app, "/", cookie).body.decode()
    assert "Всі коментарі (1)" in text
    assert text.count("відкритих коментарів: 1") == 1


def test_the_checks_block_shows_the_stored_status_and_its_age(runs_root):
    now = datetime.now().astimezone()
    summary = {
        "at": (now - timedelta(hours=3, minutes=5)).isoformat(timespec="seconds"),
        "commit": "abc1234",
        "uncommitted_changes": True,
        "lint": {"ok": True},
        "tests": {"ok": False, "passed": 190, "failed": 2, "skipped": 1, "error": 0},
    }
    checks_path(runs_root).write_text(json.dumps(summary))
    text = home_page([], [], read_checks(runs_root), False, now)
    assert "lint: ок" in text and "тести: не пройшли" in text
    assert "passed: 190" in text and "failed: 2" in text
    assert "3 год тому" in text and "abc1234" in text
    checks_path(runs_root).write_text("{broken")
    assert read_checks(runs_root) is None


def test_pytest_summary_lines_are_parsed():
    output = "....\n193 passed, 1 skipped in 20.31s\n"
    assert parse_test_counts(output) == {"passed": 193, "failed": 0, "skipped": 1, "error": 0}
    failed = "2 failed, 5 passed, 3 errors in 1.0s"
    assert parse_test_counts(failed) == {"passed": 5, "failed": 2, "skipped": 0, "error": 3}
    assert parse_test_counts("") == {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
