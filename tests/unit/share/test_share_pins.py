"""Pins: comments attached to a point of an element."""

from __future__ import annotations

import json
import math

import pytest
from conftest import body_json, get, post

from cellpainting.share.comments import (
    MAX_FINGERPRINT_LENGTH,
    MAX_KEY_LENGTH,
    CommentError,
    CommentStore,
    clean_pin,
    comments_path,
    describe_pin,
    format_threads,
    read_comments,
)
from cellpainting.share.widget import inject_widget

PAGE = "/files/enamine-4t1/compare/report.html"
IMAGE_PIN = {"scope": "element", "x": 0.25, "y": 0.75, "fingerprint": "640x480|dose response"}
ROW_PIN = {"scope": "row", "x": 0.5, "y": 0.5, "row": "Cmpd 3 EC50", "col": 2}


def pinned(pin, **overrides):
    """A valid comment payload carrying a pin."""
    base = {"page": PAGE, "element": "img:dose response", "author": "Оля", "kind": "question"}
    return {**base, "text": "Що це за точка?", "pin": pin, **overrides}


def test_a_pin_round_trips_through_the_log_and_the_fold(runs_root):
    store = CommentStore(runs_root)
    first = store.create(pinned(IMAGE_PIN), run="20261219-110000")
    row = store.create(pinned(ROW_PIN, element="table:Доза-відповідь"))
    reply = store.create(pinned({"x": 0.1, "y": 0.1}, parent=first.id, kind="answer"))
    store.set_status(first.id, "resolve")

    image_thread, row_thread = read_comments(runs_root)
    assert image_thread.pin == {**IMAGE_PIN, "row": None, "col": None}
    assert image_thread.status == "resolved" and image_thread.run == "20261219-110000"
    assert row_thread.pin == {**ROW_PIN, "fingerprint": None} and row_thread.id == row.id
    # a reply sits in its thread's place and never carries a pin of its own
    assert image_thread.replies[0].id == reply.id and image_thread.replies[0].pin is None
    stored = [json.loads(line) for line in comments_path(runs_root).read_text().splitlines()]
    assert "pin" in stored[0] and "pin" not in stored[2]


def test_an_old_comment_without_a_pin_still_folds(runs_root):
    old = {
        "event": "create",
        "id": "abc123",
        "at": "2026-12-19T10:00:00+02:00",
        "page": PAGE,
        "element": "h:Звіт",
        "author": "Оля",
        "kind": "remark",
        "text": "старий коментар",
        "parent": None,
        "run": None,
    }
    broken = {**old, "id": "def456", "pin": {"x": 7, "y": "left"}}
    comments_path(runs_root).write_text(json.dumps(old) + "\n" + json.dumps(broken) + "\n")
    first, second = read_comments(runs_root)
    assert first.id == "abc123" and first.pin is None and first.text == "старий коментар"
    # a stored pin that no longer validates leaves a plain comment, not a lost one
    assert second.id == "def456" and second.pin is None
    plain = CommentStore(runs_root).create({**old, "text": "новий без мітки"})
    assert plain.pin is None
    assert "pin" not in json.loads(comments_path(runs_root).read_text().splitlines()[-1])


@pytest.mark.parametrize(
    "pin",
    [
        {"x": 1.01, "y": 0.5},
        {"x": -0.1, "y": 0.5},
        {"x": "0.5", "y": 0.5},
        {"x": 0.5, "y": None},
        {"x": 0.5},
        {"x": True, "y": 0.5},
        {"x": math.nan, "y": 0.5},
        {"x": math.inf, "y": 0.5},
        {"x": 0.5, "y": 0.5, "scope": "viewport"},
        {"x": 0.5, "y": 0.5, "scope": "row"},
        {"x": 0.5, "y": 0.5, "row": 5},
        {"x": 0.5, "y": 0.5, "row": "r" * (MAX_KEY_LENGTH + 1)},
        {"x": 0.5, "y": 0.5, "col": -1},
        {"x": 0.5, "y": 0.5, "col": 1.5},
        {"x": 0.5, "y": 0.5, "col": 10**9},
        {"x": 0.5, "y": 0.5, "fingerprint": "f" * (MAX_FINGERPRINT_LENGTH + 1)},
        {"x": 0.5, "y": 0.5, "fingerprint": ["list"]},
        [0.5, 0.5],
        "0.5,0.5",
    ],
)
def test_malformed_pins_are_refused_and_nothing_is_written(runs_root, pin):
    with pytest.raises(CommentError):
        CommentStore(runs_root).create(pinned(pin))
    assert not comments_path(runs_root).exists()


def test_a_clean_pin_keeps_only_known_fields():
    pin = clean_pin({"x": 0, "y": 1, "onclick": "alert(1)", "extra": {"deep": 1}})
    assert pin == {
        "scope": "element",
        "x": 0.0,
        "y": 1.0,
        "row": None,
        "col": None,
        "fingerprint": None,
    }
    assert clean_pin(None) is None
    assert clean_pin({"x": 0.123456789, "y": 0.5})["x"] == 0.1235


def test_the_api_stores_pins_and_rejects_bad_ones(app, cookie):
    created = post(app, "/api/comments", pinned(ROW_PIN, element="table:Доза"), cookie)
    assert created.status == 201
    assert body_json(created)["comment"]["pin"]["row"] == "Cmpd 3 EC50"
    listed = body_json(get(app, f"/api/comments?page={PAGE}", cookie))["threads"]
    assert listed[0]["pin"] == {**ROW_PIN, "fingerprint": None}
    assert listed[0]["run"] == "20261219-110000"

    bad = post(app, "/api/comments", pinned({"x": 2, "y": 0.5}), cookie)
    assert bad.status == 400 and "pin.x" in body_json(bad)["error"]
    assert post(app, "/api/comments", pinned({"x": 0.5, "y": 0.5}), None).status == 401
    foreign = post(app, "/api/comments", pinned(IMAGE_PIN), cookie, origin="http://evil.test")
    assert foreign.status == 403
    assert len(read_comments(app.runs_root)) == 1


def test_the_comments_page_marks_pins_and_links_to_them(app, cookie):
    row = "<img src=x onerror=alert(1)>"
    pin = body_json(post(app, "/api/comments", pinned({**ROW_PIN, "row": row}), cookie))["comment"]
    plain = pinned(None, element="h:Звіт", text="без мітки")
    del plain["pin"]
    post(app, "/api/comments", plain, cookie)

    page = get(app, "/comments", cookie).body.decode()
    assert page.count("📍 мітка</span>") == 1
    assert f"/files/enamine-4t1/compare/latest/report.html#c-{pin['id']}" in page
    assert "report.html#c=h%3A" in page  # element comments keep their element link
    assert "&lt;img src=x onerror=alert(1)&gt;" in page and "<img src=x" not in page
    assert "стовпець 3" in page


def test_pins_are_described_in_the_terminal(runs_root):
    store = CommentStore(runs_root)
    store.create(pinned(ROW_PIN, element="table:Доза"))
    store.create(pinned({"scope": "section", "x": 0.5, "y": 0.25}, element="h:Метрики"))
    text = format_threads(read_comments(runs_root))
    assert "📍 мітка: рядок «Cmpd 3 EC50», стовпець 3 (x=0.50, y=0.50)" in text
    assert "📍 мітка: у розділі (x=0.50, y=0.25)" in text
    assert describe_pin(clean_pin({"x": 0.1, "y": 0.2})) == "на елементі (x=0.10, y=0.20)"


def test_the_injected_widget_carries_the_pin_mode_control():
    page = inject_widget("<html><body><h1>x</h1></body></html>", "/")
    assert "Поставити мітку" in page and "shc-pintoggle" in page
    assert "shc-pin-layer" in page and "поставлено на попередній версії" in page
    assert "#c-" in page or "c-([0-9a-f]+)" in page
    tasks_only = inject_widget("<html><body></body></html>", "/comments", anchors=False)
    assert '"anchors": false' in tasks_only


def test_the_widget_links_the_header_logo_to_the_home_page():
    page = inject_widget("<html><body><header class='masthead'></header></body></html>", PAGE)
    assert "linkMasthead" in page and "link.href = '/'" in page


def test_a_page_without_a_header_gets_one_and_keeps_a_single_copy():
    bare = inject_widget("<html><body class='x'><h1>Title</h1></body></html>", "/p")
    assert bare.count("<header class='masthead'>") == 1
    assert bare.index("<header class='masthead'>") < bare.index("<h1>Title</h1>")

    again = inject_widget(bare, "/p")
    assert again.count("<header class='masthead'>") == 1
