"""Comments: the event log, its fold, the API and what reaches a page."""

from __future__ import annotations

import json

import pytest
from conftest import body_json, get, post

from cellpainting.share.app import MAX_BODY_BYTES
from cellpainting.share.comments import (
    MAX_TEXT_LENGTH,
    CommentError,
    CommentStore,
    comments_path,
    fold_events,
    format_threads,
    open_threads,
    read_comments,
)

REPORT_PAGE = "/files/enamine-4t1/compare/report.html"
ATTACK = "<script>alert(1)</script> & <img src=x onerror=alert(2)>"


def new_comment(**overrides):
    """A valid comment payload."""
    base = {"page": REPORT_PAGE, "element": "h:Доза-відповідь", "author": "Оля", "kind": "question"}
    return {**base, "text": "Чому EC50 сильніший?", **overrides}


def test_create_reply_resolve_and_reopen_round_trip_through_the_log(runs_root):
    store = CommentStore(runs_root)
    first = store.create(new_comment(), run="20261219-110000")
    reply = store.create(new_comment(kind="answer", text="Бо так", parent=first.id, author="Ігор"))
    nested = store.create(new_comment(kind="clarification", text="А саме?", parent=reply.id))
    store.set_status(first.id, "resolve", "Ігор")

    (thread,) = read_comments(runs_root)
    assert thread.id == first.id and thread.status == "resolved"
    assert thread.run == "20261219-110000"
    assert [item.id for item in thread.replies] == [reply.id, nested.id]
    assert nested.parent == first.id
    assert open_threads(read_comments(runs_root)) == []

    store.set_status(first.id, "reopen")
    assert read_comments(runs_root)[0].status == "open"
    lines = comments_path(runs_root).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["event"] for line in lines] == [
        "create",
        "create",
        "create",
        "resolve",
        "reopen",
    ]


def test_the_fold_ignores_broken_and_unknown_events(runs_root):
    store = CommentStore(runs_root)
    kept = store.create(new_comment())
    with comments_path(runs_root).open("a") as handle:
        handle.write("not json\n[1, 2]\n")
        handle.write(json.dumps({"event": "resolve", "id": "missing"}) + "\n")
        handle.write(json.dumps({"event": "create", "id": "half"}) + "\n")
    assert [thread.id for thread in read_comments(runs_root)] == [kept.id]
    assert fold_events([]) == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"text": ""},
        {"text": "x" * (MAX_TEXT_LENGTH + 1)},
        {"kind": "rant"},
        {"page": 5},
        {"element": ""},
        {"author": "a" * 500},
        {"parent": "no-such-id"},
    ],
)
def test_invalid_comments_are_refused_and_nothing_is_written(runs_root, overrides):
    store = CommentStore(runs_root)
    with pytest.raises(CommentError):
        store.create(new_comment(**overrides))
    assert not comments_path(runs_root).exists()


def test_a_reply_must_stay_on_its_thread_page(runs_root):
    store = CommentStore(runs_root)
    first = store.create(new_comment())
    with pytest.raises(CommentError):
        store.create(new_comment(page="/", parent=first.id))
    with pytest.raises(CommentError):
        store.set_status("no-such-id", "resolve")


def test_the_api_stores_a_comment_and_records_the_run_it_saw(app, cookie):
    created = post(app, "/api/comments", new_comment(), cookie)
    assert created.status == 201
    comment = body_json(created)["comment"]
    assert comment["run"] == "20261219-110000" and comment["status"] == "open"

    listed = body_json(get(app, f"/api/comments?page={REPORT_PAGE}", cookie))["threads"]
    assert [item["id"] for item in listed] == [comment["id"]]
    assert body_json(get(app, "/api/comments?page=/", cookie))["threads"] == []

    target = f"/api/comments/{comment['id']}/status"
    assert post(app, target, {"action": "resolve", "author": "Ігор"}, cookie).status == 200
    assert read_comments(app.runs_root)[0].status == "resolved"
    assert post(app, target, {"action": "delete"}, cookie).status == 400
    assert post(app, "/api/comments/nope/status", {"action": "resolve"}, cookie).status == 400


def test_the_api_rejects_non_json_oversized_and_malformed_bodies(app, cookie):
    as_form = post(app, "/api/comments", b"text=hi", cookie, content_type="text/plain")
    assert as_form.status == 400
    assert post(app, "/api/comments", b"{not json", cookie).status == 400
    assert post(app, "/api/comments", ["a", "list"], cookie).status == 400
    huge = new_comment(text="x" * (MAX_BODY_BYTES + 1))
    assert post(app, "/api/comments", huge, cookie).status == 413
    assert post(app, "/api/comments", new_comment(kind="rant"), cookie).status == 400
    assert read_comments(app.runs_root) == []


def test_comment_text_is_escaped_wherever_the_server_renders_it(app, cookie):
    payload = new_comment(text=ATTACK, author="<b>bold</b>", element='h:"><script>x</script>')
    assert post(app, "/api/comments", payload, cookie).status == 201
    page = get(app, "/comments", cookie).body.decode()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<script>alert(1)" not in page and "<img src=x" not in page
    assert "<b>bold</b>" not in page and "<script>x</script>" not in page
    api = get(app, f"/api/comments?page={REPORT_PAGE}", cookie)
    assert api.content_type.startswith("application/json")
    assert body_json(api)["threads"][0]["text"] == ATTACK


def test_the_comments_page_filters_and_links_back_to_the_element(app, cookie):
    first = body_json(post(app, "/api/comments", new_comment(text="перше"), cookie))["comment"]
    post(app, "/api/comments", new_comment(page="/", element="page", text="друге"), cookie)
    post(app, f"/api/comments/{first['id']}/status", {"action": "resolve"}, cookie)

    everything = get(app, "/comments", cookie).body.decode()
    assert "перше" in everything and "друге" in everything
    assert "/files/enamine-4t1/compare/latest/report.html#c=h%3A" in everything
    still_open = get(app, "/comments?status=open", cookie).body.decode()
    assert "друге" in still_open and "перше" not in still_open
    main_only = get(app, "/comments?direction=main", cookie).body.decode()
    assert "перше" in main_only and "друге" not in main_only
    assert f"data-status-id='{first['id']}'" in main_only and "reopen" in main_only


def test_open_comments_print_grouped_by_page(runs_root):
    store = CommentStore(runs_root)
    store.create(new_comment())
    store.create(new_comment(page="/", element="card:main", text="Друге\nз рядком"))
    text = format_threads(open_threads(read_comments(runs_root)))
    assert text.index(REPORT_PAGE) < text.index("card:main")
    assert "Оля (питання)" in text and "з рядком" in text
    assert "немає" in format_threads([])
