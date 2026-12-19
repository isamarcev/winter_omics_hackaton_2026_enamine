"""Editing a comment: a new event, never a rewrite."""

from __future__ import annotations

import json

import pytest
from conftest import body_json, get, post

from cellpainting.share.comments import (
    MAX_TEXT_LENGTH,
    CommentError,
    CommentNotFoundError,
    CommentStore,
    comments_path,
    fold_events,
    format_threads,
    read_comments,
    read_events,
)
from cellpainting.share.widget import inject_widget

PAGE = "/files/enamine-4t1/compare/report.html"


def new_comment(**overrides):
    """A valid comment payload."""
    base = {"page": PAGE, "element": "h:Звіт", "author": "Оля", "kind": "question"}
    return {**base, "text": "перша версія", **overrides}


def test_an_edit_changes_text_and_kind_and_keeps_the_old_version(runs_root):
    store = CommentStore(runs_root)
    first = store.create(new_comment())
    reply = store.create(new_comment(parent=first.id, text="відповідь", kind="answer"))
    before = comments_path(runs_root).read_text(encoding="utf-8")

    edited = store.edit(first.id, {"text": " друга версія ", "kind": "remark", "author": "Оля"})
    assert (edited.text, edited.kind, edited.edited_by) == ("друга версія", "remark", "Оля")
    store.edit(reply.id, {"text": "уточнена відповідь", "kind": "clarification", "author": "Ігор"})

    (thread,) = read_comments(runs_root)
    assert (thread.text, thread.kind) == ("друга версія", "remark")
    assert thread.author == "Оля" and thread.element == "h:Звіт" and thread.status == "open"
    assert thread.history == [
        {"text": "перша версія", "kind": "question", "at": thread.at, "by": "Оля"}
    ]
    answer = thread.replies[0]
    assert (answer.text, answer.kind, answer.edited_by) == (
        "уточнена відповідь",
        "clarification",
        "Ігор",
    )
    assert answer.parent == first.id and answer.author == "Оля"
    # append-only: the earlier lines are byte-for-byte what they were
    after = comments_path(runs_root).read_text(encoding="utf-8")
    assert after.startswith(before) and len(after.splitlines()) == 4
    assert json.loads(after.splitlines()[2]) | {"at": ""} == {
        "event": "edit",
        "id": first.id,
        "at": "",
        "author": "Оля",
        "kind": "remark",
        "text": "друга версія",
    }


def test_several_edits_keep_their_order_in_the_history(runs_root):
    store = CommentStore(runs_root)
    first = store.create(new_comment())
    for number, editor in enumerate(["Оля", "Ігор", "Ліза"], start=2):
        store.edit(first.id, {"text": f"версія {number}", "kind": "question", "author": editor})
    (thread,) = read_comments(runs_root)
    assert thread.text == "версія 4" and thread.edited_by == "Ліза"
    assert [version["text"] for version in thread.history] == [
        "перша версія",
        "версія 2",
        "версія 3",
    ]
    assert [version["by"] for version in thread.history] == ["Оля", "Оля", "Ігор"]


def test_an_edit_of_an_unknown_comment_is_refused_and_ignored_on_fold(runs_root):
    store = CommentStore(runs_root)
    kept = store.create(new_comment())
    with pytest.raises(CommentNotFoundError):
        store.edit("no-such-id", {"text": "x", "kind": "question"})
    with comments_path(runs_root).open("a") as handle:
        handle.write(json.dumps({"event": "edit", "id": "ghost", "text": "x", "kind": "remark"}))
        handle.write("\n")
        handle.write(json.dumps({"event": "edit", "id": kept.id, "text": "", "kind": "remark"}))
        handle.write("\n")
        handle.write(json.dumps({"event": "edit", "id": kept.id, "text": "x", "kind": "rant"}))
        handle.write("\n")
    (thread,) = read_comments(runs_root)
    assert thread.text == "перша версія" and thread.history == [] and thread.edited_at == ""


@pytest.mark.parametrize(
    "payload",
    [
        {"text": "", "kind": "question"},
        {"text": "   ", "kind": "question"},
        {"text": "x" * (MAX_TEXT_LENGTH + 1), "kind": "question"},
        {"text": "ok", "kind": "rant"},
        {"text": "ok"},
        {"text": 5, "kind": "question"},
        {"text": "ok", "kind": "question", "author": "a" * 500},
    ],
)
def test_invalid_edits_are_refused_and_nothing_is_written(runs_root, payload):
    store = CommentStore(runs_root)
    first = store.create(new_comment())
    with pytest.raises(CommentError):
        store.edit(first.id, payload)
    assert len(read_events(comments_path(runs_root))) == 1


def test_an_old_log_without_edits_folds_as_before():
    old = [
        {"event": "create", "id": "a1", "at": "t1", "page": PAGE, "element": "h:x", "author": "Оля"}
        | {"kind": "question", "text": "давнє", "parent": None, "run": None},
        {"event": "resolve", "id": "a1", "at": "t2", "author": "Ігор"},
    ]
    (thread,) = fold_events(old)
    assert (thread.text, thread.status, thread.history) == ("давнє", "resolved", [])
    assert thread.edited_at == "" and thread.edited_by == ""
    assert thread.to_dict()["history"] == []


def test_the_edit_route_needs_auth_same_origin_and_a_known_comment(app, cookie):
    created = body_json(post(app, "/api/comments", new_comment(), cookie))["comment"]
    target = f"/api/comments/{created['id']}/edit"
    body = {"text": "нове", "kind": "clarification", "author": "Ігор"}
    assert post(app, target, body).status == 401
    assert post(app, target, body, cookie, origin="http://evil.test").status == 403
    assert post(app, target, b"text=x", cookie, content_type="text/plain").status == 400
    assert post(app, target, {"text": "", "kind": "question"}, cookie).status == 400
    assert post(app, "/api/comments/nope/edit", body, cookie).status == 404
    assert read_comments(app.runs_root)[0].text == "перша версія"

    answer = post(app, target, body, cookie)
    assert answer.status == 200
    comment = body_json(answer)["comment"]
    assert (comment["text"], comment["kind"], comment["edited_by"]) == (
        "нове",
        "clarification",
        "Ігор",
    )
    assert comment["history"][0]["text"] == "перша версія"
    listed = body_json(get(app, f"/api/comments?page={PAGE}", cookie))["threads"][0]
    assert listed["text"] == "нове" and listed["author"] == "Оля"


def test_edited_text_is_escaped_and_marked_on_the_comments_page(app, cookie):
    created = body_json(post(app, "/api/comments", new_comment(text="<i>було</i>"), cookie))
    target = f"/api/comments/{created['comment']['id']}/edit"
    attack = "<script>alert(1)</script>"
    post(app, target, {"text": attack, "kind": "remark", "author": "<b>Ігор</b>"}, cookie)
    page = get(app, "/comments", cookie).body.decode()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page and "<script>alert(1)" not in page
    assert (
        " · змінено 20" in page
        and "(&lt;b&gt;Ігор&lt;/b&gt;)" in page
        and "<b>Ігор</b>" not in page
    )
    assert "історія змін" in page and "&lt;i&gt;було&lt;/i&gt;" in page and "<i>було" not in page
    assert f"data-comment-id='{created['comment']['id']}'" in page
    assert "data-comment-kind='remark'" in page and "data-comment-author='Оля'" in page

    same_author = body_json(post(app, "/api/comments", new_comment(text="друге"), cookie))
    second = f"/api/comments/{same_author['comment']['id']}/edit"
    post(app, second, {"text": "друге, виправлене", "kind": "question", "author": "Оля"}, cookie)
    page = get(app, "/comments", cookie).body.decode()
    assert page.count(" · змінено 20") == 2 and page.count("(Оля)") == 0


def test_the_terminal_shows_who_changed_a_comment_and_what_it_said(runs_root):
    store = CommentStore(runs_root)
    first = store.create(new_comment(text="чому 47 %?"))
    store.edit(first.id, {"text": "чому саме 47 %?", "kind": "remark", "author": "Ігор"})
    text = format_threads(read_comments(runs_root))
    assert "Оля (зауваження)" in text and "чому саме 47 %?" in text
    assert "(змінено " in text and ", Ігор)" in text
    assert "було (" in text and "Оля, питання): чому 47 %?" in text


def test_the_widget_carries_the_edit_control():
    page = inject_widget("<html><body></body></html>", "/comments", anchors=False)
    for marker in ("редагувати", "shc-editor", "/edit", "історія змін", "wireEditButtons"):
        assert marker in page
    assert "metaKey" in page and "'Escape'" in page
