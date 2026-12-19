"""Tasks: the owner's list, the progress log, the page and the API."""

from __future__ import annotations

import json

from conftest import body_json, get, post

from cellpainting.share.task_page import render_text
from cellpainting.share.tasks import (
    TaskStore,
    fold_task_events,
    format_tasks,
    load_task_list,
    read_tasks,
    task_events_path,
    tasks_path,
)

TASKS = {
    "tasks": [
        {
            "id": "second",
            "assignee": "Ліза",
            "role": "Data scientist",
            "direction": "main",
            "priority": 2,
            "title": "Друге за важливістю",
        },
        {
            "id": "first",
            "assignee": "Ліза",
            "direction": "main",
            "priority": 1,
            "title": "Нормалізація <b>стійка</b>",
            "sections": [{"label": "Проблема", "text": "рядок 1\nдив. `tables/x.csv` <script>"}],
            "steps": ["крок А", "крок Б"],
            "links": [
                {"label": "таблиця", "href": "/files/enamine-4t1/compare/latest/tables/"},
                {"label": "зовні", "href": "https://evil.test/"},
                {"label": "схема", "href": "javascript:alert(1)"},
            ],
        },
        {"id": "bio", "assignee": "Біологи", "direction": "bonus", "title": "Перевірити класи"},
        {"id": "first", "title": "повтор id"},
        {"title": "без id"},
        "not an object",
    ]
}


def write_tasks(root, content=TASKS):
    """Write the owner's task file."""
    text = content if isinstance(content, str) else json.dumps(content)
    tasks_path(root).write_text(text, encoding="utf-8")


def test_the_task_list_is_read_tolerantly(runs_root):
    write_tasks(runs_root)
    tasks, problem = load_task_list(runs_root)
    assert problem is None and [task.id for task in tasks] == ["second", "first", "bio"]
    first = tasks[1]
    assert first.steps == ["крок А", "крок Б"] and first.steps_done == [False, False]
    assert first.links == [("таблиця", "/files/enamine-4t1/compare/latest/tables/")]
    assert first.status == "todo" and tasks[2].priority is None


def test_a_missing_or_malformed_task_file_never_raises(app, cookie):
    assert load_task_list(app.runs_root) == ([], None)
    assert "Завдань ще немає" in get(app, "/tasks", cookie).body.decode()
    for broken in ("{not json", "[1, 2]", '{"tasks": "nope"}'):
        write_tasks(app.runs_root, broken)
        tasks, problem = read_tasks(app.runs_root)
        assert tasks == [] and problem
        page = get(app, "/tasks", cookie)
        assert page.status == 200 and "tasks.json" in page.body.decode()
        assert get(app, "/", cookie).status == 200


def test_progress_events_fold_and_unknown_ids_are_ignored(runs_root):
    write_tasks(runs_root)
    tasks, _ = load_task_list(runs_root)
    events = [
        {"event": "status", "task": "first", "status": "in_progress", "author": "Ліза", "at": "t1"},
        {
            "event": "step",
            "task": "first",
            "step": 1,
            "checked": True,
            "author": "Ліза",
            "at": "t2",
        },
        {"event": "status", "task": "gone", "status": "done"},
        {"event": "status", "task": "second", "status": "bogus"},
        {"event": "step", "task": "first", "step": 7, "checked": True},
        {"event": "step", "task": "bio", "step": 0, "checked": True},
        {"event": "status", "task": "bio", "status": "done", "author": "Оля", "at": "t3"},
    ]
    by_id = {task.id: task for task in fold_task_events(tasks, events)}
    assert by_id["first"].status == "in_progress" and by_id["first"].steps_done == [False, True]
    assert (by_id["first"].updated_by, by_id["first"].updated_at) == ("Ліза", "t2")
    assert by_id["second"].status == "todo" and by_id["second"].updated_at == ""
    assert by_id["bio"].status == "done" and not by_id["bio"].is_open


def test_status_and_steps_round_trip_through_the_api(app, cookie):
    write_tasks(app.runs_root)
    before = tasks_path(app.runs_root).read_bytes()
    done = post(app, "/api/tasks/first/status", {"status": "done", "author": "Ліза"}, cookie)
    assert done.status == 200 and body_json(done) == {"ok": True}
    assert post(app, "/api/tasks/first/step", {"step": 0, "checked": True}, cookie).status == 200
    assert post(app, "/api/tasks/first/step", {"step": 0, "checked": False}, cookie).status == 200
    assert post(app, "/api/tasks/first/step", {"step": 1, "checked": True}, cookie).status == 200

    (first,) = [task for task in read_tasks(app.runs_root)[0] if task.id == "first"]
    assert first.status == "done" and first.steps_done == [False, True]
    assert tasks_path(app.runs_root).read_bytes() == before
    lines = task_events_path(app.runs_root).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and json.loads(lines[0])["author"] == "Ліза"


def test_a_result_note_is_kept_with_the_task_and_shown_on_its_card(app, cookie):
    write_tasks(app.runs_root)
    closed = {"status": "done", "author": "Ліза", "note": " Причину <b>не</b> розділити "}
    assert post(app, "/api/tasks/first/status", closed, cookie).status == 200
    assert post(app, "/api/tasks/first/status", {"status": "in_progress"}, cookie).status == 200

    (first,) = [task for task in read_tasks(app.runs_root)[0] if task.id == "first"]
    assert first.status == "in_progress"
    assert (first.result, first.result_by) == ("Причину <b>не</b> розділити", "Ліза")
    page = get(app, "/tasks", cookie).body.decode("utf-8")
    assert "Результат" in page and "Причину &lt;b&gt;не&lt;/b&gt; розділити" in page
    assert "data-task-result='second'" in page and "data-task-result-save='second'" in page
    too_long = {"status": "done", "note": "a" * 5000}
    assert post(app, "/api/tasks/first/status", too_long, cookie).status == 400
    assert post(app, "/api/tasks/first/status", {"status": "done", "note": 5}, cookie).status == 400


def test_invalid_task_writes_are_refused_and_not_logged(app, cookie):
    write_tasks(app.runs_root)
    assert post(app, "/api/tasks/first/status", {"status": "done"}).status == 401
    foreign = post(app, "/api/tasks/first/status", {"status": "done"}, cookie, origin="http://x")
    assert foreign.status == 403
    assert post(app, "/api/tasks/gone/status", {"status": "done"}, cookie).status == 400
    assert post(app, "/api/tasks/first/status", {"status": "bogus"}, cookie).status == 400
    assert post(app, "/api/tasks/first/step", {"step": 9, "checked": True}, cookie).status == 400
    assert post(app, "/api/tasks/first/step", {"step": "0", "checked": True}, cookie).status == 400
    long_name = {"status": "done", "author": "a" * 500}
    assert post(app, "/api/tasks/first/status", long_name, cookie).status == 400
    assert post(app, "/api/tasks/first/delete", {}, cookie).status == 404
    assert not task_events_path(app.runs_root).exists()


def test_the_page_groups_orders_filters_and_counts(app, cookie):
    write_tasks(app.runs_root)
    TaskStore(app.runs_root).set_status("second", "done", "Ліза")
    text = get(app, "/tasks", cookie).body.decode()
    assert "Ліза · Data scientist" in text and "виконано 1 із 2" in text
    assert "Біологи" in text and "виконано 0 із 1" in text
    assert text.index("data-ckey='first'") < text.index("data-ckey='second'")
    assert "data-task-step='1'" in text and "data-task-status='in_progress'" in text
    only_open = get(
        app, "/tasks?status=todo&assignee=%D0%9B%D1%96%D0%B7%D0%B0", cookie
    ).body.decode()
    assert "data-ckey='first'" in only_open and "data-ckey='second'" not in only_open
    assert "data-ckey='bio'" not in only_open
    bonus = get(app, "/tasks?direction=bonus", cookie).body.decode()
    assert "data-ckey='bio'" in bonus and "data-ckey='first'" not in bonus


def test_task_text_is_escaped_and_backticks_become_code(app, cookie):
    write_tasks(app.runs_root)
    text = get(app, "/tasks", cookie).body.decode()
    assert "Нормалізація &lt;b&gt;стійка&lt;/b&gt;" in text and "<b>стійка</b>" not in text
    assert "рядок 1\nдив. <code>tables/x.csv</code> &lt;script&gt;" in text
    assert "evil.test" not in text and "javascript:" not in text
    assert render_text("`a<b>` і `незакритий") == "<code>a&lt;b&gt;</code> і `незакритий"


def test_home_counts_open_tasks_per_direction_and_links_the_page(app, cookie):
    write_tasks(app.runs_root)
    TaskStore(app.runs_root).set_status("second", "done")
    text = get(app, "/", cookie).body.decode()
    assert "<a href='/tasks'>Завдання</a>" in text
    assert "<a href='/tasks?direction=main'>відкритих завдань: 1</a>" in text
    assert "<a href='/tasks?direction=bonus'>відкритих завдань: 1</a>" in text
    assert "<a href='/tasks?direction=warmup'>відкритих завдань: 0</a>" in text


def test_tasks_print_with_their_status(runs_root):
    write_tasks(runs_root)
    store = TaskStore(runs_root)
    store.set_status("first", "in_progress", "Ліза")
    store.set_step("first", 0, True, "Ліза")
    text = format_tasks(*read_tasks(runs_root))
    assert "Ліза  (0 із 2 виконано)" in text
    assert "[у роботі] Нормалізація <b>стійка</b>  (first)  кроки 1/2" in text
    assert "[x] крок А" in text and "[ ] крок Б" in text
    assert "немає" in format_tasks([])
    assert format_tasks([], "зламано") == "зламано\n"
