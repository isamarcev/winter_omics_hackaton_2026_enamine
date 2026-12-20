"""The navigation drawer injected into every page behind the login."""

from __future__ import annotations

from conftest import get

from cellpainting.share.navigation import current_href, drawer_markup, nav_groups, nav_links
from cellpainting.share.pages import shell
from cellpainting.share.widget import inject_widget

DRAWER = "id='shn-drawer'"
REPORT_URL = "/files/enamine-4t1/compare/latest/report.html"


def test_the_drawer_and_the_top_row_show_the_same_links():
    row = shell("x", "", open_comments=3)
    drawer = drawer_markup("/", open_comments=3)
    for link in nav_links(3):
        assert f"<a href='{link.href}'>{link.label}</a>" in row
        assert f"href='{link.href}'" in drawer and link.label in drawer
    assert [group.title for group in nav_groups()] == ["", "Напрями", "Матеріали", "Робота"]
    assert "/files/hypotheses/index.html" in drawer and "Всі коментарі (3)" in drawer
    assert "/files/methodology/index.html" in drawer and "Методологія аналізу" in drawer
    assert "/files/slides/index.html" in drawer and "Слайди: методологія" in drawer


def test_the_comments_link_has_no_count_when_none_is_known():
    assert ">Всі коментарі</a>" in drawer_markup("/")


def test_the_current_page_is_highlighted_once():
    assert current_href("/tasks") == "/tasks"
    assert current_href("/files/report-biologists.html") == "/files/report-biologists.html"
    # a run report highlights the direction its task belongs to
    assert current_href("/files/enamine-4t1/compare/report.html") == "/d/main"
    assert current_href("/files/research/common-axis.html") == ""
    markup = drawer_markup("/tasks")
    assert markup.count("aria-current='page'") == 1
    assert "<a href='/tasks' aria-current='page'>Завдання</a>" in markup
    assert "aria-current" not in drawer_markup("")


def test_the_drawer_is_closed_accessible_and_out_of_reach_of_comments():
    markup = drawer_markup("/")
    assert markup.startswith("<div class='shn-root' data-nocomment>")
    assert "aria-expanded='false'" in markup and "aria-controls='shn-drawer'" in markup
    assert "aria-label='Меню навігації'" in markup and "aria-label='Закрити меню'" in markup
    # headings would become comment anchors and section borders for pins
    assert "<h" not in markup


def test_the_widget_carries_the_drawer_once_with_its_behaviour():
    page = inject_widget("<html><body><h1>x</h1></body></html>", "/", open_comments=2)
    assert page.count(DRAWER) == 1 and "Всі коментарі (2)" in page
    assert page.index(DRAWER) < page.index("window.SHARE_PAGE") < page.rindex("</body>")
    assert "wireDrawer" in page and "if (event.key === 'Escape') hide();" in page
    assert "prefers-reduced-motion" in page
    # the last section of a page must not stretch over the fixed menu
    assert "document.querySelector('.shn-root') || panel" in page


def test_every_page_behind_the_login_has_the_drawer_and_the_login_page_has_none(app, cookie):
    for target in ("/", "/tasks", "/comments", "/d/main", "/approved", "/no-such-page"):
        assert get(app, target, cookie).body.decode().count(DRAWER) == 1, target
    for target in ("/files/report-biologists.html", REPORT_URL, "/files/enamine-4t1/"):
        assert get(app, target, cookie).body.decode().count(DRAWER) == 1, target
    login = get(app, "/login").body.decode()
    assert "shn-" not in login and "<nav" not in login


def test_a_served_report_highlights_its_direction_and_counts_open_comments(app, cookie):
    app.store.create(
        {"page": "/", "element": "page", "author": "Оля", "kind": "question", "text": "?"}
    )
    text = get(app, REPORT_URL, cookie).body.decode()
    assert "<a href='/d/main' aria-current='page'>Основне завдання</a>" in text
    assert "Всі коментарі (1)" in text


def test_a_page_without_a_viewport_gets_one_so_phones_do_not_shrink_it():
    bare = inject_widget("<html><head><title>x</title></head><body></body></html>", "/p")
    assert bare.count("name='viewport'") == 1
    assert bare.index("name='viewport'") < bare.index("<title>")
    own = "<html><head><meta name=\"viewport\" content=\"width=600\"></head><body></body></html>"
    assert "width=device-width" not in inject_widget(own, "/p")
    assert "name='viewport'" not in inject_widget("<body>no head</body>", "/p")
