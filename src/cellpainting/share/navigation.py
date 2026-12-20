"""The dashboard's links, declared once for the top row and for the side drawer.

App pages show the links as a row under the header; every page behind the
login, including reports served from ``runs/``, gets the same links in a
drawer opened by the burger button. Both are rendered from :func:`nav_groups`.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

from cellpainting.share.approved import APPROVED_PATH, APPROVED_TITLE
from cellpainting.share.discovery import (
    BIOLOGISTS_REPORT,
    DIRECTIONS,
    FILES_PREFIX,
    direction_slug_of_page,
)

#: Hand-written list of the team's hypotheses and one-off studies, kept under runs/.
HYPOTHESES_PAGE = "hypotheses/index.html"
#: Hand-written cheat sheet on how the data were filtered and the methods chosen, under runs/.
METHODOLOGY_PAGE = "methodology/index.html"
#: Hand-written text and figures of the method slides of the talk, under runs/.
SLIDES_PAGE = "slides/index.html"
DRAWER_ID = "shn-drawer"
BURGER_ICON = (
    "<svg viewBox='0 0 20 20' width='20' height='20' aria-hidden='true'>"
    "<path d='M3 5h14M3 10h14M3 15h14' stroke='currentColor' stroke-width='2' "
    "stroke-linecap='round'/></svg>"
)


@dataclass(frozen=True)
class NavLink:
    """One destination: where it leads and what it is called."""

    href: str
    label: str


@dataclass(frozen=True)
class NavGroup:
    """Links that belong together; an empty title means no heading in the drawer."""

    title: str
    links: tuple[NavLink, ...]


def nav_groups(open_comments: int | None = None) -> tuple[NavGroup, ...]:
    """Every link of the dashboard, grouped the way the drawer shows them.

    Args:
        open_comments: number shown next to the comments link; None leaves it out.
    """
    count = "" if open_comments is None else f" ({open_comments})"
    directions = tuple(NavLink(f"/d/{item.slug}", item.title) for item in DIRECTIONS)
    materials = (
        NavLink(f"{FILES_PREFIX}{BIOLOGISTS_REPORT}", "Звіт для біологів"),
        NavLink(f"{FILES_PREFIX}{HYPOTHESES_PAGE}", "Гіпотези та дослідження"),
        NavLink(f"{FILES_PREFIX}{METHODOLOGY_PAGE}", "Методологія аналізу"),
        NavLink(f"{FILES_PREFIX}{SLIDES_PAGE}", "Слайди: методологія"),
        NavLink(APPROVED_PATH, APPROVED_TITLE),
    )
    work = (NavLink("/tasks", "Завдання"), NavLink("/comments", f"Всі коментарі{count}"))
    return (
        NavGroup("", (NavLink("/", "Головна"),)),
        NavGroup("Напрями", directions),
        NavGroup("Матеріали", materials),
        NavGroup("Робота", work),
    )


def nav_links(open_comments: int | None = None) -> list[NavLink]:
    """The same links as one flat row, in drawer order."""
    return [link for group in nav_groups(open_comments) for link in group.links]


def current_href(page: str) -> str:
    """The link to highlight on a page: the page itself, or the direction its run belongs to."""
    hrefs = {link.href for link in nav_links()}
    if page in hrefs:
        return page
    direction = f"/d/{direction_slug_of_page(page)}"
    return direction if direction in hrefs else ""


def _link(link: NavLink, current: str) -> str:
    """One drawer link, marked when it is where the reader is."""
    mark = " aria-current='page'" if link.href == current else ""
    return f"<a href='{html.escape(link.href)}'{mark}>{html.escape(link.label)}</a>"


def drawer_markup(page: str, open_comments: int | None = None) -> str:
    """The burger button and the drawer it opens, closed until the widget script wires them.

    Args:
        page: stable key of the page being served, to highlight where the reader is.
        open_comments: number shown next to the comments link; None leaves it out.
    """
    current = current_href(page)
    parts = []
    for group in nav_groups(open_comments):
        if group.title:
            parts.append(f"<p class='shn-group'>{html.escape(group.title)}</p>")
        parts.extend(_link(link, current) for link in group.links)
    # why: data-nocomment keeps the comment widget from adding buttons or pins to the menu
    return (
        "<div class='shn-root' data-nocomment>"
        "<button type='button' class='shn-burger' aria-label='Меню навігації' "
        f"aria-expanded='false' aria-controls='{DRAWER_ID}'>{BURGER_ICON}</button>"
        "<div class='shn-backdrop'></div>"
        f"<nav class='shn-drawer' id='{DRAWER_ID}' aria-label='Навігація'>"
        "<div class='shn-head'><span>Навігація</span><button type='button' class='shn-close' "
        f"aria-label='Закрити меню'>×</button></div>{''.join(parts)}</nav></div>"
    )
