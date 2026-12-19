"""A minimal, safe Markdown-to-HTML renderer for the READMEs the dashboard shows.

It knows headings, lists, pipe tables, fenced code, paragraphs, and inline
code, bold and links — what the generated README uses. Everything is escaped
first; the only markup in the output is what this module adds itself.
"""

from __future__ import annotations

import html
import re

FENCE = "```"
HEADING = re.compile(r"^(#{1,4})\s+(.*)$")
BULLET = re.compile(r"^\s*[-*]\s+(.*)$")
NUMBERED = re.compile(r"^\s*\d+[.)]\s+(.*)$")
TABLE_RULE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")
LINK = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")
CODE = re.compile(r"`([^`\n]+)`")
BOLD = re.compile(r"\*\*([^*\n]+)\*\*")
UNSAFE_LINK_CHARACTERS = set("`*\\")


def _is_safe_target(target: str) -> bool:
    """Whether a link target is http(s), a path on this site or a relative path."""
    if UNSAFE_LINK_CHARACTERS & set(target):
        return False
    if target.startswith(("http://", "https://")):
        return True
    if target.startswith("/"):
        return not target.startswith(("//", "/\\"))
    # why: a colon in a relative target would make it a scheme, e.g. javascript:
    return ":" not in target


def _link(match: re.Match[str]) -> str:
    """An anchor for a safe link; anything else stays as the text it was."""
    text, target = match.group(1), match.group(2)
    if not _is_safe_target(target):
        return match.group(0)
    return f"<a href='{target}'>{text}</a>"


def render_inline(text: str) -> str:
    """Escape a line and turn links, code spans and bold into markup."""
    escaped = html.escape(text)
    return BOLD.sub(r"<b>\1</b>", CODE.sub(r"<code>\1</code>", LINK.sub(_link, escaped)))


def _cells(line: str) -> list[str]:
    """Cells of one pipe-table row."""
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _table(lines: list[str]) -> str:
    """A pipe table: the first row is the header, the rule under it is dropped."""
    rows = [_cells(line) for line in lines if not TABLE_RULE.match(line.strip())]
    head = "".join(f"<th>{render_inline(cell)}</th>" for cell in rows[0])
    body = "".join(
        "<tr>" + "".join(f"<td>{render_inline(cell)}</td>" for cell in row) + "</tr>"
        for row in rows[1:]
    )
    return (
        f"<div class='scroll'><table><thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def _list(lines: list[str], pattern: re.Pattern[str], tag: str) -> str:
    """A flat list."""
    items = "".join(f"<li>{render_inline(pattern.match(line).group(1))}</li>" for line in lines)
    return f"<{tag}>{items}</{tag}>"


def _block_kind(line: str) -> str:
    """Which kind of block a line belongs to."""
    if not line.strip():
        return "blank"
    if line.startswith(FENCE):
        return "fence"
    if HEADING.match(line):
        return "heading"
    if line.lstrip().startswith("|"):
        return "table"
    if BULLET.match(line):
        return "bullet"
    if NUMBERED.match(line):
        return "numbered"
    return "text"


def _render_block(kind: str, lines: list[str]) -> str:
    """Render consecutive lines of one kind."""
    if kind == "heading":
        parts = []
        for line in lines:
            marks, text = HEADING.match(line).groups()
            parts.append(f"<h{len(marks)}>{render_inline(text)}</h{len(marks)}>")
        return "".join(parts)
    if kind == "table":
        return _table(lines)
    if kind == "bullet":
        return _list(lines, BULLET, "ul")
    if kind == "numbered":
        return _list(lines, NUMBERED, "ol")
    return f"<p>{render_inline(' '.join(line.strip() for line in lines))}</p>"


def render_markdown(text: str) -> str:
    """Render Markdown text as an HTML fragment.

    Args:
        text: untrusted Markdown.

    Returns:
        HTML in which every character of the input is escaped; unknown syntax
        is shown as plain text.
    """
    output: list[str] = []
    pending: list[str] = []
    pending_kind = ""
    code: list[str] | None = None
    for line in text.splitlines():
        if code is not None:
            if line.startswith(FENCE):
                output.append(f"<pre><code>{html.escape(chr(10).join(code))}</code></pre>")
                code = None
            else:
                code.append(line)
            continue
        kind = _block_kind(line)
        if pending and kind != pending_kind:
            output.append(_render_block(pending_kind, pending))
            pending = []
        if kind == "fence":
            code = []
        elif kind != "blank":
            pending.append(line)
            pending_kind = kind
    if pending:
        output.append(_render_block(pending_kind, pending))
    if code is not None:
        output.append(f"<pre><code>{html.escape(chr(10).join(code))}</code></pre>")
    return "".join(output)
