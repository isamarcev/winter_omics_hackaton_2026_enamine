"""What every one-off study shares: where outputs go, logging, and the conclusions file.

The studies are run from the repository root after ``make reproduce``. Tables, figures and
pages go to ``runs/research/``, which is not tracked: they hold results on the organizers'
data. For the same reason a page's conclusions are not written in the tracked code: they live
in ``runs/research/notes/<page>.txt`` and are read from there when the page is built.
"""

import html
import logging
import re
from pathlib import Path
from typing import Any

OUT = "runs/research/"
NOTES_DIR = OUT + "notes/"
BACK_LINK = "<p><a href='/files/hypotheses/index.html'>← Гіпотези та дослідження</a></p>"
SECTION_HEADER = re.compile(r"^\[\[(.+?)\]\]\s*$", re.MULTILINE)
PLACEHOLDER = (
    "<p class='note'>Висновки цього розділу сформульовано на даних організаторів, тому в"
    " репозиторій вони не входять. Текст читається з файлу <code>{path}</code>,"
    " розділ <code>[[{key}]]</code>; числа для нього — у таблицях поруч.</p>"
)
#: Page style of the studies that share ``grid`` and ``number`` below.
CSS = (
    "<style>body{font:16px/1.55 -apple-system,'Segoe UI',sans-serif;max-width:1040px;"
    "margin:2rem auto;padding:0 1.2rem;color:#1c2430}h2{margin-top:2.2rem;"
    "border-bottom:2px solid #d5dbe3;padding-bottom:.3rem}table{border-collapse:collapse;"
    "font-size:.86rem;margin:.8rem 0}th,td{border:1px solid #d5dbe3;padding:.28rem .5rem;"
    "text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef2f6}"
    "img{max-width:100%;border:1px solid #d5dbe3}.note{background:#fff6dc;"
    "border-left:4px solid #d9a400;padding:.5rem .9rem}.key{background:#e8f3ea;"
    "border-left:4px solid #3c8a4e;padding:.6rem 1rem}.warn{background:#fdecec;"
    "border-left:4px solid #c0392b;padding:.6rem 1rem}.low{color:#8a93a0}"
    "td.l{text-align:left}</style>"
)


def configure_logging() -> logging.Logger:
    """Send the study's progress lines to the terminal and return its logger."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return logging.getLogger("research")


def write_text(name: str, content: str) -> None:
    """Write one output file of a study into ``runs/research/``."""
    Path(OUT).mkdir(parents=True, exist_ok=True)
    Path(OUT + name).write_text(content, encoding="utf-8")


def number(value: float, digits: int = 1, sign: bool = False) -> str:
    """A number the way a page prints it: decimal comma, typographic minus.

    Args:
        value: what to print.
        digits: digits after the comma.
        sign: whether a positive value gets a plus.
    """
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return text.replace(".", ",").replace("-", "−")


def grid(header: list[Any], body: list[list[Any]]) -> str:
    """An HTML table from a header and lines of ready cells; only the header is escaped."""
    head = "".join(f"<th>{html.escape(str(cell))}</th>" for cell in header)
    lines = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in line) + "</tr>" for line in body
    )
    return f"<table><tr>{head}</tr>{lines}</table>"


class Notes:
    """Conclusions of one page, kept outside the repository.

    The file is plain text split into sections by ``[[key]]`` lines. A section is an HTML
    fragment and may refer to values the study computed with ``str.format`` fields, for
    example ``{threshold:.2f}`` or ``{scores[Cmpd 1 EC90]:+.2f}``.
    """

    def __init__(self, page: str) -> None:
        """Read the sections written for a page; a missing file means no sections.

        Args:
            page: file name of the notes without the extension.
        """
        self.path = Path(NOTES_DIR) / f"{page}.txt"
        self.sections: dict[str, str] = {}
        if self.path.is_file():
            pieces = SECTION_HEADER.split(self.path.read_text(encoding="utf-8"))
            self.sections = {
                key.strip(): body.strip("\n")
                for key, body in zip(pieces[1::2], pieces[2::2], strict=True)
            }

    def text(self, key: str, default: str | None = None, **values: Any) -> str:
        """One section with the computed values filled in.

        Args:
            key: section name.
            default: neutral text to use when the section is absent; without it the page
                gets a paragraph saying where the conclusions are read from.
            **values: what the section's ``str.format`` fields may refer to.

        Raises:
            ValueError: the section refers to a value the study does not provide.
        """
        template = self.sections.get(key, default)
        if template is None:
            return PLACEHOLDER.format(path=self.path.as_posix(), key=key)
        try:
            return template.format(**values)
        except (KeyError, IndexError, AttributeError) as error:
            raise ValueError(f"{self.path}, section [[{key}]]: unknown value {error}") from error
