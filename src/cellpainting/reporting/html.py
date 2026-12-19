"""Self-contained HTML report for one run.

Written for the people on the team who do not open a terminal: one file that
opens with a double click, with the figures embedded, so it can be sent as is.

Nothing here knows which task ran. Metrics are rendered from whatever shape the
workflow produced — a number, a mapping, a matrix — so a metric registered
after the briefing shows up without touching this module.
"""

from __future__ import annotations

import base64
import html
import json
import logging
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cellpainting.config import Config
from cellpainting.contracts import QCReport
from cellpainting.reporting.branding import ACCENT, CHANNELS, TEAM, favicon, masthead

logger = logging.getLogger(__name__)

MAX_LIST_ITEMS = 40
FLOAT_DIGITS = 4

STYLE = """
:root {
  color-scheme: light dark;
  --ink: light-dark(#14161a, #e8eaed);
  --muted: light-dark(#5c6470, #9aa3b0);
  --line: light-dark(#e2e5ea, #2a2f38);
  --panel: light-dark(#f6f7f9, #1b1f26);
  --accent: ACCENT_COLOUR;
}
* { box-sizing: border-box; }
body {
  font: 15px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: var(--ink); margin: 0 auto; max-width: 64rem; padding: 2.5rem 1.5rem 5rem;
  -webkit-font-smoothing: antialiased;
}
.masthead { display: flex; align-items: center; gap: .9rem; padding-bottom: 1rem; }
.masthead .mark { display: flex; color: var(--ink); }
.masthead .team { margin: 0; font-size: 1.05rem; font-weight: 650; letter-spacing: -.01em; }
.masthead .event { margin: .1rem 0 0; font-size: .78rem; color: var(--muted); }
.rule { height: 3px; border-radius: 2px; margin-bottom: 2.2rem;
        background: linear-gradient(90deg, CHANNEL_STOPS); }
h1 { font-size: 1.75rem; font-weight: 680; letter-spacing: -.02em; margin: 0 0 .35rem; }
h2 { font-size: 1.1rem; font-weight: 640; letter-spacing: -.01em;
     margin: 2.6rem 0 .8rem; padding-bottom: .45rem; border-bottom: 1px solid var(--line); }
h3 { font-size: .88rem; font-weight: 620; text-transform: uppercase; letter-spacing: .06em;
     color: var(--muted); margin: 1.4rem 0 .4rem; }
.sub { color: var(--muted); margin: 0 0 1.6rem; font-size: .88rem; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr));
         gap: .7rem; margin: 1.4rem 0 .4rem; }
.card { padding: .85rem 1rem; border-radius: .6rem; background: var(--panel);
        border-left: 3px solid var(--accent); }
.card b { display: block; font-size: 1.5rem; font-weight: 640; letter-spacing: -.02em;
          font-variant-numeric: tabular-nums; line-height: 1.2; }
.card span { font-size: .72rem; color: var(--muted); text-transform: uppercase;
             letter-spacing: .07em; }
table { border-collapse: collapse; margin: .6rem 0 1.2rem; font-size: .9rem; width: auto; }
th, td { text-align: left; padding: .38rem 1.1rem .38rem 0; vertical-align: top; }
th { font-weight: 600; color: var(--muted); font-size: .78rem;
     text-transform: uppercase; letter-spacing: .05em; }
tbody tr + tr td { border-top: 1px solid var(--line); }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
tbody tr:hover td { background: var(--panel); }
figure { margin: 1.4rem 0; }
figure img { max-width: 100%; border-radius: .5rem; border: 1px solid var(--line);
             background: #fff; }
figcaption { font-size: .82rem; color: var(--muted); margin-top: .4rem; }
details { margin: .7rem 0; }
summary { cursor: pointer; font-size: .88rem; color: var(--muted); }
summary:hover { color: var(--ink); }
pre { overflow-x: auto; font-size: .78rem; line-height: 1.5; padding: .9rem 1rem;
      border-radius: .5rem; background: var(--panel); border: 1px solid var(--line); }
.note { padding: .85rem 1.1rem; border-radius: .5rem; background: var(--panel);
        border-left: 3px solid var(--accent); margin: 1.2rem 0; font-size: .92rem; }
.footer { margin-top: 3.5rem; padding-top: 1rem; border-top: 1px solid var(--line);
          font-size: .78rem; color: var(--muted); }
a { color: var(--accent); text-decoration-thickness: 1px; text-underline-offset: 2px; }
"""


def stylesheet() -> str:
    """The shared stylesheet with the team palette substituted in."""
    stops = ", ".join(
        f"{colour} {index * 100 // max(len(CHANNELS) - 1, 1)}%"
        for index, colour in enumerate(CHANNELS.values())
    )
    return STYLE.replace("ACCENT_COLOUR", ACCENT).replace("CHANNEL_STOPS", stops)


def page(title: str, body: str) -> str:
    """Wrap rendered sections in a complete, self-contained document."""
    return (
        "<!doctype html>\n<html lang='uk'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title>"
        f"<link rel='icon' href='{favicon()}'>"
        f"<style>{stylesheet()}</style></head><body>"
        f"{masthead()}<div class='rule'></div>"
        f"{body}"
        f"<footer class='footer'>{html.escape(TEAM)} · згенеровано пайплайном cellpainting</footer>"
        "</body></html>\n"
    )


def build_html_report(
    config: Config,
    qc: QCReport,
    metrics: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    notes: str,
    figures: Sequence[Path],
    run_name: str,
    elapsed: float,
    artifacts: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Render one run as a single HTML document.

    Args:
        config: the resolved configuration of this run.
        qc: the quality report produced before fitting.
        metrics: whatever the workflow returned, of any shape.
        preprocessing: the fitted preprocessor's summary.
        notes: the workflow's plain-language note.
        figures: PNG files to embed, in display order.
        run_name: how the run is referred to, used as the title.
        elapsed: runtime in seconds.
        artifacts: files of this run per subfolder, relative to the run
            directory; linked from the report when given.
    """
    sections = [
        _header(config, run_name, elapsed),
        _summary_cards(qc, preprocessing, metrics),
        _notes(notes),
        _section("Метрики", _render_value(metrics)),
        _section("Якість даних", _quality(qc)),
        _section("Передобробка", _preprocessing(preprocessing)),
        _section("Фігури", _figures(figures)),
        _section("Файли запуску", _files(artifacts or {})),
        _section("Конфігурація", _details("Повний конфіг", config.to_dict())),
    ]
    return page(run_name, "".join(sections))


def _header(config: Config, run_name: str, elapsed: float) -> str:
    """Title block: what ran, on what, how long it took."""
    inputs = ", ".join(path.name for path in _safe_inputs(config))
    when = datetime.now().strftime("%d.%m.%Y %H:%M")
    return (
        f"<h1>{html.escape(config.task)} — {html.escape(config.source)}</h1>"
        f"<p class='sub'>{html.escape(run_name)} · {when} · {elapsed:.1f} с<br>"
        f"Вхід: {html.escape(inputs)}</p>"
    )


def _safe_inputs(config: Config) -> list[Path]:
    """Input paths, falling back to the raw setting if a file has since moved."""
    try:
        return config.input_paths
    except Exception:  # noqa: BLE001 - a report must render even for a moved input
        raw = config.input if isinstance(config.input, list) else [config.input]
        return [Path(item) for item in raw]


def _summary_cards(qc: QCReport, preprocessing: Mapping[str, Any], metrics: Mapping) -> str:
    """The four numbers worth seeing before anything else."""
    cards = {
        "Рядків": qc.summary.get("rows"),
        "Ознак на вході": qc.summary.get("features"),
        "Ознак лишилось": preprocessing.get("kept"),
        "Рядків з аномаліями": len(qc.flagged_rows),
    }
    headline = _headline_metric(metrics)
    if headline:
        cards[headline[0]] = headline[1]
    return (
        "<div class='cards'>"
        + "".join(
            f"<div class='card'><b>{_number(value)}</b><span>{html.escape(label)}</span></div>"
            for label, value in cards.items()
            if value is not None
        )
        + "</div>"
    )


def _headline_metric(metrics: Mapping[str, Any]) -> tuple[str, float] | None:
    """The first scalar metric found, whatever the task called it."""
    for key, value in metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return key, value
        if isinstance(value, Mapping):
            for nested_key, nested in value.items():
                if isinstance(nested, (int, float)) and not isinstance(nested, bool):
                    return f"{key} · {nested_key}", nested
    return None


def _notes(notes: str) -> str:
    """The workflow's own sentence about what this run means."""
    return f"<p class='note'>{html.escape(notes)}</p>" if notes else ""


def _section(title: str, body: str) -> str:
    """A titled section, omitted when it has nothing to show."""
    return f"<h2>{html.escape(title)}</h2>{body}" if body else ""


def _quality(qc: QCReport) -> str:
    """QC summary, distributions and the flagged identifiers."""
    scalars = {
        key: value for key, value in qc.summary.items() if not isinstance(value, (dict, list))
    }
    blocks = [_mapping_table(scalars)]
    for label, mapping in (
        ("Контролі по плашках", qc.summary.get("controls_per_plate")),
        ("Розподіли анотацій", qc.distributions),
    ):
        if mapping:
            blocks.append(f"<h3>{html.escape(label)}</h3>{_render_value(mapping)}")
    if qc.failed_rows:
        blocks.append(
            _details(f"Рядки без жодного значення ({len(qc.failed_rows)})", qc.failed_rows)
        )
    if qc.flagged_rows:
        blocks.append(_details(f"Рядки з аномаліями ({len(qc.flagged_rows)})", qc.flagged_rows))
    return "".join(blocks)


def _preprocessing(preprocessing: Mapping[str, Any]) -> str:
    """What the transform kept and why it dropped the rest."""
    return _render_value(preprocessing)


def _figures(figures: Sequence[Path]) -> str:
    """Embed every figure so the file travels on its own."""
    blocks = []
    for path in figures:
        if not path.is_file():
            continue
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        # why: figure files are hyphenated on disk; a caption reads better with spaces
        caption = html.escape(path.stem.replace("-", " "))
        blocks.append(
            f"<figure><img alt='{caption}' src='data:image/png;base64,{encoded}'>"
            f"<figcaption>{caption}</figcaption></figure>"
        )
    return "".join(blocks)


def _files(artifacts: Mapping[str, Sequence[str]]) -> str:
    """Relative links to everything next to this report, one block per subfolder."""
    blocks = []
    for folder, files in artifacts.items():
        if not files:
            continue
        links = "".join(
            f"<li><a href='{html.escape(quote(path))}'>{html.escape(path.split('/')[-1])}</a></li>"
            for path in files
        )
        blocks.append(
            f"<details><summary>{html.escape(folder)}/ ({len(files)})</summary>"
            f"<ul>{links}</ul></details>"
        )
    return "".join(blocks)


def _render_value(value: Any) -> str:
    """Render any JSON-shaped value as readable HTML.

    Mappings of scalars become two-column tables, nested mappings become
    subsections, lists of lists become matrices. This is what lets a metric
    nobody has written yet still appear in the report.
    """
    if isinstance(value, Mapping):
        scalars = {k: v for k, v in value.items() if not isinstance(v, (Mapping, list))}
        nested = {k: v for k, v in value.items() if isinstance(v, (Mapping, list))}
        parts = [_mapping_table(scalars)] if scalars else []
        for key, item in nested.items():
            parts.append(f"<h3>{html.escape(str(key))}</h3>{_render_value(item)}")
        return "".join(parts)
    if isinstance(value, list):
        if value and all(isinstance(row, list) for row in value):
            return _matrix_table(value)
        shown = [html.escape(str(item)) for item in value[:MAX_LIST_ITEMS]]
        suffix = f" … ще {len(value) - MAX_LIST_ITEMS}" if len(value) > MAX_LIST_ITEMS else ""
        return f"<p>{', '.join(shown)}{suffix}</p>" if shown else ""
    return f"<p>{_number(value)}</p>"


def _mapping_table(mapping: Mapping[str, Any]) -> str:
    """Two columns: name and value."""
    if not mapping:
        return ""
    rows = "".join(
        f"<tr><td>{html.escape(str(key))}</td><td class='n'>{_number(value)}</td></tr>"
        for key, value in mapping.items()
    )
    return f"<table><tbody>{rows}</tbody></table>"


def _matrix_table(matrix: list[list[Any]]) -> str:
    """A square of numbers, such as a confusion matrix."""
    rows = "".join(
        "<tr>" + "".join(f"<td class='n'>{_number(cell)}</td>" for cell in row) + "</tr>"
        for row in matrix
    )
    return f"<table><tbody>{rows}</tbody></table>"


def _details(summary: str, payload: Any) -> str:
    """A collapsed block for anything long."""
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, default=str)
    return (
        f"<details><summary>{html.escape(summary)}</summary>"
        f"<pre>{html.escape(text)}</pre></details>"
    )


def _number(value: Any) -> str:
    """Format a value for a table cell without losing meaning."""
    if isinstance(value, bool) or value is None:
        return html.escape(str(value))
    if isinstance(value, float):
        return f"{value:.{FLOAT_DIGITS}f}".rstrip("0").rstrip(".") if value else "0"
    if isinstance(value, int):
        return f"{value:,}".replace(",", " ")
    return html.escape(str(value))
