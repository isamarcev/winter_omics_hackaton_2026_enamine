"""Team branding for the generated reports.

The mark is drawn from the palette rather than stored as a blob: one arc per
Cell Painting channel, arranged around a nucleus so the ring reads as a C.
Change :data:`TEAM` or :data:`CHANNELS` and both the logo and the report colours
follow. Nothing else in the package knows about branding.
"""

from __future__ import annotations

import base64
import math

TEAM = "Creators"
EVENT = "Winter Omics Hackathon · Київ · 19–20 грудня 2026"

#: Fluorescence channels of the Cell Painting assay, and the report palette.
CHANNELS: dict[str, str] = {
    "DNA": "#3B7DE0",
    "ER": "#2BA86A",
    "RNA": "#EFC132",
    "AGP": "#F08A33",
    "Mito": "#E05555",
}

ACCENT = CHANNELS["DNA"]

# Geometry of the mark, in the 48x48 viewBox.
_CENTER = 24.0
_RADIUS = 17.0
_NUCLEUS = 5.5
_ARC_START = 40.0
_ARC_END = 320.0
_ARC_GAP = 9.0


def _polar(angle: float) -> tuple[float, float]:
    """A point on the ring, with the y axis flipped for SVG coordinates."""
    radians = math.radians(angle)
    return _CENTER + _RADIUS * math.cos(radians), _CENTER - _RADIUS * math.sin(radians)


def _arcs() -> str:
    """One stroked arc per channel, evenly spaced around the opening."""
    count = len(CHANNELS)
    span = (_ARC_END - _ARC_START - _ARC_GAP * (count - 1)) / count
    segments = []
    for index, (name, colour) in enumerate(CHANNELS.items()):
        start = _ARC_START + index * (span + _ARC_GAP)
        x0, y0 = _polar(start)
        x1, y1 = _polar(start + span)
        segments.append(
            f'<path d="M{x0:.2f} {y0:.2f}A{_RADIUS} {_RADIUS} 0 0 0 {x1:.2f} {y1:.2f}"'
            f' stroke="{colour}"><title>{name}</title></path>'
        )
    return "".join(segments)


def logo(size: int = 40) -> str:
    """The team mark as inline SVG, so a report needs no external files."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48"'
        f' width="{size}" height="{size}" fill="none" stroke-width="5"'
        f' stroke-linecap="round" role="img" aria-label="{TEAM}">'
        f"{_arcs()}"
        f'<circle cx="{_CENTER}" cy="{_CENTER}" r="{_NUCLEUS}"'
        f' fill="currentColor" stroke="none"/>'
        "</svg>"
    )


def favicon() -> str:
    """The mark as a data URI, so a saved report keeps its icon in the tab."""
    encoded = base64.b64encode(logo(48).encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def masthead() -> str:
    """The header shared by every generated page."""
    return (
        "<header class='masthead'>"
        f"<span class='mark'>{logo()}</span>"
        f"<div><p class='team'>{TEAM}</p><p class='event'>{EVENT}</p></div>"
        "</header>"
    )
