"""Reading an IN Carta feature name.

A name is three things at once: an object, a measurement and a channel
(``Nuclei Count wv1``). Interpretation happens per channel and per measurement
family, so every module that groups features asks this one.

The parser is deliberately tolerant: separators may be spaces or underscores,
and an unrecognised name is returned with empty parts rather than raising. A
feature nobody can read is a reporting problem, not a reason to stop a run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Fluorescent channel to the structure it stains, in Cell Painting wording.
CHANNEL_STAINS: dict[str, str] = {
    "wv1": "DNA",
    "wv2": "ER",
    "wv3": "RNA",
    "wv4": "AGP",
    "wv5": "Mito",
}

#: Segmented objects IN Carta reports for this screen.
OBJECTS: frozenset[str] = frozenset({"Nuclei", "Cells", "Organelles"})

UNKNOWN = "unknown"
COUNT = "count"
INTENSITY = "intensity"
TEXTURE = "texture"
MORPHOMETRY = "morphometry"

_CHANNEL_PATTERN = re.compile(r"^wv\d+$", re.IGNORECASE)
_SEPARATORS = re.compile(r"[_\s]+")

#: Keywords that place a measurement in a family. Checked in this order, so a
#: name matching two families lands in the more specific one.
_FAMILY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (COUNT, ("count", "number")),
    (
        TEXTURE,
        (
            "entropy",
            "energy",
            "glnu",
            "run length",
            "emphasis",
            "contrast",
            "homogeneity",
            "haralick",
            "texture",
            "correlation",
            "sre",
            "lre",
            "variance",
        ),
    ),
    (INTENSITY, ("intensity", "brightness", "integrated", "sum", "std")),
    (
        MORPHOMETRY,
        (
            "area",
            "perimeter",
            "elongation",
            "compactness",
            "form factor",
            "roundness",
            "diameter",
            "axis",
            "radius",
            "width",
            "length",
            "eccentricity",
            "solidity",
            "extent",
            "shape",
        ),
    ),
)


@dataclass(frozen=True)
class FeatureName:
    """One feature name, split into the parts biology is read from.

    Attributes:
        raw: the column name exactly as it appears in the input table.
        object: ``Nuclei``, ``Cells``, ``Organelles`` or ``unknown``.
        measurement: what was measured, lowercased (``mean intensity``).
        channel: ``wv1`` … ``wv5``, or ``unknown`` when the name carries none.
        family: ``count``, ``intensity``, ``texture``, ``morphometry`` or ``unknown``.
    """

    raw: str
    object: str
    measurement: str
    channel: str
    family: str

    @property
    def stain(self) -> str:
        """The structure the channel stains (``DNA``, ``Mito``, …)."""
        return CHANNEL_STAINS.get(self.channel, UNKNOWN)

    @property
    def group(self) -> str:
        """Channel and family together — the usual unit of interpretation."""
        return f"{self.stain}/{self.family}"


def parse_feature(name: str) -> FeatureName:
    """Split a feature name into object, measurement, channel and family.

    Args:
        name: a column name such as ``Cells Mean Intensity wv5``.

    Returns:
        The parsed name; unreadable parts come back as ``unknown``.
    """
    tokens = [token for token in _SEPARATORS.split(name.strip()) if token]
    obj = tokens[0] if tokens and tokens[0] in OBJECTS else UNKNOWN
    channel = tokens[-1].lower() if tokens and _CHANNEL_PATTERN.match(tokens[-1]) else UNKNOWN
    middle = tokens[1 if obj != UNKNOWN else 0 : len(tokens) - (1 if channel != UNKNOWN else 0)]
    measurement = " ".join(middle).lower()
    return FeatureName(name, obj, measurement or UNKNOWN, channel, _family(measurement))


def _family(measurement: str) -> str:
    """Classify a measurement by keyword."""
    for family, keywords in _FAMILY_KEYWORDS:
        if any(keyword in measurement for keyword in keywords):
            return family
    return UNKNOWN


def parse_features(names: list[str]) -> list[FeatureName]:
    """Parse a whole feature list, preserving order."""
    return [parse_feature(name) for name in names]


def group_by(names: list[str], key: str = "stain") -> dict[str, list[str]]:
    """Group feature names by one parsed attribute.

    Args:
        names: feature columns.
        key: attribute of :class:`FeatureName` to group on — ``stain``,
            ``channel``, ``object``, ``family`` or ``group``.

    Returns:
        Group name to the features it contains, in input order.

    Raises:
        AttributeError: the attribute does not exist on :class:`FeatureName`.
    """
    groups: dict[str, list[str]] = {}
    for parsed in parse_features(names):
        groups.setdefault(str(getattr(parsed, key)), []).append(parsed.raw)
    return groups


def count_feature(names: list[str], channel: str = "wv1") -> str | None:
    """Find the nuclei-count column the organizers count cells by.

    Args:
        names: feature columns.
        channel: the DNA channel in this dataset.

    Returns:
        The matching column name, or ``None`` when the table has no count.
    """
    for parsed in parse_features(names):
        if parsed.family == COUNT and parsed.channel == channel and parsed.object == "Nuclei":
            return parsed.raw
    return next((p.raw for p in parse_features(names) if p.family == COUNT), None)
