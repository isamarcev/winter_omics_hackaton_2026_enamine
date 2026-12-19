"""Reading IN Carta feature names."""

from __future__ import annotations

from cellpainting.features import (
    COUNT,
    INTENSITY,
    MORPHOMETRY,
    TEXTURE,
    UNKNOWN,
    count_feature,
    group_by,
    parse_feature,
)


def test_object_measurement_channel():
    parsed = parse_feature("Cells Mean Intensity wv5")
    assert (parsed.object, parsed.measurement, parsed.channel) == (
        "Cells",
        "mean intensity",
        "wv5",
    )
    assert parsed.stain == "Mito"
    assert parsed.family == INTENSITY


def test_underscores_are_the_same_separator():
    underscored = parse_feature("Nuclei_Area_wv1")
    spaced = parse_feature("Nuclei Area wv1")
    assert (underscored.object, underscored.measurement, underscored.channel) == (
        spaced.object,
        spaced.measurement,
        spaced.channel,
    )


def test_families():
    assert parse_feature("Nuclei Count wv1").family == COUNT
    assert parse_feature("Cells Entropy wv4").family == TEXTURE
    assert parse_feature("Organelles Area wv4").family == MORPHOMETRY


def test_unreadable_name_does_not_raise():
    parsed = parse_feature("whatever")
    assert parsed.object == UNKNOWN
    assert parsed.channel == UNKNOWN
    assert parsed.stain == UNKNOWN


def test_grouping_by_stain_keeps_input_order():
    names = ["Nuclei Area wv1", "Cells Mean Intensity wv5", "Nuclei Entropy wv1"]
    assert group_by(names) == {
        "DNA": ["Nuclei Area wv1", "Nuclei Entropy wv1"],
        "Mito": ["Cells Mean Intensity wv5"],
    }


def test_count_feature_prefers_nuclei_on_the_dna_channel():
    names = ["Cells Count wv3", "Nuclei Count wv1", "Nuclei Area wv1"]
    assert count_feature(names) == "Nuclei Count wv1"


def test_count_feature_is_none_without_one():
    assert count_feature(["Nuclei Area wv1"]) is None
