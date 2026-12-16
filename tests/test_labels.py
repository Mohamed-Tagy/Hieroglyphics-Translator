"""Tests for the Gardiner label clean-up rules."""

import pytest

from hieroglyph.data.labels import UNKNOWN, clean_label, label_sort_key


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("G17", "G17"),
        (" G17 ", "G17"),  # spaces are trimmed
        ("G017", "G17"),  # leading zeros are removed
        ("m40", "M40"),  # category in upper case
        ("AA15", "Aa15"),  # Aa is written as Gardiner writes it
        ("aa1", "Aa1"),
        ("N35a", "N35A"),  # variant letter in upper case
        ("M12B", "M12B"),
    ],
)
def test_valid_codes_are_normalised(raw, expected):
    assert clean_label(raw) == (expected, "")


@pytest.mark.parametrize(
    "raw",
    [None, "", "UNKNOWN", "//", ",", "?", "NU16", "Ff4", "NL5A", "J1", "A0", "G", "17"],
)
def test_everything_else_is_unknown(raw):
    assert clean_label(raw)[0] == UNKNOWN


@pytest.mark.parametrize(
    "raw, label, note",
    [
        ("S29*damaged*", "S29", "damaged"),  # the annotator was sure of the sign
        ("W3*var*", "W3", "var"),
        ("U1*hierat*", "U1", "hierat"),
        ("N35*?*", UNKNOWN, "uncertain"),  # the annotator was not sure
        ("*?*", UNKNOWN, "uncertain"),
        ("*unk*", UNKNOWN, "uncertain"),
        ("?*hierat?", UNKNOWN, "uncertain+hierat"),
    ],
)
def test_remarks_in_asterisks(raw, label, note):
    assert clean_label(raw) == (label, note)


def test_sort_key_follows_gardiner_order():
    codes = ["Aa1", "Z1", "G17", "A10", "A2", "N35A", "N35"]
    assert sorted(codes, key=label_sort_key) == ["A2", "A10", "G17", "N35", "N35A", "Z1", "Aa1"]
