"""Clean-up of Gardiner codes, so the three datasets use one spelling.

A Gardiner code is a category (one letter ``A`` to ``Z`` without ``J``, or
``Aa``), a number, and sometimes a variant letter: ``G17``, ``N35A``, ``Aa1``.

The rules are the ones in GUIDELINES.md, section 5:

* spaces are trimmed;
* the category is written as Gardiner writes it (``aa15`` and ``AA15`` -> ``Aa15``);
* leading zeros are removed (``G017`` -> ``G17``);
* the variant letter is upper case (``N35a`` -> ``N35A``);
* anything else becomes ``UNKNOWN``. Nothing is dropped silently.

The MEH dataset adds a remark between asterisks, for example ``S29*damaged*``.
The remark is returned as a note. A sign marked uncertain (``?``) becomes
``UNKNOWN``, because the annotator was not sure which sign it is. A sign marked
damaged, variant or hieratic keeps its code, because the annotator was sure.
"""

from __future__ import annotations

import re

UNKNOWN = "UNKNOWN"

# Gardiner's categories in his order. There is no J; Aa comes last.
CATEGORIES = list("ABCDEFGHIKLMNOPQRSTUVWXYZ") + ["Aa"]

_CODE = re.compile(r"^([A-Za-z]+)(\d+)([A-Za-z]?)$")


def clean_label(raw: str | None) -> tuple[str, str]:
    """Turn a raw label into ``(label, note)``.

    ``label`` is a cleaned Gardiner code or ``UNKNOWN``. ``note`` is an empty
    string, or remarks joined by ``+`` such as ``damaged`` or ``uncertain``.
    """
    if raw is None:
        return UNKNOWN, ""
    text = raw.strip()

    # "S29*damaged*" -> base "S29", remark "damaged".
    base, _, remark = text.partition("*")
    remark = remark.replace("*", "").strip().lower()

    notes = []
    if "?" in text or remark == "unk":
        notes.append("uncertain")
    remark = remark.replace("?", "")
    if remark and remark != "unk":
        notes.append(remark)
    note = "+".join(notes)

    match = _CODE.match(base.strip())
    if match is None:
        return UNKNOWN, note
    category, number, variant = match.groups()
    category = "Aa" if category.lower() == "aa" else category.upper()
    if category not in CATEGORIES or int(number) == 0:
        return UNKNOWN, note
    if "uncertain" in notes:
        return UNKNOWN, note
    return f"{category}{int(number)}{variant.upper()}", note


def label_sort_key(label: str) -> tuple[int, int, str]:
    """Sort key that puts codes in Gardiner's order: A1, A2, ..., Z11, Aa1, ..."""
    category, number, variant = _CODE.match(label).groups()
    return CATEGORIES.index(category), int(number), variant
