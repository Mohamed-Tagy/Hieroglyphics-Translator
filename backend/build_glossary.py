"""Build an ignored local glossary from the project's specified Unicode source."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from hieroglyph.data.labels import clean_label

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "backend/.runtime/glossary.csv"
FIELDS = {"kEH_Desc": "description", "kEH_Func": "function", "kEH_FVal": "sound"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    text = args.source.read_text(encoding="utf-8-sig")
    if "Unikemet-16.0.0.txt" not in text[:2000]:
        raise ValueError("Expected official Unikemet 16.0.0 source header")
    labels = json.loads((ROOT / "data/splits/labels.json").read_text())
    glyphs = defaultdict(dict)
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        codepoint, prop, value = line.split("\t", 2)
        glyphs[codepoint][prop] = value
    matches = defaultdict(set)
    for codepoint, props in glyphs.items():
        for code in props.get("kEH_JSesh", "").split():
            label, _ = clean_label(code)
            if label in labels:
                matches[label].add(codepoint)

    DEST.parent.mkdir(exist_ok=True)
    described = 0
    with DEST.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["label", "codepoint", "description", "function", "sound", "source"]
        )
        writer.writeheader()
        for label in labels:
            codepoint = next(iter(matches[label])) if len(matches[label]) == 1 else ""
            props = glyphs.get(codepoint, {})
            values = {column: props.get(prop, "") for prop, column in FIELDS.items()}
            described += bool(values["description"])
            writer.writerow(
                dict(
                    label=label,
                    codepoint=codepoint,
                    source="Unikemet 16.0.0" if codepoint else "",
                    **values,
                )
            )
    print(
        f"{len(labels)} canonical rows; {described} descriptions; "
        f"{sum(len(v) > 1 for v in matches.values())} ambiguous codes left empty"
    )


if __name__ == "__main__":
    main()
