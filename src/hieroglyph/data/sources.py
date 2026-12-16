"""Read the three raw datasets into one common shape.

Each reader returns two lists of plain dictionaries.

A crop (one sign) has:
    crop_id     unique ID, for example ``unas_030000`` or ``mmm_STN1_0``
    raw_label   the label exactly as the dataset gives it
    source      ``unas``, ``mmm`` or ``meh``
    style       ``unas``, the MMM style code, or ``meh``
    document    the picture, source document or page set the sign came from
    order       position of the sign inside its document (reading order)
    page_id     the page the sign is on, or "" when the dataset has no pages
    box         (left, top, right, bottom) on that page, or None
    file        the crop image on disk, or None when it must be cut from the page

A page (a full picture) has:
    page_id, file, source, document
"""

from __future__ import annotations

import json
import re
from pathlib import Path

# ---------------------------------------------------------------- Pyramid of Unas


def read_unas(raw: Path) -> tuple[list[dict], list[dict]]:
    """Read the original Pyramid of Unas archive (Franken and van Gemert, 2013).

    Every picture has one location file. Each line is
    ``030000_S29.png,71,27,105,104,``: crop file name, then left, top, right,
    bottom in pixels. The file name holds the picture number (2 digits), the
    sign number (4 digits) and the Gardiner code.
    """
    base = raw / "unas" / "Dataset"
    crops, pages = [], []
    location_files = sorted((base / "Manual" / "Locations").glob("*.txt"), key=_stem_number)
    for location_file in location_files:
        number = int(location_file.stem)
        page_id = f"unas_{number:02d}"
        pages.append(
            {
                "page_id": page_id,
                "file": base / "Pictures" / f"egyptianTexts{number}.jpg",
                "source": "unas",
                "document": page_id,
            }
        )
        for line in location_file.read_text().splitlines():
            fields = [field for field in line.strip().split(",") if field]
            if not fields:
                continue
            name, left, top, right, bottom = fields
            digits, raw_label = Path(name).stem.split("_", 1)
            crops.append(
                {
                    "crop_id": f"unas_{digits}",
                    "raw_label": raw_label,
                    "source": "unas",
                    "style": "unas",
                    "document": page_id,
                    "order": int(digits[2:]),
                    "page_id": page_id,
                    "box": (int(left), int(top), int(right), int(bottom)),
                    "file": base / "Manual" / "Raw" / str(number) / name,
                }
            )
    return crops, pages


def _stem_number(path: Path) -> int:
    return int(path.stem)


# ---------------------------------------------------------------------------- MMM

_MMM_NAME = re.compile(r"^([A-Z]{3})(\d+)_(\d+)_(.+)\.png$")


def read_mmm(raw: Path, drop_styles: list[str]) -> tuple[list[dict], list[dict]]:
    """Read the MMM single-sign crops (Golyadkin et al., ACM Multimedia 2025).

    File names look like ``STN1_0_G5.png``: style and document number, sign
    number, Gardiner code. MMM has no full pages, so the page list is empty.
    Styles in ``drop_styles`` are skipped.
    """
    base = raw / "mmm" / "MMM"
    crops = []
    for style_folder in sorted(folder for folder in base.iterdir() if folder.is_dir()):
        style = style_folder.name
        if style in drop_styles:
            continue
        for file in style_folder.iterdir():
            match = _MMM_NAME.match(file.name)
            if match is None:
                raise ValueError(f"Unexpected MMM file name: {file.name}")
            _, document_number, index, raw_label = match.groups()
            crops.append(
                {
                    "crop_id": f"mmm_{style}{document_number}_{index}",
                    "raw_label": raw_label,
                    "source": "mmm",
                    "style": style,
                    "document": f"mmm_{style}{document_number}",
                    "order": int(index),
                    "page_id": "",
                    "box": None,
                    "file": file,
                }
            )
    crops.sort(key=lambda crop: (crop["document"], crop["order"]))
    return crops, []


# ---------------------------------------------------------------------------- MEH


def read_meh(raw: Path) -> tuple[list[dict], list[dict], int]:
    """Read the MEH pages (Golyadkin et al., ICCV 2025).

    ``annotations.json`` lists each page with its lines, and each line with its
    signs: ``text`` (Gardiner code) and the corners ``x1, y1, x2, y2``. Boxes
    labelled ``Non-egypt`` are not hieroglyphs and are skipped; their number is
    returned as the third value.

    Pages scanned from the same document (``70_1.png`` to ``70_6.png``) share
    one document name, so they always land in the same split.
    """
    base = raw / "meh" / "MEH"
    annotations = json.loads((base / "annotations.json").read_text(encoding="utf-8"))
    crops, pages, skipped = [], [], 0
    for page in sorted(annotations, key=lambda entry: entry["image_name"]):
        stem = Path(page["image_name"]).stem
        page_id = f"meh_{stem}"
        # "70_3" -> document "meh_70"; "image_3" stays a document of its own.
        part = re.match(r"^(\d+)_\d+$", stem)
        document = f"meh_{part.group(1)}" if part else page_id
        pages.append(
            {
                "page_id": page_id,
                "file": base / "images" / page["image_name"],
                "source": "meh",
                "document": document,
            }
        )
        index = 0
        for line in page["lines"]:
            for sign in line["hieroglyphs"]:
                if sign["label"] != "Hieroglyph":
                    skipped += 1
                    continue
                crops.append(
                    {
                        "crop_id": f"{page_id}_{index:04d}",
                        "raw_label": sign["text"],
                        "source": "meh",
                        "style": "meh",
                        "document": document,
                        "order": index,
                        "page_id": page_id,
                        "box": (sign["x1"], sign["y1"], sign["x2"], sign["y2"]),
                        "file": None,
                    }
                )
                index += 1
    return crops, pages, skipped
