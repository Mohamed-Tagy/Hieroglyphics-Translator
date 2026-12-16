"""Build the unified dataset from the three raw downloads.

Steps:

1. read Pyramid of Unas, MMM and MEH into one common shape (``sources.py``);
2. clean every label (``labels.py``);
3. give every sign a split for protocols P1/P2 and for P3 (``splits.py``);
4. write the crop images and page images to ``data/processed/``;
5. write the files everyone reads to ``data/splits/``:
   ``crops.csv``, ``pages.csv``, ``pages_<split>.json``, ``labels.json``,
   ``unmapped_labels.txt`` and ``summary.json``.

The result depends only on the raw files and the config, so two people who
run it get the same files.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

from hieroglyph.data.labels import UNKNOWN, clean_label, label_sort_key
from hieroglyph.data.sources import read_meh, read_mmm, read_unas
from hieroglyph.data.splits import SPLITS, split_by_group, split_by_order
from hieroglyph.utils import paths

CROP_COLUMNS = [
    "crop_id",
    "path",
    "label",
    "source",
    "style",
    "group",
    "split",
    "split_p3",
    "page_id",
    "raw_label",
    "note",
]
PAGE_COLUMNS = [
    "page_id",
    "image_id",
    "path",
    "source",
    "group",
    "split",
    "width",
    "height",
    "boxes",
]


def build(config: dict) -> dict:
    """Build everything described in the module docstring. Returns the summary."""
    raw = paths.raw_dir()
    fractions = tuple(config["fractions"])

    # 1. Read.
    unas_crops, unas_pages = read_unas(raw)
    mmm_crops, _ = read_mmm(raw, config["mmm_drop_styles"])
    meh_crops, meh_pages, non_egypt = read_meh(raw)
    crops = unas_crops + mmm_crops + meh_crops
    pages = unas_pages + meh_pages

    # 2. Clean labels.
    for crop in crops:
        crop["label"], crop["note"] = clean_label(crop["raw_label"])

    # 3. Splits.
    assign_splits(crops, fractions, config["seed"], config["min_documents_for_group_split"])
    assign_p3(crops, config["p3_train_styles"], config["p3_test_styles"])
    split_of_page = {crop["page_id"]: crop["split"] for crop in crops if crop["page_id"]}
    group_of_page = {crop["page_id"]: crop["group"] for crop in crops if crop["page_id"]}

    # 4. Images.
    write_images(crops, pages)

    # 5. Split files.
    out = paths.splits_dir()
    out.mkdir(parents=True, exist_ok=True)
    classes = sorted({c["label"] for c in crops if c["label"] != UNKNOWN}, key=label_sort_key)
    class_number = {label: number for number, label in enumerate(classes)}
    (out / "labels.json").write_text(json.dumps(class_number, indent=1) + "\n", encoding="utf-8")

    write_csv(out / "crops.csv", CROP_COLUMNS, crops)

    boxes_on_page = Counter(crop["page_id"] for crop in crops if crop["page_id"])
    for image_id, page in enumerate(pages, start=1):
        page["image_id"] = image_id
        page["split"] = split_of_page[page["page_id"]]
        page["group"] = group_of_page[page["page_id"]]
        page["boxes"] = boxes_on_page[page["page_id"]]
    write_csv(out / "pages.csv", PAGE_COLUMNS, pages)
    for split in SPLITS:
        write_coco(out / f"pages_{split}.json", split, pages, crops)

    write_unmapped(out / "unmapped_labels.txt", crops)
    summary = summarise(crops, pages, classes, non_egypt, config)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


# ------------------------------------------------------------------------ splits


def assign_splits(crops: list[dict], fractions, seed: int, min_documents: int) -> None:
    """Fill ``split`` and ``group`` for every crop (protocols P1 and P2).

    Crops are handled one style at a time, so every style appears in train,
    validation and test. A style with at least ``min_documents`` documents is
    split by whole document. A style with fewer is cut by reading order.
    """
    by_style = defaultdict(list)
    for crop in crops:
        by_style[(crop["source"], crop["style"])].append(crop)

    for style_crops in by_style.values():
        sizes = Counter(crop["document"] for crop in style_crops)
        if len(sizes) >= min_documents:
            split_of = split_by_group(dict(sizes), fractions, seed)
            for crop in style_crops:
                crop["group"] = crop["document"]
                crop["split"] = split_of[crop["document"]]
        else:
            by_document = defaultdict(list)
            for crop in style_crops:
                by_document[crop["document"]].append(crop)
            for document, document_crops in by_document.items():
                document_crops.sort(key=lambda crop: crop["order"])
                names = split_by_order(len(document_crops), fractions)
                for crop, split in zip(document_crops, names):
                    crop["split"] = split
                    crop["group"] = f"{document}_part{SPLITS.index(split) + 1}"


def assign_p3(crops: list[dict], train_styles: list[str], test_styles: list[str]) -> None:
    """Fill ``split_p3`` (style shift).

    Validation: the P1 validation rows of the MMM training styles. Train: all
    other rows of those styles (their P1 test rows are free to train on here,
    because P3 is tested on different styles). Test: every labelled row of the
    held-out MMM styles. Everything else, including Unas and MEH, is ``unused``.
    """
    for crop in crops:
        crop["split_p3"] = "unused"
        if crop["source"] != "mmm":
            continue
        if crop["style"] in train_styles:
            crop["split_p3"] = "val" if crop["split"] == "val" else "train"
        elif crop["style"] in test_styles and crop["label"] != UNKNOWN:
            crop["split_p3"] = "test"


# ------------------------------------------------------------------------ images


def write_images(crops: list[dict], pages: list[dict]) -> None:
    """Write page and crop images under ``data/processed/`` and record their paths."""
    crop_root = paths.processed_dir() / "crops"
    page_root = paths.processed_dir() / "pages"
    for folder in (crop_root, page_root):
        if folder.exists():
            shutil.rmtree(folder)

    # Pages. Unas pictures are copied. MEH pages are saved as plain RGB, with
    # any transparent area painted white, so crops and detector see the same pixels.
    opened = {}
    for page in pages:
        source_file = page["file"]
        if page["source"] == "unas":
            relative = Path("unas") / f"{page['page_id']}.jpg"
            (page_root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_file, page_root / relative)
            with Image.open(source_file) as image:
                page["width"], page["height"] = image.size
        else:
            relative = Path("meh") / f"{page['page_id']}.png"
            (page_root / relative).parent.mkdir(parents=True, exist_ok=True)
            image = to_rgb(Image.open(source_file))
            image.save(page_root / relative)
            page["width"], page["height"] = image.size
            opened[page["page_id"]] = image
        page["path"] = relative.as_posix()

    # Crops. Unas and MMM crops already exist as files and are copied unchanged.
    # MEH crops are cut from the page with the annotated box.
    for crop in crops:
        if crop["source"] == "unas":
            relative = Path("unas") / f"{crop['crop_id']}.png"
        elif crop["source"] == "mmm":
            relative = Path("mmm") / crop["style"] / f"{crop['crop_id']}.png"
        else:
            relative = Path("meh") / crop["page_id"] / f"{crop['crop_id']}.png"
        target = crop_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if crop["file"] is not None:
            shutil.copyfile(crop["file"], target)
        else:
            opened[crop["page_id"]].crop(crop["box"]).save(target)
        crop["path"] = relative.as_posix()


def to_rgb(image: Image.Image) -> Image.Image:
    """Return the image as RGB; transparent pixels become white."""
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        return Image.alpha_composite(white, image).convert("RGB")
    return image.convert("RGB")


# ------------------------------------------------------------------ output files


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    """Write ``rows`` as CSV with exactly ``columns``."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def write_coco(path: Path, split: str, pages: list[dict], crops: list[dict]) -> None:
    """Write the boxes of one split in COCO format, with one class named "sign".

    Two extra fields are added to each box: ``crop_id`` and ``label`` (the
    Gardiner code), which the whole-pipeline score needs.
    """
    images = [
        {
            "id": page["image_id"],
            "file_name": page["path"],
            "width": page["width"],
            "height": page["height"],
        }
        for page in pages
        if page["split"] == split
    ]
    image_id = {page["page_id"]: page["image_id"] for page in pages if page["split"] == split}
    annotations = []
    for crop in crops:
        if crop["page_id"] not in image_id:
            continue
        left, top, right, bottom = crop["box"]
        width, height = right - left, bottom - top
        annotations.append(
            {
                "id": len(annotations) + 1,
                "image_id": image_id[crop["page_id"]],
                "category_id": 1,
                "bbox": [left, top, width, height],
                "area": width * height,
                "iscrowd": 0,
                "crop_id": crop["crop_id"],
                "label": crop["label"],
            }
        )
    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "sign"}],
    }
    path.write_text(json.dumps(coco) + "\n", encoding="utf-8")


def write_unmapped(path: Path, crops: list[dict]) -> None:
    """List every raw label that became UNKNOWN, with its count per source."""
    counts = Counter(
        (crop["source"], str(crop["raw_label"])) for crop in crops if crop["label"] == UNKNOWN
    )
    lines = ["source\traw_label\tcount"]
    for (source, raw_label), count in sorted(
        counts.items(), key=lambda item: (item[0][0], -item[1])
    ):
        lines.append(f"{source}\t{raw_label}\t{count}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------- summary


def examples_bin(count: int) -> str:
    """Name the P2 group for a class with ``count`` training examples."""
    if count == 0:
        return "0"
    if count == 1:
        return "1"
    if count <= 5:
        return "2-5"
    if count <= 20:
        return "6-20"
    return ">20"


def summarise(crops, pages, classes, non_egypt: int, config: dict) -> dict:
    """Count what was built. Saved as ``summary.json`` and used in the report."""
    labelled = [crop for crop in crops if crop["label"] != UNKNOWN]
    train_count = Counter(crop["label"] for crop in labelled if crop["split"] == "train")
    test = [crop for crop in labelled if crop["split"] == "test"]

    def by(key: str, rows: list[dict]) -> dict:
        table = defaultdict(lambda: {split: 0 for split in SPLITS})
        for row in rows:
            table[row[key]][row["split"]] += 1
        return dict(sorted(table.items()))

    p3_train = Counter(crop["label"] for crop in crops if crop["split_p3"] == "train")
    p3_test = [crop for crop in crops if crop["split_p3"] == "test"]
    return {
        "data_tag": config["data_tag"],
        "crops_total": len(crops),
        "crops_labelled": len(labelled),
        "crops_unknown": len(crops) - len(labelled),
        "meh_non_egypt_boxes_skipped": non_egypt,
        "classes_total": len(classes),
        "classes_in_train": len(train_count),
        "crops_by_source": by("source", crops),
        "crops_by_style": by("style", crops),
        "notes": dict(Counter(crop["note"] for crop in crops if crop["note"])),
        "classes_by_training_examples": dict(
            Counter(examples_bin(train_count[label]) for label in classes)
        ),
        "test_crops_by_training_examples": dict(
            Counter(examples_bin(train_count[crop["label"]]) for crop in test)
        ),
        "pages_by_source": by("source", pages),
        "boxes_by_split": {
            split: sum(page["boxes"] for page in pages if page["split"] == split)
            for split in SPLITS
        },
        "p3": {
            "train_styles": config["p3_train_styles"],
            "test_styles": config["p3_test_styles"],
            "train": sum(1 for crop in crops if crop["split_p3"] == "train"),
            "val": sum(1 for crop in crops if crop["split_p3"] == "val"),
            "test": len(p3_test),
            "train_classes": len(p3_train),
            "test_crops_with_class_in_train": sum(1 for c in p3_test if p3_train[c["label"]] > 0),
        },
    }


def main(config_path: str) -> None:
    """Command-line entry point: build from a YAML config and print the summary."""
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    summary = build(config)
    print(json.dumps(summary, indent=1))
