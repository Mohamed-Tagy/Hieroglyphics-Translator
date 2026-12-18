"""Convert COCO page annotations into a one-class YOLO dataset."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import yaml

from hieroglyph.utils.paths import data_dir, processed_dir, splits_dir


def coco_box_to_yolo(
    bbox: list[float],
    img_width: int,
    img_height: int,
) -> tuple[float, float, float, float]:
    """Convert COCO [x, y, w, h] in pixels to normalized YOLO [xc, yc, w, h]."""
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions: {img_width}x{img_height}")
    if len(bbox) != 4:
        raise ValueError(f"Expected 4 box coordinates, got {len(bbox)}: {bbox}")

    x, y, w, h = (float(v) for v in bbox)
    if w <= 0 or h <= 0:
        raise ValueError(f"Box width and height must be positive, got {bbox}")
    if x < 0 or y < 0 or x + w > img_width + 1e-6 or y + h > img_height + 1e-6:
        raise ValueError(
            f"Box {bbox} lies outside image bounds {img_width}x{img_height}"
        )

    xc = min(max((x + w / 2.0) / img_width, 0.0), 1.0)
    yc = min(max((y + h / 2.0) / img_height, 0.0), 1.0)
    wn = min(max(w / img_width, 0.0), 1.0)
    hn = min(max(h / img_height, 0.0), 1.0)
    return xc, yc, wn, hn


def convert_coco_split_to_yolo(
    coco_json_path: Path,
    pages_root: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
) -> dict[str, int]:
    """Convert one COCO split JSON into YOLO images/ and labels/ directories."""
    with coco_json_path.open("r", encoding="utf-8") as f:
        coco: dict[str, Any] = json.load(f)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])

    anns_by_image: dict[int, list[dict[str, Any]]] = {
        img["id"]: [] for img in images
    }
    for ann in annotations:
        img_id = ann["image_id"]
        if img_id not in anns_by_image:
            raise ValueError(
                f"Annotation {ann.get('id')} references unknown image_id {img_id}"
            )
        anns_by_image[img_id].append(ann)

    empty_images = 0
    total_boxes = 0

    for img in images:
        rel_path = Path(img["file_name"])
        src_img = pages_root / rel_path
        if not src_img.is_file():
            raise FileNotFoundError(f"Missing page image: {src_img}")

        dst_img = out_images_dir / rel_path
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        if not dst_img.exists():
            shutil.copy2(src_img, dst_img)

        dst_lbl = (out_labels_dir / rel_path).with_suffix(".txt")
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)

        img_anns = anns_by_image[img["id"]]
        if not img_anns:
            empty_images += 1
            dst_lbl.write_text("", encoding="utf-8")
            continue

        lines: list[str] = []
        for ann in img_anns:
            xc, yc, wn, hn = coco_box_to_yolo(
                ann["bbox"], int(img["width"]), int(img["height"])
            )
            lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            total_boxes += 1

        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "images": len(images),
        "annotations": total_boxes,
        "empty_images": empty_images,
    }


def build_yolo_dataset(
    output_dir: Path | None = None,
    splits: tuple[str, ...] = ("train", "val"),
) -> tuple[Path, dict[str, dict[str, int]]]:
    """Build one-class YOLO dataset and dataset.yaml from shared COCO splits."""
    yolo_root = output_dir or (data_dir() / "interim" / "yolo")
    pages_root = processed_dir() / "pages"
    s_dir = splits_dir()

    summary: dict[str, dict[str, int]] = {}
    yaml_cfg: dict[str, Any] = {
        "path": str(yolo_root.resolve()),
        "nc": 1,
        "names": {0: "sign"},
    }

    for split in splits:
        coco_path = s_dir / f"pages_{split}.json"
        if not coco_path.is_file():
            raise FileNotFoundError(f"Missing COCO split file: {coco_path}")

        img_dir = yolo_root / "images" / split
        lbl_dir = yolo_root / "labels" / split
        summary[split] = convert_coco_split_to_yolo(
            coco_path, pages_root, img_dir, lbl_dir
        )
        yaml_cfg[split] = f"images/{split}"

    yolo_root.mkdir(parents=True, exist_ok=True)
    yaml_path = yolo_root / "dataset.yaml"
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_cfg, f, sort_keys=False)

    return yaml_path, summary
