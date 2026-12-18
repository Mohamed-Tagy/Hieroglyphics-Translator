"""Convert COCO page annotations into a one-class YOLO dataset."""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageOps

from hieroglyph.utils.paths import data_dir, processed_dir, splits_dir


def _assert_safe_path(target: Path, root: Path) -> Path:
    """Ensure target and its parents up to root are not symlinks and stay inside root."""
    root_resolved = root.resolve()
    if root.is_symlink():
        raise ValueError(f"Refusing symlink output root: {root}")

    # Check target and every intermediate component down to root.
    rel = target.relative_to(root) if target != root else Path(".")
    curr = root
    for part in rel.parts:
        curr = curr / part
        if curr.is_symlink():
            raise ValueError(f"Refusing symlink path: {curr}")

    resolved = target.resolve()
    if resolved != root_resolved and not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path {target} resolves outside {root}: {resolved}")
    return resolved


def _safe_remove_tree_contents(dir_path: Path, root: Path) -> None:
    """Safely remove a directory inside root without following symlinks."""
    if not dir_path.exists() and not dir_path.is_symlink():
        return
    _assert_safe_path(dir_path, root)
    if not dir_path.is_dir():
        raise ValueError(f"Expected directory at {dir_path}")

    for entry in list(dir_path.iterdir()):
        _assert_safe_path(entry, root)
        if entry.is_dir():
            _safe_remove_tree_contents(entry, root)
            entry.rmdir()
        else:
            entry.unlink()


def _clean_generated_yolo_content(yolo_root: Path) -> None:
    """Remove only known generated YOLO artifacts inside yolo_root safely."""
    if not yolo_root.exists():
        return
    if yolo_root.is_symlink():
        raise ValueError(f"Refusing symlink output root: {yolo_root}")

    # Remove any Ultralytics *.cache files in yolo_root or labels/.
    for cache_file in list(yolo_root.glob("*.cache")):
        _assert_safe_path(cache_file, yolo_root)
        if cache_file.is_file():
            cache_file.unlink()

    labels_dir = yolo_root / "labels"
    if labels_dir.exists() or labels_dir.is_symlink():
        _assert_safe_path(labels_dir, yolo_root)
        if labels_dir.is_dir():
            for cache_file in list(labels_dir.rglob("*.cache")):
                _assert_safe_path(cache_file, yolo_root)
                if cache_file.is_file():
                    cache_file.unlink()

    for sub_name in ("images", "labels"):
        sub_dir = yolo_root / sub_name
        if sub_dir.exists() or sub_dir.is_symlink():
            _safe_remove_tree_contents(sub_dir, yolo_root)
            sub_dir.rmdir()

    dataset_yaml = yolo_root / "dataset.yaml"
    if dataset_yaml.exists() or dataset_yaml.is_symlink():
        _assert_safe_path(dataset_yaml, yolo_root)
        dataset_yaml.unlink()


def get_sign_category_id(coco: dict[str, Any], source_name: str = "COCO") -> int:
    """Return the unique category_id for category name 'sign'."""
    categories = coco.get("categories", [])
    sign_cats = [c for c in categories if c.get("name") == "sign"]
    if len(sign_cats) == 0:
        raise ValueError(f"{source_name}: missing required category named 'sign'")
    if len(sign_cats) > 1:
        ids = [c.get("id") for c in sign_cats]
        raise ValueError(
            f"{source_name}: ambiguous 'sign' category (found multiple IDs: {ids})"
        )
    return int(sign_cats[0]["id"])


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
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise ValueError(f"Box contains non-finite values: {bbox}")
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


def _validate_coco_split(
    coco_json_path: Path,
    pages_root: Path,
) -> tuple[dict[str, Any], list[str]]:
    """Validate one COCO split completely without modifying any output files."""
    errors: list[str] = []
    if not coco_json_path.is_file():
        return {}, [f"Missing COCO split file: {coco_json_path}"]

    with coco_json_path.open("r", encoding="utf-8") as f:
        coco: dict[str, Any] = json.load(f)

    try:
        sign_cat_id = get_sign_category_id(coco, source_name=coco_json_path.name)
    except ValueError as exc:
        errors.append(str(exc))
        sign_cat_id = None

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])

    images_by_id: dict[int, dict[str, Any]] = {}
    for img in images:
        img_id = img.get("id")
        file_name = img.get("file_name", "<unknown>")
        images_by_id[img_id] = img

        src_img = pages_root / Path(file_name)
        if not src_img.is_file():
            errors.append(
                f"image_id={img_id} file_name={file_name}: missing page image at {src_img}"
            )
            continue

        try:
            with Image.open(src_img) as im:
                transposed = ImageOps.exif_transpose(im)
                actual_w, actual_h = transposed.size
        except Exception as exc:
            errors.append(
                f"image_id={img_id} file_name={file_name}: failed to open image ({exc})"
            )
            continue

        expected_w = int(img.get("width", -1))
        expected_h = int(img.get("height", -1))
        if actual_w != expected_w or actual_h != expected_h:
            errors.append(
                f"image_id={img_id} file_name={file_name}: dimension mismatch "
                f"(COCO={expected_w}x{expected_h}, actual_after_exif={actual_w}x{actual_h})"
            )

    for ann in annotations:
        ann_id = ann.get("id", "<unknown>")
        img_id = ann.get("image_id")
        img = images_by_id.get(img_id)
        if img is None:
            errors.append(
                f"ann_id={ann_id} image_id={img_id} file_name=<unknown>: "
                f"annotation references unknown image_id"
            )
            continue

        file_name = img.get("file_name", "<unknown>")
        if sign_cat_id is not None and int(ann.get("category_id", -1)) != sign_cat_id:
            errors.append(
                f"ann_id={ann_id} image_id={img_id} file_name={file_name}: "
                f"invalid category_id={ann.get('category_id')} (expected {sign_cat_id} for 'sign')"
            )

        try:
            coco_box_to_yolo(
                ann.get("bbox", []),
                int(img.get("width", -1)),
                int(img.get("height", -1)),
            )
        except ValueError as exc:
            errors.append(
                f"ann_id={ann_id} image_id={img_id} file_name={file_name}: {exc}"
            )

    return coco, errors


def _write_validated_coco_split(
    coco: dict[str, Any],
    pages_root: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
) -> dict[str, int]:
    """Write a pre-validated COCO split into YOLO images/ and labels/ directories."""
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])

    anns_by_image: dict[int, list[dict[str, Any]]] = {
        img["id"]: [] for img in images
    }
    for ann in annotations:
        anns_by_image[ann["image_id"]].append(ann)

    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    empty_images = 0
    total_boxes = 0

    for img in images:
        rel_path = Path(img["file_name"])
        src_img = pages_root / rel_path
        dst_img = out_images_dir / rel_path
        _assert_safe_path(dst_img, out_images_dir)
        dst_img.parent.mkdir(parents=True, exist_ok=True)

        should_copy = True
        if dst_img.exists():
            src_stat = src_img.stat()
            dst_stat = dst_img.stat()
            if (
                src_stat.st_size == dst_stat.st_size
                and src_stat.st_mtime_ns == dst_stat.st_mtime_ns
            ):
                should_copy = False
        if should_copy:
            shutil.copy2(src_img, dst_img)

        dst_lbl = (out_labels_dir / rel_path).with_suffix(".txt")
        _assert_safe_path(dst_lbl, out_labels_dir)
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


def convert_coco_split_to_yolo(
    coco_json_path: Path,
    pages_root: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
) -> dict[str, int]:
    """Validate and convert one COCO split JSON into YOLO images/ and labels/."""
    coco, errors = _validate_coco_split(coco_json_path, pages_root)
    if errors:
        raise ValueError(
            f"COCO-to-YOLO validation failed with {len(errors)} error(s):\n"
            + "\n".join(f"- {e}" for e in errors)
        )
    return _write_validated_coco_split(coco, pages_root, out_images_dir, out_labels_dir)


def build_yolo_dataset(
    output_dir: Path | None = None,
    splits: tuple[str, ...] = ("train", "val"),
    *,
    allow_test: bool = False,
) -> tuple[Path, dict[str, dict[str, int]]]:
    """Validate all splits, safely clean stale artifacts, and rebuild YOLO dataset."""
    if "test" in splits and not allow_test:
        raise ValueError(
            "Refusing to convert 'test' split without explicit allow_test=True"
        )

    yolo_root = output_dir or (data_dir() / "interim" / "yolo")
    pages_root = processed_dir() / "pages"
    s_dir = splits_dir()

    # 1. Validate all requested splits BEFORE touching any existing output files.
    validated_splits: dict[str, dict[str, Any]] = {}
    all_errors: list[str] = []
    for split in splits:
        coco_path = s_dir / f"pages_{split}.json"
        coco, errors = _validate_coco_split(coco_path, pages_root)
        if errors:
            all_errors.extend(f"[{split}] {e}" for e in errors)
        else:
            validated_splits[split] = coco

    if all_errors:
        raise ValueError(
            f"COCO-to-YOLO validation failed with {len(all_errors)} error(s):\n"
            + "\n".join(f"- {e}" for e in all_errors)
        )

    # 2. Safely clean stale generated artifacts inside yolo_root.
    _clean_generated_yolo_content(yolo_root)
    yolo_root.mkdir(parents=True, exist_ok=True)

    # 3. Rebuild images, labels, and dataset.yaml.
    summary: dict[str, dict[str, int]] = {}
    yaml_cfg: dict[str, Any] = {
        "path": str(yolo_root.resolve()),
        "nc": 1,
        "names": {0: "sign"},
    }

    for split in splits:
        img_dir = yolo_root / "images" / split
        lbl_dir = yolo_root / "labels" / split
        summary[split] = _write_validated_coco_split(
            validated_splits[split], pages_root, img_dir, lbl_dir
        )
        yaml_cfg[split] = f"images/{split}"

    yaml_path = yolo_root / "dataset.yaml"
    _assert_safe_path(yaml_path, yolo_root)
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_cfg, f, sort_keys=False)

    return yaml_path, summary
