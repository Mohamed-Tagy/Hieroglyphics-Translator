"""Unit tests for Track E COCO-to-YOLO conversion and safe rebuild."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from hieroglyph.detection.yolo_data import (
    build_yolo_dataset,
    coco_box_to_yolo,
    convert_coco_split_to_yolo,
    get_sign_category_id,
)


def _make_rgb_image(path: Path, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), color=(255, 255, 255)).save(path)


def _make_exif_rotated_image(path: Path, raw_w: int, raw_h: int) -> None:
    """Create a JPEG with EXIF Orientation=6 (90 deg CW -> transposed size h x w)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (raw_w, raw_h), color=(255, 255, 255))
    exif = img.getexif()
    exif[0x0112] = 6  # Orientation: Rotate 90 CW
    img.save(path, format="JPEG", exif=exif)


def test_coco_box_to_yolo_valid() -> None:
    xc, yc, wn, hn = coco_box_to_yolo([10.0, 20.0, 40.0, 60.0], 100, 200)
    assert xc == pytest.approx(0.30)
    assert yc == pytest.approx(0.25)
    assert wn == pytest.approx(0.40)
    assert hn == pytest.approx(0.30)


def test_coco_box_to_yolo_rejects_invalid_box() -> None:
    with pytest.raises(ValueError):
        coco_box_to_yolo([10, 20, 0, 50], 100, 200)
    with pytest.raises(ValueError):
        coco_box_to_yolo([90, 20, 20, 50], 100, 200)


def test_exif_transposed_dimensions_checked(tmp_path: Path) -> None:
    pages_dir = tmp_path / "pages"
    img_path = pages_dir / "rot.jpg"
    # Raw stored size is 100x200; after EXIF Orientation=6 transpose it is 200x100.
    _make_exif_rotated_image(img_path, raw_w=100, raw_h=200)

    good_coco = {
        "images": [{"id": 1, "file_name": "rot.jpg", "width": 200, "height": 100}],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}
        ],
        "categories": [{"id": 1, "name": "sign"}],
    }
    good_json = tmp_path / "good.json"
    good_json.write_text(json.dumps(good_coco), encoding="utf-8")
    summary = convert_coco_split_to_yolo(
        good_json, pages_dir, tmp_path / "out_i", tmp_path / "out_l"
    )
    assert summary == {"images": 1, "annotations": 1, "empty_images": 0}

    bad_coco = {
        "images": [{"id": 1, "file_name": "rot.jpg", "width": 100, "height": 200}],
        "annotations": [],
        "categories": [{"id": 1, "name": "sign"}],
    }
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps(bad_coco), encoding="utf-8")
    with pytest.raises(ValueError, match="actual_after_exif=200x100"):
        convert_coco_split_to_yolo(
            bad_json, pages_dir, tmp_path / "out_i2", tmp_path / "out_l2"
        )


def test_validation_collects_all_errors_and_checks_categories(tmp_path: Path) -> None:
    pages_dir = tmp_path / "pages"
    _make_rgb_image(pages_dir / "p1.jpg", 100, 100)
    _make_rgb_image(pages_dir / "p2.jpg", 100, 100)

    # Missing 'sign' category + wrong dimension + wrong category_id + invalid box
    coco = {
        "images": [
            {"id": 1, "file_name": "p1.jpg", "width": 999, "height": 100},
            {"id": 2, "file_name": "p2.jpg", "width": 100, "height": 100},
        ],
        "annotations": [
            {"id": 42, "image_id": 2, "category_id": 99, "bbox": [10, 10, 0, 20]}
        ],
        "categories": [{"id": 1, "name": "not_sign"}],
    }
    coco_path = tmp_path / "bad.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        convert_coco_split_to_yolo(
            coco_path, pages_dir, tmp_path / "i", tmp_path / "l"
        )
    msg = str(exc_info.value)
    assert "missing required category named 'sign'" in msg
    assert "file_name=p1.jpg" in msg
    assert "ann_id=42" in msg
    assert "file_name=p2.jpg" in msg


def test_wrong_category_id_rejected(tmp_path: Path) -> None:
    pages_dir = tmp_path / "pages"
    _make_rgb_image(pages_dir / "p1.jpg", 100, 100)
    coco = {
        "images": [{"id": 1, "file_name": "p1.jpg", "width": 100, "height": 100}],
        "annotations": [
            {"id": 7, "image_id": 1, "category_id": 2, "bbox": [10, 10, 20, 20]}
        ],
        "categories": [{"id": 1, "name": "sign"}],
    }
    coco_path = tmp_path / "wrong_cat.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    with pytest.raises(ValueError, match="ann_id=7.*invalid category_id=2"):
        convert_coco_split_to_yolo(
            coco_path, pages_dir, tmp_path / "i", tmp_path / "l"
        )


def test_empty_annotations_and_missing_image(tmp_path: Path) -> None:
    pages_dir = tmp_path / "pages"
    _make_rgb_image(pages_dir / "sub" / "p1.jpg", 100, 100)
    _make_rgb_image(pages_dir / "sub" / "p2.jpg", 100, 100)

    coco = {
        "images": [
            {"id": 1, "file_name": "sub/p1.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "sub/p2.jpg", "width": 100, "height": 100},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}
        ],
        "categories": [{"id": 1, "name": "sign"}],
    }
    coco_path = tmp_path / "pages_val.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")

    summary = convert_coco_split_to_yolo(
        coco_path,
        pages_dir,
        tmp_path / "yolo" / "images" / "val",
        tmp_path / "yolo" / "labels" / "val",
    )
    assert summary == {"images": 2, "annotations": 1, "empty_images": 1}
    assert (tmp_path / "yolo" / "labels" / "val" / "sub" / "p1.txt").read_text(
        encoding="utf-8"
    ).strip() == "0 0.200000 0.200000 0.200000 0.200000"
    assert (tmp_path / "yolo" / "labels" / "val" / "sub" / "p2.txt").read_text(
        encoding="utf-8"
    ) == ""

    (pages_dir / "sub" / "p2.jpg").unlink()
    with pytest.raises(ValueError, match="missing page image"):
        convert_coco_split_to_yolo(
            coco_path,
            pages_dir,
            tmp_path / "yolo2" / "images" / "val",
            tmp_path / "yolo2" / "labels" / "val",
        )


def test_safe_rebuild_cleans_stale_preserves_unrelated_and_guards_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    splits_path = tmp_path / "splits"
    pages_path = tmp_path / "processed" / "pages"
    yolo_out = tmp_path / "interim" / "yolo"
    outside_file = tmp_path / "outside_keep.txt"
    outside_file.write_text("keep", encoding="utf-8")

    _make_rgb_image(pages_path / "p1.jpg", 100, 100)
    coco = {
        "images": [{"id": 1, "file_name": "p1.jpg", "width": 100, "height": 100}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}
        ],
        "categories": [{"id": 1, "name": "sign"}],
    }
    splits_path.mkdir(parents=True)
    (splits_path / "pages_train.json").write_text(json.dumps(coco), encoding="utf-8")
    (splits_path / "pages_val.json").write_text(json.dumps(coco), encoding="utf-8")

    monkeypatch.setattr("hieroglyph.detection.yolo_data.splits_dir", lambda: splits_path)
    monkeypatch.setattr(
        "hieroglyph.detection.yolo_data.processed_dir", lambda: tmp_path / "processed"
    )

    # Populate stale artifacts + an unrelated file inside yolo_out
    stale_img = yolo_out / "images" / "train" / "stale.jpg"
    stale_lbl = yolo_out / "labels" / "train" / "stale.txt"
    stale_cache = yolo_out / "labels" / "train.cache"
    unrelated = yolo_out / "notes.txt"
    for p in (stale_img, stale_lbl, stale_cache, unrelated):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("old", encoding="utf-8")

    yaml_path, summary = build_yolo_dataset(output_dir=yolo_out, splits=("train", "val"))
    assert yaml_path.is_file()
    assert summary["train"]["images"] == 1
    assert not stale_img.exists()
    assert not stale_lbl.exists()
    assert not stale_cache.exists()
    assert unrelated.read_text(encoding="utf-8") == "old"
    assert outside_file.read_text(encoding="utf-8") == "keep"

    # If validation fails on rebuild, existing generated content remains untouched
    bad_coco = {
        "images": [{"id": 1, "file_name": "missing.jpg", "width": 100, "height": 100}],
        "annotations": [],
        "categories": [{"id": 1, "name": "sign"}],
    }
    (splits_path / "pages_val.json").write_text(json.dumps(bad_coco), encoding="utf-8")
    with pytest.raises(ValueError):
        build_yolo_dataset(output_dir=yolo_out, splits=("train", "val"))
    assert (yolo_out / "images" / "train" / "p1.jpg").is_file()
    assert (yolo_out / "labels" / "train" / "p1.txt").is_file()


def test_safe_rebuild_refuses_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    splits_path = tmp_path / "splits"
    pages_path = tmp_path / "processed" / "pages"
    yolo_out = tmp_path / "interim" / "yolo"
    _make_rgb_image(pages_path / "p1.jpg", 100, 100)
    coco = {
        "images": [{"id": 1, "file_name": "p1.jpg", "width": 100, "height": 100}],
        "annotations": [],
        "categories": [{"id": 1, "name": "sign"}],
    }
    splits_path.mkdir(parents=True)
    (splits_path / "pages_val.json").write_text(json.dumps(coco), encoding="utf-8")

    monkeypatch.setattr("hieroglyph.detection.yolo_data.splits_dir", lambda: splits_path)
    monkeypatch.setattr(
        "hieroglyph.detection.yolo_data.processed_dir", lambda: tmp_path / "processed"
    )

    yolo_out.mkdir(parents=True)
    (yolo_out / "images").mkdir()
    real_target = tmp_path / "do_not_delete.txt"
    real_target.write_text("precious", encoding="utf-8")
    link_path = yolo_out / "images" / "link.txt"

    try:
        link_path.symlink_to(real_target)
    except OSError:
        # Windows without Developer Mode may disallow creating real symlinks;
        # simulate symlink detection for link_path directly.
        link_path.write_text("stub", encoding="utf-8")
        orig_is_symlink = Path.is_symlink
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self == link_path else orig_is_symlink(self),
        )

    with pytest.raises(ValueError, match="symlink"):
        build_yolo_dataset(output_dir=yolo_out, splits=("val",))
    assert real_target.read_text(encoding="utf-8") == "precious"


def test_get_sign_category_id_non_first_position() -> None:
    coco = {
        "categories": [
            {"id": 1, "name": "other"},
            {"id": 7, "name": "sign"},
        ]
    }
    assert get_sign_category_id(coco) == 7
