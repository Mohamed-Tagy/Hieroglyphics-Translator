"""Unit tests for Track E COCO-to-YOLO conversion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hieroglyph.detection.yolo_data import coco_box_to_yolo, convert_coco_split_to_yolo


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


def test_convert_coco_split_handles_empty_annotations_and_missing_image(
    tmp_path: Path,
) -> None:
    pages_dir = tmp_path / "pages"
    (pages_dir / "sub").mkdir(parents=True)
    (pages_dir / "sub" / "p1.jpg").write_bytes(b"fakejpg")
    (pages_dir / "sub" / "p2.jpg").write_bytes(b"fakejpg")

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

    # Missing image raises FileNotFoundError
    (pages_dir / "sub" / "p2.jpg").unlink()
    with pytest.raises(FileNotFoundError):
        convert_coco_split_to_yolo(
            coco_path,
            pages_dir,
            tmp_path / "yolo2" / "images" / "val",
            tmp_path / "yolo2" / "labels" / "val",
        )
