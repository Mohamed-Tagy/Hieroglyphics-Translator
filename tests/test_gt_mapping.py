"""Tests for the validation ground-truth mapping (Track E, validation-only)."""

from __future__ import annotations

import json

import pytest

from hieroglyph.data.labels import UNKNOWN
from hieroglyph.pipeline.gt_mapping import build_validation_mapping, gt_records_to_frame
from hieroglyph.utils import paths


def _write_inputs(tmp_path, annotations, crops_rows, labels, images):
    import csv

    pv = tmp_path / "pages_val.json"
    pv.write_text(json.dumps({"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "sign"}]}))
    cp = tmp_path / "crops.csv"
    cols = ["crop_id", "path", "label", "page_id", "split"]
    with cp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in crops_rows:
            w.writerow(r)
    lp = tmp_path / "labels.json"
    lp.write_text(json.dumps(labels))
    return pv, cp, lp


def _ann(aid, image_id, crop_id, label, bbox=(10, 10, 20, 30)):
    return {"id": aid, "image_id": image_id, "category_id": 1, "bbox": list(bbox), "area": bbox[2] * bbox[3], "iscrowd": 0, "crop_id": crop_id, "label": label}


@pytest.mark.skipif(
    not (paths.processed_dir() / "crops").is_dir(),
    reason="needs the built dataset in data/processed/crops (not in Git)",
)
def test_real_val_mapping_is_complete_and_reliable():
    """The real validation data maps 2457/2457 annotations with no anomalies."""
    records, report = build_validation_mapping()
    assert report.n_annotations == 2457
    assert report.n_matched == 2457
    assert report.n_unmatched == 0
    assert report.n_duplicate_crop_id == 0
    assert report.n_missing_image == 0
    assert report.n_missing_crop_file == 0
    assert report.reliable is True
    # 41 UNKNOWN labels in val (sentinel, handled, not a class)
    assert report.n_unknown_label == 41
    # labels.json has 260 classes; UNKNOWN is not a key
    assert all(r.label_known for r in records)


def test_normal_match(tmp_path):
    pv, cp, lp = _write_inputs(
        tmp_path,
        [_ann(1, 100, "c1", "M17")],
        [{"crop_id": "c1", "path": "c1.png", "label": "M17", "page_id": "p1", "split": "val"}],
        {"M17": 0, "G1": 1},
        [{"id": 100, "file_name": "p1.jpg", "width": 1000, "height": 1000}],
    )
    # create the crop file so it resolves
    (tmp_path / "crops").mkdir()
    (tmp_path / "crops" / "c1.png").write_bytes(b"")
    records, report = build_validation_mapping(pv, cp, lp, tmp_path / "crops")
    assert len(records) == 1
    r = records[0]
    assert r.crop_id == "c1" and r.label == "M17" and r.label_known is True
    assert r.bbox_xywh == (10, 10, 20, 30)
    assert report.n_matched == 1 and report.reliable is True


def test_unmatched_crop_id_reported_not_raised(tmp_path):
    pv, cp, lp = _write_inputs(
        tmp_path,
        [_ann(1, 100, "ghost", "M17")],
        [{"crop_id": "c1", "path": "c1.png", "label": "M17", "page_id": "p1", "split": "val"}],
        {"M17": 0},
        [{"id": 100, "file_name": "p1.jpg", "width": 100, "height": 100}],
    )
    records, report = build_validation_mapping(pv, cp, lp, tmp_path / "crops")
    assert records == []
    assert report.n_unmatched == 1
    assert report.reliable is False


def test_duplicate_crop_id_counted(tmp_path):
    pv, cp, lp = _write_inputs(
        tmp_path,
        [_ann(1, 100, "c1", "M17")],
        [
            {"crop_id": "c1", "path": "c1.png", "label": "M17", "page_id": "p1", "split": "val"},
            {"crop_id": "c1", "path": "c1b.png", "label": "M17", "page_id": "p1", "split": "val"},
        ],
        {"M17": 0},
        [{"id": 100, "file_name": "p1.jpg", "width": 100, "height": 100}],
    )
    records, report = build_validation_mapping(pv, cp, lp, tmp_path / "crops")
    # one record (first wins) but duplicate flagged
    assert len(records) == 1
    assert report.n_duplicate_crop_id == 1
    assert "duplicate_crop_id_in_crops_csv" in records[0].note


def test_invalid_label_reported(tmp_path):
    pv, cp, lp = _write_inputs(
        tmp_path,
        [_ann(1, 100, "c1", "NOTACODE")],
        [{"crop_id": "c1", "path": "c1.png", "label": "NOTACODE", "page_id": "p1", "split": "val"}],
        {"M17": 0},
        [{"id": 100, "file_name": "p1.jpg", "width": 100, "height": 100}],
    )
    records, report = build_validation_mapping(pv, cp, lp, tmp_path / "crops")
    assert len(records) == 1
    assert records[0].label_known is False
    assert report.n_invalid_label == 1


def test_unknown_label_is_valid_sentinel(tmp_path):
    pv, cp, lp = _write_inputs(
        tmp_path,
        [_ann(1, 100, "c1", UNKNOWN)],
        [{"crop_id": "c1", "path": "c1.png", "label": UNKNOWN, "page_id": "p1", "split": "val"}],
        {"M17": 0},  # UNKNOWN deliberately absent
        [{"id": 100, "file_name": "p1.jpg", "width": 100, "height": 100}],
    )
    records, report = build_validation_mapping(pv, cp, lp, tmp_path / "crops")
    assert len(records) == 1
    assert records[0].label == UNKNOWN
    assert records[0].label_known is True  # sentinel handled explicitly
    assert report.n_unknown_label == 1
    assert report.n_invalid_label == 0


def test_invalid_bbox_reported(tmp_path):
    pv, cp, lp = _write_inputs(
        tmp_path,
        [_ann(1, 100, "c1", "M17", bbox=(10, 10, 0, 30))],  # zero width
        [{"crop_id": "c1", "path": "c1.png", "label": "M17", "page_id": "p1", "split": "val"}],
        {"M17": 0},
        [{"id": 100, "file_name": "p1.jpg", "width": 100, "height": 100}],
    )
    records, report = build_validation_mapping(pv, cp, lp, tmp_path / "crops")
    assert records == []
    assert report.n_unmatched == 1  # invalid bbox treated as unusable


def test_missing_image_reported(tmp_path):
    pv, cp, lp = _write_inputs(
        tmp_path,
        [_ann(999, 12345, "c1", "M17")],  # image_id not in images
        [{"crop_id": "c1", "path": "c1.png", "label": "M17", "page_id": "p1", "split": "val"}],
        {"M17": 0},
        [{"id": 100, "file_name": "p1.jpg", "width": 100, "height": 100}],
    )
    records, report = build_validation_mapping(pv, cp, lp, tmp_path / "crops")
    assert len(records) == 1  # still mapped, but flagged
    assert report.n_missing_image == 1
    assert "image_id_not_in_pages_val" in records[0].note


def test_missing_crop_file_reported(tmp_path):
    pv, cp, lp = _write_inputs(
        tmp_path,
        [_ann(1, 100, "c1", "M17")],
        [{"crop_id": "c1", "path": "does/not/exist.png", "label": "M17", "page_id": "p1", "split": "val"}],
        {"M17": 0},
        [{"id": 100, "file_name": "p1.jpg", "width": 100, "height": 100}],
    )
    records, report = build_validation_mapping(pv, cp, lp, tmp_path / "crops")
    assert len(records) == 1
    assert report.n_missing_crop_file == 1
    assert "crop_file_missing" in records[0].note


def test_frame_rendering():
    records, _ = build_validation_mapping()
    df = gt_records_to_frame(records)
    assert len(df) == 2457
    for col in ["annotation_id", "image_id", "crop_id", "page_id", "label", "label_known", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]:
        assert col in df.columns