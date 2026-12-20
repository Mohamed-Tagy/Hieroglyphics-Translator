"""Synthetic unit tests for Track E COCO evaluator (coco_eval.py)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from hieroglyph.detection.coco_eval import (
    _extract_ap,
    _run_cocoeval,
    _prepare_gt_coco,
    compute_macro_per_page_ap50,
    evaluate_coco_predictions,
    evaluate_operating_points,
    evaluate_without_largest_pages,
)


def _write_synthetic_setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create synthetic GT, train GT, and pages.csv in tmp_path."""
    train_gt = {
        "images": [{"id": 1, "file_name": "p1.jpg", "width": 1000, "height": 1000}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 7, "bbox": [10, 10, 10, 10]},   # area 100
            {"id": 2, "image_id": 1, "category_id": 7, "bbox": [30, 10, 20, 20]},   # area 400
            {"id": 3, "image_id": 1, "category_id": 7, "bbox": [60, 10, 30, 30]},   # area 900
        ],
        "categories": [{"id": 7, "name": "sign"}],
    }
    val_gt = {
        "images": [
            {"id": 10, "file_name": "m1.jpg", "width": 1000, "height": 1000},
            {"id": 11, "file_name": "u1.jpg", "width": 1000, "height": 1000},
        ],
        "annotations": [
            {"id": 101, "image_id": 10, "category_id": 7, "bbox": [10, 10, 10, 10]},
            {"id": 102, "image_id": 11, "category_id": 7, "bbox": [60, 10, 30, 30]},
        ],
        "categories": [{"id": 7, "name": "sign"}],
    }
    train_p = tmp_path / "pages_train.json"
    val_p = tmp_path / "pages_val.json"
    csv_p = tmp_path / "pages.csv"
    train_p.write_text(json.dumps(train_gt), encoding="utf-8")
    val_p.write_text(json.dumps(val_gt), encoding="utf-8")
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["page_id", "image_id", "path", "source", "group", "split", "width", "height", "boxes"])
        w.writerow(["m1", 10, "m1.jpg", "meh", "g1", "val", 1000, 1000, 1])
        w.writerow(["u1", 11, "u1.jpg", "unas", "g2", "val", 1000, 1000, 1])
    return val_p, train_p, csv_p


def test_perfect_predictions_give_ap_1_and_deterministic(tmp_path: Path) -> None:
    val_p, train_p, csv_p = _write_synthetic_setup(tmp_path)
    preds = [
        {"image_id": 10, "category_id": 7, "bbox": [10, 10, 10, 10], "score": 0.99},
        {"image_id": 11, "category_id": 7, "bbox": [60, 10, 30, 30], "score": 0.98},
    ]
    pred_p = tmp_path / "preds.json"
    pred_p.write_text(json.dumps(preds), encoding="utf-8")

    r1 = evaluate_coco_predictions(
        pred_p, split="val", gt_path=val_p, train_gt_path=train_p, pages_csv_path=csv_p,
        output_path=tmp_path / "m1.json",
    )
    r2 = evaluate_coco_predictions(
        pred_p, split="val", gt_path=val_p, train_gt_path=train_p, pages_csv_path=csv_p,
        output_path=tmp_path / "m2.json",
    )
    assert r1["coco_metrics"]["AP"] == pytest.approx(1.0)
    assert r1["coco_metrics"]["AP50"] == pytest.approx(1.0)
    assert r1["by_source"]["meh"]["AP50"] == pytest.approx(1.0)
    assert r1["by_source"]["unas"]["AP50"] == pytest.approx(1.0)
    assert r1["coco_metrics"] == r2["coco_metrics"]


def test_150_boxes_maxdets_matters(tmp_path: Path) -> None:
    gt = {
        "images": [{"id": 1, "file_name": "dense.jpg", "width": 2000, "height": 2000}],
        "annotations": [
            {"id": i + 1, "image_id": 1, "category_id": 1, "bbox": [i * 12, 10, 10, 10]}
            for i in range(150)
        ],
        "categories": [{"id": 1, "name": "sign"}],
    }
    preds = [
        {"image_id": 1, "category_id": 1, "bbox": [i * 12, 10, 10, 10], "score": 0.9}
        for i in range(150)
    ]
    coco_gt, _ = _prepare_gt_coco(gt)
    ev_default = _run_cocoeval(coco_gt, preds, [1], max_dets=[1, 10, 100])
    ev_3000 = _run_cocoeval(coco_gt, preds, [1], max_dets=[100, 1000, 3000])
    assert ev_default.stats[0] < 1.0  # AP@[.50:.95] capped at 100/150
    assert ev_default.stats[1] < 1.0  # AP50 capped at 100/150
    assert ev_3000.stats[0] < 1.0     # pycocotools stats[0] still uses maxDets=100!
    assert ev_3000.stats[1] == pytest.approx(1.0)
    from hieroglyph.detection.coco_eval import _extract_ap
    assert _extract_ap(ev_3000, area_idx=0, iou_idx=None, maxdet_idx=0) < 1.0
    assert _extract_ap(ev_3000, area_idx=0, iou_idx=None, maxdet_idx=2) == pytest.approx(1.0)

    # End-to-end evaluator must extract AP@[.50:.95]=1.0 at maxDets=3000
    # both overall and in per-source breakdown.
    gt_p = tmp_path / "dense_val.json"
    pred_p = tmp_path / "dense_preds.json"
    csv_p = tmp_path / "dense_pages.csv"
    gt_p.write_text(json.dumps(gt), encoding="utf-8")
    pred_p.write_text(json.dumps(preds), encoding="utf-8")
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["page_id", "image_id", "path", "source", "group", "split", "width", "height", "boxes"])
        w.writerow(["d1", 1, "dense.jpg", "meh", "g1", "val", 2000, 2000, 150])

    rep = evaluate_coco_predictions(
        pred_p,
        split="val",
        gt_path=gt_p,
        train_gt_path=gt_p,
        pages_csv_path=csv_p,
        output_path=tmp_path / "dense_metrics.json",
    )
    assert rep["AP_maxDets100"] < 1.0
    assert rep["coco_metrics"]["AP"] == pytest.approx(1.0)
    assert rep["coco_metrics"]["AP50"] == pytest.approx(1.0)
    assert rep["by_source"]["meh"]["AP_maxDets100"] < 1.0
    assert rep["by_source"]["meh"]["AP"] == pytest.approx(1.0)
    assert rep["by_source"]["meh"]["AP50"] == pytest.approx(1.0)
    assert rep["per_page_diagnostic"][0]["AP50"] == pytest.approx(1.0)


def test_shifted_boxes_ap50_vs_ap75(tmp_path: Path) -> None:
    val_p, train_p, csv_p = _write_synthetic_setup(tmp_path)
    # Shift [10,10,10,10] by 2px in x -> intersection 8*10=80, union 120 -> IoU=0.667 (>=0.5, <0.75)
    preds = [
        {"image_id": 10, "category_id": 7, "bbox": [12, 10, 10, 10], "score": 0.9},
        {"image_id": 11, "category_id": 7, "bbox": [66, 10, 30, 30], "score": 0.9},  # IoU=24/36=0.667
    ]
    pred_p = tmp_path / "shifted.json"
    pred_p.write_text(json.dumps(preds), encoding="utf-8")
    r = evaluate_coco_predictions(
        pred_p, split="val", gt_path=val_p, train_gt_path=train_p, pages_csv_path=csv_p,
        output_path=tmp_path / "m.json",
    )
    assert r["coco_metrics"]["AP50"] == pytest.approx(1.0)
    assert r["coco_metrics"]["AP75"] == pytest.approx(0.0)


def test_operating_point_no_double_counting() -> None:
    gt = {
        "images": [{"id": 1, "file_name": "p.jpg", "width": 100, "height": 100}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}],
        "categories": [{"id": 1, "name": "sign"}],
    }
    preds = [
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9},
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.8},
    ]
    rows, _ = evaluate_operating_points(gt, preds, thresholds=[0.5])
    assert rows[0]["tp"] == 1
    assert rows[0]["fp"] == 1
    assert rows[0]["fn"] == 0


def test_test_split_guard_and_empty_and_invalid_preds(tmp_path: Path) -> None:
    val_p, train_p, csv_p = _write_synthetic_setup(tmp_path)
    pred_p = tmp_path / "empty.json"
    pred_p.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="allow_test=True"):
        evaluate_coco_predictions(pred_p, split="test")

    r_empty = evaluate_coco_predictions(
        pred_p, split="val", gt_path=val_p, train_gt_path=train_p, pages_csv_path=csv_p,
        output_path=tmp_path / "m_empty.json",
    )
    assert r_empty["total_predictions"] == 0
    assert r_empty["coco_metrics"]["AP50"] == pytest.approx(0.0)

    bad_pred_p = tmp_path / "bad.json"
    bad_pred_p.write_text(
        json.dumps([{"image_id": 999, "category_id": 1, "bbox": [0, 0, -5, 10], "score": 1.5}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Prediction validation failed"):
        evaluate_coco_predictions(
            bad_pred_p, split="val", gt_path=val_p, train_gt_path=train_p, pages_csv_path=csv_p,
            output_path=tmp_path / "m_bad.json",
        )


def test_macro_per_page_excludes_zero_gt_pages() -> None:
    """Pages with n_gt == 0 must not enter the unweighted mean."""
    per_page = [
        {"image_id": 1, "n_gt": 10, "AP50": 1.0},
        {"image_id": 2, "n_gt": 0, "AP50": -1.0},
        {"image_id": 3, "n_gt": 5, "AP50": 0.0},
    ]
    info = compute_macro_per_page_ap50(per_page)
    assert info["n_pages_in_mean"] == 2
    assert info["n_pages_excluded_zero_gt"] == 1
    assert info["zero_gt_image_ids"] == [2]
    assert info["macro_per_page_ap50"] == 0.5


def test_macro_per_page_all_zero_gt_returns_zero() -> None:
    info = compute_macro_per_page_ap50(
        [{"image_id": 1, "n_gt": 0, "AP50": -1.0}, {"image_id": 2, "n_gt": 0, "AP50": 0.0}]
    )
    assert info["macro_per_page_ap50"] == 0.0
    assert info["n_pages_in_mean"] == 0
    assert info["zero_gt_image_ids"] == [1, 2]


def test_without_largest_pages_excludes_from_both(tmp_path: Path) -> None:
    """Removing image 3 and 50 must drop both their gt and their predictions."""
    val_p, train_p, csv_p = _write_synthetic_setup(tmp_path)
    # val_gt has images 10 and 11; add a third page with lots of gt and preds.
    val_gt = json.loads(val_p.read_text(encoding="utf-8"))
    val_gt["images"].append(
        {"id": 3, "file_name": "big.jpg", "width": 1000, "height": 1000}
    )
    val_gt["annotations"].extend(
        {"id": 200 + i, "image_id": 3, "category_id": 7, "bbox": [10 + i * 10, 10, 10, 10]}
        for i in range(20)
    )
    # Deliberately leave page 3 with 10 un-annotated boxes so the full AP50 != 1.0.
    val_gt["images"].append(
        {"id": 4, "file_name": "unmatched.jpg", "width": 1000, "height": 1000}
    )
    val_gt["annotations"].extend(
        {"id": 300 + i, "image_id": 4, "category_id": 7, "bbox": [10 + i * 10, 10, 10, 10]}
        for i in range(10)
    )
    val_p.write_text(json.dumps(val_gt), encoding="utf-8")

    preds = [
        {"image_id": 10, "category_id": 7, "bbox": [10, 10, 10, 10], "score": 0.9},
        {"image_id": 11, "category_id": 7, "bbox": [60, 10, 30, 30], "score": 0.9},
    ] + [
        {"image_id": 3, "category_id": 7, "bbox": [10 + i * 10, 10, 10, 10], "score": 0.9}
        for i in range(20)
    ]
    pred_p = tmp_path / "preds.json"
    pred_p.write_text(json.dumps(preds), encoding="utf-8")

    full = evaluate_coco_predictions(
        pred_p, split="val", gt_path=val_p, train_gt_path=train_p, pages_csv_path=csv_p,
        include_breakdowns=False, output_path=tmp_path / "full.json",
    )
    drop = evaluate_without_largest_pages(
        pred_p, split="val", exclude_image_ids=[3, 4], gt_path=val_p,
        train_gt_path=train_p, pages_csv_path=csv_p,
    )
    assert drop["excluded_image_ids"] == [3, 4]
    assert drop["n_pages_remaining"] == 2
    assert drop["n_gt_remaining"] == 2
    assert drop["n_gt_excluded"] == 30
    assert drop["AP50"] == pytest.approx(1.0)
    assert full["coco_metrics"]["AP50"] < 1.0
    # Excluding the pages with unmatched gt raises AP50.
    assert drop["AP50"] > full["coco_metrics"]["AP50"]


def test_without_largest_pages_macro_matches_recomputed_mean(tmp_path: Path) -> None:
    val_p, train_p, csv_p = _write_synthetic_setup(tmp_path)
    preds = [
        {"image_id": 10, "category_id": 7, "bbox": [10, 10, 10, 10], "score": 0.9},
        {"image_id": 11, "category_id": 7, "bbox": [60, 10, 30, 30], "score": 0.9},
    ]
    pred_p = tmp_path / "preds2.json"
    pred_p.write_text(json.dumps(preds), encoding="utf-8")
    drop = evaluate_without_largest_pages(
        pred_p, split="val", exclude_image_ids=[3], gt_path=val_p,
        train_gt_path=train_p, pages_csv_path=csv_p,
    )
    # With pages 3 absent, all remaining pages have gt; macro should equal their mean.
    per_page = drop["macro_per_page_ap50"]
    assert per_page["n_pages_in_mean"] == 2


def test_summarize_subset_matches_recomputed_eval(tmp_path: Path) -> None:
    """Slicing evalImgs by image_id must equal a fresh COCOeval on the same subset.

    Regression: pycocotools does not order evalImgs like the input image list,
    so positional slicing returned the wrong entries.
    """
    from hieroglyph.detection.coco_eval import _summarize_subset

    val_p, train_p, csv_p = _write_synthetic_setup(tmp_path)
    val_gt = json.loads(val_p.read_text(encoding="utf-8"))
    # Give page 3 many boxes so it changes the aggregate if included.
    val_gt["images"].append({"id": 3, "file_name": "big.jpg", "width": 1000, "height": 1000})
    val_gt["annotations"].extend(
        {"id": 200 + i, "image_id": 3, "category_id": 7, "bbox": [10 + i * 10, 10, 10, 10]}
        for i in range(20)
    )
    val_p.write_text(json.dumps(val_gt), encoding="utf-8")

    preds = [
        {"image_id": 10, "category_id": 7, "bbox": [10, 10, 10, 10], "score": 0.9},
        {"image_id": 11, "category_id": 7, "bbox": [60, 10, 30, 30], "score": 0.9},
    ] + [
        {"image_id": 3, "category_id": 7, "bbox": [10 + i * 10, 10, 10, 10], "score": 0.9}
        for i in range(20)
    ]
    pred_p = tmp_path / "preds.json"
    pred_p.write_text(json.dumps(preds), encoding="utf-8")

    from hieroglyph.detection.coco_eval import _prepare_gt_coco, _run_cocoeval, COCO_MAX_DETS

    coco_gt, _ = _prepare_gt_coco(val_gt)
    img_ids = [int(i["id"]) for i in val_gt["images"]]
    ev_full = _run_cocoeval(coco_gt, preds, img_ids, max_dets=COCO_MAX_DETS)

    sub = _summarize_subset(ev_full, img_ids, [10, 11])
    # Recompute from scratch with only those images.
    ev_fresh = _run_cocoeval(coco_gt, preds, [10, 11], max_dets=COCO_MAX_DETS)
    assert _extract_ap(sub, area_idx=0, iou_idx=0, maxdet_idx=2) == pytest.approx(
        _extract_ap(ev_fresh, area_idx=0, iou_idx=0, maxdet_idx=2)
    )
    assert _extract_ap(sub, area_idx=0, iou_idx=None, maxdet_idx=2) == pytest.approx(
        _extract_ap(ev_fresh, area_idx=0, iou_idx=None, maxdet_idx=2)
    )


def test_macro_per_page_zero_gt_page_is_excluded_from_mean(tmp_path: Path) -> None:
    """A page with no gt boxes must not drag the macro mean down."""
    val_p, train_p, csv_p = _write_synthetic_setup(tmp_path)
    # Add an image with gt but no predictions (so AP50 is 0) and one empty page.
    val_gt = json.loads(val_p.read_text(encoding="utf-8"))
    val_gt["images"].append({"id": 99, "file_name": "empty.jpg", "width": 100, "height": 100})
    val_gt["annotations"].extend(
        {"id": 400 + i, "image_id": 99, "category_id": 7, "bbox": [10 + i * 10, 10, 10, 10]}
        for i in range(5)
    )
    # A page with zero ground-truth boxes: its AP50 must be excluded from the mean.
    val_gt["images"].append({"id": 98, "file_name": "empty_gt.jpg", "width": 100, "height": 100})
    val_p.write_text(json.dumps(val_gt), encoding="utf-8")
    # Keep pages.csv in sync so the per-page diagnostic includes both pages.
    with csv_p.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["empty", 99, "empty.jpg", "meh", "g9", "val", 100, 100, 5])
        w.writerow(["zero_gt", 98, "empty_gt.jpg", "meh", "g8", "val", 100, 100, 0])
    # image 99 has gt and no predictions -> AP50 0
    pred_p = tmp_path / "preds3.json"
    pred_p.write_text(
        json.dumps([
            {"image_id": 10, "category_id": 7, "bbox": [10, 10, 10, 10], "score": 0.9},
            {"image_id": 11, "category_id": 7, "bbox": [60, 10, 30, 30], "score": 0.9},
        ]),
        encoding="utf-8",
    )
    r = evaluate_coco_predictions(
        pred_p, split="val", gt_path=val_p, train_gt_path=train_p, pages_csv_path=csv_p,
        output_path=tmp_path / "m3.json",
    )
    detail = r["macro_per_page_ap50_detail"]
    assert detail["n_pages_in_input"] == 4
    assert detail["n_pages_in_mean"] == 3
    assert detail["n_pages_excluded_zero_gt"] == 1
    assert detail["zero_gt_image_ids"] == [98]
    # page 99 AP50 should be 0.0 (gt present, no preds)
    page99 = next(p for p in r["per_page_diagnostic"] if p["image_id"] == 99)
    assert page99["n_gt"] == 5
    assert page99["AP50"] == 0.0
    # macro = mean(1.0, 1.0, 0.0) = 0.666667 (page 98 with zero gt excluded)
    assert r["macro_per_page_ap50"] == pytest.approx(2 / 3, abs=1e-6)
