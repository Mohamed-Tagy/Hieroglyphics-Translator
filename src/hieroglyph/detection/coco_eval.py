"""COCO detection evaluation for Track E (pycocotools + operating-point F1).

Note: This module lives in ``src/hieroglyph/detection/coco_eval.py`` and may be
moved to ``src/hieroglyph/evaluation/`` later if Track D agrees.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from hieroglyph.detection.yolo_data import get_sign_category_id
from hieroglyph.utils.paths import results_dir, splits_dir

COCO_MAX_DETS = [100, 1000, 3000]
OPERATING_THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 19)]

STAT_LABELS = [
    ("AP", "AP@[.50:.95] (explicitly extracted at maxDets=3000)"),
    ("AP50", "AP@0.50 (maxDets=3000)"),
    ("AP75", "AP@0.75 (maxDets=3000)"),
    ("AP_small", "AP small (COCO areaRng, maxDets=3000)"),
    ("AP_medium", "AP medium (COCO areaRng, maxDets=3000)"),
    ("AP_large", "AP large (COCO areaRng, maxDets=3000)"),
    ("AR_100", "AR@100"),
    ("AR_1000", "AR@1000"),
    ("AR_3000", "AR@3000"),
    ("AR_small", "AR small (COCO areaRng, maxDets=3000)"),
    ("AR_medium", "AR medium (COCO areaRng, maxDets=3000)"),
    ("AR_large", "AR large (COCO areaRng, maxDets=3000)"),
]


def _extract_ap(
    ev: COCOeval,
    *,
    area_idx: int = 0,
    iou_idx: int | None = None,
    maxdet_idx: int = 2,
) -> float:
    """Extract AP from COCOeval.eval['precision'] at explicit maxdet_idx (2 => 3000)."""
    p = ev.eval["precision"]
    s = p[:, :, :, area_idx, maxdet_idx] if iou_idx is None else p[iou_idx, :, :, area_idx, maxdet_idx]
    valid = s[s > -1]
    return float(np.mean(valid)) if valid.size > 0 else -1.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _prepare_gt_coco(gt_data: dict[str, Any]) -> tuple[COCO, int]:
    """Build an in-memory COCO object with area/iscrowd filled and return sign_cat_id."""
    gt_copy = json.loads(json.dumps(gt_data))
    sign_cat_id = get_sign_category_id(gt_copy, source_name="GT")
    for ann in gt_copy.get("annotations", []):
        bbox = ann["bbox"]
        if "area" not in ann or ann["area"] is None:
            ann["area"] = float(bbox[2]) * float(bbox[3])
        if "iscrowd" not in ann or ann["iscrowd"] is None:
            ann["iscrowd"] = 0

    coco_gt = COCO()
    coco_gt.dataset = gt_copy
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()
    return coco_gt, sign_cat_id


def _validate_predictions(
    preds: list[dict[str, Any]],
    valid_img_ids: set[int],
    sign_cat_id: int,
) -> None:
    """Validate prediction records; raise ValueError with all errors if invalid."""
    errors: list[str] = []
    for idx, p in enumerate(preds):
        img_id = p.get("image_id")
        if img_id not in valid_img_ids:
            errors.append(f"pred[{idx}]: unknown image_id={img_id}")
        cat_id = p.get("category_id")
        if cat_id != sign_cat_id:
            errors.append(
                f"pred[{idx}] (image_id={img_id}): invalid category_id={cat_id}, expected {sign_cat_id}"
            )
        bbox = p.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            errors.append(f"pred[{idx}] (image_id={img_id}): invalid bbox={bbox}")
        else:
            vals = [float(v) for v in bbox]
            if not all(math.isfinite(v) for v in vals):
                errors.append(f"pred[{idx}] (image_id={img_id}): non-finite bbox={bbox}")
            elif vals[2] <= 0 or vals[3] <= 0:
                errors.append(
                    f"pred[{idx}] (image_id={img_id}): non-positive bbox size={bbox}"
                )
        score = p.get("score")
        if score is None or not math.isfinite(float(score)) or not (0.0 <= float(score) <= 1.0):
            errors.append(f"pred[{idx}] (image_id={img_id}): invalid score={score}")

    if errors:
        preview = "\n".join(f"- {e}" for e in errors[:20])
        suffix = f"\n... and {len(errors) - 20} more" if len(errors) > 20 else ""
        raise ValueError(f"Prediction validation failed ({len(errors)} errors):\n{preview}{suffix}")


def _run_cocoeval(
    coco_gt: COCO,
    preds: list[dict[str, Any]],
    img_ids: list[int],
    max_dets: list[int] | None = None,
    area_rng: list[list[float]] | None = None,
    area_rng_lbl: list[str] | None = None,
    coco_dt: COCO | None = None,
) -> COCOeval:
    """Run COCOeval silently and return the evaluator."""
    with contextlib.redirect_stdout(io.StringIO()):
        if coco_dt is not None:
            dt_obj = coco_dt
        elif preds:
            dt_obj = coco_gt.loadRes(preds)
        else:
            dt_obj = COCO()
            dt_obj.dataset = {
                "images": coco_gt.dataset.get("images", []),
                "annotations": [],
                "categories": coco_gt.dataset.get("categories", []),
            }
            dt_obj.createIndex()
        ev = COCOeval(coco_gt, dt_obj, "bbox")
        ev.params.imgIds = list(img_ids)
        ev.params.maxDets = list(max_dets or COCO_MAX_DETS)
        if area_rng is not None and area_rng_lbl is not None:
            ev.params.areaRng = area_rng
            ev.params.areaRngLbl = area_rng_lbl
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev


def compute_train_size_terciles(train_gt_path: Path) -> tuple[float, float]:
    """Compute 33rd and 66th percentile GT box areas from train GT only."""
    with train_gt_path.open("r", encoding="utf-8") as f:
        train_gt = json.load(f)
    areas = [float(a["bbox"][2]) * float(a["bbox"][3]) for a in train_gt.get("annotations", [])]
    if not areas:
        raise ValueError(f"No annotations found in train GT: {train_gt_path}")
    p33, p66 = np.percentile(areas, [33, 66])
    return float(p33), float(p66)


def _load_page_sources(pages_csv_path: Path) -> dict[int, str]:
    """Map image_id -> source from data/splits/pages.csv."""
    mapping: dict[int, str] = {}
    with pages_csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            mapping[int(row["image_id"])] = str(row["source"])
    return mapping


def _box_iou_xywh(b1: list[float], b2: list[float]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1 = max(x1, x2)
    iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h1, y2 + h2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0.0 else 0.0


def evaluate_operating_points(
    gt_data: dict[str, Any],
    preds: list[dict[str, Any]],
    thresholds: list[float] | None = None,
    iou_thresh: float = 0.5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate 1-to-1 matched P/R/F1 at IoU>=0.5 across confidence thresholds."""
    thresh_list = thresholds or OPERATING_THRESHOLDS
    gt_by_img: dict[int, list[list[float]]] = {img["id"]: [] for img in gt_data["images"]}
    for ann in gt_data.get("annotations", []):
        gt_by_img[ann["image_id"]].append([float(v) for v in ann["bbox"]])

    preds_by_img: dict[int, list[dict[str, Any]]] = {img["id"]: [] for img in gt_data["images"]}
    for p in preds:
        preds_by_img[p["image_id"]].append(p)
    for img_id in preds_by_img:
        preds_by_img[img_id].sort(key=lambda x: float(x["score"]), reverse=True)

    total_gt = sum(len(v) for v in gt_by_img.values())
    # Precompute IoU matrix once per image so threshold sweeps are instant.
    iou_mats: dict[int, np.ndarray] = {}
    scores_by_img: dict[int, np.ndarray] = {}
    for img_id, gt_boxes in gt_by_img.items():
        p_list = preds_by_img[img_id]
        scores_by_img[img_id] = np.array([float(p["score"]) for p in p_list], dtype=np.float32)
        if not p_list or not gt_boxes:
            iou_mats[img_id] = np.zeros((len(p_list), len(gt_boxes)), dtype=np.float32)
            continue
        pb = np.array([p["bbox"] for p in p_list], dtype=np.float32)
        gb = np.array(gt_boxes, dtype=np.float32)
        ix1 = np.maximum(pb[:, None, 0], gb[None, :, 0])
        iy1 = np.maximum(pb[:, None, 1], gb[None, :, 1])
        ix2 = np.minimum(pb[:, None, 0] + pb[:, None, 2], gb[None, :, 0] + gb[None, :, 2])
        iy2 = np.minimum(pb[:, None, 1] + pb[:, None, 3], gb[None, :, 1] + gb[None, :, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        union = (pb[:, None, 2] * pb[:, None, 3]) + (gb[None, :, 2] * gb[None, :, 3]) - inter
        iou_mats[img_id] = np.where(union > 0.0, inter / union, 0.0)

    rows: list[dict[str, Any]] = []

    for thr in thresh_list:
        tp = 0
        fp = 0
        for img_id, gt_boxes in gt_by_img.items():
            n_gt = len(gt_boxes)
            matched = np.zeros(n_gt, dtype=bool)
            sc = scores_by_img[img_id]
            mat = iou_mats[img_id]
            n_above = int(np.searchsorted(-sc, -thr, side="right")) if sc.size else 0
            for i in range(n_above):
                if n_gt == 0:
                    fp += 1
                    continue
                row_iou = mat[i]
                eligible = (row_iou >= iou_thresh) & (~matched)
                if np.any(eligible):
                    best_j = int(np.argmax(np.where(eligible, row_iou, -1.0)))
                    matched[best_j] = True
                    tp += 1
                else:
                    fp += 1
        fn = total_gt - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append(
            {
                "threshold": thr,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
            }
        )

    # Tie-break: prefer higher threshold when F1 is tied.
    best_row = max(rows, key=lambda r: (r["f1"], r["threshold"]))
    return rows, best_row


def _summarize_subset(
    ev_full: COCOeval,
    full_img_ids: list[int],
    sub_img_ids: list[int],
) -> COCOeval:
    """Accumulate and summarize a subset of images by slicing ``evalImgs``.

    pycocotools does not order ``evalImgs`` the same way ``imgIds`` is given,
    so entries are looked up by the ``image_id`` they store. ``None`` slots
    (empty category/area/image combinations) are preserved under their position
    so the subset reproduces the full run exactly. This is far cheaper than
    re-running ``evaluate()`` for every per-page summary.
    """
    n_cat = len(ev_full._paramsEval.catIds) if ev_full._paramsEval.useCats else 1
    n_area = len(ev_full.params.areaRng)
    n_img = len(full_img_ids)

    # Index non-None entries: (cat, area, image_id) -> entry.
    indexed: dict[tuple[int, int, int], dict] = {}
    for k_idx in range(n_cat):
        for a_idx in range(n_area):
            base = (k_idx * n_area + a_idx) * n_img
            for entry in ev_full.evalImgs[base: base + n_img]:
                if entry is not None:
                    indexed[(k_idx, a_idx, int(entry["image_id"]))] = entry

    # Rebuild the subset list in the same (cat, area, sub_img_ids) layout,
    # using None where the full run had no entry for that combination.
    sub_eval_imgs: list[dict | None] = []
    for k_idx in range(n_cat):
        for a_idx in range(n_area):
            for iid in sub_img_ids:
                sub_eval_imgs.append(indexed.get((k_idx, a_idx, int(iid))))

    ev_sub = COCOeval(ev_full.cocoGt, ev_full.cocoDt, "bbox")
    ev_sub.params = copy.deepcopy(ev_full.params)
    ev_sub.params.imgIds = list(sub_img_ids)
    ev_sub._paramsEval = copy.deepcopy(ev_sub.params)
    ev_sub.evalImgs = sub_eval_imgs
    with contextlib.redirect_stdout(io.StringIO()):
        ev_sub.accumulate()
        ev_sub.summarize()
    return ev_sub


def compare_paired_per_page(
    unsliced_report: dict[str, Any],
    sliced_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare per-page AP50 matched strictly by image_id (sliced minus unsliced).

    Rows are matched on the exact ``image_id`` key, never by row order. Pages
    that are absent from one report are excluded and reported in
    ``missing_from_unsliced`` / ``missing_from_sliced``.
    """
    u_by_id = {int(r["image_id"]): r for r in unsliced_report["per_page_diagnostic"]}
    s_by_id = {int(r["image_id"]): r for r in sliced_report["per_page_diagnostic"]}
    shared_ids = sorted(set(u_by_id.keys()) & set(s_by_id.keys()))
    missing_from_unsliced = sorted(set(s_by_id) - set(u_by_id))
    missing_from_sliced = sorted(set(u_by_id) - set(s_by_id))
    rows: list[dict[str, Any]] = []
    improved = 0
    worse = 0
    equal = 0
    for iid in shared_ids:
        u = u_by_id[iid]
        s = s_by_id[iid]
        diff = round(float(s["AP50"]) - float(u["AP50"]), 6)
        if diff > 1e-6:
            improved += 1
        elif diff < -1e-6:
            worse += 1
        else:
            equal += 1
        rows.append(
            {
                "image_id": iid,
                "file_name": u["file_name"],
                "source": u["source"],
                "n_gt": u["n_gt"],
                "unsliced_AP50": u["AP50"],
                "sliced_AP50": s["AP50"],
                "diff_AP50": diff,
            }
        )
    return {
        "rows": rows,
        "improved": improved,
        "worse": worse,
        "equal": equal,
        "n_shared_pages": len(shared_ids),
        "missing_from_unsliced": missing_from_unsliced,
        "missing_from_sliced": missing_from_sliced,
    }


def _summarize_subset_report(
    ev_main: COCOeval,
    full_img_ids: list[int],
    keep_ids: list[int],
) -> dict[str, Any]:
    """Aggregate AP/AP50/AP75 for a subset of images matched by image_id."""
    ev_drop = _summarize_subset(ev_main, full_img_ids, keep_ids)
    return {
        "excluded_image_ids": sorted(set(full_img_ids) - set(keep_ids)),
        "n_pages_remaining": len(keep_ids),
        "AP": round(_extract_ap(ev_drop, area_idx=0, iou_idx=None, maxdet_idx=2), 6),
        "AP50": round(_extract_ap(ev_drop, area_idx=0, iou_idx=0, maxdet_idx=2), 6),
        "AP75": round(_extract_ap(ev_drop, area_idx=0, iou_idx=5, maxdet_idx=2), 6),
    }


def compute_macro_per_page_ap50(per_page: list[dict[str, Any]]) -> dict[str, Any]:
    """Unweighted arithmetic mean of per-page AP50 over pages with n_gt > 0.

    Pages with zero ground-truth boxes are excluded from the mean and reported
    in ``n_pages_excluded_zero_gt``. Their AP50 is still listed in the input.
    """
    zero_gt = [r["image_id"] for r in per_page if int(r["n_gt"]) == 0]
    valid = [
        float(r["AP50"])
        for r in per_page
        if int(r["n_gt"]) > 0 and float(r["AP50"]) > -1
    ]
    n_invalid_ap = sum(
        1 for r in per_page if int(r["n_gt"]) > 0 and float(r["AP50"]) <= -1
    )
    return {
        "macro_per_page_ap50": round(float(np.mean(valid)), 6) if valid else 0.0,
        "n_pages_in_input": len(per_page),
        "n_pages_in_mean": len(valid),
        "n_pages_excluded_zero_gt": len(zero_gt),
        "zero_gt_image_ids": zero_gt,
        "n_pages_excluded_invalid_ap": n_invalid_ap,
        "note": (
            "Unweighted arithmetic mean of per-page AP50 over pages with n_gt > 0 "
            f"and a finite AP50 ({len(valid)} pages). "
            f"{len(zero_gt)} zero-GT page(s) excluded: {zero_gt}. "
            f"{n_invalid_ap} page(s) with n_gt > 0 but no valid AP50 excluded."
        ),
    }


def evaluate_without_largest_pages(
    predictions_path: Path,
    split: str = "val",
    *,
    exclude_image_ids: list[int] = (3, 50),
    gt_path: Path | None = None,
    train_gt_path: Path | None = None,
    pages_csv_path: Path | None = None,
    max_dets: list[int] | None = None,
) -> dict[str, Any]:
    """Re-run pycocotools with the given image IDs removed from BOTH gt and predictions.

    The same evaluator settings are used as the full run: maxDets=[100, 1000, 3000],
    standard COCO area ranges, and all statistics extracted at maxdet index 2 (3000).
    """
    s_dir = splits_dir()
    resolved_gt = gt_path or (s_dir / f"pages_{split}.json")

    with resolved_gt.open("r", encoding="utf-8") as f:
        gt_data = json.load(f)
    with predictions_path.open("r", encoding="utf-8") as f:
        preds = json.load(f)

    coco_gt, sign_cat_id = _prepare_gt_coco(gt_data)
    img_ids = [int(img["id"]) for img in gt_data["images"]]
    drop_set = set(exclude_image_ids)
    keep_ids = [i for i in img_ids if i not in drop_set]
    if not keep_ids:
        raise ValueError(f"All images excluded: {sorted(drop_set)}")
    _validate_predictions(preds, set(img_ids), sign_cat_id)

    ev_main = _run_cocoeval(coco_gt, preds, img_ids, max_dets=max_dets or COCO_MAX_DETS)
    stats = _summarize_subset_report(ev_main, img_ids, keep_ids)
    stats["excluded_image_ids"] = sorted(drop_set)

    gt_count_by_img = {i: 0 for i in img_ids}
    for a in gt_data.get("annotations", []):
        gt_count_by_img[int(a["image_id"])] += 1
    stats["n_gt_remaining"] = sum(gt_count_by_img[i] for i in keep_ids)
    stats["n_gt_excluded"] = sum(gt_count_by_img[i] for i in sorted(drop_set) if i in gt_count_by_img)
    stats["macro_per_page_ap50"] = compute_macro_per_page_ap50(
        _per_page_rows(ev_main, img_ids, keep_ids, gt_count_by_img)
    )
    stats["note"] = (
        "Excluded from BOTH predictions and ground truth, same evaluator settings "
        f"(maxDets={max_dets or COCO_MAX_DETS}, statistics at maxdet index 2 = 3000)."
    )

    out_path = results_dir() / "metrics" / f"{predictions_path.stem}.without_largest.metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def _per_page_rows(
    ev_main: COCOeval,
    full_img_ids: list[int],
    keep_ids: list[int],
    gt_count_by_img: dict[int, int],
) -> list[dict[str, Any]]:
    """Per-page AP50 rows for a subset of images, keyed by image_id."""
    return [
        {
            "image_id": iid,
            "file_name": "",
            "source": "",
            "n_gt": gt_count_by_img.get(iid, 0),
            "n_pred": 0,
            "AP50": round(_extract_ap(_summarize_subset(ev_main, full_img_ids, [iid]), area_idx=0, iou_idx=0, maxdet_idx=2), 6),
        }
        for iid in keep_ids
    ]


def evaluate_coco_predictions(
    predictions_path: Path,
    split: str = "val",
    *,
    allow_test: bool = False,
    gt_path: Path | None = None,
    train_gt_path: Path | None = None,
    pages_csv_path: Path | None = None,
    output_path: Path | None = None,
    include_breakdowns: bool = True,
    exclude_image_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Evaluate COCO predictions with pycocotools, terciles, per-source, and F1."""
    if split == "test" and not allow_test:
        raise ValueError("Refusing to evaluate 'test' split without allow_test=True")

    s_dir = splits_dir()
    resolved_gt = gt_path or (s_dir / f"pages_{split}.json")
    resolved_train_gt = train_gt_path or (s_dir / "pages_train.json")
    resolved_pages_csv = pages_csv_path or (s_dir / "pages.csv")

    with resolved_gt.open("r", encoding="utf-8") as f:
        gt_data = json.load(f)
    with predictions_path.open("r", encoding="utf-8") as f:
        preds = json.load(f)

    coco_gt, sign_cat_id = _prepare_gt_coco(gt_data)
    img_ids = [int(img["id"]) for img in gt_data["images"]]
    _validate_predictions(preds, set(img_ids), sign_cat_id)

    # Prediction counts & cap warning
    counts_by_img: dict[int, int] = {i: 0 for i in img_ids}
    for p in preds:
        counts_by_img[int(p["image_id"])] += 1
    max_preds_per_image = max(counts_by_img.values()) if counts_by_img else 0
    pages_at_cap = sum(1 for c in counts_by_img.values() if c >= COCO_MAX_DETS[-1])
    cap_warning = max_preds_per_image > COCO_MAX_DETS[-1]

    # Standard 12 COCO statistics (all APs explicitly extracted at maxDets=3000, index 2)
    ev_main = _run_cocoeval(coco_gt, preds, img_ids, max_dets=COCO_MAX_DETS)
    standard_stats = {
        "AP": round(_extract_ap(ev_main, area_idx=0, iou_idx=None, maxdet_idx=2), 6),
        "AP50": round(_extract_ap(ev_main, area_idx=0, iou_idx=0, maxdet_idx=2), 6),
        "AP75": round(_extract_ap(ev_main, area_idx=0, iou_idx=5, maxdet_idx=2), 6),
        "AP_small": round(_extract_ap(ev_main, area_idx=1, iou_idx=None, maxdet_idx=2), 6),
        "AP_medium": round(_extract_ap(ev_main, area_idx=2, iou_idx=None, maxdet_idx=2), 6),
        "AP_large": round(_extract_ap(ev_main, area_idx=3, iou_idx=None, maxdet_idx=2), 6),
        "AR_100": round(float(ev_main.stats[6]), 6),
        "AR_1000": round(float(ev_main.stats[7]), 6),
        "AR_3000": round(float(ev_main.stats[8]), 6),
        "AR_small": round(float(ev_main.stats[9]), 6),
        "AR_medium": round(float(ev_main.stats[10]), 6),
        "AR_large": round(float(ev_main.stats[11]), 6),
    }

    # Train-derived GT box-size terciles
    size_terciles: dict[str, Any] = {}
    by_source: dict[str, Any] = {}
    per_page: list[dict[str, Any]] = []
    op_table: list[dict[str, Any]] = []
    op_best: dict[str, Any] = {}

    if include_breakdowns:
        p33, p66 = compute_train_size_terciles(resolved_train_gt)
        tercile_rng = [[0.0, 1e10], [0.0, p33], [p33, p66], [p66, 1e10]]
        tercile_lbl = ["all", "small_tercile", "medium_tercile", "large_tercile"]
        ev_terc = _run_cocoeval(
            coco_gt, preds, img_ids, max_dets=COCO_MAX_DETS,
            area_rng=tercile_rng, area_rng_lbl=tercile_lbl,
            coco_dt=ev_main.cocoDt,
        )
        tercile_counts = {"small": 0, "medium": 0, "large": 0}
        for ann in gt_data.get("annotations", []):
            area = float(ann["bbox"][2]) * float(ann["bbox"][3])
            if area < p33:
                tercile_counts["small"] += 1
            elif area < p66:
                tercile_counts["medium"] += 1
            else:
                tercile_counts["large"] += 1

        def _tercile_aps(rng_idx: int) -> tuple[float, float]:
            ap = _extract_ap(ev_terc, area_idx=rng_idx, iou_idx=None, maxdet_idx=2)
            ap50 = _extract_ap(ev_terc, area_idx=rng_idx, iou_idx=0, maxdet_idx=2)
            return (ap if ap > -1 else 0.0), (ap50 if ap50 > -1 else 0.0)

        s_ap, s_ap50 = _tercile_aps(1)
        m_ap, m_ap50 = _tercile_aps(2)
        l_ap, l_ap50 = _tercile_aps(3)

        size_terciles = {
            "p33": round(p33, 2),
            "p66": round(p66, 2),
            "small": {"n_gt": tercile_counts["small"], "AP": round(s_ap, 6), "AP50": round(s_ap50, 6)},
            "medium": {"n_gt": tercile_counts["medium"], "AP": round(m_ap, 6), "AP50": round(m_ap50, 6)},
            "large": {"n_gt": tercile_counts["large"], "AP": round(l_ap, 6), "AP50": round(l_ap50, 6)},
        }

        # Per-source breakdown (reuse ev_main.evalImgs, explicit maxDets=3000)
        page_sources = _load_page_sources(resolved_pages_csv)
        for src_name in sorted({page_sources.get(i, "unknown") for i in img_ids}):
            src_ids = [i for i in img_ids if page_sources.get(i, "unknown") == src_name]
            src_gt_count = sum(1 for a in gt_data.get("annotations", []) if a["image_id"] in set(src_ids))
            ev_src = _summarize_subset(ev_main, img_ids, src_ids)
            by_source[src_name] = {
                "n_pages": len(src_ids),
                "n_gt": src_gt_count,
                "AP": round(_extract_ap(ev_src, area_idx=0, iou_idx=None, maxdet_idx=2), 6),
                "AP50": round(_extract_ap(ev_src, area_idx=0, iou_idx=0, maxdet_idx=2), 6),
                "AP_maxDets100": round(float(ev_src.stats[0]), 6),
            }

        # Per-page diagnostic AP50 (reuse ev_main.evalImgs, explicit maxDets=3000)
        gt_count_by_img = {i: 0 for i in img_ids}
        for a in gt_data.get("annotations", []):
            gt_count_by_img[int(a["image_id"])] += 1
        for img in gt_data["images"]:
            iid = int(img["id"])
            ev_pg = _summarize_subset(ev_main, img_ids, [iid])
            per_page.append(
                {
                    "image_id": iid,
                    "file_name": img["file_name"],
                    "source": page_sources.get(iid, "unknown"),
                    "n_gt": gt_count_by_img[iid],
                    "n_pred": counts_by_img[iid],
                    "AP50": round(_extract_ap(ev_pg, area_idx=0, iou_idx=0, maxdet_idx=2), 6),
                }
            )

        # Macro per-page AP50 (unweighted arithmetic mean over pages with n_gt > 0)
        macro_info = compute_macro_per_page_ap50(per_page)
        macro_per_page_ap50 = macro_info["macro_per_page_ap50"]
        n_pages_excluded_zero_gt = macro_info["n_pages_excluded_zero_gt"]

        # Operating-point P/R/F1
        op_table, op_best = evaluate_operating_points(gt_data, preds)

        # Aggregate metrics excluding specified image IDs (default: largest val pages [3, 50])
        drop_ids = set(exclude_image_ids if exclude_image_ids is not None else [3, 50])
        keep_ids = [i for i in img_ids if i not in drop_ids]
        without_largest: dict[str, Any] = {}
        if keep_ids and len(keep_ids) < len(img_ids):
            without_largest = _summarize_subset_report(ev_main, img_ids, keep_ids)
            without_largest["excluded_image_ids"] = sorted(drop_ids)
            without_largest["n_gt_remaining"] = sum(gt_count_by_img[i] for i in keep_ids)
            without_largest["n_gt_excluded"] = sum(
                gt_count_by_img[i] for i in sorted(drop_ids) if i in gt_count_by_img
            )
            without_largest["macro_per_page_ap50"] = compute_macro_per_page_ap50(
                _per_page_rows(ev_main, img_ids, keep_ids, gt_count_by_img)
            )
            without_largest["note"] = (
                "Excluded from BOTH predictions and ground truth, same evaluator "
                f"settings (maxDets={COCO_MAX_DETS}, statistics at maxdet index 2)."
            )
    else:
        macro_per_page_ap50 = None
        n_pages_excluded_zero_gt = 0
        without_largest = {}

    report = {
        "predictions_path": str(predictions_path.resolve()),
        "predictions_sha256": _sha256_file(predictions_path),
        "split": split,
        "gt_path": str(resolved_gt.resolve()),
        "maxDets": COCO_MAX_DETS,
        "ap_max_dets": COCO_MAX_DETS[-1],
        "AP_maxDets100": round(_extract_ap(ev_main, area_idx=0, iou_idx=None, maxdet_idx=0), 6),
        "total_predictions": len(preds),
        "max_predictions_per_image": max_preds_per_image,
        "pages_at_max_dets_cap": pages_at_cap,
        "cap_warning": cap_warning,
        "coco_metrics": standard_stats,
        "macro_per_page_ap50": macro_per_page_ap50,
        "macro_per_page_ap50_note": (
            macro_info["note"] if include_breakdowns
            else "Skipped: include_breakdowns=False"
        ),
        "macro_per_page_ap50_detail": macro_info if include_breakdowns else None,
        "n_pages_excluded_zero_gt": n_pages_excluded_zero_gt,
        "without_largest_pages": without_largest,
        "by_source": by_source,
        "size_terciles": size_terciles,
        "per_page_diagnostic": per_page,
        "operating_points": op_table,
        "f1_optimal_operating_point": op_best,
    }

    out_path = output_path or (
        results_dir() / "metrics" / f"{predictions_path.stem}.metrics.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
