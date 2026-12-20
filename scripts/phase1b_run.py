"""Phase 1B: frozen-detector inference (validation) + detector-to-GT matching.

Uses the frozen Phase 4 settings: primary seed 1, inference 768, operating
confidence 0.25, NMS IoU 0.50, max_det 3000, plain full-page inference
(no SAHI). Predictions come from the existing frozen inference implementation
(yolo_runner.predict_unsliced_coco, COCO xyxy in original-page coords). They are
converted to xywh for the matcher. Outputs go to results/phase1b/ only.

Never touches the test split.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from hieroglyph.detection.yolo_runner import predict_unsliced_coco
from hieroglyph.pipeline.matching import match_predictions_to_gt
from hieroglyph.pipeline.schema import Detection


@dataclass(frozen=True)
class Gt:
    """Minimal GT record for matching (duck-typed; matcher needs these 4 fields)."""

    annotation_id: int
    image_id: int
    bbox_xywh: tuple[float, float, float, float]  # xywh, original-page px
    crop_id: str


def _xyxy_to_xywh(box):
    x1, y1, x2, y2 = (float(v) for v in box)
    return (x1, y1, x2 - x1, y2 - y1)


def _xywh_to_xyxy(box):
    x, y, w, h = (float(v) for v in box)
    return (x, y, x + w, y + h)


def load_gt(coco_path: Path) -> dict[int, list[Gt]]:
    """Build {image_id: [Gt,...]} from the validation COCO manifest."""
    with coco_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)
    gt_by_img: dict[int, list[Gt]] = {int(im["id"]): [] for im in coco["images"]}
    for ann in coco["annotations"]:
        img_id = int(ann["image_id"])
        gt_by_img.setdefault(img_id, []).append(
            Gt(
                annotation_id=int(ann["id"]),
                image_id=img_id,
                bbox_xywh=tuple(float(v) for v in ann["bbox"]),  # xywh page coords
                crop_id=str(ann.get("crop_id", "")),
            )
        )
    return gt_by_img


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 1B: frozen inference (val) + GT matching")
    ap.add_argument("--weights", required=True, help="path to frozen best.pt (seed 1)")
    ap.add_argument("--out", default="results/phase1b")
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--max-det", type=int, default=3000)
    ap.add_argument("--iou-matching", type=float, default=0.50)
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Frozen inference (validation only) -> in-memory COCO xyxy predictions.
    print(f"[1b] inference: weights={args.weights} split={args.split} imgsz={args.imgsz} "
          f"conf={args.conf} iou={args.iou} max_det={args.max_det}")
    preds = predict_unsliced_coco(
        weights_path=Path(args.weights),
        split=args.split,
        conf=args.conf,
        imgsz=args.imgsz,
        max_det=args.max_det,
        output_path=None,  # in-memory
        iou=args.iou,
        mode="map",
    )
    print(f"[1b] inference produced {len(preds)} raw detections")

    # 2) Load validation GT.
    from hieroglyph.utils.paths import splits_dir

    coco_path = splits_dir() / f"pages_{args.split}.json"
    gt_by_img = load_gt(coco_path)
    print(f"[1b] GT: {sum(len(v) for v in gt_by_img.values())} annotations across {len(gt_by_img)} images")

    # 3) Convert predictions (COCO xywh from build_coco_predictions) to per-image detections.
    preds_by_img: dict[int, list[Detection]] = {}
    for p in preds:
        img_id = int(p["image_id"])
        # build_coco_predictions emits bbox as xywh (rounded) and key "score".
        det = Detection(
            image_id=img_id,
            detection_id="",  # provisional; reassigned below
            bbox_xywh=tuple(float(v) for v in p["bbox"]),
            confidence=float(p["score"]),
        )
        preds_by_img.setdefault(img_id, []).append(det)

    # Deterministic collision-free ids per image.
    from hieroglyph.pipeline.matching import assign_detection_ids

    for img_id in preds_by_img:
        preds_by_img[img_id] = assign_detection_ids(preds_by_img[img_id])

    # 4) Match per image.
    all_results = []
    per_page = []
    n_tp = n_fp = n_fn = 0
    dup_ids = set()
    loc_ids = set()
    for img_id in sorted(set(preds_by_img) | set(gt_by_img)):
        d = preds_by_img.get(img_id, [])
        g = gt_by_img.get(img_id, [])
        r = match_predictions_to_gt(d, g, iou_threshold=args.iou_matching)
        n_tp += r.n_tp
        n_fp += r.n_fp
        n_fn += r.n_fn
        dup_ids |= r.duplicate_detection_ids
        loc_ids |= r.localization_failure_detection_ids
        per_page.append(
            {
                "image_id": img_id,
                "n_pred": len(d),
                "n_gt": len(g),
                "tp": r.n_tp,
                "fp": r.n_fp,
                "fn": r.n_fn,
                "duplicates": len(r.duplicate_detection_ids),
                "localization_failures": len(r.localization_failure_detection_ids),
                "gt_only": bool(r.gt_only_image_ids),
                "empty_predictions": bool(r.empty_prediction_image_ids),
            }
        )
        all_results.append(r)

    # 5) Aggregate summary.
    total_pred = sum(len(v) for v in preds_by_img.values())
    total_gt = sum(len(v) for v in gt_by_img.values())
    summary = {
        "split": args.split,
        "checkpoint": str(Path(args.weights).resolve()),
        "inference": {
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou_nms": args.iou,
            "max_det": args.max_det,
            "mode": "plain (unsliced)",
            "sahi": False,
        },
        "matching": {"iou_threshold": args.iou_matching, "assignment": "max-cardinality, then max total IoU (Hungarian/scipy linear_sum_assignment)"},
        "totals": {
            "n_predictions": total_pred,
            "n_gt": total_gt,
            "tp": n_tp,
            "fp": n_fp,
            "fn": n_fn,
            "duplicates": len(dup_ids),
            "localization_failures": len(loc_ids),
        },
        "accounting": {
            "tp + fp == n_predictions": n_tp + n_fp == total_pred,
            "tp + fn == n_gt": n_tp + n_fn == total_gt,
        },
        "per_page": per_page,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 6) Matched pairs (machine-readable).
    pairs = []
    for r in all_results:
        for m in r.matches:
            pairs.append(
                {
                    "image_id": m.image_id,
                    "prediction_id": m.detection_id,
                    "gt_annotation_id": m.gt_annotation_id,
                    "gt_crop_id": m.gt_crop_id,
                    "iou": round(m.iou, 6),
                }
            )
    (out_dir / "matched_pairs.json").write_text(json.dumps(pairs, indent=2), encoding="utf-8")

    # 7) FP/FN/duplicate diagnostics (machine-readable).
    # Each prediction is emitted ONCE with kind "fp" plus boolean diagnostic
    # flags (is_duplicate / is_localization_failure); duplicates and
    # localization failures are SUBSETS of FP, never additional FP rows.
    diagnostics = []
    for img_id in sorted(set(preds_by_img) | set(gt_by_img)):
        d = preds_by_img.get(img_id, [])
        g = gt_by_img.get(img_id, [])
        r = match_predictions_to_gt(d, g, iou_threshold=args.iou_matching)
        dup_ids_local = set(r.duplicate_detection_ids)
        loc_ids_local = set(r.localization_failure_detection_ids)
        for pid in sorted(r.fp_detection_ids):
            diagnostics.append(
                {
                    "image_id": img_id,
                    "kind": "fp",
                    "prediction_id": pid,
                    "is_duplicate": pid in dup_ids_local,
                    "is_localization_failure": pid in loc_ids_local,
                }
            )
        for aid in sorted(r.fn_annotation_ids):
            diagnostics.append({"image_id": img_id, "kind": "fn", "gt_annotation_id": aid, "gt_crop_id": next((str(x.crop_id) for x in g if int(x.annotation_id) == aid), "")})
    (out_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")

    # 8) Run metadata.
    try:
        import ultralytics

        ul_version = ultralytics.__version__
    except Exception:
        ul_version = "NOT RECORDED"
    meta = {
        "phase": "1b",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "weights_path": str(Path(args.weights).resolve()),
        "weights_sha256": _sha256(Path(args.weights)),
        "frozen_yaml_sha256": _sha256(Path("configs/detection/frozen_detection.yaml")),
        "seed": 1,
        "split": args.split,
        "inference_settings": {"imgsz": args.imgsz, "conf": args.conf, "iou_nms": args.iou, "max_det": args.max_det, "mode": "plain"},
        "matching_settings": {"iou_threshold": args.iou_matching, "assignment": "max-cardinality then max IoU"},
        "software": {"python": platform.python_version(), "ultralytics": ul_version, "platform": platform.platform()},
        "counts": {"n_predictions": total_pred, "n_gt": total_gt, "tp": n_tp, "fp": n_fp, "fn": n_fn},
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 9) Report.
    report = _build_report(summary, meta)
    (out_dir / "PHASE1B_REPORT.md").write_text(report, encoding="utf-8")

    print(f"[1b] TP={n_tp} FP={n_fp} FN={n_fn} dup={len(dup_ids)} loc={len(loc_ids)}")
    print(f"[1b] accounting check: tp+fp==n_pred {n_tp+n_fp==total_pred}, tp+fn==n_gt {n_tp+n_fn==total_gt}")
    print(f"[1b] wrote outputs to {out_dir.resolve()}")
    return 0


def _sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_report(s: dict, meta: dict) -> str:
    t = s["totals"]
    ok = "PASS" if (s["accounting"]["tp + fp == n_predictions"] and s["accounting"]["tp + fn == n_gt"]) else "FAIL"
    return f"""# Phase 1B — Frozen Detector → Validation Ground-Truth Matching

## Inference configuration
- Checkpoint: `{meta['weights_path']}`
- Seed: {meta['seed']} (primary)
- Split: {s['split']} (validation only)
- Inference: imgsz={s['inference']['imgsz']}, conf={s['inference']['conf']}, NMS IoU={s['inference']['iou_nms']}, max_det={s['inference']['max_det']}, plain full-page (no SAHI)
- Matching IoU threshold: {s['matching']['iou_threshold']}
- Assignment: maximum-cardinality one-to-one, then maximum total IoU (scipy linear_sum_assignment)

## Aggregate results
| metric | value |
|---|---|
| predictions | {t['n_predictions']} |
| GT | {t['n_gt']} |
| TP | {t['tp']} |
| FP | {t['fp']} |
| FN | {t['fn']} |
| duplicate detections (diagnostic subset of FP) | {t['duplicates']} |
| localization failures (FP overlapping GT < threshold) | {t['localization_failures']} |

Accounting verification (TP+FP==preds, TP+FN==GT): **{ok}**

## Per-page
| image_id | pred | GT | TP | FP | FN | dup | loc-fail |
|---|---|---|---|---|---|---|---|
""" + "\n".join(
        f"| {p['image_id']} | {p['n_pred']} | {p['n_gt']} | {p['tp']} | {p['fp']} | {p['fn']} | {p['duplicates']} | {p['localization_failures']} |"
        for p in s["per_page"]
    ) + f"""

## Run metadata
- frozen YAML SHA-256: `{meta['frozen_yaml_sha256']}`
- weights SHA-256: `{meta['weights_sha256']}`
- software: python {meta['software']['python']}, ultralytics {meta['software']['ultralytics']}
- timestamp (UTC): {meta['timestamp_utc']}

## Notes
- Duplicate detections are a diagnostic subset of FP (not additional FP).
- Localization failures are FP that overlap a GT but remain below the matching threshold.
- Empty-prediction pages and GT-only pages are reported per page.
"""


if __name__ == "__main__":
    raise SystemExit(main())