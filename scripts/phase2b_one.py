"""Run one Phase 2b grid config in a fresh process and write its result row.

Usage: python scripts/phase2b_one.py --config-id ID --slice-size N --overlap F
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hieroglyph.detection.coco_eval import (
    compare_paired_per_page,
    evaluate_coco_predictions,
)
from hieroglyph.detection.sahi_infer import predict_sliced_coco
from hieroglyph.utils.paths import REPO_ROOT, results_dir

WEIGHTS = REPO_ROOT / "models" / "yolo" / "yolo26s_baseline_seed0" / "weights" / "best.pt"
POSTPROCESS_TYPE = "GREEDYNMM"
MATCH_METRIC = "IOU"
MATCH_THRESHOLD = 0.5
SLICE_IMGSZ = 640
CONF = 0.001
MAX_DET = 3000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-id", required=True)
    ap.add_argument("--slice-size", type=int, required=True)
    ap.add_argument("--overlap", type=float, required=True)
    ap.add_argument("--root", type=Path, default=None,
                    help="Output root; defaults to results/phase2b/_latest")
    args = ap.parse_args()

    root = (args.root.resolve() if args.root else Path((REPO_ROOT / "results/phase2b/_latest/RESULTS_DIR").read_text().strip()))
    preds_dir = root / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    out_json = preds_dir / f"{args.config_id}.json"

    row: dict[str, Any] = {
        "config_id": args.config_id,
        "slice_size": args.slice_size,
        "overlap": args.overlap,
        "slice_imgsz": SLICE_IMGSZ,
        "postprocess_type": POSTPROCESS_TYPE,
        "match_metric": MATCH_METRIC,
        "match_threshold": MATCH_THRESHOLD,
        "force_postprocess_type": True,
        "full_page_pass": False,
        "conf": CONF,
        "max_det": MAX_DET,
    }
    t0 = time.perf_counter()
    try:
        preds, meta = predict_sliced_coco(
            weights_path=WEIGHTS,
            split="val",
            slice_size=args.slice_size,
            overlap=args.overlap,
            slice_imgsz=SLICE_IMGSZ,
            postprocess_type=POSTPROCESS_TYPE,
            match_metric=MATCH_METRIC,
            match_threshold=MATCH_THRESHOLD,
            full_page_pass=False,
            force_postprocess_type=True,
            conf=CONF,
            max_det=MAX_DET,
            output_path=out_json,
        )
        rep = evaluate_coco_predictions(
            out_json, split="val",
            output_path=preds_dir / f"{args.config_id}.metrics.json",
        )
        wl = rep.get("without_largest_pages") or {}
        macro_detail = rep.get("macro_per_page_ap50_detail") or {}
        row.update({
            "AP": rep["coco_metrics"]["AP"],
            "AP50": rep["coco_metrics"]["AP50"],
            "AP75": rep["coco_metrics"]["AP75"],
            "AP_small": rep["coco_metrics"]["AP_small"],
            "AR_3000": rep["coco_metrics"]["AR_3000"],
            "macro_per_page_ap50": rep.get("macro_per_page_ap50"),
            "n_pages": len(rep.get("per_page_diagnostic", [])),
            "n_pages_zero_gt_excluded": macro_detail.get("n_pages_excluded_zero_gt"),
            "without_largest_AP50": wl.get("AP50"),
            "without_largest_macro": (wl.get("macro_per_page_ap50") or {}).get("macro_per_page_ap50"),
            "num_predictions": len(preds),
            "max_preds_per_image": meta["max_predictions_per_image"],
            "pages_hit_max_det": meta["pages_hit_max_det"],
            "runtime_per_page_sec": meta["runtime_per_page_sec"],
            "total_runtime_sec": round(time.perf_counter() - t0, 3),
            "effective_postprocess_type": meta["effective_postprocess_type"],
            "effective_match_metric": meta["effective_match_metric"],
            "requested_postprocess_type": meta["requested_postprocess_type"],
            "requested_match_metric": meta["requested_match_metric"],
            "config_hash": meta["config_hash"],
            "weights_sha256": meta["weights_sha256"],
            "status": "success",
            "error": "",
        })
        # Paired comparison vs the unsliced baseline, matched by image_id.
        base = REPO_ROOT / "results/predictions/det_yolo26s_unsliced-val.json"
        base_rep = evaluate_coco_predictions(
            base, split="val",
            output_path=root / f"{args.config_id}_vs_unsliced.metrics.json",
        )
        pair = compare_paired_per_page(base_rep, rep)
        (root / f"{args.config_id}_paired_unsliced.json").write_text(
            json.dumps(pair, indent=2), encoding="utf-8"
        )
        row["n_pages_improved"] = pair["improved"]
        row["n_pages_worse"] = pair["worse"]
        row["n_pages_equal"] = pair["equal"]
    except Exception as exc:  # noqa: BLE001
        row.update({
            "AP": -1.0, "AP50": -1.0, "AP75": -1.0, "AP_small": -1.0, "AR_3000": -1.0,
            "macro_per_page_ap50": None, "n_pages": 0, "n_pages_zero_gt_excluded": None,
            "without_largest_AP50": None, "without_largest_macro": None,
            "num_predictions": 0, "max_preds_per_image": 0, "pages_hit_max_det": 0,
            "runtime_per_page_sec": 0.0,
            "total_runtime_sec": round(time.perf_counter() - t0, 3),
            "effective_postprocess_type": None, "effective_match_metric": None,
            "requested_postprocess_type": None, "requested_match_metric": None,
            "config_hash": None, "weights_sha256": None,
            "status": "failure", "error": f"{type(exc).__name__}: {exc}"[:1000],
        })

    (root / "results" / f"{args.config_id}.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "results" / f"{args.config_id}.json").write_text(
        json.dumps(row, indent=2), encoding="utf-8"
    )
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()