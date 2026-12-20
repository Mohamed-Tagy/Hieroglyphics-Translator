"""Phase 2c — unsliced full-page control at imgsz {512,640,768,1024,1280}.

Plain full-page YOLO inference (no SAHI), same weights, conf 0.001, iou 0.7,
max_det 3000. Each imgsz is written to a NEW directory (never overwrites) and
evaluated with the same evaluator as the SAHI runs. If an imgsz runs out of
VRAM it is reported as SKIPPED (OOM).

Outputs: results/phase2c/unsliced_<ts>/  (predictions, meta, metrics, summary.json)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

WEIGHTS = REPO_ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
IMGSZ_GRID = [512, 640, 768, 1024, 1280]
CONF = 0.001
IOU = 0.7
MAX_DET = 3000


def evaluate(prediction_path: Path) -> dict:
    from hieroglyph.detection.coco_eval import evaluate_coco_predictions

    r = evaluate_coco_predictions(prediction_path, "val", include_breakdowns=True)
    cm = r.get("coco_metrics") or {}
    w = r.get("without_largest_pages") or {}
    w_macro = (w.get("macro_per_page_ap50") or {})

    def pick(*names):
        for n in names:
            if n in cm and cm[n] is not None:
                return cm[n]
        return None

    terc = r.get("size_terciles")
    if isinstance(terc, dict):
        # size_terciles mixes count buckets (p33/p66) with AP50 buckets (small/medium/large)
        terc_ap50 = {}
        for k, v in terc.items():
            if isinstance(v, dict):
                terc_ap50[k] = v.get("AP50") or v.get("ap50") or v.get("AP_50")
            elif k in ("small", "medium", "large"):
                terc_ap50[k] = v
    else:
        terc_ap50 = terc

    return {
        "AP": cm.get("AP"),
        "AP50": cm.get("AP50"),
        "AP75": cm.get("AP75"),
        "macro_per_page_ap50": r.get("macro_per_page_ap50"),
        "AP50_without_largest": w.get("AP50"),
        "AP_without_largest": w.get("AP"),
        "macro_without_largest": w_macro.get("macro_per_page_ap50"),
        "AR_maxDets3000": cm.get("AR_3000"),
        "total_predictions": r.get("total_predictions"),
        "pages_at_max_dets_cap": r.get("pages_at_max_dets_cap") or r.get("pages_hit_max_det"),
        "size_terciles_AP50": terc_ap50,
    }


def run_one(imgsz: int, root: Path) -> dict:
    cfg_dir = root / f"unsliced_imgsz{imgsz}"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    out_json = cfg_dir / "predictions.json"

    from hieroglyph.detection.yolo_runner import predict_unsliced_coco

    t0 = time.perf_counter()
    try:
        preds = predict_unsliced_coco(
            weights_path=WEIGHTS,
            split="val",
            conf=CONF,
            imgsz=imgsz,
            max_det=MAX_DET,
            output_path=out_json,
            iou=IOU,
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or ("cuda" in str(e).lower() and "memory" in str(e).lower()):
            return {"imgsz": imgsz, "status": "SKIPPED_OOM", "error": str(e)[:300]}
        raise
    elapsed = time.perf_counter() - t0

    meta_path = out_json.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    metrics = evaluate(out_json)

    row = {
        "imgsz": imgsz,
        "effective_scale_at_val_median": round(imgsz / 1569.0, 4),  # val median long side
        "conf": CONF,
        "iou": IOU,
        "max_det": MAX_DET,
        "runtime_sec_total": round(elapsed, 2),
        "num_predictions": meta.get("num_predictions", metrics.get("total_predictions")),
        "pages_hit_max_det": meta.get("num_pages_hit_max_det", metrics.get("pages_at_max_dets_cap")),
        **metrics,
        "status": "OK",
    }
    (cfg_dir / "metrics.json").write_text(json.dumps(row, indent=2, default=str))
    print(
        f"imgsz={imgsz}: AP={row.get('AP')} AP50={row.get('AP50')} "
        f"macro={row.get('macro_per_page_ap50')} w/oL={row.get('AP50_without_largest')} "
        f"preds={row.get('num_predictions')} maxdet_pg={row.get('pages_hit_max_det')} "
        f"({elapsed:.1f}s)",
        flush=True,
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--imgszs", type=int, nargs="+", default=IMGSZ_GRID)
    args = ap.parse_args()

    root = args.root or (REPO_ROOT / "results/phase2c" / ("unsliced" + time.strftime("_20261219_%H%M%S")))
    root.mkdir(parents=True, exist_ok=True)

    rows = []
    for imgsz in args.imgszs:
        try:
            rows.append(run_one(imgsz, root))
        except Exception as e:  # noqa: BLE001
            rows.append({"imgsz": imgsz, "status": "FAILED", "error": str(e)[:300]})
            print(f"imgsz={imgsz}: FAILED ({e})", flush=True)

    (root / "summary.json").write_text(json.dumps({"imgsz_grid": args.imgszs, "rows": rows}, indent=2, default=str))
    print(f"\nWrote {root/'summary.json'}")


if __name__ == "__main__":
    main()