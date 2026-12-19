"""Phase 2f (5) — per-source + size-tercile AP50 for the best SAHI row and best unsliced row.

Best SAHI: rerun_iou_20261219/sahi_s2048_o0.2_iou0.5 (AP50 0.4983).
Best unsliced: phase2e rerun unsliced_i768_iou05 (AP50 0.4940).
Uses include_breakdowns=True -> by_size_tercile + by_source.
"""
import json
from pathlib import Path

from hieroglyph.detection.coco_eval import evaluate_coco_predictions

ROOT = Path(__file__).resolve().parents[1]
SAHI_BEST = ROOT / "results/phase2f/rerun_iou_20261219/sahi_s2048_o0.2_iou0.5/predictions.json"
UNSLICED_BEST = ROOT / "results/phase2e/rerun_20261219_055143/unsliced_i768_iou05/predictions.json"


def summarize(pf, label):
    r = evaluate_coco_predictions(pf, "val", include_breakdowns=True)
    terc = r.get("size_terciles") or {}
    src = r.get("by_source") or {}
    out = {
        "label": label,
        "AP50": (r.get("coco_metrics") or {}).get("AP50"),
        "terciles_AP50": {k: v.get("AP50") for k, v in terc.items() if isinstance(v, dict)},
        "by_source": src,
    }
    print(f"\n=== {label} === AP50={out['AP50']}")
    print("  terciles AP50:", out["terciles_AP50"])
    # per-source: try common shapes
    if src:
        if isinstance(src, dict):
            for k, v in src.items():
                if isinstance(v, dict):
                    print(f"  source {k}: AP50={v.get('AP50')} n_pred={v.get('total_predictions') or v.get('n_predictions')}")
                else:
                    print(f"  source {k}: {v}")
    return out


out = {}
out["sahi_best"] = summarize(SAHI_BEST, "SAHI s2048/0.2 iou0.5 (best SAHI)")
out["unsliced_best"] = summarize(UNSLICED_BEST, "unsliced i768 iou0.5 (best unsliced)")
(ROOT / "results/phase2f/best_rows_terciles_source.json").write_text(json.dumps(out, indent=2, default=str))
print("\nwrote best_rows_terciles_source.json")