"""Evaluate the 3 unsliced baselines (plain runs, iou explicit -> unaffected by per_call_iou)."""
import json
from pathlib import Path

from hieroglyph.detection.coco_eval import evaluate_coco_predictions

ROOT = Path(__file__).resolve().parents[1]
P2F = ROOT / "results/phase2f"
P2E = ROOT / "results/phase2e/rerun_20261219_055143"


def ev(pf):
    r = evaluate_coco_predictions(pf, "val", include_breakdowns=False)
    cm = r.get("coco_metrics") or {}
    w = r.get("without_largest_pages") or {}
    return dict(AP=cm.get("AP"), AP50=cm.get("AP50"), macro=r.get("macro_per_page_ap50"),
                woL=w.get("AP50"), AR3k=cm.get("AR_3000"), preds=r.get("total_predictions"))


rows = []
for label, sub in [("unsliced_i768_iou0.5", "unsliced_i768_iou05"),
                  ("unsliced_i640_iou0.5", "unsliced_i640_iou05"),
                  ("unsliced_i640_iou0.7", "unsliced_i640_iou07")]:
    cand = P2F / "reruns_unsliced" / sub
    if not cand.exists():
        cand = P2E / sub
    pf = cand / "predictions.json"
    if not pf.exists():
        print("MISSING", pf, flush=True)
        continue
    row = ev(pf)
    row.update(label=label, kind="unsliced", iou=None, capS=None)
    rows.append(row)
    print(f"{label}: AP50={row['AP50']} preds={row['preds']}", flush=True)

(P2F / "table_unsliced.json").write_text(json.dumps(rows, indent=2, default=str))
print("wrote table_unsliced.json", flush=True)