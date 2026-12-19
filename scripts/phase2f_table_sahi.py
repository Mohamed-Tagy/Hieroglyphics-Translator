"""Evaluate ONLY the 4 new SAHI iou re-runs (core metrics). Write partial JSON."""
import json
import sys
from pathlib import Path

from hieroglyph.detection.coco_eval import evaluate_coco_predictions

ROOT = Path(__file__).resolve().parents[1]
P2F = ROOT / "results/phase2f"


def ev(pf):
    r = evaluate_coco_predictions(pf, "val", include_breakdowns=False)
    cm = r.get("coco_metrics") or {}
    w = r.get("without_largest_pages") or {}
    return dict(AP=cm.get("AP"), AP50=cm.get("AP50"), macro=r.get("macro_per_page_ap50"),
                woL=w.get("AP50"), AR3k=cm.get("AR_3000"), preds=r.get("total_predictions"))


rows = []
for d in sorted((P2F / "rerun_iou_20261219").iterdir()):
    if not d.is_dir():
        continue
    pf = d / "predictions.json"
    if not pf.exists():
        continue
    rm = json.loads((d / "run_meta.json").read_text())
    row = ev(pf)
    row.update(label=d.name, kind="sahi", iou=rm.get("per_call_iou"), capS=rm.get("slices_hit_per_call_cap"))
    rows.append(row)
    print(f"{d.name}: AP50={row['AP50']} preds={row['preds']}", flush=True)

(P2F / "table_sahi_only.json").write_text(json.dumps(rows, indent=2, default=str))
print("wrote table_sahi_only.json", flush=True)