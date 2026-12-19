"""Build the Phase 2f table (core metrics, no teriles) robustly (None-safe)."""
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

for label, sub in [("unsliced_i768_iou0.5", "unsliced_i768_iou05"),
                  ("unsliced_i640_iou0.5", "unsliced_i640_iou05"),
                  ("unsliced_i640_iou0.7", "unsliced_i640_iou07")]:
    cand = P2F / "reruns_unsliced" / sub
    if not cand.exists():
        cand = P2E / sub
    pf = cand / "predictions.json"
    if not pf.exists():
        continue
    row = ev(pf)
    row.update(label=label, kind="unsliced", iou=None, capS=None)
    rows.append(row)

def f(v, n=4):
    return "  None" if v is None else f"{v:.{n}f}"

print(f"{'label':30s} {'AP':>7} {'AP50':>7} {'macro':>7} {'w/oL':>7} {'AR3k':>6} {'preds':>6} {'iou':>4} {'capS':>4}")
for r in rows:
    print(f"{r['label']:30s} {f(r['AP']):>7} {f(r['AP50']):>7} {f(r['macro']):>7} {f(r['woL']):>7} "
          f"{f(r['AR3k'],2):>6} {r['preds']:6d} {str(r['iou']):>4} {str(r['capS']):>4}", flush=True)
(P2F / "table_direct.json").write_text(json.dumps(rows, indent=2, default=str))
print("wrote", P2F / "table_direct.json")