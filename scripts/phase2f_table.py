"""Phase 2f (5) — evaluate the 4 SAHI iou re-runs + reuse unsliced baselines, build the table.

SAHI re-runs (per_call_iou 0.7/0.5, per_call_max_det 3000): results/phase2f/rerun_iou/*.
Unsliced baselines (plain runs pass iou explicitly -> unaffected by per_call_iou; verified
by reading predict_unsliced_coco source which forwards iou=iou to model.predict):
  - i768 iou0.5, i640 iou0.5, i640 iou0.7 from Phase 2e rerun (results/phase2e/rerun_.../unsliced_*).

Writes results/phase2f/table.json with the one table + per-source + tercile for best rows.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hieroglyph.detection.coco_eval import evaluate_coco_predictions

ROOT = Path(__file__).resolve().parents[1]
P2F = ROOT / "results/phase2f"
P2E_RERUN = ROOT / "results/phase2e/rerun_20261219_055143"


def eval_pred_file(p: Path, label: str, with_terciles: bool = True):
    r = evaluate_coco_predictions(p, "val", include_breakdowns=True)
    cm = r.get("coco_metrics") or {}
    w = r.get("without_largest_pages") or {}
    terc = r.get("by_size_tercile") or {}
    return {
        "label": label,
        "AP": cm.get("AP"), "AP50": cm.get("AP50"),
        "macro_per_page_ap50": r.get("macro_per_page_ap50"),
        "AP50_without_largest": w.get("AP50"),
        "AR_maxDets3000": cm.get("AR_3000"),
        "total_predictions": r.get("total_predictions"),
        "pages_at_max_dets_cap": r.get("pages_at_max_dets_cap") or r.get("pages_hit_max_det"),
        "AP50_small_tercile": terc.get("small", {}).get("AP50") if with_terciles else None,
        "AP50_medium_tercile": terc.get("medium", {}).get("AP50") if with_terciles else None,
        "AP50_large_tercile": terc.get("large", {}).get("AP50") if with_terciles else None,
    }


def main():
    import sys as _sys
    with_terciles = "--no-terciles" not in _sys.argv
    rows = []
    # SAHI re-runs
    for d in sorted((P2F / "rerun_iou_20261219").iterdir()):
        if not d.is_dir():
            continue
        pf = d / "predictions.json"
        if not pf.exists():
            continue
        rm = json.loads((d / "run_meta.json").read_text()) if (d / "run_meta.json").exists() else {}
        row = eval_pred_file(pf, d.name, with_terciles=with_terciles)
        row["slice_size"] = rm.get("slice_size")
        row["overlap"] = rm.get("overlap")
        row["per_call_iou"] = rm.get("per_call_iou")
        row["per_call_max_det"] = rm.get("per_call_max_det")
        row["slices_hit_per_call_cap"] = rm.get("slices_hit_per_call_cap")
        row["pages_hit_per_call_cap"] = rm.get("pages_hit_per_call_cap")
        row["runtime_per_page_sec"] = rm.get("runtime_per_page_sec")
        row["runtime_sec"] = rm.get("run_seconds")
        rows.append(row)

    # unsliced baselines (reuse from 2e rerun; plain runs pass iou explicitly -> unaffected)
    unsliced_map = {
        "unsliced_i768_iou0.5": "unsliced_i768_iou05",
        "unsliced_i640_iou0.5": "unsliced_i640_iou05",
        "unsliced_i640_iou0.7": None,  # not in the 2e rerun (only 05/06); skip or mark
    }
    for label, sub in unsliced_map.items():
        if sub is None:
            continue
        cand = P2E_RERUN / sub
        pf = cand / "predictions.json"
        if not pf.exists():
            continue
        row = eval_pred_file(pf, label, with_terciles=with_terciles)
        row["kind"] = "unsliced"
        rows.append(row)

    (P2F / "table.json").write_text(json.dumps(rows, indent=2, default=str))
    # print a compact table
    print(f"{'label':34s} {'AP':>6} {'AP50':>6} {'macro':>6} {'w/oL':>6} {'AR3k':>5} {'preds':>6} {'iou':>4} {'capS':>4} {'rt/pg':>6}")
    for r in rows:
        iou = r.get("per_call_iou") or (0.7 if "iou0.7" in r["label"] else 0.5 if "iou0.5" in r["label"] else "?")
        print(f"{r['label']:34s} {r['AP']:6.4f} {r['AP50']:6.4f} {r['macro_per_page_ap50']:6.4f} "
              f"{r['AP50_without_largest']:6.4f} {r['AR_maxDets3000']:5.2f} {r['total_predictions']:6d} "
              f"{str(iou):>4} {str(r.get('slices_hit_per_call_cap','')):>4} {str(r.get('runtime_per_page_sec','')):>6}")
    print(f"\nwrote {P2F/'table.json'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()