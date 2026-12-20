"""Phase 3A validation evaluation: run the same evaluator (maxDets [100,1000,3000],
stats at 3000) with breakdowns (per-source, size terciles, F1-optimal) on every
results/phase3a/predictions/*_val_*.json and print a compact row.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hieroglyph.detection.coco_eval import evaluate_coco_predictions

PRED_ROOT = Path(__file__).resolve().parent.parent / "results" / "phase3a" / "predictions"


def evaluate_one(pf: Path) -> dict:
    """Evaluate one predictions file with breakdowns; return a flat row dict."""
    meta_path = pf.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    r = evaluate_coco_predictions(pf, "val", include_breakdowns=True)
    cm = r.get("coco_metrics") or {}
    w = r.get("without_largest_pages") or {}
    f1 = r.get("f1_optimal_operating_point") or {}
    if not isinstance(f1, dict) or "threshold" not in f1:
        f1 = {}
    src = r.get("by_source") or {}
    terc = r.get("size_terciles") or {}
    return {
        "file": pf.name,
        "imgsz": meta.get("imgsz"),
        "weights_path": meta.get("weights_path"),
        "num_predictions": r.get("total_predictions"),
        "pages_at_max_dets_cap": r.get("pages_at_max_dets_cap"),
        "AP": cm.get("AP"),
        "AP50": cm.get("AP50"),
        "AP75": cm.get("AP75"),
        "AR_100": cm.get("AR_100"),
        "AR_1000": cm.get("AR_1000"),
        "AR_3000": cm.get("AR_3000"),
        "macro_per_page_ap50": r.get("macro_per_page_ap50"),
        "woL3_50_AP50": w.get("AP50"),
        "f1_threshold": f1.get("threshold"),
        "f1_precision": f1.get("precision"),
        "f1_recall": f1.get("recall"),
        "f1_f1": f1.get("f1"),
        "by_source": src,
        "size_terciles": terc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=None, help="specific prediction json paths")
    ap.add_argument("--out", type=Path, default=None, help="optional aggregate json")
    args = ap.parse_args()

    files = args.files or [str(p) for p in sorted(PRED_ROOT.glob("*_val_*.json"))]
    files = [Path(f) for f in files]
    files = [f for f in files if not f.name.endswith(".meta.json")]
    rows = []
    for pf in files:
        r = evaluate_one(pf)
        rows.append(r)
        print(f"\n=== {pf.name} (imgsz={r['imgsz']}) ===")
        print(f"  preds={r['num_predictions']} cap_pages={r['pages_at_max_dets_cap']}")
        print(f"  AP={r['AP']} AP50={r['AP50']} AP75={r['AP75']} AR100={r['AR_100']} AR1000={r['AR_1000']} AR3000={r['AR_3000']}")
        print(f"  macro={r['macro_per_page_ap50']} w/oL{{3,50}}={r['woL3_50_AP50']}")
        print(f"  F1opt threshold={r['f1_threshold']} P={r['f1_precision']} R={r['f1_recall']} F1={r['f1_f1']}")
        print(f"  by_source={json.dumps(r['by_source'], default=str)[:400]}")
        print(f"  size_terciles={json.dumps(r['size_terciles'], default=str)[:400]}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()