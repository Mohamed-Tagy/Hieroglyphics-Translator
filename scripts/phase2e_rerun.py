"""Phase 2e (3) — re-run with per_call_max_det=3000 forced, new filenames.

Configs: SAHI 2048/0.2, 1536/0.2, 1024/0.2, 768/0.2 (forced GREEDYNMM/IOU/0.5,
slice imgsz 640, conf 0.001, max_det 3000, per_call_max_det 3000);
plus plain unsliced 640/768 iou 0.5/0.6 (no SAHI, so unaffected by the SAHI per-call cap).
All evaluated with the same evaluator. New timestamped dir; nothing overwritten.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

WEIGHTS = REPO_ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"


def evaluate(preds_json: Path) -> dict:
    from hieroglyph.detection.coco_eval import evaluate_coco_predictions

    r = evaluate_coco_predictions(preds_json, "val", include_breakdowns=True)
    cm = r.get("coco_metrics") or {}
    w = r.get("without_largest_pages") or {}
    wm = w.get("macro_per_page_ap50") or {}
    return {
        "AP": cm.get("AP"), "AP50": cm.get("AP50"),
        "macro_per_page_ap50": r.get("macro_per_page_ap50"),
        "AP50_without_largest": w.get("AP50"),
        "AR_maxDets3000": cm.get("AR_3000"),
        "total_predictions": r.get("total_predictions"),
        "pages_at_max_dets_cap": r.get("pages_at_max_dets_cap") or r.get("pages_hit_max_det"),
        "macro_without_largest": wm.get("macro_per_page_ap50"),
    }


def run_sahi(cfg_id: str, ss: int, ov: float, root: Path) -> dict:
    d = root / cfg_id
    d.mkdir(parents=True, exist_ok=True)
    out = d / "predictions.json"
    cmd = [
        sys.executable, str(REPO_ROOT / "scripts/predict_sahi.py"),
        str(WEIGHTS), "--split", "val",
        "--slice-size", str(ss), "--overlap", str(ov), "--slice-imgsz", "640",
        "--postprocess-type", "GREEDYNMM", "--match-metric", "IOU", "--match-threshold", "0.5",
        "--conf", "0.001", "--max-det", "3000",
        "--per-call-max-det", "3000",
        "--output", str(out),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return {"cfg_id": cfg_id, "status": "FAILED", "error": (proc.stderr or proc.stdout)[-500:]}
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    m = evaluate(out)
    m.update({"cfg_id": cfg_id, "kind": "sahi", "slice_size": ss, "overlap": ov,
              "per_call_max_det": meta.get("per_call_max_det"),
              "slices_hit_per_call_cap": meta.get("slices_hit_per_call_cap"),
              "max_boxes_in_any_slice_call": meta.get("max_boxes_in_any_slice_call"),
              "pages_hit_max_det_b": meta.get("pages_hit_max_det"),
              "runtime_sec": round(elapsed, 2), "status": "OK"})
    return m


def run_unsliced(cfg_id: str, imgsz: int, iou: float, root: Path) -> dict:
    from hieroglyph.detection.yolo_runner import predict_unsliced_coco

    d = root / cfg_id
    d.mkdir(parents=True, exist_ok=True)
    out = d / "predictions.json"
    t0 = time.perf_counter()
    try:
        predict_unsliced_coco(weights_path=WEIGHTS, split="val", conf=0.001,
                             imgsz=imgsz, max_det=3000, output_path=out, iou=iou)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            return {"cfg_id": cfg_id, "status": "SKIPPED_OOM"}
        raise
    elapsed = time.perf_counter() - t0
    m = evaluate(out)
    m.update({"cfg_id": cfg_id, "kind": "unsliced", "imgsz": imgsz, "iou": iou,
              "runtime_sec": round(elapsed, 2), "status": "OK"})
    return m


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None)
    args = ap.parse_args()
    root = args.root or (REPO_ROOT / "results/phase2e" / ("rerun" + time.strftime("_20261219_%H%M%S")))
    root.mkdir(parents=True, exist_ok=True)

    rows = []
    for ss in (2048, 1536, 1024, 768):
        rows.append(run_sahi(f"sahi_s{ss}_o0.2", ss, 0.2, root))
    for imgsz in (640, 768):
        for iou in (0.5, 0.6):
            rows.append(run_unsliced(f"unsliced_i{imgsz}_iou{str(iou).replace('.','')}", imgsz, iou, root))

    (root / "rerun_summary.json").write_text(json.dumps({"root": str(root), "rows": rows}, indent=2, default=str))
    print(f"Wrote {root/'rerun_summary.json'}")
    for r in rows:
        if r["status"] == "OK":
            print(f"{r['cfg_id']}: AP50={r['AP50']:.4f} macro={r['macro_per_page_ap50']:.4f} "
                  f"preds={r['total_predictions']} slices_cap={r.get('slices_hit_per_call_cap')}")


if __name__ == "__main__":
    main()