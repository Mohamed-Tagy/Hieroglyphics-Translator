"""Phase 2f (4) — re-run SAHI 2048/0.2 and 1536/0.2, each with per_call_iou 0.7 and 0.5.

New filenames under results/phase2f/rerun_iou/. Forced GREEDYNMM/IOU/0.5 (postprocess),
slice imgsz 640, conf 0.001, per_call_max_det 3000. per_call_iou varies {0.7, 0.5}.
Each config writes its own .meta.json recording the effective per-call iou/max_det.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hieroglyph.detection.sahi_infer import predict_sliced_coco

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
OUT = ROOT / "results/phase2f/rerun_iou_20261219"  # fresh: does not overwrite any 2f artifact
OUT.mkdir(parents=True, exist_ok=True)

CONFIGS = [
    ("sahi_s2048_o0.2_iou0.7", 2048, 0.2, 0.7),
    ("sahi_s2048_o0.2_iou0.5", 2048, 0.2, 0.5),
    ("sahi_s1536_o0.2_iou0.7", 1536, 0.2, 0.7),
    ("sahi_s1536_o0.2_iou0.5", 1536, 0.2, 0.5),
]

summary = {}
for name, ss, ov, iou in CONFIGS:
    t0 = time.perf_counter()
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    preds, meta = predict_sliced_coco(
        weights_path=WEIGHTS, split="val", slice_size=ss, overlap=ov, slice_imgsz=640,
        conf=0.001, max_det=3000, per_call_max_det=3000, per_call_iou=iou,
        postprocess_type="GREEDYNMM", match_metric="IOU", match_threshold=0.5,
        force_postprocess_type=True,
        output_path=d / "predictions.json",
    )
    dt = time.perf_counter() - t0
    meta["run_seconds"] = round(dt, 2)
    # write a consolidated meta alongside predictions for clarity
    (d / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    summary[name] = {
        "slice_size": ss, "overlap": ov, "per_call_iou": iou,
        "per_call_max_det": meta.get("per_call_max_det"),
        "total_predictions": meta.get("total_predictions"),
        "slices_hit_per_call_cap": meta.get("slices_hit_per_call_cap"),
        "pages_hit_max_det": meta.get("pages_hit_max_det"),
        "runtime_sec": round(dt, 2),
        "dir": str(d),
    }
    print(f"{name}: preds={meta.get('total_predictions')} slices_cap={meta.get('slices_hit_per_call_cap')} "
          f"pagesB={meta.get('pages_hit_max_det')} {dt:.1f}s", flush=True)

(OUT / "rerun_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print("wrote", OUT / "rerun_summary.json")