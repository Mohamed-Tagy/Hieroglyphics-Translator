"""Phase 4 Step 1 runtime verification + SAHI-2048 / SAHI-1536 inference.

Instruments ultralytics.YOLO.__call__ (= model.predict) so we can PROVE what
max_det / iou / conf / imgsz actually reach EVERY underlying slice prediction
call, independent of meta/config. Writes predictions + a runtime-verification
JSON. Scratch/probe dir; no old artifacts touched.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

WEIGHTS = REPO_ROOT / "models/yolo/yolo26s_a2_i640_nbs4_seed0/weights/best.pt"
GT = REPO_ROOT / "data/splits/pages_val.json"
PAGES = REPO_ROOT / "data/processed/pages"

CONFIGS = {
    "SAHI-2048": dict(slice_size=2048, overlap=0.2, slice_imgsz=768),
    "SAHI-1536": dict(slice_size=1536, overlap=0.2, slice_imgsz=768),
}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=None)
    args = ap.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)

    weights = args.weights or (
        REPO_ROOT / "models/yolo/yolo26s_a2_i640_nbs4_seed0/weights/best.pt"
    )

    from ultralytics import YOLO

    captured = []
    orig_yolo_call = YOLO.__call__

    def instrumented_yolo_call(self, *a, **kw):
        res = orig_yolo_call(self, *a, **kw)
        n = 0
        try:
            if isinstance(res, list):
                n = sum(len(r.boxes) for r in res if getattr(r, "boxes", None) is not None)
            elif res is not None and getattr(res, "boxes", None) is not None:
                n = len(res.boxes)
        except Exception:
            pass
        captured.append({"kwargs": dict(kw), "n_boxes": n})
        return res

    YOLO.__call__ = instrumented_yolo_call

    from hieroglyph.detection import sahi_infer

    report = {}
    for name, c in CONFIGS.items():
        captured.clear()
        t0 = time.perf_counter()
        preds, meta = sahi_infer.predict_sliced_coco(
            weights_path=weights,
            split="val",
            slice_size=c["slice_size"],
            overlap=c["overlap"],
            slice_imgsz=c["slice_imgsz"],
            postprocess_type="GREEDYNMM",
            match_metric="IOU",
            match_threshold=0.5,
            force_postprocess_type=True,
            conf=0.001,
            max_det=3000,
            per_call_max_det=3000,
            per_call_iou=0.5,
            output_path=root / f"{name}_predictions.json",
            device="cuda:0",
            gt_path=GT,
            pages_root=PAGES,
        )
        elapsed = time.perf_counter() - t0

        # What actually reached model.predict
        kw_sets = [c2["kwargs"] for c2 in captured]
        max_dets = {kw.get("max_det", "<NOT PASSED>") for kw in kw_sets}
        ious = {kw.get("iou", "<NOT PASSED>") for kw in kw_sets}
        confs = {kw.get("conf", "<NOT PASSED>") for kw in kw_sets}
        imgszs = {kw.get("imgsz", "<NOT PASSED>") for kw in kw_sets}

        report[name] = {
            "config": c,
            "requested": {
                "conf": 0.001,
                "postprocess_type": "GREEDYNMM",
                "match_metric": "IOU",
                "match_threshold": 0.5,
                "force_postprocess_type": True,
                "per_call_iou": 0.5,
                "per_call_max_det": 3000,
            },
            "meta_effective": {
                "effective_postprocess_type": meta.get("effective_postprocess_type"),
                "effective_match_metric": meta.get("effective_match_metric"),
                "effective_match_threshold": meta.get("effective_match_threshold"),
                "per_call_iou": meta.get("per_call_iou"),
                "per_call_max_det": meta.get("per_call_max_det"),
            },
            "runtime_kwargs": {
                "n_yolo_predict_calls": len(captured),
                "max_det_values": sorted([str(x) for x in max_dets]),
                "iou_values": sorted([str(x) for x in ious]),
                "conf_values": sorted([str(x) for x in confs]),
                "imgsz_values": sorted([str(x) for x in imgszs]),
            },
            "total_predictions": len(preds),
            "runtime_per_page_sec": meta.get("runtime_per_page_sec"),
            "seconds_total": round(elapsed, 2),
        }
        print(f"\n=== {name} ===")
        print(f"  yolo.predict calls: {len(captured)}")
        print(f"  actual max_det per call: {report[name]['runtime_kwargs']['max_det_values']}")
        print(f"  actual iou per call:     {report[name]['runtime_kwargs']['iou_values']}")
        print(f"  actual conf per call:    {report[name]['runtime_kwargs']['conf_values']}")
        print(f"  actual imgsz per call:   {report[name]['runtime_kwargs']['imgsz_values']}")
        print(f"  effective pp: {meta.get('effective_postprocess_type')}/{meta.get('effective_match_metric')}"
              f" thr={meta.get('effective_match_threshold')}")
        print(f"  preds={len(preds)}  {elapsed:.1f}s ({meta.get('runtime_per_page_sec')}s/page)")

    (root / "runtime_verification.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {root/'runtime_verification.json'}")


if __name__ == "__main__":
    main()