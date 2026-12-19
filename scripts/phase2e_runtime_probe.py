"""Phase 2e (1) — RUNTIME instrumentation (robust): patch ultralytics.YOLO.__call__ globally.

Records every real kwargs dict reaching YOLO.__call__ (= model.predict) during the
REAL sahi_infer.predict_sliced_coco path (force_postprocess_type=True), plus the number
of boxes in each result. This proves what max_det/conf/iou/imgsz actually reach the model
per slice-call. New dir only, no old artifacts, no code modification.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

WEIGHTS = REPO_ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--slice-size", type=int, default=2048)
    ap.add_argument("--overlap", type=float, default=0.2)
    args = ap.parse_args()

    root = args.root or (REPO_ROOT / "results/phase2e" / time.strftime("20261219_%H%M%S"))
    root.mkdir(parents=True, exist_ok=True)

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

    import torch
    from hieroglyph.detection import sahi_infer

    t0 = time.perf_counter()
    preds, meta = sahi_infer.predict_sliced_coco(
        weights_path=WEIGHTS, split="val",
        slice_size=args.slice_size, overlap=args.overlap, slice_imgsz=640,
        postprocess_type="GREEDYNMM", match_metric="IOU", match_threshold=0.5,
        force_postprocess_type=True, conf=0.001, max_det=3000,
        output_path=root / "probe_predictions.json",
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        gt_path=REPO_ROOT / "data/splits/pages_val.json",
        pages_root=REPO_ROOT / "data/processed/pages",
    )
    elapsed = time.perf_counter() - t0

    print(f"\n=== YOLO.__call__ invocations: {len(captured)} ===")
    for i, c in enumerate(captured):
        kw = c["kwargs"]
        print(f"call {i}: n_boxes={c['n_boxes']}")
        for k in ("max_det", "conf", "iou", "imgsz", "device", "verbose"):
            print(f"   {k} = {kw.get(k, '<NOT PASSED -> ultralytics default>')}")

    out = {
        "slice_size": args.slice_size, "overlap": args.overlap,
        "sahi_infer_max_det_arg": 3000,
        "n_yolo_calls": len(captured),
        "yolo_calls": captured,
        "max_det_passed": any("max_det" in c["kwargs"] for c in captured),
        "iou_passed": any("iou" in c["kwargs"] for c in captured),
        "effective_max_det": sorted({str(c["kwargs"].get("max_det")) for c in captured}),
        "effective_conf": sorted({str(c["kwargs"].get("conf")) for c in captured}),
        "effective_iou": sorted({str(c["kwargs"].get("iou")) for c in captured}),
        "effective_imgsz": sorted({str(c["kwargs"].get("imgsz")) for c in captured}),
        "output_pred_count": len(preds),
        "runtime_sec": round(elapsed, 2),
    }
    (root / "runtime_maxdet_probe.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\nWrote {root/'runtime_maxdet_probe.json'}")


if __name__ == "__main__":
    main()