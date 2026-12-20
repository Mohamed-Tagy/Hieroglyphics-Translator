"""Phase 3A validation inference: plain full-page, conf 0.001, iou 0.5, max_det 3000,
inference imgsz in {512,640,768,1024}, val split only, new filenames under results/phase3a/."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hieroglyph.detection.yolo_runner import predict_unsliced_coco

OUT_ROOT = Path(__file__).resolve().parent.parent / "results" / "phase3a" / "predictions"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[512, 640, 768, 1024])
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--max-det", type=int, default=3000)
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for imgsz in args.imgsz:
        out = OUT_ROOT / f"{args.model_tag}_val_i{imgsz}_conf0.001_iou0.5_maxdet3000.json"
        if out.exists():
            print(f"SKIP (exists): {out}")
            continue
        t0 = time.time()
        preds = predict_unsliced_coco(
            weights_path=args.weights,
            split=args.split,
            conf=args.conf,
            imgsz=imgsz,
            max_det=args.max_det,
            output_path=out,
            iou=args.iou,
            mode="map",
            model_name=args.model_tag,
            seed=0,
        )
        dt = time.time() - t0
        meta = {
            "weights_path": str(args.weights.resolve()),
            "model": args.model_tag,
            "split": args.split,
            "mode": "map",
            "conf": args.conf,
            "iou": args.iou,
            "max_det": args.max_det,
            "imgsz": imgsz,
            "num_predictions": len(preds),
            "inference_seconds": round(dt, 2),
            "runtime_per_page_seconds": round(dt / 10, 3),
        }
        out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"DONE {out.name}: {len(preds)} preds in {dt:.1f}s")


if __name__ == "__main__":
    main()