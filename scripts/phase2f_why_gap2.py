"""Phase 2f (3c) — isolate the SAHI-vs-unsliced gap on page 42 (1 slice).

Determines whether the gap is (i) the postprocess merge (try thr=1.1 = never merge),
(ii) per-slice iou (0.5 vs 0.7), or (iii) something structural.
Compares on page 42 (1243x2005, 1 slice at 2048):
  plain unsliced 640 with iou 0.5 / 0.7 / 0.9
  SAHI 2048 GREEDYNMM thr 0.99 / thr 1.1 (never merge)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hieroglyph.detection.yolo_runner import processed_dir, splits_dir, predict_unsliced_coco
from hieroglyph.detection.sahi_infer import predict_sliced_coco

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
PAGE_ID = 42

pages = json.loads((splits_dir() / "pages_val.json").read_text())
img = next(i for i in pages["images"] if i["id"] == PAGE_ID)
img_path = processed_dir() / "pages" / img["file_name"]
print(f"page {PAGE_ID}: {img['width']}x{img['height']}\n")

print("plain unsliced 640 (per iou):")
for iou in (0.5, 0.7, 0.9):
    p = predict_unsliced_coco(weights_path=WEIGHTS, split="val", conf=0.001, imgsz=640,
                             max_det=3000, iou=iou)
    print(f"  iou={iou}: {len([x for x in p if x['image_id']==PAGE_ID])}")

print("\nSAHI 2048 GREEDYNMM (per match_threshold, per_call_iou 0.7, per_call_max_det 3000):")
for thr in (0.99, 1.1):
    p, meta = predict_sliced_coco(
        weights_path=WEIGHTS, split="val", slice_size=2048, overlap=0.2, slice_imgsz=640,
        conf=0.001, max_det=3000, per_call_max_det=3000, per_call_iou=0.7,
        match_threshold=thr, output_path=None,
    )
    print(f"  thr={thr} (pp={meta['effective_postprocess_type']}): page42={len([x for x in p if x['image_id']==PAGE_ID])} total={len(p)}")