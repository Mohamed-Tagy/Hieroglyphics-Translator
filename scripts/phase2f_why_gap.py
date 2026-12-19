"""Phase 2f (3b) — WHY does SAHI 2048 raw < plain unsliced 640 on small pages?

Tests whether the gap is the postprocess merge or the per-slice input, by comparing,
on page 42 (1 slice, 1243x2005):
  (a) SAHI per-slice RAW via perform_batch_inference (no merge) 
  (b) plain unsliced 640 iou 0.7 max_det 3000
  (c) SAHI 2048 via get_sliced_prediction with GREEDYNMM 0.99 (what the equivalence script used)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from hieroglyph.detection.yolo_runner import processed_dir, splits_dir, predict_unsliced_coco

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
PAGE_ID = 42

pages = json.loads((splits_dir() / "pages_val.json").read_text())
img = next(i for i in pages["images"] if i["id"] == PAGE_ID)
img_path = processed_dir() / "pages" / img["file_name"]
print(f"page {PAGE_ID}: {img['width']}x{img['height']}")

# plain unsliced 640 iou 0.7
unsliced = predict_unsliced_coco(
    weights_path=WEIGHTS, split="val", conf=0.001, imgsz=640, max_det=3000, iou=0.7
)
n_unsliced = len([p for p in unsliced if p["image_id"] == PAGE_ID])
print(f"plain unsliced 640 iou0.7 maxdet3000: {n_unsliced}")

# SAHI per-slice RAW (no merge) via the SAHI ultralytics model directly
from sahi.models.ultralytics import UltralyticsDetectionModel

um = UltralyticsDetectionModel(
    model_path=str(WEIGHTS), confidence_threshold=0.001, device="cuda:0", image_size=640
)
arr = np.array(Image.open(img_path).convert("RGB"))
# whole page as a single slice, no merge
res_list = um.perform_batch_inference([arr])
n_raw = sum(len(r.object_prediction_list) for r in res_list if r.object_prediction_list)
print(f"SAHI per-slice RAW (perform_batch_inference, no merge): {n_raw}")

# SAHI via get_sliced_prediction with GREEDYNMM match_threshold 0.99 (the equivalence config)
from sahi.predict import get_sliced_prediction

res = get_sliced_prediction(
    str(img_path), um, slice_height=2048, slice_width=2048,
    overlap_height_ratio=0.2, overlap_width_ratio=0.2,
    postprocess_type="GREEDYNMM", postprocess_match_threshold=0.99,
)
n_merged = len(res.object_prediction_list)
print(f"SAHI 2048 GREEDYNMM thr0.99 (merged): {n_merged}")

print("\nSummary page42: unsliced=%d  sahi_raw_nomerge=%d  sahi_merged_0.99=%d" % (n_unsliced, n_raw, n_merged))