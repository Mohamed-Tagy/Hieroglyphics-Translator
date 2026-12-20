"""Phase 2f diag 3 — per-slice raw counts with/without iou injection on page 3 (1 slice).

Compare:
  (a) SAHI per-slice RAW (perform_batch_inference, no merge) with iou NOT injected (default 0.5)
  (b) SAHI per-slice RAW with iou=0.7 injected
  (c) plain unsliced 640 iou 0.5 / 0.7
Counts should be ~equal for the whole page if input matches; a large gap indicates the
injection is corrupting, not just changing NMS.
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
PAGE_ID = 3

pages = json.loads((splits_dir() / "pages_val.json").read_text())
img = next(i for i in pages["images"] if i["id"] == PAGE_ID)
img_path = processed_dir() / "pages" / img["file_name"]
print(f"page {PAGE_ID}: {img['width']}x{img['height']}")

# plain unsliced
for iou in (0.5, 0.7):
    p = predict_unsliced_coco(weights_path=WEIGHTS, split="val", conf=0.001, imgsz=640,
                             max_det=3000, iou=iou)
    print(f"plain unsliced 640 iou={iou}: page3={len([x for x in p if x['image_id']==PAGE_ID])}")

# SAHI per-slice raw via perform_batch_inference, with controlled iou injected into YOLO
from sahi.models.ultralytics import UltralyticsDetectionModel
from ultralytics import YOLO

arr = np.array(Image.open(img_path).convert("RGB"))


def sahi_raw_slice(iou_to_inject):
    um = UltralyticsDetectionModel(model_path=str(WEIGHTS), confidence_threshold=0.001,
                                   device="cuda:0", image_size=640)
    yolo = um.model
    orig = YOLO.__call__
    def patched(self, *a, **kw):
        if iou_to_inject is not None:
            kw["iou"] = iou_to_inject
        kw["max_det"] = 3000
        return orig(self, *a, **kw)
    YOLO.__call__ = patched
    try:
        res = um.perform_batch_inference([arr])
    finally:
        YOLO.__call__ = orig
    return sum(len(r.object_prediction_list) for r in res if r.object_prediction_list)


print(f"SAHI page3 per-slice RAW iou-not-injected(default0.5): {sahi_raw_slice(None)}")
print(f"SAHI page3 per-slice RAW iou=0.7 injected:            {sahi_raw_slice(0.7)}")
print(f"SAHI page3 per-slice RAW iou=0.5 injected:            {sahi_raw_slice(0.5)}")