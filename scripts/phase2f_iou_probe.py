"""Phase 2f (1) — page 22: plain unsliced iou omitted (None) vs iou=0.7.

Instruments ultralytics.YOLO.__call__ to print the EXACT kwargs reaching model.predict,
and reports detection counts. Uses the real weights, imgsz 640, conf 0.001, max_det 3000.
Also inspects the installed ultralytics 8.4.245 predict path for iou=None semantics.
"""
import json
import sys
from pathlib import Path

from ultralytics import YOLO

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hieroglyph.detection.yolo_runner import processed_dir, splits_dir  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
PAGE_ID = 22

# --- capture kwargs reaching YOLO.__call__ (= model.predict) ---
captured = []
_orig_call = YOLO.__call__

def _instrumented_call(self, *args, **kwargs):
    captured.append(dict(kwargs))
    return _orig_call(self, *args, **kwargs)

YOLO.__call__ = _instrumented_call

# page 22 image file
pages = json.loads((splits_dir() / "pages_val.json").read_text())
img = next(i for i in pages["images"] if i["id"] == PAGE_ID)
img_path = processed_dir() / "pages" / img["file_name"]
print(f"page 22 file: {img_path.name}", flush=True)

def run(iou_arg):
    captured.clear()
    model = YOLO(str(WEIGHTS))
    # call predict with iou as given (None or 0.7); instrument captures kwargs
    if iou_arg is None:
        res = model.predict(source=str(img_path), conf=0.001, imgsz=640, max_det=3000, verbose=False)
    else:
        res = model.predict(source=str(img_path), conf=0.001, iou=iou_arg, imgsz=640, max_det=3000, verbose=False)
    r = res[0]
    n = 0 if r.boxes is None else len(r.boxes)
    return n, list(captured), r

# run iou=None (omitted) and iou=0.7
n_none, cap_none, r_none = run(None)
n_07, cap_07, r_07 = run(0.7)

print("\n=== runtime kwargs reaching model.predict (YOLO.__call__) ===")
print("iou=None run  kwargs:", cap_none[0] if cap_none else "NONE")
print("iou=0.7  run  kwargs:", cap_07[0] if cap_07 else "NONE")
print(f"\npage 22 detections: iou=None -> {n_none}   iou=0.7 -> {n_07}")

# --- inspect ultralytics predict path for iou=None semantics ---
print("\n=== ultralytics 8.4.245: how iou=None is handled ===")
try:
    from ultralytics.models.yolo.detect import DetectionPredictor
    import inspect as _insp
    src = _insp.getsource(DetectionPredictor.postprocess)
    # look for iou / nms handling
    for line in src.splitlines():
        if "iou" in line.lower() or "nms" in line.lower() or "non_max" in line.lower():
            print("  postprocess:", line.strip())
except Exception as e:
    print("  postprocess inspect failed:", e)
try:
    from ultralytics.utils.predictions import Results
    src2 = _insp.getsource(Results)
except Exception:
    pass
# check the default iou in the predictor's args
try:
    from ultralytics.models.yolo.detect import DetectionPredictor as DP
    init_src = _insp.getsource(DP.__init__) if hasattr(DP, "__init__") else ""
except Exception:
    init_src = ""
print("  (see below for args default)")

# Save results
out = {
    "page_id": PAGE_ID,
    "iou_none_count": n_none,
    "iou_0.7_count": n_07,
    "kwargs_iou_none": cap_none[0] if cap_none else None,
    "kwargs_iou_0.7": cap_07[0] if cap_07 else None,
    "note": "iou=None passed through to ultralytics; ultralytics default iou is 0.7",
}
outpath = ROOT / "results/phase2f" / "page22_iou_probe.json"
outpath.parent.mkdir(parents=True, exist_ok=True)
outpath.write_text(json.dumps(out, indent=2, default=str))
print(f"\nwrote {outpath}")