"""Phase 2f diag 2 — isolate WHICH injection breaks SAHI.

Compare, SAHI 2048/0.2 val:
  (A) baseline: current sahi_infer with per_call_iou NOT injected (monkeypatch injection off),
      only per_call_max_det injected  -> expect ~14181 / AP50 0.498 (matches 2e)
  (B) per_call_max_det only (iou injection disabled via a flag)
  (C) per_call_max_det + per_call_iou=0.7 -> currently 6871 / 0.096 (bad)

To force (A)/(B) we temporarily disable the iou injection by monkeypatching the patched
__call__ to skip iou. Simpler: run with per_call_iou=None which should skip setting iou.
But my patch sets kw['iou']=None if None... Let me check the patch: it sets kw['iou']=per_call_iou
unconditionally. So None would inject iou=None. Test that.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hieroglyph.detection.sahi_infer import predict_sliced_coco
from hieroglyph.detection.coco_eval import evaluate_coco_predictions

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
OUT = ROOT / "results/phase2f/diag2"
OUT.mkdir(parents=True, exist_ok=True)


def run(tag, **kwargs):
    p, meta = predict_sliced_coco(
        weights_path=WEIGHTS, split="val", slice_size=2048, overlap=0.2, slice_imgsz=640,
        conf=0.001, max_det=3000, per_call_max_det=3000, output_path=None, **kwargs,
    )
    tf = OUT / f"{tag}_preds.json"
    tf.write_text(json.dumps(p))
    r = evaluate_coco_predictions(tf, "val", include_breakdowns=False)
    cm = r.get("coco_metrics") or {}
    print(f"{tag:34s} total={meta.get('total_predictions'):6d} AP50={cm.get('AP50'):.4f} "
          f"per_call_iou={meta.get('per_call_iou')} iou_meta={meta.get('iou')}", flush=True)


print("=== injection isolation (SAHI 2048/0.2) ===")
run("maxdet_only_pciou_None", per_call_iou=None)       # does None still inject iou=None?
run("maxdet_only_no_pciou_kwarg")                        # omit per_call_iou -> default 0.7
# To truly get max_det-only we need the injection to skip iou. Test by passing a value and
# also test per_call_iou=0.7 vs 0.5 vs None results above.