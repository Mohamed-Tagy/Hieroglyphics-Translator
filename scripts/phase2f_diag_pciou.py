"""Phase 2f diagnostic — does injecting per_call_iou change SAHI raw counts / AP?

Controlled: SAHI 2048/0.2 on val, three ways, compare total preds + per-page counts for
pages 3, 20, 42 and full AP50:
  (a) no per_call_iou (legacy 2e behavior: iou not injected -> Ultralytics default 0.5)
  (b) per_call_iou=0.5 (explicit inject 0.5)
  (c) per_call_iou=0.7 (explicit inject 0.7)
If (a)==(b) but (c) differs, the injection at 0.5 is neutral and 0.7 changes raw.
If (a)!=(b), the injection itself (even neutral value) is perturbing -> bug in injection.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hieroglyph.detection.sahi_infer import predict_sliced_coco
from hieroglyph.detection.coco_eval import evaluate_coco_predictions

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
OUT = ROOT / "results/phase2f/diag"
OUT.mkdir(parents=True, exist_ok=True)


def run(tag, **kwargs):
    p, meta = predict_sliced_coco(
        weights_path=WEIGHTS, split="val", slice_size=2048, overlap=0.2, slice_imgsz=640,
        conf=0.001, max_det=3000, per_call_max_det=3000, output_path=None, **kwargs,
    )
    r = evaluate_coco_predictions(__import__("io").StringIO(json.dumps(p)), "val",
                                 include_breakdowns=False) if False else None
    # evaluate by writing temp file
    tf = OUT / f"{tag}_preds.json"
    tf.write_text(json.dumps(p))
    r = evaluate_coco_predictions(tf, "val", include_breakdowns=False)
    cm = r.get("coco_metrics") or {}
    per_page = r.get("per_page_ap50") or {}
    p3 = per_page.get(3) if isinstance(per_page, dict) else None
    print(f"{tag:28s} total={meta.get('total_predictions'):6d} AP50={cm.get('AP50'):.4f} "
          f"per_call_iou={meta.get('per_call_iou')} iou_meta={meta.get('iou')} "
          f"page3_AP50={p3}", flush=True)
    return meta, cm


print("=== controlled SAHI 2048/0.2 per_call_iou test ===")
run("a_no_pciou")  # no per_call_iou kwarg -> default None (legacy)
run("b_pciou_0.5", per_call_iou=0.5)
run("c_pciou_0.7", per_call_iou=0.7)