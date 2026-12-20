"""Run plain unsliced i640 iou0.7 (plain runs pass iou explicitly -> unaffected by per_call_iou)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hieroglyph.detection.yolo_runner import predict_unsliced_coco

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
out = ROOT / "results/phase2f/reruns_unsliced/unsliced_i640_iou07"
out.mkdir(parents=True, exist_ok=True)
predict_unsliced_coco(weights_path=W, split="val", conf=0.001, imgsz=640, max_det=3000,
                     iou=0.7, output_path=out / "predictions.json")
print("wrote", out / "predictions.json")