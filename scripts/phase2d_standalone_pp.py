"""Phase 2d — standalone postprocess control on raw unsliced-640 detections.

Applies SAHI GREEDYNMM/IOU/0.5 and NMS/IOU/0.7 postprocess to the RAW unsliced-640
(detections before postprocess, conf 0.001, max_det 3000) and evaluates with the
same evaluator. Flat JSON list format (as the evaluator expects). New dir only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from sahi import AutoDetectionModel  # noqa: E402
from sahi.postprocess.combine import GreedyNMMPostprocess, NMSPostprocess  # noqa: E402
from sahi.predict import get_prediction  # noqa: E402

WEIGHTS = REPO_ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
PAGES_VAL = REPO_ROOT / "data/splits/pages_val.json"
PAGES_ROOT = REPO_ROOT / "data/processed/pages"
CONF, MAX_DET = 0.001, 3000


def load_pages():
    d = json.loads(PAGES_VAL.read_text())
    imgs = d["images"] if isinstance(d, dict) else d
    return sorted(imgs, key=lambda x: int(x["id"]))


def evaluate(preds_json: Path) -> dict:
    from hieroglyph.detection.coco_eval import evaluate_coco_predictions

    r = evaluate_coco_predictions(preds_json, "val", include_breakdowns=True)
    cm = r.get("coco_metrics") or {}
    w = r.get("without_largest_pages") or {}
    wm = w.get("macro_per_page_ap50") or {}
    return {
        "AP": cm.get("AP"), "AP50": cm.get("AP50"),
        "macro_per_page_ap50": r.get("macro_per_page_ap50"),
        "AP50_without_largest": w.get("AP50"),
        "AR_maxDets3000": cm.get("AR_3000"),
        "total_predictions": r.get("total_predictions"),
        "pages_at_max_dets_cap": r.get("pages_at_max_dets_cap") or r.get("pages_hit_max_det"),
        "macro_without_largest": wm.get("macro_per_page_ap50"),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)

    pages = load_pages()
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=str(WEIGHTS),
        confidence_threshold=CONF,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        image_size=640,
    )

    raw_by_image = {}
    for page in pages:
        iid = int(page["id"])
        res = get_prediction(str(PAGES_ROOT / page["file_name"]), model,
                             shift_amount=[0, 0], full_shape=[page["height"], page["width"]],
                             postprocess=None, verbose=0)
        raw_by_image[iid] = res.object_prediction_list
    print(f"collected raw detections for {len(raw_by_image)} pages", flush=True)

    def run(tag: str, cls, thr: float, metric: str) -> dict:
        d = root / tag
        d.mkdir(parents=True, exist_ok=True)
        out = d / "predictions.json"
        t0 = time.perf_counter()
        pp = cls(match_threshold=thr, match_metric=metric, class_agnostic=False)
        merged = {}
        total = 0
        for iid, preds in raw_by_image.items():
            m = pp(preds)
            merged[iid] = m
            total += len(m)
        anns = []
        for iid, preds in merged.items():
            for p in preds:
                x, y, w, h = p.bbox.to_xywh()
                anns.append({"image_id": int(iid), "category_id": 1,
                             "bbox": [round(float(x), 2), round(float(y), 2),
                                      round(float(w), 2), round(float(h), 2)],
                             "score": round(float(p.score.value), 6)})
        out.write_text(json.dumps(anns))  # flat list
        elapsed = time.perf_counter() - t0
        m = evaluate(out)
        m.update({"tag": tag, "imgsz": 640, "iou": None,
                  "postprocess": f"{cls.__name__} {metric} {thr}",
                  "runtime_sec": round(elapsed, 2), "status": "OK",
                  "n_predictions_total": total})
        print(f"{tag}: preds={total} AP50={m['AP50']} macro={m['macro_per_page_ap50']}", flush=True)
        return m

    rows = [
        run("raw640_greedy0.5_iou0.5", GreedyNMMPostprocess, 0.5, "IOU"),
        run("raw640_nms0.7_iou0.7", NMSPostprocess, 0.7, "IOU"),
    ]
    (root / "standalone_postprocess.json").write_text(json.dumps({"rows": rows}, indent=2, default=str))
    print(f"Wrote {root/'standalone_postprocess.json'}", flush=True)


if __name__ == "__main__":
    main()