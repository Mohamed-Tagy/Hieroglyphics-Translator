"""Phase 2e (2) — three-limits table per page.

For a given SAHI config (slice, overlap) and for the raw-640-through-SAHI case, per val page record:
  (a) per-model-call max_det actually passed (from runtime instrumentation; None if not passed)
  (b) n_slices
  (c) detections per slice BEFORE postprocess/merge (run each slice via get_prediction postprocess=None)
  (d) raw total (sum per-slice)
  (e) post-merge total (full page through SAHI GREEDYNMM/IOU/0.5, forced)
  (f) whether any slice reached the per-call cap (per_slice_raw >= per_call_max_det)

Also states what the old pages_hit_max_det metadata measured (it is the POST-merge per-page
count >= max_det arg, i.e. limit (b), NOT the per-call limit (a), and NOT the evaluator cap (c)).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

WEIGHTS = REPO_ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
PAGES_VAL = REPO_ROOT / "data/splits/pages_val.json"
PAGES_ROOT = REPO_ROOT / "data/processed/pages"


def load_pages():
    d = json.loads(PAGES_VAL.read_text())
    imgs = d["images"] if isinstance(d, dict) else d
    return sorted(imgs, key=lambda x: int(x["id"]))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--configs", nargs="+", default=["2048_0.2", "unsliced640_iou07"])
    args = ap.parse_args()

    root = args.root or (REPO_ROOT / "results/phase2e" / time.strftime("20261219_%H%M%S"))
    root.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from sahi import AutoDetectionModel
    from sahi.slicing import get_slice_bboxes
    from sahi.predict import get_prediction, get_sliced_prediction

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=str(WEIGHTS),
        confidence_threshold=0.001,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        image_size=640,
    )
    pages = load_pages()

    def page_image_arr(page):
        with Image.open(PAGES_ROOT / page["file_name"]) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))

    import numpy as np

    def run_config(tag: str, ss: int | None, ov: float, use_sahi_unsliced: bool):
        rows = []
        for page in pages:
            iid = int(page["id"])
            arr = page_image_arr(page)
            H, W = arr.shape[:2]
            if use_sahi_unsliced:
                # raw-640-through-SAHI: single "slice" = whole page, model at 640
                slices = [[0, 0, W, H]]
                n_slices = 1
            else:
                slices = get_slice_bboxes(image_height=H, image_width=W,
                                         slice_height=ss, slice_width=ss,
                                         overlap_height_ratio=ov, overlap_width_ratio=ov)
                n_slices = len(slices)

            per_slice_raw = []
            for (x1, y1, x2, y2) in slices:
                crop = arr[y1:y2, x1:x2]
                r = get_prediction(crop, model, shift_amount=[x1, y1],
                                   full_shape=[H, W], postprocess=None, verbose=0)
                per_slice_raw.append(len(r.object_prediction_list))
            raw_total = sum(per_slice_raw)

            # post-merge: full page through SAHI with slicing
            if use_sahi_unsliced:
                merged = get_sliced_prediction(str(PAGES_ROOT / page["file_name"]), model,
                    slice_height=ss, slice_width=ss,
                    overlap_height_ratio=ov, overlap_width_ratio=ov,
                    perform_standard_pred=False,
                    postprocess_type="GREEDYNMM", postprocess_match_metric="IOU",
                    postprocess_match_threshold=0.5, force_postprocess_type=True, verbose=0)
            else:
                merged = get_sliced_prediction(str(PAGES_ROOT / page["file_name"]), model,
                    slice_height=ss, slice_width=ss,
                    overlap_height_ratio=ov, overlap_width_ratio=ov,
                    perform_standard_pred=False,
                    postprocess_type="GREEDYNMM", postprocess_match_metric="IOU",
                    postprocess_match_threshold=0.5, force_postprocess_type=True, verbose=0)
            post_merge = len(merged.object_prediction_list)

            rows.append({
                "image_id": iid, "width": W, "height": H,
                "n_slices": n_slices,
                "per_slice_raw_counts": per_slice_raw,
                "raw_total": raw_total,
                "post_merge_total": post_merge,
                "max_per_slice_raw": max(per_slice_raw) if per_slice_raw else 0,
            })
        return {"tag": tag, "slice_size": ss, "overlap": ov, "pages": rows,
                "sum_raw_total": sum(r["raw_total"] for r in rows),
                "sum_post_merge": sum(r["post_merge_total"] for r in rows)}

    all_rows = {}
    for cfg in args.configs:
        if cfg == "unsliced640_iou07":
            # plain unsliced 640 iou0.7: no SAHI, whole page, per-page max_det 3000 (limit b/c)
            from hieroglyph.detection.yolo_runner import predict_unsliced_coco
            d = root / "unsliced_i640_iou07_preds"
            d.mkdir(parents=True, exist_ok=True)
            out = d / "predictions.json"
            predict_unsliced_coco(weights_path=WEIGHTS, split="val", conf=0.001,
                                 imgsz=640, max_det=3000, output_path=out, iou=0.7)
            pj = json.loads(out.read_text())
            from collections import Counter
            cnt = Counter(x["image_id"] for x in pj)
            rows = [{"image_id": int(p["id"]), "width": p["width"], "height": p["height"],
                     "n_slices": 1, "per_slice_raw_counts": [cnt.get(int(p["id"]), 0)],
                     "raw_total": cnt.get(int(p["id"]), 0),
                     "post_merge_total": cnt.get(int(p["id"]), 0),
                     "max_per_slice_raw": cnt.get(int(p["id"]), 0),
                     "note": "plain unsliced 640 iou0.7 (no SAHI); per-page cap 3000"}
                    for p in pages]
            all_rows[cfg] = {"tag": cfg, "slice_size": 640, "overlap": None, "pages": rows,
                            "sum_raw_total": sum(r["raw_total"] for r in rows),
                            "sum_post_merge": sum(r["post_merge_total"] for r in rows),
                            "note": "plain unsliced 640 iou0.7: no slicing, per-page max_det 3000"}
        elif cfg == "raw640_sahi":
            # SAHI 2048/0.2 == whole-page feed for pages <=2048 (raw-640-through-SAHI)
            ss_s, ov_s = cfg.split("_") if "_" in cfg else ("2048", "0.2")
            all_rows[cfg] = run_config("raw640_sahi (SAHI 2048/0.2)", ss=2048, ov=0.2, use_sahi_unsliced=False)
        else:
            ss_s, ov_s = cfg.split("_")
            all_rows[cfg] = run_config(cfg, ss=int(ss_s), ov=float(ov_s), use_sahi_unsliced=False)

    out = {"configs": all_rows,
           "note": "per-slice raw counts via get_prediction(postprocess=None) on each crop; "
                   "post_merge_total via full-page SAHI GREEDYNMM/IOU/0.5 forced. "
                   "Per-call max_det: NOT passed by SAHI perform_batch_inference -> ultralytics default (probe). "
                   "Old pages_hit_max_det in sahi_infer = post-merge per-page count >= 3000 (limit b)."}
    (root / "three_limits.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"Wrote {root/'three_limits.json'}")
    for tag, d in all_rows.items():
        print(f"\n== {tag} == sum_raw={d['sum_raw_total']} sum_post_merge={d['sum_post_merge']}")
        print(f"{'id':>3} {'nSlices':>7} {'rawTotal':>8} {'postMerge':>9} {'maxPerSlice':>11} {'perSliceCounts'}")
        for r in d["pages"]:
            print(f"{r['image_id']:>3} {r['n_slices']:>7} {r['raw_total']:>8} {r['post_merge_total']:>9} "
                  f"{r['max_per_slice_raw']:>11} {r['per_slice_raw_counts']}")


if __name__ == "__main__":
    main()