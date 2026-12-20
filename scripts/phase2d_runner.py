"""Phase 2d — inference-only checks on VALIDATION (no training, no test, new dirs, no commits).

1. SINGLE-SLICE EQUIVALENCE: for val pages with long side <= 2048, confirm SAHI slice=2048
   feeds the whole page (same input as unsliced imgsz 640) and compare per-page RAW
   detections (count + coords within tolerance) before postprocess. Also isolates the
   effect of the GREEDYNMM merge by re-running with a non-merging threshold (0.99).
2. POSTPROCESS CONTROL: unsliced imgsz {640,768} x iou {0.5,0.6,0.7} (conf 0.001, max_det
   3000), plus raw unsliced-640 detections with SAHI GREEDYNMM/IOU/0.5 and NMS/IOU/0.7
   postprocess applied standalone. All evaluated with the same evaluator.

Outputs (new): results/phase2d/<ts>/  (predictions, metas, metrics, summary.json)
No existing artifact is overwritten; no code is modified (new scripts only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from sahi.postprocess.combine import GreedyNMMPostprocess, NMSPostprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

WEIGHTS = REPO_ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
PAGES_VAL = REPO_ROOT / "data/splits/pages_val.json"
PAGES_ROOT = REPO_ROOT / "data/processed/pages"

CONF = 0.001
MAX_DET = 3000
TOL = 2.0  # coordinate tolerance for single-slice equivalence


def load_pages() -> list[dict]:
    data = json.loads(PAGES_VAL.read_text())
    imgs = data["images"] if isinstance(data, dict) else data
    return sorted(imgs, key=lambda x: int(x["id"]))


def get_model(imgsz: int):
    from sahi import AutoDetectionModel

    return AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(WEIGHTS),
        confidence_threshold=CONF,
        device="cuda:0" if __import__("torch").cuda.is_available() else "cpu",
        image_size=imgsz,
    )


def raw_detections(img_path: Path, model, full_shape: list[int]):
    """Plain full-page inference, NO postprocess -> list of ObjectPrediction."""
    from sahi.predict import get_prediction

    res = get_prediction(
        str(img_path),
        model,
        shift_amount=[0, 0],
        full_shape=full_shape,
        postprocess=None,
        verbose=0,
    )
    return res.object_prediction_list


def to_xywh_score(preds) -> np.ndarray:
    rows = []
    for p in preds:
        x, y, w, h = p.bbox.to_xywh()
        rows.append([x, y, w, h, p.score.value])
    return np.array(rows, dtype=float)


def match_counts(A: np.ndarray, B: np.ndarray, tol: float = TOL):
    """Greedy match by coords; return (matched_A, unmatched_A, unmatched_B)."""
    if len(A) == 0 and len(B) == 0:
        return 0, 0, 0
    used = set()
    unmatched_A = []
    for i, row in enumerate(A):
        x, y, w, h, s = row
        found = None
        for j, b in enumerate(B):
            if j in used:
                continue
            bx, by, bw, bh, bs = b
            if (
                abs(x - bx) <= tol
                and abs(y - by) <= tol
                and abs(w - bw) <= tol
                and abs(h - bh) <= tol
            ):
                found = j
                break
        if found is not None:
            used.add(found)
        else:
            unmatched_A.append(row)
    unmatched_B = [B[j] for j in range(len(B)) if j not in used]
    return len(A) - len(unmatched_A), unmatched_A, unmatched_B


def evaluate_coco(preds_json: Path) -> dict:
    from hieroglyph.detection.coco_eval import evaluate_coco_predictions

    r = evaluate_coco_predictions(preds_json, "val", include_breakdowns=True)
    cm = r.get("coco_metrics") or {}
    w = r.get("without_largest_pages") or {}
    wm = w.get("macro_per_page_ap50") or {}
    return {
        "AP": cm.get("AP"),
        "AP50": cm.get("AP50"),
        "macro_per_page_ap50": r.get("macro_per_page_ap50"),
        "AP50_without_largest": w.get("AP50"),
        "AR_maxDets3000": cm.get("AR_3000"),
        "total_predictions": r.get("total_predictions"),
        "pages_at_max_dets_cap": r.get("pages_at_max_dets_cap") or r.get("pages_hit_max_det"),
        "macro_without_largest": wm.get("macro_per_page_ap50"),
    }


def build_coco_predictions(preds_by_image: dict[int, list], images_meta: list[dict], category_id: int = 1) -> dict:
    """Wrap per-image ObjectPrediction lists into a COCO predictions dict (json-ready)."""
    out = []
    for iid, preds in preds_by_image.items():
        for p in preds:
            x, y, w, h = p.bbox.to_xywh()
            out.append(
                {
                    "image_id": int(iid),
                    "category_id": category_id,
                    "bbox": [round(float(x), 2), round(float(y), 2), round(float(w), 2), round(float(h), 2)],
                    "score": round(float(p.score.value), 6),
                }
            )
    return {"annotations": out}


def save_preds(predictions: list, path: Path) -> None:
    # evaluator expects a FLAT JSON list of annotation dicts (not {"annotations": ...})
    path.write_text(json.dumps(predictions))


def part1(root: Path) -> dict:
    """Single-slice equivalence on pages with long side <= 2048."""
    pages = load_pages()
    small = [p for p in pages if max(p["width"], p["height"]) <= 2048]
    model640 = get_model(640)

    rows = []
    for page in small:
        iid = int(page["id"])
        img_path = PAGES_ROOT / page["file_name"]
        full_shape = [page["height"], page["width"]]
        raw = raw_detections(img_path, model640, full_shape)
        raw_arr = to_xywh_score(raw)

        # SAHI 2048 forced GREEDYNMM/IOU/0.5 (the real config)
        from sahi.predict import get_sliced_prediction

        sahi_res = get_sliced_prediction(
            str(img_path),
            model640,
            slice_height=2048,
            slice_width=2048,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            perform_standard_pred=False,
            postprocess_type="GREEDYNMM",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=0.5,
            force_postprocess_type=True,
            verbose=0,
        )
        sahi_arr = to_xywh_score(sahi_res.object_prediction_list)

        # control: same but non-merging threshold (0.99) to isolate input equivalence
        sahi_noMerge = get_sliced_prediction(
            str(img_path),
            model640,
            slice_height=2048,
            slice_width=2048,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            perform_standard_pred=False,
            postprocess_type="GREEDYNMM",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=0.99,
            force_postprocess_type=True,
            verbose=0,
        )
        nm_arr = to_xywh_score(sahi_noMerge.object_prediction_list)

        m_main, unA_main, unB_main = match_counts(sahi_arr, raw_arr)
        m_nm, unA_nm, unB_nm = match_counts(nm_arr, raw_arr)

        rows.append(
            {
                "image_id": iid,
                "width": page["width"],
                "height": page["height"],
                "n_raw_unsliced640": len(raw_arr),
                "n_sahi2048_greedy0.5": len(sahi_arr),
                "n_sahi2048_nomerge0.99": len(nm_arr),
                "matched_main": m_main,
                "unmatched_sahi_main": len(unA_main),
                "unmatched_raw_main": len(unB_main),
                "matched_nomerge": m_nm,
                "unmatched_sahi_nomerge": len(unA_nm),
                "unmatched_raw_nomerge": len(unB_nm),
                "input_equivalent_nomerge": len(unA_nm) == 0 and len(unB_nm) == 0,
                "postprocess_differs_main": not (
                    len(unA_main) == 0 and len(unB_main) == 0
                ),
            }
        )
        print(
            f"  p{iid}: raw={len(raw_arr)} sahi={len(sahi_arr)} nomerge={len(nm_arr)} "
            f"input_eq_nomerge={rows[-1]['input_equivalent_nomerge']} "
            f"main_differs={rows[-1]['postprocess_differs_main']}",
            flush=True,
        )

    return {"config": "SAHI 2048 / GREEDYNMM IOU 0.5 forced, imgsz 640", "pages": rows,
            "n_pages": len(rows),
            "all_input_equivalent_nomerge": all(r["input_equivalent_nomerge"] for r in rows),
            "all_main_differs": all(r["postprocess_differs_main"] for r in rows)}


def part2(root: Path) -> dict:
    """Postprocess control grid + standalone postprocess on raw unsliced-640."""
    from hieroglyph.detection.yolo_runner import predict_unsliced_coco

    pages = load_pages()
    page_ids = [int(p["id"]) for p in pages]
    rows = []

    def run_unsliced(imgsz: int, iou: float, tag: str) -> dict:
        d = root / tag
        d.mkdir(parents=True, exist_ok=True)
        out = d / "predictions.json"
        t0 = time.perf_counter()
        try:
            preds = predict_unsliced_coco(
                weights_path=WEIGHTS, split="val", conf=CONF, imgsz=imgsz,
                max_det=MAX_DET, output_path=out, iou=iou,
            )
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                return {"tag": tag, "imgsz": imgsz, "iou": iou, "status": "SKIPPED_OOM"}
            raise
        elapsed = time.perf_counter() - t0
        m = evaluate_coco(out)
        m.update({"tag": tag, "imgsz": imgsz, "iou": iou, "postprocess": "none (raw NMS 0.7 by YOLO)",
                  "runtime_sec": round(elapsed, 2), "status": "OK"})
        return m

    # unsliced imgsz {640,768} x iou {0.5,0.6,0.7}
    for imgsz in (640, 768):
        for iou in (0.5, 0.6, 0.7):
            rows.append(run_unsliced(imgsz, iou, f"unsliced_i{imgsz}_iou{str(iou).replace('.','')}"))

    # raw unsliced-640 detections + standalone SAHI postprocess GREEDYNMM/IOU/0.5 and NMS/IOU/0.7
    raw_by_image: dict[int, list] = {}
    model640 = get_model(640)
    for page in pages:
        iid = int(page["id"])
        raw_by_image[iid] = raw_detections(PAGES_ROOT / page["file_name"], model640, [page["height"], page["width"]])

    def apply_postprocess(tag: str, pp_cls, threshold: float, metric: str) -> dict:
        d = root / tag
        d.mkdir(parents=True, exist_ok=True)
        out = d / "predictions.json"
        pp = pp_cls(match_threshold=threshold, match_metric=metric, class_agnostic=False)
        merged_by_image: dict[int, list] = {}
        total = 0
        for iid, preds in raw_by_image.items():
            merged = pp(preds)
            merged_by_image[iid] = merged
            total += len(merged)
        coco = build_coco_predictions(merged_by_image, pages)
        save_preds(coco["annotations"], out)
        m = evaluate_coco(out)
        m.update({"tag": tag, "imgsz": 640, "iou": None,
                  "postprocess": f"{pp_cls.__name__} {metric} {threshold}",
                  "runtime_sec": 0.0, "status": "OK",
                  "n_predictions_total": total})
        return m

    rows.append(apply_postprocess("raw640_greedy0.5_iou0.5", GreedyNMMPostprocess, 0.5, "IOU"))
    rows.append(apply_postprocess("raw640_nms0.7_iou0.7", NMSPostprocess, 0.7, "IOU"))

    return {"rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--parts", nargs="+", default=["1", "2"], choices=["1", "2"])
    args = ap.parse_args()

    root = args.root or (REPO_ROOT / "results/phase2d" / time.strftime("20261219_%H%M%S"))
    root.mkdir(parents=True, exist_ok=True)
    print(f"output root: {root}", flush=True)

    summary = {"root": str(root)}
    if "1" in args.parts:
        print("\n=== PART 1: single-slice equivalence ===", flush=True)
        summary["part1_single_slice_equivalence"] = part1(root)
    if "2" in args.parts:
        print("\n=== PART 2: postprocess control ===", flush=True)
        summary["part2_postprocess_control"] = part2(root)

    (root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nWrote {root/'summary.json'}", flush=True)


if __name__ == "__main__":
    main()