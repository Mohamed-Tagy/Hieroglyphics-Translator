"""Phase 2f (3) — RAW equivalence, second attempt.

7 val pages with long side <= 2048 (3,20,22,23,27,42,55):
  A) SAHI slice 2048, merge effectively disabled (match threshold 0.99),
     per_call_max_det 3000, per_call_iou 0.7 -> RAW detections (pre-merge).
  B) plain unsliced 640, iou 0.7, max_det 3000.

Compare per page: counts, then coordinates+scores within tolerance.
Both sides' runtime kwargs are printed (via the patched __call__ capture) to prove
per-call max_det=3000 and iou=0.7 reached model.predict on BOTH sides.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from ultralytics import YOLO

from hieroglyph.detection.yolo_runner import processed_dir, splits_dir, predict_unsliced_coco
from hieroglyph.detection.sahi_infer import predict_sliced_coco

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
OUT = ROOT / "results/phase2f/raw_equivalence_2nd"
OUT.mkdir(parents=True, exist_ok=True)

SMALL_PAGES = [3, 20, 22, 23, 27, 42, 55]


def capture_kwargs(fn, *args, **kwargs):
    """Run fn with YOLO.__call__ AND YOLO.predict patched; return (result, kwargs_reaching_predict).

    Covers both SAHI (which calls YOLO.__call__ via perform_batch_inference) and plain
    unsliced (which calls YOLO.predict directly). Records the kwargs actually received.
    """
    captured = []
    orig_call = YOLO.__call__
    orig_predict = YOLO.predict

    def patched_call(self, *a, **kw):
        captured.append(dict(kw))
        return orig_call(self, *a, **kw)

    def patched_predict(self, *a, **kw):
        captured.append(dict(kw))
        return orig_predict(self, *a, **kw)

    YOLO.__call__ = patched_call
    YOLO.predict = patched_predict
    try:
        res = fn(*args, **kwargs)
    finally:
        YOLO.__call__ = orig_call
        YOLO.predict = orig_predict
    return res, captured


def to_xyxy_arrays(preds):
    """Flatten flat COCO prediction list -> per-image (xyxy N,4) + scores N."""
    by_img = {}
    for p in preds:
        by_img.setdefault(p["image_id"], []).append(p)
    out = {}
    for iid, ps in by_img.items():
        xyxy = np.array([[b["bbox"][0], b["bbox"][1], b["bbox"][0] + b["bbox"][2], b["bbox"][1] + b["bbox"][3]] for b in ps])
        scores = np.array([b["score"] for b in ps])
        out[iid] = (xyxy, scores)
    return out


def match_count(ref, cand, tol=2.0):
    """How many cand boxes match a ref box (coord tol) with similar score; returns (matched, cand_only)."""
    ref_boxes, ref_s = ref
    cand_boxes, cand_s = cand
    matched = 0
    used = set()
    # greedy: for each cand, find unmatched ref within tol on center and close score
    from scipy.spatial import cKDTree  # type: ignore

    # fallback if scipy missing
    try:
        tree = cKDTree(ref_boxes)
    except Exception:
        tree = None
    if tree is not None:
        dist, idx = tree.query(cand_boxes, k=1)
        for ci in range(len(cand_boxes)):
            if dist[ci] <= tol:
                ri = idx[ci]
                if ri not in used and abs(ref_s[ri] - cand_s[ci]) <= 0.05:
                    used.add(ri)
                    matched += 1
        return matched, len(cand_boxes) - matched
    # numpy fallback
    for ci in range(len(cand_boxes)):
        d = np.linalg.norm(ref_boxes - cand_boxes[ci], axis=1)
        j = int(np.argmin(d))
        if d[j] <= tol and j not in used and abs(ref_s[j] - cand_s[ci]) <= 0.05:
            used.add(j)
            matched += 1
    return matched, len(cand_boxes) - matched


def main():
    pages = json.loads((splits_dir() / "pages_val.json").read_text())
    pids = {i["id"]: i for i in pages["images"]}

    # --- B) plain unsliced 640 iou 0.7 max_det 3000 (whole val, then subset) ---
    print("Running plain unsliced 640 iou 0.7 max_det 3000 ...", flush=True)
    unsliced_preds, unsliced_kw = capture_kwargs(
        predict_unsliced_coco,
        weights_path=WEIGHTS, split="val", conf=0.001, imgsz=640, max_det=3000, iou=0.7,
    )
    print("  plain unsliced kwargs reaching predict:", unsliced_kw[0] if unsliced_kw else "NONE", flush=True)
    unsliced_by = to_xyxy_arrays(unsliced_preds)

    # --- A) SAHI slice 2048, merge disabled (match_threshold 0.99), per-call 3000/iou0.7 ---
    print("Running SAHI 2048 o0.2 match_threshold 1.1 (no merge) per_call_iou 0.7 per_call_max_det 3000 ...", flush=True)
    sahi_out, sahi_kw = capture_kwargs(
        predict_sliced_coco,
        weights_path=WEIGHTS, split="val", slice_size=2048, overlap=0.2, slice_imgsz=640,
        conf=0.001, max_det=3000, per_call_max_det=3000, per_call_iou=0.7,
        match_threshold=1.1,  # GREEDYNMM IoU >1.1 = impossible to merge (truly raw)
        output_path=OUT / "sahi2048_nomerge_preds.json",
    )
    sahi_preds = sahi_out[0] if isinstance(sahi_out, tuple) else sahi_out
    print("  SAHI kwargs reaching predict:", sahi_kw[0] if sahi_kw else "NONE", flush=True)
    sahi_by = to_xyxy_arrays(sahi_preds)

    # --- compare per page (raw, pre-merge) ---
    rows = []
    print(f"\n{'id':>3} {'n_unsliced':>10} {'n_sahi_raw':>11} {'matched':>8} {'cand_only':>10} {'tol_ok':>7}")
    for pid in SMALL_PAGES:
        u = unsliced_by.get(pid, (np.zeros((0, 4)), np.zeros((0,))))
        s = sahi_by.get(pid, (np.zeros((0, 4)), np.zeros((0,))))
        matched, cand_only = match_count(u, s, tol=2.0)
        ok = matched == len(s[0]) and matched == len(u[0])
        rows.append({"image_id": pid, "n_unsliced": len(u[0]), "n_sahi_raw": len(s[0]),
                     "matched": matched, "cand_only": cand_only, "identical": bool(ok)})
        print(f"{pid:>3} {len(u[0]):>10} {len(s[0]):>11} {matched:>8} {cand_only:>10} {str(ok):>7}")

    summary = {"small_pages": SMALL_PAGES,
              "plain_unsliced_kwargs": unsliced_kw[0] if unsliced_kw else None,
              "sahi_kwargs": sahi_kw[0] if sahi_kw else None,
              "per_page": rows,
              "all_identical": all(r["identical"] for r in rows)}
    (OUT / "raw_equivalence_2nd.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nall_identical={summary['all_identical']}")
    print(f"wrote {OUT/'raw_equivalence_2nd.json'}")


if __name__ == "__main__":
    main()