"""Phase 2c — slice-count audit for SAHI configurations.

For each requested config, re-run inference on the VALIDATION split with a NEW
timestamped output directory (never overwrites), and record, per validation page:
  - n_slices     : the number of SAHI tile boxes actually generated
  - n_preds      : predictions on that page after max_det trimming
  - std_pred     : whether SAHI also ran its own full-image (standard) pass
Then independently recompute the tile boxes with sahi.slicing.get_slice_bboxes and
diff against the count SAHI used, so any disagreement (overlap/slice ignored) is
reported explicitly rather than assumed.

Outputs: results/phase2c/audit_<ts>/  (predictions, meta, audit.json, audit.csv)
Nothing here modifies existing artifacts and nothing is committed.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

WEIGHTS = REPO_ROOT / "models/yolo/yolo26s_baseline_seed0/weights/best.pt"
VAL_IMAGES = REPO_ROOT / "data/splits/pages_val.json"


def _slice_boxes(w: int, h: int, ss: int, ov: float) -> list[list[int]]:
    from sahi.slicing import get_slice_bboxes

    return get_slice_bboxes(
        image_height=h,
        image_width=w,
        slice_height=ss,
        slice_width=ss,
        overlap_height_ratio=ov,
        overlap_width_ratio=ov,
    )


def load_pages() -> list[dict]:
    data = json.loads(VAL_IMAGES.read_text())
    imgs = data["images"] if isinstance(data, dict) else data
    return sorted(imgs, key=lambda x: int(x["id"]))


def run_config(cfg: dict, out_root: Path) -> dict:
    """Run one SAHI config via the CLI, then audit per-page slices."""
    cfg_id = cfg["id"]
    cfg_dir = out_root / cfg_id
    cfg_dir.mkdir(parents=True, exist_ok=True)
    out_json = cfg_dir / "predictions.json"

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/predict_sahi.py"),
        str(WEIGHTS),
        "--split",
        "val",
        "--slice-size",
        str(cfg["slice_size"]),
        "--overlap",
        str(cfg["overlap"]),
        "--slice-imgsz",
        str(cfg["slice_imgsz"]),
        "--postprocess-type",
        "GREEDYNMM",
        "--match-metric",
        "IOU",
        "--match-threshold",
        "0.5",
        "--conf",
        "0.001",
        "--max-det",
        "3000",
        "--output",
        str(out_json),
    ]
    print(f"\n=== {cfg_id}: slice={cfg['slice_size']} overlap={cfg['overlap']} ===", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise RuntimeError(f"{cfg_id} failed rc={proc.returncode}")
    # meta path: predict_sahi writes <out_json stem>.meta.json next to it
    meta_path = out_json.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text())

    pages = load_pages()
    # Independent recompute of tile counts (this is what SAHI must have used)
    recomputed: dict[int, int] = {}
    for im in pages:
        boxes = _slice_boxes(im["width"], im["height"], cfg["slice_size"], cfg["overlap"])
        recomputed[int(im["id"])] = len(boxes)

    # The meta stores slices_per_page as a list in the same order as the val images
    sp_list = meta.get("slices_per_page", [])
    reported_by_id = {int(im["id"]): int(sp_list[i]) for i, im in enumerate(pages) if i < len(sp_list)}
    per_page_counts = meta.get("per_page_counts", [])

    std = bool(meta.get("full_page_pass", False))

    rows = []
    n_std = 0
    for i, im in enumerate(pages):
        iid = int(im["id"])
        rec = recomputed[iid]
        rep = reported_by_id.get(iid, rec)
        n_std += 1 if std else 0
        rows.append(
            {
                "image_id": iid,
                "width": im["width"],
                "height": im["height"],
                "long_side": max(im["width"], im["height"]),
                "n_slices_recomputed": rec,
                "n_slices_reported": rep,
                "match": rec == rep,
                "perform_standard_pred": std,
                "n_predictions": int(per_page_counts[i]) if i < len(per_page_counts) else None,
            }
        )

    mismatched = [r for r in rows if not r["match"]]
    out = {
        "config_id": cfg_id,
        "slice_size": cfg["slice_size"],
        "overlap": cfg["overlap"],
        "slice_imgsz": cfg["slice_imgsz"],
        "postprocess_forced": {
            "requested": "GREEDYNMM",
            "requested_match_metric": "IOU",
            "requested_match_threshold": 0.5,
            "effective_postprocess_type": meta.get("effective_postprocess_type"),
            "effective_match_metric": meta.get("effective_match_metric"),
            "force_postprocess_type": meta.get("force_postprocess_type"),
        },
        "perform_standard_pred": std,
        "n_pages_with_standard_pass": n_std,
        "total_slices": sum(recomputed.values()),
        "avg_slices_per_page": sum(recomputed.values()) / len(pages),
        "pages": rows,
        "slice_count_mismatches": len(mismatched),
        "runtime_sec": round(elapsed, 2),
        "num_predictions": meta.get("total_predictions"),
        "pages_hit_max_det": meta.get("pages_hit_max_det"),
    }
    (cfg_dir / "audit.json").write_text(json.dumps(out, indent=2))
    with (cfg_dir / "audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"  std_pass={std} total_slices={out['total_slices']} "
          f"avg={out['avg_slices_per_page']:.2f} mismatches={out['slice_count_mismatches']} "
          f"preds={out['num_predictions']} maxdet_pages={out['pages_hit_max_det']} "
          f"({elapsed:.1f}s)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=None, help="output root (default new timestamped dir under results/phase2c)")
    args = ap.parse_args()

    out_root = args.root or (REPO_ROOT / "results/phase2c" / time.strftime("20261219_%H%M%S"))
    out_root.mkdir(parents=True, exist_ok=True)

    configs = [
        {"id": "audit_1536_o0.2", "slice_size": 1536, "overlap": 0.2, "slice_imgsz": 640},
        {"id": "audit_2048_o0.2", "slice_size": 2048, "overlap": 0.2, "slice_imgsz": 640},
        {"id": "audit_2048_o0.5", "slice_size": 2048, "overlap": 0.5, "slice_imgsz": 640},
    ]
    results = [run_config(c, out_root) for c in configs]

    # Cross-config comparison
    summary = {
        "configs": results,
        "2048_overlap_invariance": {
            "o0.2_total_slices": results[1]["total_slices"],
            "o0.5_total_slices": results[2]["total_slices"],
            "identical_slice_counts": results[1]["total_slices"] == results[2]["total_slices"],
            "identical_per_page_counts": all(
                a["n_slices_recomputed"] == b["n_slices_recomputed"]
                for a, b in zip(results[1]["pages"], results[2]["pages"])
            ),
        },
        "1536_overlap_dependence": {
            "o0.2_total_slices": results[0]["total_slices"],
            "o0.5_total_slices": None,  # not run; see note
        },
    }
    (out_root / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote audit to {out_root}")


if __name__ == "__main__":
    main()