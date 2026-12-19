"""Phase 2b coarse grid: forced GREEDYNMM/IOU/0.5, slice imgsz 640.

Runs on the VALIDATION split only. No training, no test access, no overwrites:
every prediction and metrics file gets a new timestamped output directory.

Each config runs in its own child process so a CUDA error cannot poison the
grid. Results are appended to phase2b_grid.csv as they complete.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

# Fixed by the task: forced postprocess, slice imgsz, val only, conf, maxDets.
POSTPROCESS_TYPE = "GREEDYNMM"
MATCH_METRIC = "IOU"
MATCH_THRESHOLD = 0.5
SLICE_IMGSZ = 640
CONF = 0.001
MAX_DET = 3000

SLICE_SIZES = (768, 1024, 1536, 2048)
OVERLAPS = (0.2, 0.4, 0.5)


def run_one(cfg_id: str, slice_size: int, overlap: float, root: Path) -> dict[str, Any]:
    """Run a single config in a fresh child process; return its result row."""
    cmd = [
        PYTHON, str(REPO_ROOT / "scripts" / "phase2b_one.py"),
        "--config-id", cfg_id,
        "--slice-size", str(slice_size),
        "--overlap", str(overlap),
        "--root", str(root),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    manifest = root / "results" / f"{cfg_id}.json"
    if manifest.is_file():
        return json.loads(manifest.read_text(encoding="utf-8"))
    return {
        "config_id": cfg_id,
        "slice_size": slice_size,
        "overlap": overlap,
        "status": "failure",
        "error": (proc.stderr or proc.stdout)[-800:],
    }


def main() -> None:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    root = REPO_ROOT / "results" / "phase2b" / ts
    preds_dir = root / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    csv_path = root / "phase2b_grid.csv"

    fieldnames = [
        "config_id", "slice_size", "overlap", "slice_imgsz",
        "postprocess_type", "match_metric", "match_threshold", "force_postprocess_type",
        "full_page_pass", "conf", "max_det",
        "AP", "AP50", "AP75", "AP_small", "AR_3000",
        "macro_per_page_ap50", "n_pages", "n_pages_zero_gt_excluded",
        "without_largest_AP50", "without_largest_macro",
        "num_predictions", "max_preds_per_image", "pages_hit_max_det",
        "runtime_per_page_sec", "total_runtime_sec",
        "effective_postprocess_type", "effective_match_metric",
        "n_pages_improved", "n_pages_worse", "n_pages_equal",
        "status", "error",
    ]

    # Page-count guard: skip slice sizes larger than every val page.
    val_pages = json.loads((REPO_ROOT / "data/splits/pages_val.json").read_text(encoding="utf-8"))
    max_dim = max(max(im["width"], im["height"]) for im in val_pages["images"])
    sizes = [s for s in SLICE_SIZES if s <= max_dim]

    configs = [(ss, ov) for ss in sizes for ov in OVERLAPS]
    # Edge extension is decided after the first pass; handled in a second pass.
    rows: list[dict[str, Any]] = []

    def flush() -> None:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    for ss, ov in configs:
        cfg_id = f"p2b_s{ss}_o{ov}"
        print(f"=== {cfg_id} ===", flush=True)
        row = run_one(cfg_id, ss, ov, root)
        row.update({
            "slice_imgsz": SLICE_IMGSZ,
            "postprocess_type": POSTPROCESS_TYPE,
            "match_metric": MATCH_METRIC,
            "match_threshold": MATCH_THRESHOLD,
            "force_postprocess_type": True,
            "full_page_pass": False,
            "conf": CONF,
            "max_det": MAX_DET,
        })
        rows.append(row)
        flush()
        print(
            f"[{cfg_id}] {row.get('status')} AP50={row.get('AP50')} "
            f"macro={row.get('macro_per_page_ap50')} "
            f"maxdet_pages={row.get('pages_hit_max_det')}",
            flush=True,
        )

    # Edge extension: extend the overlap edge once if the best config sits on it.
    ok = [r for r in rows if r.get("status") == "success"]
    if ok:
        best = max(ok, key=lambda r: (r.get("AP") or -1, r.get("AP50") or -1))
        best_ov = float(best["overlap"])
        if best_ov == min(OVERLAPS):
            configs2 = [(int(best["slice_size"]), 0.1)]
        elif best_ov == max(OVERLAPS):
            configs2 = [(int(best["slice_size"]), 0.6)]
        else:
            configs2 = []
        for ss, ov in configs2:
            cfg_id = f"p2b_s{ss}_o{ov}_edge"
            print(f"=== {cfg_id} (edge extension) ===", flush=True)
            row = run_one(cfg_id, ss, ov, root)
            row.update({
                "slice_imgsz": SLICE_IMGSZ,
                "postprocess_type": POSTPROCESS_TYPE,
                "match_metric": MATCH_METRIC,
                "match_threshold": MATCH_THRESHOLD,
                "force_postprocess_type": True,
                "full_page_pass": False,
                "conf": CONF,
                "max_det": MAX_DET,
                "edge_extension": True,
            })
            rows.append(row)
            flush()
            print(
                f"[{cfg_id}] {row.get('status')} AP50={row.get('AP50')} "
                f"macro={row.get('macro_per_page_ap50')}",
                flush=True,
            )

    summary = {
        "timestamp_utc": ts,
        "results_dir": str(root),
        "fixed": {
            "split": "val",
            "slice_imgsz": SLICE_IMGSZ,
            "postprocess_type": POSTPROCESS_TYPE,
            "match_metric": MATCH_METRIC,
            "match_threshold": MATCH_THRESHOLD,
            "force_postprocess_type": True,
            "conf": CONF,
            "max_det": MAX_DET,
            "full_page_pass": False,
        },
        "grid": {"slice_sizes": list(SLICE_SIZES), "overlaps": list(OVERLAPS),
                 "effective_slice_sizes": sizes},
        "n_configs": len(rows),
        "best_by_AP50": max(ok, key=lambda r: r.get("AP50") or -1)["config_id"] if ok else None,
        "best_by_AP": max(ok, key=lambda r: r.get("AP") or -1)["config_id"] if ok else None,
        "note": "Winner selection uses AP (primary) and AP50 (secondary).",
    }
    (root / "phase2b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nGrid complete: {csv_path}")
    print(f"Summary: {root / 'phase2b_summary.json'}")


if __name__ == "__main__":
    main()