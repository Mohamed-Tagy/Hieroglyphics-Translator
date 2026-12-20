"""Phase 2b analysis: paired table, largest-page exclusion, page-level detail.

Reads the batch manifests and writes a single summary JSON/CSV for the report.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from hieroglyph.detection.coco_eval import (
    compare_paired_per_page,
    evaluate_coco_predictions,
    evaluate_without_largest_pages,
)
from hieroglyph.utils.paths import REPO_ROOT, results_dir


def load_manifests(root: Path) -> list[dict[str, Any]]:
    """Load every per-config result manifest under a run root."""
    return [
        json.loads(f.read_text(encoding="utf-8"))
        for f in sorted((root / "results").glob("*.json"))
        if f.is_file()
    ]


def build_paired_table(
    root: Path, sliced_ids: list[str], base_pred: Path
) -> dict[str, Any]:
    """Paired sliced-minus-unsliced AP50 per page, matched by image_id."""
    base_rep = evaluate_coco_predictions(
        base_pred, split="val",
        output_path=root / "_base_rep.metrics.json",
    )
    per_config: dict[str, Any] = {}
    for cid in sliced_ids:
        pred = root / "predictions" / f"{cid}.json"
        if not pred.is_file():
            continue
        rep = evaluate_coco_predictions(
            pred, split="val",
            output_path=root / f"_rep_{cid}.metrics.json",
        )
        pair = compare_paired_per_page(base_rep, rep)
        per_config[cid] = {
            "paired": pair,
            "macro_per_page_ap50": rep.get("macro_per_page_ap50"),
            "AP50": rep["coco_metrics"]["AP50"],
        }
    return per_config


def largest_page_analysis(
    pred: Path, root: Path, exclude: list[int] = (3, 50)
) -> dict[str, Any]:
    """Aggregate AP50 with and without the two largest pages (ids 3 and 50)."""
    full = evaluate_coco_predictions(
        pred, split="val",
        output_path=root / "_full.metrics.json",
    )
    drop = evaluate_without_largest_pages(
        pred, split="val", exclude_image_ids=list(exclude),
        output_path=root / "_drop.metrics.json",
    )
    return {
        "full_AP50": full["coco_metrics"]["AP50"],
        "full_macro": full.get("macro_per_page_ap50"),
        "excluded": drop["excluded_image_ids"],
        "without_AP50": drop["AP50"],
        "without_macro": drop["macro_per_page_ap50"]["macro_per_page_ap50"],
        "n_pages_remaining": drop["n_pages_remaining"],
        "n_gt_remaining": drop["n_gt_remaining"],
        "n_gt_excluded": drop["n_gt_excluded"],
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    root: Path = args.root

    manifests = load_manifests(root)
    ok = [m for m in manifests if m.get("status") == "success"]
    print(f"configs: {len(manifests)} (success: {len(ok)})")
    print(f"{'config':22} {'AP50':>8} {'macro':>8} {'w/oL':>8} {'maxdet_pg':>10} {'imp/wr/eq':>12}")
    for m in sorted(manifests, key=lambda r: r["config_id"]):
        if m.get("status") != "success":
            print(f"{m['config_id']:22} FAIL {str(m.get('error'))[:80]}")
            continue
        print(
            f"{m['config_id']:22} {m['AP50']:8.4f} {m['macro_per_page_ap50']:8.4f} "
            f"{m['without_largest_AP50']:8.4f} {m['pages_hit_max_det']:>10} "
            f"{m.get('n_pages_improved',0)}/{m.get('n_pages_worse',0)}/{m.get('n_pages_equal',0):>3}"
        )


if __name__ == "__main__":
    main()