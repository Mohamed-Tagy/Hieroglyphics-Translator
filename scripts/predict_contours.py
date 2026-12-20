"""Run Track A classical contour sign detection or validation ablation sweep."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hieroglyph.detection.contours import (
    ContourDetectorConfig,
    default_contour_output_path,
    detect_signs_on_image,
    evaluate_coco_predictions,
    load_contour_config,
    load_page_grayscale,
    predict_contours_coco,
)
from hieroglyph.utils.paths import processed_dir, results_dir, splits_dir


def _run_sweep(sweep_cfg_path: Path, out_csv: Path, best_pred_out: Path) -> None:
    """Run validation-only ablation sweep on ``pages_val.json`` and save CSV + best JSON."""
    raw = load_contour_config(sweep_cfg_path)
    base_params: dict[str, Any] = dict(raw.get("defaults", {}))
    candidates: list[dict[str, Any]] = list(raw.get("candidates", []))
    if not candidates:
        raise ValueError(f"No 'candidates' entries found in sweep config: {sweep_cfg_path}")

    coco_val_path = splits_dir() / "pages_val.json"
    coco_val = json.loads(coco_val_path.read_text(encoding="utf-8"))
    categories = coco_val.get("categories", [])
    cat_id = 1
    for c in categories:
        if str(c.get("name", "")).strip().lower() == "sign":
            cat_id = int(c["id"])
            break

    pages_root = processed_dir() / "pages"
    pages_cache: list[tuple[int, np.ndarray]] = []
    for img_info in coco_val["images"]:
        p = pages_root / img_info["file_name"]
        gray = load_page_grayscale(
            p,
            expected_width=int(img_info["width"]),
            expected_height=int(img_info["height"]),
        )
        pages_cache.append((int(img_info["id"]), gray))

    n_pages = len(pages_cache)
    rows: list[dict[str, Any]] = []
    best_key = (-1.0, -1.0, -1.0)
    best_cfg: ContourDetectorConfig | None = None
    best_name = ""

    for entry in candidates:
        name = str(entry.get("name", f"cand_{len(rows)}"))
        merged = {**base_params, **{k: v for k, v in entry.items() if k != "name"}}
        cfg = ContourDetectorConfig.from_dict(merged)

        t0 = time.perf_counter()
        preds: list[dict[str, Any]] = []
        for image_id, gray in pages_cache:
            boxes, scores = detect_signs_on_image(gray, cfg)
            for (x, y, bw, bh), s in zip(boxes.tolist(), scores.tolist()):
                if bw <= 0.0 or bh <= 0.0:
                    continue
                preds.append(
                    {
                        "image_id": image_id,
                        "category_id": cat_id,
                        "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                        "score": round(min(max(float(s), 0.0), 1.0), 6),
                    }
                )
        elapsed = time.perf_counter() - t0
        metrics = evaluate_coco_predictions(coco_val_path, preds)

        row = {
            "name": name,
            "fg_mode": cfg.fg_mode,
            "clahe_clip": cfg.clahe_clip,
            "adaptive_block_frac": cfg.adaptive_block_frac,
            "adaptive_c": cfg.adaptive_c,
            "close_ksize": cfg.close_ksize,
            "close_frac": cfg.close_frac,
            "remove_lines": cfg.remove_lines,
            "strip_oversized_cc": cfg.strip_oversized_cc,
            "nms_iou": cfg.nms_iou,
            "contain_thresh": cfg.contain_thresh,
            "num_preds": int(metrics["num_preds"]),
            "preds_per_page": round(metrics["num_preds"] / max(n_pages, 1), 1),
            "map50_d100": round(metrics["map50_d100"], 6),
            "map50_95_d100": round(metrics["map50_95_d100"], 6),
            "ar_d100": round(metrics["ar_d100"], 6),
            "map50_d1000": round(metrics["map50_d1000"], 6),
            "map50_95_d1000": round(metrics["map50_95_d1000"], 6),
            "ar_d1000": round(metrics["ar_d1000"], 6),
            "runtime_sec": round(elapsed, 3),
        }
        rows.append(row)

        # Select primary winner by mAP@0.5 (maxDets=1000, matching Track E max_det=1000),
        # breaking ties by mAP@0.5:0.95 (maxDets=1000) and mAP@0.5 (maxDets=100).
        key = (metrics["map50_d1000"], metrics["map50_95_d1000"], metrics["map50_d100"])
        if key > best_key:
            best_key = key
            best_cfg = cfg
            best_name = name

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    print(f"=== Contour Detector Validation Ablation ({n_pages} pages in pages_val.json) ===")
    display_cols = [
        "name",
        "fg_mode",
        "preds_per_page",
        "map50_d100",
        "map50_95_d100",
        "map50_d1000",
        "map50_95_d1000",
        "ar_d1000",
        "runtime_sec",
    ]
    print(df[display_cols].to_string(index=False))
    print(f"\nSaved validation ablation table to: {out_csv}")

    assert best_cfg is not None
    predict_contours_coco(
        best_cfg,
        split="val",
        output_path=best_pred_out,
        config_name=f"contour_baseline ({best_name})",
        allow_test=False,
    )
    print(
        f"Best val contour config: '{best_name}' -> "
        f"mAP@0.5(d1000)={best_key[0]:.4f}, mAP@0.5:0.95(d1000)={best_key[1]:.4f}, "
        f"mAP@0.5(d100)={best_key[2]:.4f}"
    )
    print(f"Saved best validation COCO predictions to: {best_pred_out}")

    # Read-only reference check against Track E's unsliced YOLO validation JSON if present
    yolo_val_path = results_dir() / "predictions" / "det_yolo26s_unsliced-val.json"
    if yolo_val_path.is_file():
        yolo_m = evaluate_coco_predictions(coco_val_path, yolo_val_path)
        print(
            "\nReference (read-only) Track E det_yolo26s_unsliced-val.json on pages_val.json:\n"
            f"  num_preds={int(yolo_m['num_preds'])}, "
            f"mAP@0.5(d100)={yolo_m['map50_d100']:.4f}, "
            f"mAP@0.5:0.95(d100)={yolo_m['map50_95_d100']:.4f}, "
            f"mAP@0.5(d1000)={yolo_m['map50_d1000']:.4f}, "
            f"mAP@0.5:0.95(d1000)={yolo_m['map50_95_d1000']:.4f}, "
            f"AR(d1000)={yolo_m['ar_d1000']:.4f}"
        )


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for single-run contour detection or validation sweep."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=None,
        help="Path to single contour detector YAML config",
    )
    parser.add_argument(
        "--sweep",
        type=Path,
        default=None,
        help="Path to validation-only sweep YAML config",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="COCO page split to run inference on (default: val)",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Required explicit flag to permit inference on the held-out test split",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional COCO predictions output JSON path",
    )
    parser.add_argument(
        "--ablation-out",
        type=Path,
        default=None,
        help="Optional CSV path for --sweep validation ablation table",
    )
    args = parser.parse_args(argv)

    if args.sweep is not None:
        if args.split != "val":
            parser.error("--sweep is restricted strictly to --split val")
        ablation_csv = args.ablation_out or (
            results_dir() / "metrics" / "a_contour_val_ablation.csv"
        )
        best_pred = args.output or default_contour_output_path("baseline", "val")
        _run_sweep(args.sweep, ablation_csv, best_pred)
        return

    if args.config is None:
        parser.error("Provide either a config YAML path or --sweep <sweep_yaml>")

    if args.split == "test" and not args.allow_test:
        parser.error("--split test requires explicit --allow-test flag")

    raw_cfg = load_contour_config(args.config)
    cfg = ContourDetectorConfig.from_dict(raw_cfg)
    variant = str(raw_cfg.get("variant", "baseline"))
    output = args.output or default_contour_output_path(variant, args.split)

    if args.split == "test" and output.exists():
        print(
            f"Error: refusing to overwrite existing test prediction output: {output}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    t0 = time.perf_counter()
    preds = predict_contours_coco(
        cfg,
        split=args.split,
        output_path=output,
        config_name=str(raw_cfg.get("run_name", args.config.stem)),
        allow_test=args.allow_test,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"Saved {len(preds)} contour predictions on '{args.split}' in {elapsed:.2f}s to: {output}"
    )

    if args.split == "val":
        coco_gt = splits_dir() / "pages_val.json"
        metrics = evaluate_coco_predictions(coco_gt, preds)
        print(
            f"pages_val.json COCO scores: "
            f"mAP@0.5(d100)={metrics['map50_d100']:.4f}, "
            f"mAP@0.5:0.95(d100)={metrics['map50_95_d100']:.4f}, "
            f"mAP@0.5(d1000)={metrics['map50_d1000']:.4f}, "
            f"mAP@0.5:0.95(d1000)={metrics['map50_95_d1000']:.4f}"
        )


if __name__ == "__main__":
    main()
