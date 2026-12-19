"""Run sequential SAHI validation sweep (Stages 1-5) on pages_val.json only."""

from __future__ import annotations

import csv
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

from hieroglyph.detection.coco_eval import evaluate_coco_predictions
from hieroglyph.detection.sahi_infer import (
    _git_info,
    _sha256_file,
    default_sliced_output_path,
    predict_sliced_coco,
)
from hieroglyph.utils.paths import REPO_ROOT, results_dir


def main() -> None:
    weights = REPO_ROOT / "models" / "yolo" / "yolo26s_baseline_seed0" / "weights" / "best.pt"
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    sweep_csv = results_dir() / "metrics" / "sweeps" / f"sahi_val_sweep_{ts}.csv"
    sweep_csv.parent.mkdir(parents=True, exist_ok=True)
    sweep_preds_dir = results_dir() / "predictions" / "sweeps" / ts
    sweep_preds_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "config_id", "stage", "slice_size", "overlap", "slice_imgsz",
        "postprocess_type", "match_metric", "match_threshold", "full_page_pass",
        "AP", "AP50", "AR_3000", "num_predictions", "max_preds_per_image",
        "runtime_per_page_sec", "total_runtime_sec", "status", "error",
    ]
    rows: list[dict[str, Any]] = []

    def run_cfg(cfg_id: str, stage: str, **kw: Any) -> dict[str, Any]:
        out_json = sweep_preds_dir / f"{cfg_id}.json"
        t0 = time.perf_counter()
        try:
            preds, meta = predict_sliced_coco(
                weights_path=weights,
                split="val",
                conf=0.001,
                max_det=3000,
                output_path=out_json,
                **kw,
            )
            rep = evaluate_coco_predictions(
                out_json,
                split="val",
                output_path=sweep_preds_dir / f"{cfg_id}.metrics.json",
                include_breakdowns=False,
            )
            row = {
                "config_id": cfg_id,
                "stage": stage,
                **kw,
                "AP": rep["coco_metrics"]["AP"],
                "AP50": rep["coco_metrics"]["AP50"],
                "AR_3000": rep["coco_metrics"]["AR_3000"],
                "num_predictions": len(preds),
                "max_preds_per_image": meta["max_predictions_per_image"],
                "runtime_per_page_sec": meta["runtime_per_page_sec"],
                "total_runtime_sec": round(time.perf_counter() - t0, 3),
                "status": "success",
                "error": "",
            }
        except Exception as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            row = {
                "config_id": cfg_id,
                "stage": stage,
                **kw,
                "AP": -1.0,
                "AP50": -1.0,
                "AR_3000": -1.0,
                "num_predictions": 0,
                "max_preds_per_image": 0,
                "runtime_per_page_sec": 0.0,
                "total_runtime_sec": round(time.perf_counter() - t0, 3),
                "status": "failure",
                "error": str(exc),
            }
        rows.append(row)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        with sweep_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"[{cfg_id}] status={row['status']} AP={row['AP']:.4f} AP50={row['AP50']:.4f} ({row['runtime_per_page_sec']}s/pg)")
        return row

    def pick_best(candidates: list[dict[str, Any]]) -> dict[str, Any]:
        ok = [r for r in candidates if r["status"] == "success"]
        return max(ok, key=lambda r: (r["AP"], r["AP50"], -r["runtime_per_page_sec"]))

    # Stage 1: Slice size
    s1_rows = []
    for sz in (512, 768, 1024, 1536):
        s1_rows.append(run_cfg(
            f"s1_sz{sz}", "stage1_slice_size",
            slice_size=sz, overlap=0.2, slice_imgsz=512,
            postprocess_type="GREEDYNMM", match_metric="IOS", match_threshold=0.5,
            full_page_pass=False,
        ))
    best = pick_best(s1_rows)

    # Stage 2: Overlap
    s2_rows = [best]
    for ov in (0.1, 0.3, 0.4):
        s2_rows.append(run_cfg(
            f"s2_ov{ov}", "stage2_overlap",
            slice_size=best["slice_size"], overlap=ov, slice_imgsz=512,
            postprocess_type="GREEDYNMM", match_metric="IOS", match_threshold=0.5,
            full_page_pass=False,
        ))
    best = pick_best(s2_rows)

    # Stage 3: Reduced postprocessing grid (no raw-detection cache)
    s3a_rows = []
    for pp in ("GREEDYNMM", "NMM", "NMS"):
        for mm in ("IOS", "IOU"):
            if pp == "GREEDYNMM" and mm == "IOS":
                s3a_rows.append(best)
                continue
            s3a_rows.append(run_cfg(
                f"s3a_{pp}_{mm}", "stage3_postprocess",
                slice_size=best["slice_size"], overlap=best["overlap"], slice_imgsz=512,
                postprocess_type=pp, match_metric=mm, match_threshold=0.5,
                full_page_pass=False,
            ))
    best = pick_best(s3a_rows)

    s3b_rows = [best]
    for thr in (0.3, 0.7):
        s3b_rows.append(run_cfg(
            f"s3b_thr{thr}", "stage3_threshold",
            slice_size=best["slice_size"], overlap=best["overlap"], slice_imgsz=512,
            postprocess_type=best["postprocess_type"], match_metric=best["match_metric"],
            match_threshold=thr, full_page_pass=False,
        ))
    best = pick_best(s3b_rows)

    # Stage 4: Full-page pass
    s4_row = run_cfg(
        "s4_fullpage", "stage4_full_page",
        slice_size=best["slice_size"], overlap=best["overlap"], slice_imgsz=512,
        postprocess_type=best["postprocess_type"], match_metric=best["match_metric"],
        match_threshold=best["match_threshold"], full_page_pass=True,
    )
    best = pick_best([best, s4_row])

    # Stage 5: Slice imgsz
    s5_rows = [best]
    for isz in (640, 768):
        s5_rows.append(run_cfg(
            f"s5_imgsz{isz}", "stage5_slice_imgsz",
            slice_size=best["slice_size"], overlap=best["overlap"], slice_imgsz=isz,
            postprocess_type=best["postprocess_type"], match_metric=best["match_metric"],
            match_threshold=best["match_threshold"], full_page_pass=best["full_page_pass"],
        ))
    best = pick_best(s5_rows)

    # Export final winning val predictions & evaluate
    final_out = default_sliced_output_path("yolo26s", best["slice_size"], best["overlap"], "val")
    preds, meta = predict_sliced_coco(
        weights_path=weights,
        split="val",
        slice_size=best["slice_size"],
        overlap=best["overlap"],
        slice_imgsz=best["slice_imgsz"],
        postprocess_type=best["postprocess_type"],
        match_metric=best["match_metric"],
        match_threshold=best["match_threshold"],
        full_page_pass=best["full_page_pass"],
        conf=0.001,
        max_det=3000,
        output_path=final_out,
    )
    final_rep = evaluate_coco_predictions(final_out, split="val")
    op_best = final_rep["f1_optimal_operating_point"]
    git_commit, git_dirty = _git_info()

    best_cfg = {
        "model": "yolo26s.pt",
        "checkpoint_path": str(weights.resolve()),
        "checkpoint_sha256": _sha256_file(weights),
        "slice_size": best["slice_size"],
        "overlap": best["overlap"],
        "slice_imgsz": best["slice_imgsz"],
        "postprocess_type": best["postprocess_type"],
        "match_metric": best["match_metric"],
        "match_threshold": best["match_threshold"],
        "full_page_pass": best["full_page_pass"],
        "map_conf": 0.001,
        "max_det": 3000,
        "operating_point_conf": op_best["threshold"],
        "val_operating_point": op_best,
        "val_coco_metrics": final_rep["coco_metrics"],
        "dataset_split": "val",
        "config_hash": meta["config_hash"],
        "sahi_version": str(meta["sahi_version"]),
        "ultralytics_version": str(meta["ultralytics_version"]),
        "torch_version": str(meta["torch_version"]),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }
    best_yaml = REPO_ROOT / "configs" / "detection" / "sahi_val_best.yaml"
    with best_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(best_cfg, f, sort_keys=False)

    print(f"Sweep complete. CSV: {sweep_csv}")
    print(f"Winner: {best['config_id']} -> AP={best['AP']:.4f}, AP50={best['AP50']:.4f}")
    print(f"Saved best config to {best_yaml} and predictions to {final_out}")


if __name__ == "__main__":
    main()
