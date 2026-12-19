# Phase 3 amendments (recorded only — NOT applied, awaiting approval)

## Variant B pilot
- Tile-train T in {768, 1024}, overlap 0.2, imgsz 640, seed 0.
- Test split never tiled.
- Before each full run: 1-epoch timing probe (different run_name, temporary project dir).
- Stop and ask if the projection exceeds 90 minutes.
- Evaluate B with SAHI at slice size T, slice imgsz 640, postprocess forced, plus Stage-3 re-tune.

## Variant A2 control
- Retrain on FULL pages at imgsz 640 (batch 1, mosaic 0, seed 0, deterministic).
- Training/inference scale match without tiling.
- If out of VRAM: report, retry imgsz 576.
- New run_name; NEVER overwrite yolo26s_baseline_seed0.
- Evaluate A2 with plain full-page inference at its own training imgsz.

## Comparison (all phases)
- Evaluate everything on the same val pages with per-source, per-page, and size-tercile tables.
- Baseline for comparison: the best Phase-2d configuration of the baseline model.

## Status
- Recorded 2026-12-19 during Phase 2d. Not started. Awaiting explicit approval.