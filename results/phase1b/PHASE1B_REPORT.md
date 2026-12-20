# Phase 1B — Frozen Detector → Validation Ground-Truth Matching

## Inference configuration
- Checkpoint: `C:\Users\youse\Downloads\CV Hiro\Hieroglyphics-Translator\models\yolo\yolo26s_a2_i640_nbs4_seed1\weights\best.pt`
- Seed: 1 (primary)
- Split: val (validation only)
- Inference: imgsz=768, conf=0.25, NMS IoU=0.5, max_det=3000, plain full-page (no SAHI)
- Matching IoU threshold: 0.5
- Assignment: maximum-cardinality one-to-one, then maximum total IoU (scipy linear_sum_assignment)

## Aggregate results
| metric | value |
|---|---|
| predictions | 2133 |
| GT | 2457 |
| TP | 1637 |
| FP | 496 |
| FN | 820 |
| duplicate detections (diagnostic subset of FP) | 11 |
| localization failures (FP overlapping GT < threshold) | 312 |

Accounting verification (TP+FP==preds, TP+FN==GT): **PASS**

## Per-page
| image_id | pred | GT | TP | FP | FN | dup | loc-fail |
|---|---|---|---|---|---|---|---|
| 3 | 461 | 455 | 372 | 89 | 83 | 2 | 79 |
| 15 | 319 | 191 | 181 | 138 | 10 | 1 | 21 |
| 20 | 0 | 123 | 0 | 0 | 123 | 0 | 0 |
| 22 | 9 | 20 | 5 | 4 | 15 | 0 | 3 |
| 23 | 250 | 260 | 218 | 32 | 42 | 1 | 30 |
| 27 | 22 | 47 | 20 | 2 | 27 | 0 | 2 |
| 42 | 327 | 282 | 266 | 61 | 16 | 3 | 23 |
| 50 | 663 | 878 | 501 | 162 | 377 | 4 | 146 |
| 55 | 82 | 164 | 74 | 8 | 90 | 0 | 8 |
| 57 | 0 | 37 | 0 | 0 | 37 | 0 | 0 |

## Run metadata
- frozen YAML SHA-256: `4be1e9cc174f600a492ac80c7852f3ab217092d28e1fef70e4e0768eda22d011`
- weights SHA-256: `2f4c1a2ce78467922b8ed30f4668d2e1a7e390c1f8d20bd685028275cb588538`
- software: python 3.13.5, ultralytics 8.4.245
- timestamp (UTC): 2026-12-20T03:03:17.432649+00:00

## Notes
- Duplicate detections are a diagnostic subset of FP (not additional FP).
- Localization failures are FP that overlap a GT but remain below the matching threshold.
- Empty-prediction pages and GT-only pages are reported per page.
