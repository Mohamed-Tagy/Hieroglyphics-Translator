# Phase 5C — Offline Test Artifact Recovery & Summary Consolidation

**Nature:** Offline recovery ONLY from preserved Phase 5B metric JSON files. 
No new test evaluation, inference, or metric computation was performed. 
This is descriptive statistics (n=3), not statistical significance.

## Phase 5B execution outcome

- Seeds processed in order 0 → 1 → 2; all three completed with `status=ok`.
- The process crashed **only during summary assembly**, AFTER all seed evaluations completed:
  - Stored key: `without_largest_pages_AP50` (eval_test_frozen.py:294)
  - Read key: `without_largest_pages` (eval_test_frozen.py:179)
  - `KeyError: 'without_largest_pages'` → summary.json / per_seed.json / run.log were not written by Phase 5B.
- No retry or second invocation was performed. The original evaluator bug is preserved (not fixed here).
- The three-seed metrics below are extracted from the original evaluator-produced metric JSON files.

## Preflight / integrity (Phase 0)

- Branch `e/yolo-detector`, HEAD `75f034b`.
- Frozen YAML SHA-256 = `4be1e9cc174f600a492ac80c7852f3ab217092d28e1fef70e4e0768eda22d011` (matches approved).
- All 8 recorded hashes (frozen YAML, authorization, 3 predictions, 3 metrics) recomputed and **PASS**.
- Metadata hashes computed: seed0 `22cb7486ce0e6c7d9528aabca43ffac1cc0a53c6808261b5076b4e2aea44a478`, seed1 `f92e942585db7a23527d48ceb6826fd151835a0979bb847e4bd47d01ca132b1d`, seed2 `c7f62f3b8465378ff7c76ce191c846ad0efad6cbbc0fa91ffbc8d2ffc50bc114`.
- `summary.json`, `per_seed.json`, `run.log` confirmed ABSENT in Phase 5B output (expected).

## Per-seed metrics (source: preserved Phase 5B metric JSONs)

| Metric | Seed 0 | Seed 1 (primary) | Seed 2 | Mean | SD (ddof=1) |
|---|---:|---:|---:|---:|---:|
| AP@[.5:.95] | 0.261753 | 0.269856 | 0.275492 | 0.269034 | 0.006906 |
| AP50 | 0.550456 | 0.556696 | 0.575088 | 0.560747 | 0.012806 |
| AP75 | 0.227867 | 0.224340 | 0.233199 | 0.228469 | 0.004460 |
| AR@100 | 0.142303 | 0.146245 | 0.149668 | 0.146072 | 0.003686 |
| AR@1000 | 0.382241 | 0.397158 | 0.391826 | 0.390408 | 0.007559 |
| AR@3000 | 0.400705 | 0.409502 | 0.406515 | 0.405574 | 0.004473 |
| Macro per-page AP50 | 0.560135 | 0.585912 | 0.607785 | 0.584611 | 0.023852 |
| Precision @0.25 | 0.781455 | 0.770893 | 0.785383 | 0.779244 | 0.007494 |
| Recall @0.25 | 0.445851 | 0.443983 | 0.457054 | 0.448963 | 0.007069 |
| F1 @0.25 | 0.567768 | 0.563454 | 0.577836 | 0.569686 | 0.007380 |
| MEH AP50 | 0.494187 | 0.495608 | 0.514038 | 0.501278 | 0.011074 |
| Unas AP50 | 0.843530 | 0.880332 | 0.883680 | 0.869181 | 0.022277 |
| Small tercile AP50 | 0.338475 | 0.332379 | 0.326794 | 0.332549 | 0.005842 |
| Medium tercile AP50 | 0.680282 | 0.674739 | 0.691233 | 0.682085 | 0.008393 |
| Large tercile AP50 | 0.699618 | 0.725764 | 0.761023 | 0.728802 | 0.030815 |
| Total predictions | 18083 | 16336 | 16462 | 16960 | 974 |
| Pages at max_det cap | 1 | 1 | 1 | 1 | 0 |
| AP50 w/o largest pages | N/A | N/A | N/A | N/A | N/A |

## Largest-pages diagnostic

- **N/A.** The Phase 5B test manifest has 15 images (IDs 2–65) and does NOT contain page IDs 3 or 50, so the `exclude_image_ids=[3,50]` exclusion removed nothing; `without_largest_pages` was empty `{}` in every source JSON. Not inferred or reconstructed.

## Primary seed (1) results

- AP50=0.556696, AP=0.269856, macro AP50=0.585912, F1@0.25=0.563454, total_predictions=16336.

## Recovery outputs

- `results/phase5/recovery/per_seed.json` — per-seed values + source filename + source metrics SHA-256.
- `results/phase5/recovery/summary.json` — 3-seed mean/SD (ddof=1), primary seed=1, frozen YAML hash, recovery note, largest-pages=N/A.
- `results/phase5/recovery/recovery_report.md` — this file.
- No `run.log` created (no new evaluation run occurred).

## Restrictions observed

- Did not run eval_test_frozen.py, inference, training, validation, or evaluation.
- Did not access pages_test.json, test images, or test annotations.
- Did not call COCO evaluation or metric-computation functions; did not recalculate metrics from predictions.
- Did not modify/repair/regenerate prediction JSONs, frozen YAML, checkpoints, Phase 4/5B artifacts, the evaluator, or its tests.
- Only the three permitted metric JSONs were read (prediction access: optional SHA-256 only).
- No commit/stage/reset/clean/delete/overwrite.