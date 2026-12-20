# Phase 4 — SAHI Validation, Multi-Seed Verification & Detection Freeze (Freeze Gate)

Validation split only (`pages_val.json`, 10 pages). No test access. No commits.
All numbers from actual runs or source-faithful calculations.

## 1. Discrepancies, failures, deviations (first)

1. **Seed 1 i640 had 1 degenerate prediction** — a single box with height=0
   (`image_id=22, bbox=[943.43,0,75.13,0], score=0.001555`) out of 7742. The
   shared evaluator rejects non-positive bbox sizes, so the raw file cannot be
   scored. Per "do not silently change settings," I did NOT edit the original
   prediction file. I scored an explicitly-labeled copy with only that 1
   non-positive box removed (`..._i640_..._filtered_eval.json`, 7741 preds) and
   report the deviation here. All other 5 seed/resolution files had 0 degenerate
   boxes. Effect is negligible (1 box of 7742 at conf 0.0016).
2. **SAHI runtime-verification bug caught and fixed:** my first Seed-1 SAHI run
   accidentally used Seed 0's weights (predictions byte-identical to Seed 0).
   Fixed `scripts/phase4_sahi_verify.py` to take `--weights` and re-ran Seed 1
   with Seed 1's best.pt (11290 preds, now distinct). The erroneous first output
   was discarded (not used).
3. **Optimizer-update sim bug in my first pass:** using `last_opt_step=0` gave
   540 (nbs=4) / 36 (nbs=64). The trainer initializes `last_opt_step=-1`
   (trainer.py:486), which yields the correct **541 / 37** and matches Phase 3A.
   Final counts use the corrected simulation.
4. `effective_match_threshold` is not emitted as a separate meta field by
   `predict_sliced_coco`; however the requested `match_threshold=0.5` IS passed
   to `get_sliced_prediction(postprocess_match_threshold=...)` (sahi_infer.py:182)
   and recorded in meta, and `force_postprocess_type=True` prevents the silent
   downgrade to NMS. Effective pp type/metric confirmed GREEDYNMM/IOU per config.

No other failures. No tile training, no Phase 3B, no extra seeds/Sprint 3.

## 2. SAHI comparison (Step 1, Seed 0) + Rule S

Runtime verification (proven at actual `model.predict` calls via YOLO.__call__
instrumentation) for BOTH configs on Seed 0: max_det=3000, iou=0.5, conf=0.001,
imgsz=768 per slice; effective pp GREEDYNMM/IOU thr 0.5, force=True, per_call_iou
0.5, per_call_max_det 3000. No page hit the post-merge cap; no slice hit the
per-call cap.

| config | slice / inf-imgsz / overlap | preds | AP | AP50 | AP75 | macro AP50 | woL{3,50} | AR@3000 | cap pages | s/p sec | small AP50 | MEH AP50 | Unas AP50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| plain Seed0 i768 | — | 9565 | 0.3605 | 0.6979 | 0.3429 | 0.6237 | 0.7208 | 0.4573 | 0 | 0.93 | 0.5410 | 0.6652 | 0.8448 |
| SAHI-2048 | 2048/768/0.2 | 12322 | 0.3614 | 0.6697 | 0.3645 | 0.6234 | 0.6627 | 0.4882 | 0 | 0.86 | 0.4908 | 0.6369 | 0.8449 |
| SAHI-1536 | 1536/768/0.2 | 13793 | 0.2642 | 0.4774 | 0.2661 | 0.5911 | 0.4360 | 0.5180 | 2 | 0.56 | 0.2135 | 0.4336 | 0.8559 |

**Rule S (Seed 0) vs plain i768 (0.6979):**
- SAHI-2048: diff −0.0282 (<0.02, not an exceedance), macro 0.6234 < 0.6237 → **PLAIN**
- SAHI-1536: diff −0.2205, macro lower → **PLAIN**
- Better SAHI config = SAHI-2048 (but still below plain).

**Step 1 result: Plain inference selected on Seed 0.**

## 3. Step 2 — Training Seeds 1 and 2 (A2 recipe, only seed changed)

Config diff (A2 config vs Seed0 args.yaml): all 16 training keys identical
(imgsz 640, batch 1, nbs 4, epochs 50, patience 50, optimizer auto, lr0/lrf 0.01,
momentum 0.937, wd 0.0005, warmup 3.0, mosaic 0, workers 0, deterministic true,
max_det 1000); only `seed` differs (0→1, 0→2). Both initialized from
`models/yolo26s.pt` (SHA `646f8bc3…4a1b`), not from any trained checkpoint.

| seed | epochs | best ep (fitness) | mAP50@best | mean epoch | total | optimizer | updates | identical val epochs |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| 0 (Gate 3A) | 50/50 | 46 (0.3425) | 0.6379 | 19.84s | 16.5 min | AdamW lr0.002 | 541 | 0 |
| 1 | 50/50 | 50 (0.3520) | 0.6502 | 8.76s | 7.3 min | AdamW lr0.002 | 541 | 0 |
| 2 | 50/50 | 50 (0.3464) | 0.6428 | 9.44s | 7.9 min | AdamW lr0.002 | 541 | 0 |

- Epoch-time guard: all < 1.5× Seed 0 (Seed0 19.84s → guard 29.8s); Seeds 1/2 faster.
- No OOM, no retries. All artifacts present (best.pt/last.pt/results.csv 50 rows/
  train.log/run_meta/plots). Weights path printed = `models/yolo26s.pt` for all.
- **Optimizer update count (source-faithful sim, trainer.py:486 `last_opt_step=-1`,
  warmup ramp ni<=nw, global last_opt_step, no end flush):** nbs=4, N=41, batch 1,
  50 ep, warmup 3 → nw=123, 2050 iters → **541** (matches expectation). Runtime
  observed: the trainer logs AdamW(lr=0.002) but does not print a step count, so
  runtime-observed updates = NOT RECORDED as a direct counter; simulated = 541.
  (For reference, baseline nbs=64 = 37.)

## 4. Step 3 — Validation across all 3 seeds (plain, conf 0.001, iou 0.5, max_det 3000)

### Per-seed (imgsz 640 / 768)
| seed | res | AP | AP50 | AP75 | AR100 | AR1000 | AR3000 | macro | woL{3,50} | preds | cap | small | med | large | MEH | Unas | F1thr | P | R | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 640 | 0.3153 | 0.6486 | 0.2753 | 0.1672 | 0.3963 | 0.4013 | 0.6309 | 0.7165 | 8201 | 0 | 0.4360 | 0.6411 | 0.7663 | 0.6025 | 0.8515 | 0.2 | 0.7451 | 0.6186 | 0.6760 |
| 0 | 768 | 0.3605 | 0.6979 | 0.3429 | 0.1749 | 0.4492 | 0.4573 | 0.6237 | 0.7208 | 9565 | 0 | 0.5410 | 0.7354 | 0.7741 | 0.6652 | 0.8448 | 0.2 | 0.7566 | 0.6451 | 0.6964 |
| 1 | 640 | 0.3240 | 0.6718 | 0.2730 | 0.1676 | 0.4039 | 0.4122 | 0.6362 | 0.7210 | 7741* | 0 | 0.4991 | 0.6645 | 0.7635 | 0.6275 | 0.8678 | 0.25 | 0.7655 | 0.6296 | 0.6909 |
| 1 | 768 | 0.3679 | 0.7147 | 0.3421 | 0.1739 | 0.4530 | 0.4673 | 0.6257 | 0.7306 | 8801 | 0 | 0.6108 | 0.7289 | 0.7672 | 0.6823 | 0.8569 | 0.25 | 0.7675 | 0.6663 | 0.7133 |
| 2 | 640 | 0.3215 | 0.6666 | 0.2750 | 0.1678 | 0.4059 | 0.4101 | 0.6353 | 0.7292 | 8792 | 0 | 0.4680 | 0.6413 | 0.7910 | 0.6145 | 0.8783 | 0.2 | 0.7163 | 0.6422 | 0.6773 |
| 2 | 768 | 0.3677 | 0.7067 | 0.3527 | 0.1792 | 0.4592 | 0.4714 | 0.6316 | 0.7143 | 10546 | 0 | 0.5204 | 0.7244 | 0.8026 | 0.6670 | 0.8785 | 0.2 | 0.7048 | 0.6891 | 0.6969 |

\* seed1 i640 = 7741 after removing the 1 degenerate box (deviation #1).

### Aggregate across 3 seeds (mean ± sample sd, ddof=1)
| metric | i640 mean±sd | i768 mean±sd |
|---|---|---|
| AP | 0.3203 ± 0.0045 | 0.3654 ± 0.0042 |
| AP50 | 0.6623 ± 0.0122 | 0.7064 ± 0.0084 |
| AP75 | 0.2744 ± 0.0013 | 0.3459 ± 0.0059 |
| AR@100 | 0.1675 ± 0.0003 | 0.1760 ± 0.0028 |
| AR@1000 | 0.4020 ± 0.0051 | 0.4538 ± 0.0050 |
| AR@3000 | 0.4079 ± 0.0058 | 0.4654 ± 0.0072 |
| macro AP50 | 0.6341 ± 0.0029 | 0.6270 ± 0.0041 |
| woL{3,50} AP50 | 0.7222 ± 0.0064 | 0.7219 ± 0.0082 |
| preds | 8244.7 ± 526.9 | 9637.3 ± 874.7 |
| cap pages | 0.000 ± 0.000 | 0.000 ± 0.000 |
| small tercile AP50 | 0.4677 ± 0.0316 | 0.5574 ± 0.0474 |
| medium tercile AP50 | 0.6490 ± 0.0135 | 0.7296 ± 0.0055 |
| large tercile AP50 | 0.7736 ± 0.0151 | 0.7813 ± 0.0188 |
| MEH AP50 | 0.6148 ± 0.0125 | 0.6715 ± 0.0094 |
| Unas AP50 | 0.8659 ± 0.0135 | 0.8601 ± 0.0171 |

Descriptive only (3 seeds); no significance claim.

## 5. Step 4 — Pre-registered selection rules

- **Rule 1 (resolution):** mean AP50 i768 0.7064 vs i640 0.6623, diff +0.0441 ≥ 0.01
  → choose **768**.
- **Rule 2 (primary seed @768):** seed0 0.6979, seed1 0.7147, seed2 0.7067 → highest
  seed1 → **primary seed = 1**.
- **Rule 3 (operating threshold):** F1-optimal for seed1@768 = **0.25** (P 0.7675 /
  R 0.6663 / F1 0.7133). Map-export conf stays 0.001.
- **Rule 4 (plain vs SAHI):** primary seed = 1 (not 0), so run better SAHI config
  (SAHI-2048) once on Seed 1 with identical settings + runtime verification.
  Seed1 plain i768 AP50 0.7147 / macro 0.6257 vs SAHI-2048 0.7131 / macro 0.6279:
  diff −0.0016 (<0.01 tie), macro_ok true → does not meet "exceed by ≥0.02" → **PLAIN**.

**Final selection: Plain inference, inference imgsz 768, primary seed 1,
operating threshold 0.25 (export conf 0.001).**

## 6. Step 5 — Freeze file

`configs/detection/frozen_detection.yaml` — created and verified (valid YAML;
checksums recomputed and matched). Contents:
- Checkpoints: seed0 `42f4a843…33f`, seed1 `2f4c1a2c…8538`, seed2 `7cb920e7…5a5e`
  (best.pt each); pretrained init `models/yolo26s.pt` SHA `646f8bc3…4a1b`.
- Selected config: primary_seed 1, training_imgsz 640, inference_imgsz 768, iou 0.5,
  max_det 3000, map_export_conf 0.001, operating_conf_threshold 0.25, method plain.
- Reproducibility: evaluator maxDets [100,1000,3000]; versions
  (ultralytics 8.4.245, torch 2.14.0+cu132, python 3.13.5, sahi 0.14.2);
  git commit 5753de7, dirty true.
- **SHA-256(frozen_detection.yaml) = `4be1e9cc174f600a492ac80c7852f3ab217092d28e1fef70e4e0768eda22d011`**

## 7. Tests, repo status, files

- Tests: full suite **117 passed** (no new tests required for Phase 4; all prior
  Track E + others green). `test_yolo_runner.py` 8 passed.
- Repo: HEAD `5753de7`, no new commits. Modified tracked: none. New untracked:
  `scripts/phase4_{sahi_verify,train_seed,eval_seeds,make_freeze}.py`,
  `results/phase4/**`, `configs/detection/frozen_detection.yaml`. No deletions,
  no commits, no overwrites of Seed 0/baseline artifacts (Seed 0 dir untouched).
- Created: `scripts/phase4_sahi_verify.py`, `scripts/phase4_train_seed.py`,
  `scripts/phase4_eval_seeds.py`, `scripts/phase4_make_freeze.py`;
  `results/phase4/sahi_seed0_20261220/`, `results/phase4/sahi_seed1_20261220/`
  (predictions + runtime_verification.json + evals),
  `results/phase4/predictions/seed{0,1,2}_val_i{640,768}_*.json(+meta)` incl. the
  documented filtered eval copy, `results/phase4/eval_seed{0,1,2}_i{640,768}.json`,
  `eval_SAHI-2048_seed1.json`, `eval_all_seeds.json`; plus the three trained seed
  run dirs (`models/yolo/yolo26s_a2_i640_nbs4_seed{1,2}/`).
- Freeze YAML SHA-256: `4be1e9cc174f600a492ac80c7852f3ab217092d28e1fef70e4e0768eda22d011`.

## Explicit confirmations
- No test split access (pages_val.json only; no test eval script created/run).
- No commits (HEAD 5753de7 unchanged).
- No existing run/baseline artifacts overwritten (Seed 0 and baseline dirs untouched).
- No tile training (Experiment B).
- No Sprint 3 / Phase 3B / additional experiments.

**STOP at the Freeze Gate.** Awaiting explicit approval by replying
`FREEZE APPROVED 4be1e9cc174f600a492ac80c7852f3ab217092d28e1fef70e4e0768eda22d011`.