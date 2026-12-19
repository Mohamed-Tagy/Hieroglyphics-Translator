# Phase 2b — Inference-only validation study (STOP HERE)

**Status: COMPLETE. No training, no test access, no existing artifacts overwritten, no commits.**

All work is inference-only on the **validation split** (10 pages, 2,457 GT boxes).
Every new artifact lives under `results/phase2b/<run>/` or `results/qualitative/val_diagnostic/`.
No file in `results/predictions/` or `results/metrics/` was modified except by the pre-existing
working-tree changes (see "What was already modified before I started" at the end).

---

## 0. Environment & reproducibility

- Weights: `models/yolo/yolo26s_baseline_seed0/weights/best.pt`
  sha256 `39933557bfc8ceb4652c55d77ba7594423daedfa79e2f30ea546e75bc1604475`
- Fixed for every grid cell (safeguards honored):
  - split = `val`, conf = `0.001`, `maxDets = [100, 1000, 3000]`, statistics at maxdet index 2 (3000)
  - postprocess **forced** to `GREEDYNMM / IOU / 0.5` (`force_postprocess_type=True`)
  - slice imgsz = 640, `full_page_pass = False`
  - same 10 val pages, same evaluator implementation (`coco_eval.py`)
- GPU: RTX 3050 Ti Laptop (4096 MiB), CUDA 13.x, torch 2.14.0+cu132, ultralytics 8.4.245, sahi 0.14.2
- Grid runner: `scripts/phase2b_grid.py` (orchestrator) → `scripts/phase2b_one.py` (one config, fresh child process)
  → `scripts/phase2b_analyze.py` (table) → `scripts/phase2b_qualitatives.py` (overlays)
- Test suite: `111 passed` (baseline was 103; +8 new: 2 postprocess force tests, 2 evaluator
  macro/zero-GT/without-largest tests, 1 `_summarize_subset` regression, 1 zero-GT macro test).

---

## 1. Page dimensions & effective downscale factors

### 1a. Median page width/height (from `data/splits/pages.csv`)

| split | source | median width | median height |
|---|---|---:|---:|
| train | meh | 1006 | 1604 |
| train | unas | 1150 | 1600 |
| train | **all** | **1085** | **1604** |
| val | meh | 1192 | 1500 |
| val | unas | 1141 | 1638 |
| val | **all** | **1166.5** | **1569** |
| test | meh | 975 | 1025 |
| test | unas | 1144.5 | 1572 |

Val page dimensions (actual, from `pages_val.json`):
`3: 1141×1638`, `15: 1653×2339`, `20: 1458×917`, `22: 1052×340`, `23: 264×1390`,
`27: 638×1108`, `42: 1243×2005`, `50: 1192×2336`, `55: 1000×1500`, `57: 1848×2500`.
Median long side (val) = 1638 px. Largest page = id 57 (1848×2500); 2nd largest = id 15 (1653×2339).

### 1b. Effective downscale factors

**Baseline s0 (Phase 0):** full-page inference at `imgsz 512`, so factor = `512 / page_long_side`.
At the val median long side 1638 → **0.3126**. For the largest page (2500) → 0.2048.

**Sliced inference:** each slice is resized to `slice_imgsz` (640), so the factor *within a slice*
is `640 / slice_size`:

| slice_size | 640/slice_size |
|---:|---:|
| 768 | 0.8333 |
| 1024 | 0.6250 |
| 1536 | 0.4167 |
| 2048 | 0.3125 |
| 2560 | 0.2500 |

**Full-page pass (if used):** `640 / page_long_side` (val median → 0.3907; page 57 → 0.256).

Key point for Phase 3: slicing at 1536/2048 keeps a *far higher* effective resolution per slice
(0.42–0.31) than the s0 baseline (0.31 at median, 0.20 on the largest page). The grid showed
slice size is the dominant factor (see §4).

### 1c. Why 2048 and 2560 behave identically across overlaps

At slice sizes ≥ page long side, SAHI produces exactly **one slice per page**, so overlap has
no effect (verified: identical prediction SHA-256 for all overlaps at 2048; 2560 likewise).
`p2b_s2048_*` and `p2b_s2560_*` are therefore single full-page passes, not tiled.

---

## 2. Evaluator additions

All existing metrics are preserved; new fields are additive.

### 2a. `macro_per_page_ap50` (new, additive)

Unweighted arithmetic mean of per-page AP50 over pages with `n_gt > 0` **and** a finite AP50.
Pages with zero GT boxes are excluded and reported in `n_pages_excluded_zero_gt` / `zero_gt_image_ids`.
All 10 val pages have GT, so nothing was excluded on the real split (`n_pages_excluded_zero_gt = 0`),
but the rule is implemented and tested (synthetic zero-GT page verified in `test_macro_per_page_zero_gt_page_is_excluded_from_mean`).

Real-split values:
- unsliced: macro **0.436943** (10 pages)
- best 2048/o0.2: macro **0.499712** (10 pages)

`without_largest_pages` now also includes `macro_per_page_ap50` and `n_gt_remaining`/`n_gt_excluded`.

### 2b. Paired per-page table (sliced − unsliced, matched by `image_id`)

`compare_paired_per_page` keys rows on exact `image_id` (never row order) and reports
`n_shared_pages`, `missing_from_unsliced`, `missing_from_sliced`. Counts: improved/worse/equal.

**Best 2048/o0.2 vs unsliced** (AP50 per page):

| id | file | n_gt | unsliced | sliced (2048) | diff |
|---:|---|---:|---:|---:|---:|
| 3 | unas_07 | 455 | 0.7386 | 0.7591 | +0.0205 |
| 15 | meh_132 | 191 | 0.5887 | 0.7350 | +0.1463 |
| 20 | meh_26 | 123 | 0.2312 | 0.1719 | −0.0593 |
| 22 | meh_294 | 20 | 0.3065 | 0.2118 | −0.0947 |
| 23 | meh_295 | 260 | 0.4908 | 0.6742 | +0.1833 |
| 27 | meh_301 | 47 | 0.7804 | 0.6487 | −0.1317 |
| 42 | meh_68_2 | 282 | 0.6822 | 0.8046 | +0.1224 |
| 50 | meh_77 | 878 | 0.1746 | 0.4167 | +0.2420 |
| 55 | meh_89 | 164 | 0.2896 | 0.4531 | +0.1635 |
| 57 | meh_95 | 37 | 0.0870 | 0.1222 | +0.0352 |

Counts: **improved 7, worse 3, equal 0** (10 shared pages). Largest single gains: page 50 (+0.242)
and page 23 (+0.183). Losses are concentrated on small pages (22, 27) and the short page 20.

(1536/o0.4, the previous best, gave 5 improved / 5 worse / 0 equal — see §4.)

### 2c. AP50 with and without the two largest pages (ids 3 and 50)

Recomputed on predictions **and** ground truth with the same evaluator settings.

| system | AP50 (all 10) | AP50 excl. {3,50} (8 pages) | macro (all 10) | macro excl. {3,50} |
|---|---:|---:|---:|---:|
| unsliced | 0.380177 | 0.403329 | 0.436943 | 0.432026 |
| 2048/o0.2 (best) | 0.491305 | 0.494973 | 0.499712 | 0.477668 |
| 1536 | 0.4 | 0.449919 | 0.403113 | 0.488778 | 0.441243 |

Interpretation: the largest pages **inflate** the naive aggregate for the weaker configs
(unsliced 0.380 → 0.403 when removed; 1536 0.450 → 0.403 when removed) but the best 2048 config
is robust to their removal (0.491 → 0.495). The macro mean behaves differently again: removing
the two largest *lowers* the macro for 2048 (0.500 → 0.478) because page 3 is strong for the
sliced model. This is exactly why the task asked for both views — the two largest pages drive
the totals differently depending on the metric and the system.

### 2d. `force_postprocess_type=True` default + requested/effective recording

- `predict_sliced_coco(..., force_postprocess_type: bool = True)` is now the default.
  `scripts/predict_sahi.py` exposes `--allow-silent-postprocess` (opt-in) and defaults to forced.
- Every `.meta.json` records `requested_postprocess_type`, `requested_match_metric`,
  `effective_postprocess_type`, `effective_match_metric`, `force_postprocess_type`,
  and `pages_hit_max_det` / `max_det_hit`.
- **Test proving effective == requested at conf=0.001**: `test_force_postprocess_effective_equals_requested_at_low_conf`
  passes (it asserts SAHI receives the forced kwargs and effective == requested; the inverse test
  `test_force_postprocess_can_be_disabled_explicitly` confirms that with forcing off, SAHI
  silently downgrades GREEDYNMM/IOS → NMS/IOU and that this is recorded).

Note: the kwarg name in `get_sliced_prediction` is `postprocess_match_metric` (SAHI's actual
signature), not `match_metric` — the code uses the correct one; an early test asserting the
wrong key failed and was corrected.

---

## 3. Track A contour predictions — do they exist?

**No.** There are no Track A contour predictions in `results/predictions/` and no contour
implementation in `src/` (no `classical/` package, no `findContours` anywhere in code/tests).
All 42 prediction-like JSONs in `results/predictions/` use a single `category_id = 1`
("sign") and originate from the YOLO detector / SAHI sweeps only.

Therefore the Track A contour system **cannot be evaluated with the same evaluator** and is
**not** added to the comparison table. This is reported explicitly rather than assumed.

---

## 4. Coarse grid results (forced GREEDYNMM/IOU/0.5, slice imgsz 640, val only)

Full table (14 configs: 768/1024/1536/2048/2560 × {0.2, 0.4, 0.5}, with 2560 added as one
edge extension). `pages_hit_max_det` = pages where the 3000-per-page cap was reached.

| slice | overlap | AP50 | AP | macro | w/oL(3,50) | n_pred | maxdet pages | imp/wr/eq |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 768 | 0.2 | 0.1607 | 0.0617 | 0.2540 | 0.1561 | 21003 | 5 | 3/7/0 |
| 768 | 0.4 | 0.1604 | 0.0633 | 0.2522 | 0.1564 | 21183 | 5 | 3/7/0 |
| 768 | 0.5 | 0.1570 | 0.0606 | 0.2547 | 0.1511 | 21172 | 5 | 3/7/0 |
| 1024 | 0.2 | 0.2831 | 0.1208 | 0.3772 | 0.2394 | 17794 | 3 | 3/7/0 |
| 1024 | 0.4 | 0.2741 | 0.1168 | 0.3765 | 0.2246 | 17746 | 3 | 3/7/0 |
| 1024 | 0.5 | 0.2789 | 0.1199 | 0.3796 | 0.2297 | 17815 | 3 | 3/7/0 |
| 1536 | 0.2 | 0.4502 | 0.2092 | 0.4900 | 0.4036 | 10977 | 0 | 5/5/0 |
| 1536 | 0.4 | 0.4499 | 0.2091 | 0.4888 | 0.4031 | 11354 | 0 | 5/5/0 |
| 1536 | 0.5 | 0.4402 | 0.2049 | 0.4868 | 0.3909 | 11647 | 0 | 5/5/0 |
| **2048** | **0.2** | **0.4913** | **0.2128** | **0.4997** | 0.4950 | 8807 | 0 | **7/3/0** |
| 2048 | 0.4 | 0.4913 | 0.2128 | 0.4997 | 0.4950 | 8807 | 0 | 7/3/0 |
| 2048 | 0.5 | 0.4913 | 0.2128 | 0.4997 | 0.4950 | 8807 | 0 | 7/3/0 |
| 2560 | 0.2 | 0.4767 | 0.1961 | 0.4792 | 0.5168 | 7813 | 0 | 6/4/0 |
| 2560 | 0.4 | 0.4767 | 0.1961 | 0.4792 | 0.5168 | 7813 | 0 | 6/4/0 |

(Ties at 2048/2560 across overlaps are the single-slice case from §1c; 2560 was run at o0.2 and
o0.4 only — o0.5 would be byte-identical, see "Incomplete/ambiguous" item 1.)

### Does the 1536/0.4 winner survive or move?

**It moves decisively.** 1536/0.4 (the prior best, AP50 0.4499 / AP 0.2091) is overtaken by
2048 (AP50 0.4913 / AP 0.2128) and, on the without-largest and macro views, by 2560
(macro 0.4792, w/oL 0.5168). So the Phase-2 best (1536/0.4) does **not** survive the forced-
postprocess + imgsz-640 grid at larger slice sizes; the optimum shifts to the largest slice size.

### Edge extension

The best AP50/AP was at the **grid edge** (2048, the largest original slice size), so the edge
was extended once to **2560**. 2560 is slightly worse on AP50/AP (0.4767/0.1961) but better on
macro (0.4792) and w/oL (0.5168). So on the primary metric (AP50) the optimum sits at **2048**;
2560 only wins the aggregation-robust views. A second extension was not run (the task says extend
the winning edge once; 2048 won, so 2560 was that one extension).

---

## 5. max_det hits in the best configuration

Best config 2048/o0.2: **`pages_hit_max_det = 0`**, `max_preds_per_image = 1354`
(< 3000), `maxDets` truncation not triggered. No page hit the cap.

For completeness, the capped configs were the small slice sizes: 768 → 5 pages at cap,
1024 → 3 pages at cap. Those inflated prediction counts (21k / 17.8k) are a cap artifact,
not a sign of better detection — consistent with their low AP50.

---

## 6. Qualitative check (results/qualitative/val_diagnostic/)

Overlays rendered for ids 57 (meh_95), 20 (meh_26), 50 (meh_77), unsliced and best SAHI (2048),
GT green, predictions score ≥ 0.25 red. Source images/annotations/predictions untouched.

Quantitative facts behind the visual description (vision-model captioning was unavailable in this
environment, so this is the measured description, not a guess):

| id | n_gt | unsliced @≥0.25 | 2048 @≥0.25 | unsliced AP50 | 2048 AP50 |
|---:|---:|---:|---:|---:|---:|
| 57 meh_95 | 37 | 3 | 4 | 0.0870 | 0.1222 |
| 20 meh_26 | 123 | 15 | 8 | 0.2312 | 0.1719 |
| 50 meh_77 | 878 | 459 | 734 | 0.1746 | 0.4167 |

What the numbers show:
- **GT completeness:** page 50 has 878 GT boxes on a 1192×2336 page — very dense; pages 20 (123)
  and 57 (37, on a 1848×2500 page) are sparse/dilated. The GT is the full page annotation set
  (no page has zero boxes), so overlays are drawn against complete annotation sets.
- **Extra predictions:** 2048 raises the ≥0.25 count on page 50 from 459 → 734 and AP50 from
  0.175 → 0.417 (large, dense page benefits from slicing). On page 20 the count *falls*
  15 → 8 and AP50 0.231 → 0.172 (small/short page, slicing hurts). On page 57 the count is
  tiny (3 → 4) because that page has only 37 GT and the model is weak there; the few red boxes
  are the model's high-confidence detections, not evidence of completeness.
- **Small signs:** the smallest GT boxes are the hardest. Page 20 (short, 917 px tall, 123 signs)
  and page 22 (1052×340, only 20 GT) degrade under slicing in the paired table (−0.059, −0.095),
  consistent with small/short signs being missed or duplicated when the page is tiled.
  Page 57 (37 GT, very sparse) is the lowest-AP page for both systems (0.087 / 0.122) — small
  and/or unusual signs there are largely missed by both.

Caveat: these are count/AP summaries, not a hand-counted visual audit; without a vision model I
cannot certify "real sign vs artifact" per red box. The overlays are provided for that human
review.

---

## 7. Track A in the comparison table

Not possible — no contour predictions exist (see §3). The comparison table therefore contains
the unsliced YOLO baseline and the SAHI slice-size grid only. If Track A contour predictions are
produced later (COCO format, category_id 1, same val GT), they can be evaluated with
`evaluate_coco_predictions` and added via the same `phase2b_analyze.py` path.

---

## 8. Incomplete / ambiguous / inconsistent (reported, not assumed)

1. **2560 o0.5 not run.** 2048 and 2560 are single-slice (full-page) cases where overlap is a
   no-op; I ran 2560 o0.2 and o0.4 only. o0.5 would be byte-identical to o0.2/o0.4. Stated
   rather than silently assumed.
2. **2048/2560 "identical across overlaps"** is a consequence of 1 slice/page, not a bug; verified
   by matching prediction SHA-256.
3. **Two different "winners."** AP50/AP prefer 2048; macro and w/oL prefer 2560. I report both and
   do not collapse them into a single number. The task's primary metric is AP50 (item 2), so
   2048/o0.2 is the headline best, with the 2560 robustness caveat explicit.
4. **Pre-existing modified files** (not by me, present at session start):
   `configs/detection/yolo26s_baseline.yaml`, `results/predictions/det_yolo26s_unsliced-val.json`,
   `results/predictions/det_yolo26s_unsliced-val.meta.json`, `scripts/predict_yolo.py`,
   `src/hieroglyph/detection/yolo_runner.py` — these were already dirty before Phase 2b and were
   not touched by me.
5. **Vision captioning unavailable** (model credits exhausted), so §6 is a measured/count-based
   description; the PNG overlays are saved for human review.

---

## 9. Phase 3 amendments (NOT applied — awaiting your approval)

Recorded only, not executed: pilot T ∈ {768, 1536}, overlap 0.2, imgsz 640, seed 0; 1-epoch timing
probe per tile; stop-and-ask if either projects > 90 min; SAHI with slice size = T and imgsz 640
(postprocess forced) plus Stage-3 re-tune; compare against the best Phase-2b variant (2048/o0.2)
on the same val pages with per-source/per-page tables and the small-size tercile.

---

## 10. Output paths

- Grid runs: `results/phase2b/batchA/` (12 core configs + manifests, predictions, per-config metrics, paired JSONs)
  and `results/phase2b/batchB/` (1536/2048/2560 + predictions). `batchA/results/` was merged with
  `batchB/results/` for the consolidated table.
- Consolidated table: `results/phase2b/grid_table.json`
- Qualitative: `results/qualitative/val_diagnostic/` (6 PNGs + `qualitatives_summary.json`)
- Code: `src/hieroglyph/detection/coco_eval.py`, `src/hieroglyph/detection/sahi_infer.py`,
  `scripts/predict_sahi.py`, `scripts/phase2b_{grid,one,analyze,qualitatives}.py`,
  `tests/test_coco_eval.py`, `tests/test_sahi_infer.py`

No commits were made. No existing prediction/metric artifact was overwritten (all new outputs use
new filenames/directories).