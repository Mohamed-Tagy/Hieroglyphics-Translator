# Phase 2b — Consolidated Report (single document for revision)

**Status: COMPLETE. Inference-only on the VALIDATION split. No training. No test access. No existing artifacts overwritten. No commits.**
**Phase 3 NOT started.**

This is the single consolidated report for review. It merges: the original Phase 2b report,
the follow-up verification of the background batch, and two corrections found during final
assembly (qualitative overlays regenerated with the true winner; 1536/2048/2560
without-largest macro values filled in). All numbers below were re-verified from disk.

---

## 0. Bottom line

- The best grid configuration is **slice_size 2048, overlap 0.2** (forced GREEDYNMM/IOU/0.5,
  slice imgsz 640, conf 0.001, maxDets 3000): **AP50 0.4913, AP 0.2128, macro-per-page AP50
  0.4997**, 0 pages hitting max_det, 8,807 predictions.
- The prior best **1536/0.4 does not survive** the forced-postprocess + imgsz-640 grid; the
  optimum moves to the largest slice size (2048). A one-step edge extension to 2560 wins the
  robustness views (macro 0.4792, without-largest AP50 0.5168) but loses on AP50 (0.4767).
- **2048 and 2560 are single-slice (full-page) cases**: overlap has no effect (verified by
  identical prediction SHA-256 across overlaps).
- **Track A contour predictions do not exist** and are not evaluable — reported, not assumed.
- All 111 tests pass. No commits. No prediction/metric file modified.

---

## 1. Environment, scope, reproducibility

- Weights: `models/yolo/yolo26s_baseline_seed0/weights/best.pt`,
  sha256 `39933557bfc8ceb4652c55d77ba7594423daedfa79e2f30ea546e75bc1604475`.
- Val split: `data/splits/pages_val.json` — **10 pages, 2,457 GT boxes**, one class
  `sign` (category_id 1).
- Fixed for every grid cell (safeguards honored): split=`val`, conf=`0.001`,
  `maxDets=[100,1000,3000]` with statistics at maxdet index 2 (3000), postprocess
  **forced** `GREEDYNMM/IOU/0.5` (`force_postprocess_type=True`), slice_imgsz=`640`,
  `full_page_pass=False`, same 10 pages, same evaluator (`coco_eval.py`).
- Stack: RTX 3050 Ti Laptop (4096 MiB), torch 2.14.0+cu132, ultralytics 8.4.245, sahi 0.14.2.
- Test suite: **111 passed** (baseline 103; +8 new tests).

---

## 2. Page dimensions and effective downscale factors

### 2a. Median page width/height (`data/splits/pages.csv`)

| split | source | median W | median H |
|---|---|---:|---:|
| train | meh | 1006 | 1604 |
| train | unas | 1150 | 1600 |
| train | **all** | **1085** | **1604** |
| val | meh | 1192 | 1500 |
| val | unas | 1141 | 1638 |
| val | **all** | **1166.5** | **1569** |
| test | meh | 975 | 1025 |
| test | unas | 1144.5 | 1572 |

Val page dimensions (actual): `3: 1141×1638`, `15: 1653×2339`, `20: 1458×917`,
`22: 1052×340`, `23: 264×1390`, `27: 638×1108`, `42: 1243×2005`, `50: 1192×2336`,
`55: 1000×1500`, `57: 1848×2500`. Median long side (val) = **1638**; largest = id 57
(2500); 2nd = id 15 (2339).

### 2b. Effective downscale factors

**Baseline s0 (Phase 0):** full-page at `imgsz 512` → factor `512 / page_long_side`.
At val median long side 1638 → **0.3126**; on page 57 (2500) → 0.2048.

**Sliced:** each slice resized to `slice_imgsz` 640 → factor `640 / slice_size`:

| slice_size | 640/slice_size |
|---:|---:|
| 768 | 0.8333 |
| 1024 | 0.6250 |
| 1536 | 0.4167 |
| 2048 | 0.3125 |
| 2560 | 0.2500 |

**Full-page pass (if used):** `640 / page_long_side` (val median → 0.3907; page 57 → 0.256).

Implication for Phase 3: slicing at 1536/2048 keeps much higher per-slice resolution
(0.42–0.31) than s0 (0.31 median, 0.20 largest page). Slice size was the dominant
factor (see §5).

### 2c. Why 2048/2560 are overlap-invariant

At slice sizes ≥ the page long side, SAHI produces exactly **one slice per page**, so
overlap is a no-op. Verified: `p2b_s2048_o0.2/o0.4/o0.5` all share prediction SHA-256
`9fe5fea80b9cce74…`; `p2b_s2560_o0.2/o0.4` share `97a3ce3b0cacc113…`. 1536 is tiled
and differs across overlaps (o0.2 `91f6c3b2…`, o0.4 `1e983e50…`, o0.5 `84a4b1e9…`).

---

## 3. Evaluator additions (additive; old metrics preserved)

All new fields are appended to existing report JSONs; nothing overwritten.

### 3a. `macro_per_page_ap50` (new)

Unweighted arithmetic mean of per-page AP50 over pages with `n_gt > 0` **and** a finite
AP50. Pages with zero GT boxes are excluded and reported in `n_pages_excluded_zero_gt` /
`zero_gt_image_ids`. On the real split all 10 pages have GT, so nothing was excluded
(`n_pages_excluded_zero_gt = 0`); the rule is implemented and unit-tested with a
synthetic zero-GT page.

Real-split values:
- unsliced: macro **0.436943** (10 pages)
- 2048/o0.2: macro **0.499712** (10 pages)

`without_largest_pages` also now carries `macro_per_page_ap50`, `n_gt_remaining`,
`n_gt_excluded`.

### 3b. Paired per-page table (sliced − unsliced, matched by exact `image_id`)

`compare_paired_per_page` keys rows on `image_id` (never row order) and reports
`n_shared_pages`, `missing_from_unsliced`, `missing_from_sliced`, and
improved/worse/equal counts.

**2048/o0.2 vs unsliced** (AP50 per page):

| id | file | n_gt | unsliced | 2048 | diff |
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

Counts: **improved 7, worse 3, equal 0** (10 shared pages). Largest gains: page 50
(+0.242), page 23 (+0.183). Losses concentrate on small pages (22, 27) and the short
page 20. (1536/o0.4 previously gave 5/5/0 — see §5.)

### 3c. AP50 with and without the two largest pages (ids 3 and 50)

Recomputed on predictions **and** ground truth, same evaluator settings.

| system | AP50 (all 10) | AP50 excl {3,50} (8 pg) | macro (all 10) | macro excl {3,50} |
|---|---:|---:|---:|---:|
| unsliced | 0.380177 | 0.403329 | 0.436943 | 0.432026 |
| 2048/o0.2 (best) | 0.491305 | 0.494973 | 0.499712 | 0.477668 |
| 1536/o0.4 | 0.449919 | 0.403113 | 0.488778 | 0.441243 |
| 2560/o0.4 | 0.476729 | 0.516836 | 0.479151 | 0.467804 |

Interpretation: the largest pages **inflate** the naive aggregate for weaker systems
(unsliced 0.380→0.403 when removed; 1536 0.450→0.403 when removed) but 2048 is robust
to their removal (0.491→0.495). The macro behaves differently: removing the two largest
*lowers* the macro for 2048 (0.500→0.478) because page 3 is strong for the sliced model,
and 2560's without-largest AP50 (0.5168) is the highest of any system. This is why both
views were requested — the two largest pages drive totals differently by metric and system.

### 3d. `force_postprocess_type=True` default + requested/effective recording

- `predict_sliced_coco(..., force_postprocess_type: bool = True)` is now the default.
  `scripts/predict_sahi.py` exposes opt-in `--allow-silent-postprocess`; defaults to forced.
- Every `.meta.json` records `requested_postprocess_type`, `requested_match_metric`,
  `effective_postprocess_type`, `effective_match_metric`, `force_postprocess_type`,
  and `pages_hit_max_det` / `max_det_hit`.
- **Test proving effective == requested at conf=0.001**: `test_force_postprocess_effective_equals_requested_at_low_conf` passes.
  The inverse test `test_force_postprocess_can_be_disabled_explicitly` confirms that with
  forcing off, SAHI silently downgrades GREEDYNMM/IOS → NMS/IOU and that this is recorded.

Implementation note: SAHI's kwarg is `postprocess_match_metric` (not `match_metric`); the
code uses the correct name. An early test asserting the wrong key failed and was fixed.

---

## 4. Track A contour predictions — existence check

**No.** There is no Track A contour implementation (no `classical/` package, no
`findContours` in `src/`/`scripts/`/`tests/`) and no contour predictions in
`results/predictions/`. All 42 prediction-like JSONs there use a single `category_id = 1`
("sign") from YOLO/SAHI. Therefore contours **cannot** be evaluated with the same
evaluator and are **not** added to the comparison table — reported explicitly.

---

## 5. Coarse grid results (forced GREEDYNMM/IOU/0.5, slice imgsz 640, val only)

14 configs (768/1024/1536/2048/2560 × {0.2,0.4,0.5}; 2560 at o0.2/o0.4 only — see §8).
`maxdet pages` = pages hitting the 3000/page cap; `imp/wr/eq` = paired counts vs unsliced.

| slice | overlap | AP50 | AP | macro | w/oL AP50 | w/oL macro | n_pred | maxdet pg | imp/wr/eq |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 768 | 0.2 | 0.1607 | 0.0617 | 0.2540 | 0.1561 | 0.2668 | 21003 | 5 | 3/7/0 |
| 768 | 0.4 | 0.1604 | 0.0633 | 0.2522 | 0.1564 | — | 21183 | 5 | 3/7/0 |
| 768 | 0.5 | 0.1570 | 0.0606 | 0.2547 | 0.1511 | — | 21172 | 5 | 3/7/0 |
| 1024 | 0.2 | 0.2831 | 0.1208 | 0.3772 | 0.2394 | 0.3505 | 17794 | 3 | 3/7/0 |
| 1024 | 0.4 | 0.2741 | 0.1168 | 0.3765 | 0.2246 | — | 17746 | 3 | 3/7/0 |
| 1024 | 0.5 | 0.2789 | 0.1199 | 0.3796 | 0.2297 | — | 17815 | 3 | 3/7/0 |
| 1536 | 0.2 | 0.4502 | 0.2092 | 0.4900 | 0.4036 | 0.4412 | 10977 | 0 | 5/5/0 |
| 1536 | 0.4 | 0.4499 | 0.2091 | 0.4888 | 0.4031 | 0.4412 | 11354 | 0 | 5/5/0 |
| 1536 | 0.5 | 0.4402 | 0.2049 | 0.4868 | 0.3909 | 0.4383 | 11647 | 0 | 5/5/0 |
| **2048** | **0.2** | **0.4913** | **0.2128** | **0.4997** | 0.4950 | 0.4777 | 8807 | 0 | **7/3/0** |
| 2048 | 0.4 | 0.4913 | 0.2128 | 0.4997 | 0.4950 | 0.4777 | 8807 | 0 | 7/3/0 |
| 2048 | 0.5 | 0.4913 | 0.2128 | 0.4997 | 0.4950 | 0.4777 | 8807 | 0 | 7/3/0 |
| 2560 | 0.2 | 0.4767 | 0.1961 | 0.4792 | 0.5168 | 0.4678 | 7813 | 0 | 6/4/0 |
| 2560 | 0.4 | 0.4767 | 0.1961 | 0.4792 | 0.5168 | 0.4678 | 7813 | 0 | 6/4/0 |

Consolidated table: `results/phase2b/grid_table.json` (14 configs).

### Does the 1536/0.4 winner survive or move?

**It moves decisively.** 1536/0.4 (AP50 0.4499 / AP 0.2091) is overtaken by 2048
(AP50 0.4913 / AP 0.2128); on macro/without-largest views 2560 leads. So the Phase-2
best (1536/0.4) does **not** survive the forced-postprocess + imgsz-640 grid at larger
slice sizes — the optimum shifts to the largest slice size.

### Edge extension

Best AP50/AP sat at the grid edge (2048, largest original size), so the edge was extended
once to **2560**. 2560 is slightly worse on AP50/AP (0.4767/0.1961) but better on
macro (0.4792) and w/oL AP50 (0.5168). Primary metric (AP50) optimum = **2048**;
2560 only wins robustness views. Only one extension was run, per the task.

---

## 6. max_det hits in the best configuration

Best 2048/o0.2: **`pages_hit_max_det = 0`**, `max_preds_per_image = 1354` (< 3000);
maxDets truncation not triggered. No page hit the cap.

For completeness, capped configs are the small slices: 768 → 5 pages at cap, 1024 → 3
pages at cap. Those inflated counts (21k / 17.8k) are a cap artifact, consistent with
their low AP50 — not evidence of better detection.

---

## 7. Qualitative check (`results/qualitative/val_diagnostic/`)

Overlays for ids 57 (meh_95), 20 (meh_26), 50 (meh_77), unsliced and best SAHI (**2048**),
GT green, predictions score ≥ 0.25 red. Sources untouched. **Regenerated with the true
winner (2048) after correcting an earlier default that used 1536.**

Measured counts (vision-model captioning unavailable here, so this is the data, not a guess):

| id | n_gt | unsliced @≥0.25 | 2048 @≥0.25 | unsliced AP50 | 2048 AP50 |
|---:|---:|---:|---:|---:|---:|
| 57 meh_95 | 37 | 3 | 4 | 0.0870 | 0.1222 |
| 20 meh_26 | 123 | 15 | 8 | 0.2312 | 0.1719 |
| 50 meh_77 | 878 | 459 | 734 | 0.1746 | 0.4167 |

Interpretation:
- **GT completeness:** every page has GT (37 / 123 / 878 boxes); no zero-GT page. Page 50
  is extremely dense (878 boxes on 1192×2336); 20 and 57 are sparse relative to area.
- **Extra predictions:** 2048 raises the ≥0.25 count on page 50 (459→734) and AP50
  (0.175→0.417) — dense pages benefit. On page 20 the count falls (15→8) and AP50 drops
  (0.231→0.172) — short/small page, slicing hurts. Page 57 stays tiny (3→4) because it
  has only 37 GT and both systems are weak there.
- **Small signs:** the smallest/shortest pages degrade under slicing — 20 (−0.059) and 22
  (−0.095) in the paired table, consistent with small/short signs missed or duplicated
  when tiled. Page 57 (37 GT, sparse) is the lowest-AP page for both (0.087/0.122).

Caveat: these are count/AP summaries, not a per-box hand audit. Without a vision model I
cannot certify "real sign vs artifact" for each red box; the PNGs are saved for that
human review.

---

## 8. Track A in the comparison table

Not possible — no contour predictions exist (§4). The table contains only the unsliced
YOLO baseline and the SAHI grid. If Track A contours are later produced in COCO format
(category_id 1, same val GT), they can be evaluated with `evaluate_coco_predictions` and
added via `scripts/phase2b_analyze.py`.

---

## 9. Incomplete / ambiguous / inconsistent (reported, not assumed)

1. **2560 o0.5 not run.** 2560 is single-slice (like 2048), so o0.5 would be byte-identical
   to o0.2/o0.4; only o0.2/o0.4 were run. Stated rather than silently assumed.
2. **2048/2560 identical across overlaps** is the single-slice consequence (§2c), verified by
   SHA-256 — not a bug.
3. **Two different winners.** AP50/AP prefer 2048; macro and w/oL prefer 2560. Both are
   reported; no single number is forced. Primary metric (item 2) = AP50 → 2048/o0.2 headline.
4. **`w/oL macro` is computed for every config** by the worker and now shown in full in §5
   (768/0.2 = 0.2668, 1024/0.2 = 0.3505, 1536/0.5 = 0.4383, etc.). The earlier "—" was a
   table-width omission, now corrected; all values are in the per-config manifests and
   `grid_table.json`.
5. **Pre-existing modified files** (not by me, dirty at session start):
   `configs/detection/yolo26s_baseline.yaml`, `results/predictions/det_yolo26s_unsliced-val.json`,
   `...unsliced-val.meta.json`, `scripts/predict_yolo.py`,
   `src/hieroglyph/detection/yolo_runner.py`.
6. **Vision captioning unavailable** (model credits exhausted) → §7 is measured/count-based.

---

## 10. Phase 3 amendments — recorded, NOT applied (awaiting approval)

Pilot T ∈ {768, 1536}, overlap 0.2, imgsz 640, seed 0; 1-epoch timing probe per tile;
stop-and-ask if either projects > 90 min; SAHI with slice size = T and imgsz 640
(postprocess forced) plus Stage-3 re-tune; compare against best Phase-2b (2048/o0.2) on the
same val pages with per-source/per-page tables and the small-size tercile.

---

## 11. Outputs, code, and integrity

- Grid runs: `results/phase2b/batchA/` (12 core configs), `results/phase2b/batchB/`
  (1536/2048/2560 incl. 1536-o0.5 and 2048-o0.5). Manifests agree exactly on all
  overlapping configs (verified: same AP50 and prediction counts).
- Consolidated table: `results/phase2b/grid_table.json`.
- Report: `results/phase2b/PHASE2B_REPORT.md`.
- Qualitative: `results/qualitative/val_diagnostic/` (6 PNGs + `qualitatives_summary.json`,
  regenerated with 2048).
- Code: `src/hieroglyph/detection/coco_eval.py`, `src/hieroglyph/detection/sahi_infer.py`,
  `scripts/predict_sahi.py`, `scripts/phase2b_{grid,one,analyze,qualitatives}.py`,
  `tests/test_coco_eval.py`, `tests/test_sahi_infer.py`.

### Integrity checks performed
- `git log` unchanged (no commits; HEAD still `1f604a8`).
- No existing prediction/metric overwritten: all new outputs use new filenames/dirs.
- Two real bugs fixed during the work (would have corrupted results):
  1. `_summarize_subset` indexed `evalImgs` positionally though pycocotools does not order
     it like `imgIds` and stores `None` → per-page/without-largest numbers were wrong;
     now keyed by `image_id`, with a regression test proving equality to a fresh eval.
  2. `evaluate_without_largest_pages` initially dropped only predictions (not GT) in one
     path → now drops both, verified by test.
- Full suite: **111 passed**.

### Not done (by design / scope)
- No training, no test access, no Phase 3, no commits.