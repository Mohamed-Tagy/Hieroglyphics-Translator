# Phase 2d — Inference-Only Checks (validation split)

**Status: COMPLETE. Inference-only on VALIDATION. No training. No test access. No existing
artifacts overwritten (new dirs/files only). No commits. No existing code modified (new
scripts only). Phase 3 NOT started.**

Scripts (new): `scripts/phase2d_runner.py`, `scripts/phase2d_standalone_pp.py`,
`scripts/phase2d_eval_grid.py`.
Outputs (new): `results/phase2d/20261219_044559/summary.json` (Part 1),
`results/phase2d/20261219_044708/{unsliced_i640_iou*,unsliced_i768_iou*,raw640_*/}`,
`grid_metrics.json`, `standalone_postprocess.json` (Parts 2).
Phase-3 amendments recorded in `results/phase2d/PHASE3_AMENDMENTS.md` (not applied).

---

## 1. SINGLE-SLICE EQUIVALENCE

For val pages with long side ≤ 2048 (7 pages: 3, 20, 22, 23, 27, 42, 55), SAHI slice=2048
(imgsz 640, forced GREEDYNMM/IOU/0.5) was compared per page against plain unsliced-640.

**Input equivalence is CONFIRMED.** Running SAHI 2048 with a *non-merging* threshold
(0.99, so the merge is effectively disabled) reproduces the raw unsliced-640 detections
**exactly** on all 7 pages (counts identical, 0 unmatched either side). So SAHI feeds the
model the whole page resized to 640 — the same input as unsliced-640. There is no
slicing/tiling difference on these pages.

**But the post-processed detections differ on 6 of 7 pages**, because the forced
GREEDYNMM/IOU/0.5 merge suppresses a few low-confidence overlapping duplicates even in
the single-slice case (the code postprocesses whenever `len(predictions) > 1`, not just
when `num_slices > 1`):

| id | raw unsliced-640 | SAHI 2048 GREEDYNMM 0.5 | SAHI 2048 no-merge 0.99 | input-equivalent? | merge differs? |
|---:|---:|---:|---:|:---:|:---:|
| 3  | 1000 | 998 | 1000 | yes | yes (−2) |
| 20 | 1000 | 992 | 1000 | yes | yes (−8) |
| 22 | 228  | 227 | 228  | yes | yes (−1) |
| 23 | 770  | 758 | 770  | yes | yes (−12) |
| 27 | 313  | 312 | 313  | yes | yes (−1) |
| 42 | 1000 | 1000 | 1000 | yes | **no** (0) |
| 55 | 875  | 874 | 875  | yes | yes (−1) |

One degenerate zero-width bbox `[638, 1053, 638, 1108]` was dropped by SAHI on page 27
(ultralytics warning), contributing to that page's −1.

**Conclusion for §1:** SAHI 2048 == unsliced-640 **in input** on all small pages, but the
forced GREEDYNMM/IOU/0.5 **postprocess** is what produces the small count/coordinate
differences — not slicing. (On the 3 tall pages 15/50/57 > 2048, SAHI does tile — see §4.)

---

## 2. POSTPROCESS CONTROL

All runs: conf 0.001, max_det 3000, same evaluator (macro over pages with GT; without-largest
excludes pages {3,50} from both preds and GT). Unsliced grid = YOLO NMS at the stated iou
(full-page, no SAHI). Standalone = raw unsliced-640 detections with SAHI postprocess applied
after the fact.

**Unsliced grid (YOLO NMS iou):**
| config | AP | AP50 | macro/AP50 | AP50 w/o{3,50} | AR@3000 | preds | pages@maxdet |
|---|---:|---:|---:|---:|---:|---:|---:|
| unsliced i640 iou0.5 | 0.1983 | 0.4828 | 0.4840 | 0.5137 | 0.337 | 12,238 | 0 |
| unsliced i640 iou0.6 | 0.1999 | 0.4823 | 0.4845 | 0.5116 | 0.351 | 14,466 | 0 |
| unsliced i640 iou0.7 | 0.2004 | 0.4717 | 0.4753 | 0.4990 | 0.370 | 16,862 | 1 |
| unsliced i768 iou0.5 | 0.2166 | 0.4940 | 0.4655 | 0.5045 | 0.383 | 15,213 | 1 |
| unsliced i768 iou0.6 | 0.2195 | 0.4922 | 0.4627 | 0.5031 | 0.404 | 17,210 | 3 |
| unsliced i768 iou0.7 | 0.2195 | 0.4804 | 0.4551 | 0.4932 | 0.424 | 18,830 | 3 |

**Standalone SAHI postprocess on raw unsliced-640 (YOLO NMS 0.7 base):**
| config | AP | AP50 | macro/AP50 | AP50 w/o{3,50} | AR@3000 | preds | pages@maxdet |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw640 + GREEDYNMM/IOU/0.5 | 0.1961 | 0.4767 | 0.4792 | 0.5168 | 0.324 | 7,813 | 0 |
| raw640 + NMS/IOU/0.7 | 0.1961 | 0.4767 | 0.4791 | 0.5168 | 0.324 | 7,820 | 0 |

**Next to SAHI 2048/0.2 (Phase 2b) and unsliced 640 iou0.7 (Phase 2c):**
| config | AP | AP50 | macro/AP50 | AP50 w/o{3,50} | preds |
|---|---:|---:|---:|---:|---:|
| unsliced 640 iou0.7 (Ph2c) | 0.2004 | 0.4717 | 0.4753 | 0.4990 | 16,862 |
| raw640 + GREEDYNMM/IOU/0.5 (Ph2d) | 0.1961 | 0.4767 | 0.4792 | 0.5168 | 7,813 |
| SAHI 2048/0.2 (Ph2b) | 0.2128 | 0.4913 | 0.4997 | 0.4950 | 8,807 |

Notes:
- `pages_at_max_dets_cap` is None where no page hit the per-image 3000 cap (the
  evaluator reports 0/absent); the unsliced i640 iou0.5/0.6 and both standalone runs had
  no capped pages.
- The standalone GREEDYNMM/IOU/0.5 and NMS/IOU/0.7 on raw640 are nearly identical
  (AP50 0.476729 vs 0.476708) — on unsliced 640 the merge choice barely matters.

---

## 3. SCALE TABLE CORRECTION

Recomputed per page as `640 / max(actual tile width, actual tile height)`, median over the
10 val pages, using the real SAHI tile geometry (not `640/slice_size`).

| config | median scale | min | max | note |
|---|---:|---:|---:|---|
| 1536/0.2 | **0.4217** | 0.4167 | 0.6084 | tiles 1536 or whole-page |
| 1536/0.4 | 0.4217 | 0.4167 | 0.6084 | same tiles (overlap no-op on tile size) |
| 2048/0.2 | **0.4087** | 0.3125 | 0.6084 | 2048 only on pages 15/50/57; else whole-page |
| 2048/0.4 | 0.4087 | 0.3125 | 0.6084 | identical to /0.2 (overlap-invariant) |
| 2048/0.5 | 0.4087 | 0.3125 | 0.6084 | identical to /0.2 |
| 2560/0.2 | 0.4087 | 0.2560 | 0.6084 | 1 whole-page tile/page; min 0.256 on p57 |
| 2560/0.4 | 0.4087 | 0.2560 | 0.6084 | identical |

**What changes vs the Phase-2b §2b statement.** The old table used `640/slice_size`
(1536→0.4167, 2048→0.3125, 2560→0.2500). That is the factor for a **full 2048/2560 tile**
only. Because most val pages are smaller than 2048, SAHI tiles them **whole**, so the real
median scale is higher:
- 2048: old 0.3125 → **corrected median 0.4087** (0.3125 only on the 3 tall pages; up to
  0.6084 on short pages).
- 2560: old 0.2500 → **corrected median 0.4087** (1 whole-page tile; 0.2560 only on p57).
- 1536: old 0.4167 → **corrected median 0.4217** (0.4167 when the tile is exactly 1536;
  higher on pages < 1536).

So the old §2b implication "slicing at 1536/2048 keeps much higher per-slice resolution
(0.42–0.31) than s0 (0.31 median)" is directionally right but the **2048/2560 figures were
underestimates of the median** (0.3125/0.2500 are worst-case tile scales, not medians).
The per-page spread (0.31–0.61) is the honest picture.

---

## 4. CONCLUSION — where the SAHI 2048/0.2 vs unsliced 640 gap comes from

Using only these numbers:

**(a) Postprocess (GREEDYNMM/IOU/0.5 merge vs YOLO NMS 0.7):**
- On raw unsliced-640, GREEDYNMM/IOU/0.5 gives AP50 **0.4767** vs YOLO NMS 0.7's **0.4717**
  (unsliced 640 iou0.7, Ph2c): the SAHI merge alone is **+0.005 AP50**, +0.004 macro
  (AP: 0.1961 vs 0.2004, i.e. **−0.004 AP** — the merge trades a little recall for
  precision at AP).
  (vs iou0.5/0.6 NMS which are higher: 0.4828/0.4823 — so much of the "iou0.5 advantage"
  is the NMS threshold, not GREEDYNMM.)
- On the standalone raw640, GREEDYNMM/IOU/0.5 (0.4767) ≈ NMS/IOU/0.7 (0.4767): the merge
  type barely matters on unsliced 640.
- Net: **postprocess alone explains ~+0.005 AP50 / −0.004 AP** — a small effect either way.

**(b) Slicing the 3 tall pages (15/50/57):**
- SAHI 2048/0.2 (0.4913 AP50, 0.2128 AP, 0.4997 macro) vs raw640+GREEDYNMM/IOU/0.5
  (0.4767 AP50, 0.1961 AP, 0.4792 macro): the difference attributable to tiling the 3
  tall pages is **+0.0146 AP50, +0.0167 AP, +0.0205 macro**.
- This is the bulk of the SAHI-2048/0.2 advantage over the same-640/postprocess baseline.

**Combined decomposition (data only):**
- SAHI 2048/0.2 (0.4913) − unsliced 640 iou0.7 (0.4717) = **+0.0196 AP50** total.
- Of that, postprocess on the same 640 input ≈ **+0.005**, and tiling the 3 tall pages
  ≈ **+0.015**; the two are not strictly additive (shared data) but together account for
  the whole +0.0196, with **slicing the tall pages the larger single contributor**.
- The AP gap is larger in relative terms (0.2128 vs 0.1961 on the same-postprocess base:
  +0.0167), again dominated by the tall-page tiling.
- Caveats: the tall pages (15/50/57) also carry a large share of GT/boxes, so their tiling
  moves aggregate metrics disproportionately; this is a per-page effect aggregated, not a
  per-page table here. No test split used; forced GREEDYNMM/IOU/0.5; conf 0.001; maxDets 3000.

---

## PHASE 3 AMENDMENTS (recorded, NOT applied)
See `results/phase2d/PHASE3_AMENDMENTS.md`: Variant B pilot (T∈{768,1024}, ov0.2, imgsz640,
seed0, 1-epoch probe, 90-min stop/ask, test never tiled); Variant A2 (full-page retrain at
imgsz 640, batch1/mosaic0/seed0/deterministic, new run_name, never overwrite
yolo26s_baseline_seed0, fallback 576 on VRAM); all compared on same val pages with
per-source/per-page/size-tercile tables vs the best Phase-2d baseline config.