# Phase 2c — Two Inference-Only Checks (validation split)

**Status: COMPLETE. Inference-only on VALIDATION. No training. No test access. No existing
artifacts overwritten (new timestamped dirs). No commits. No changes to existing code (new
scripts only). Phase 3 NOT started.**

Two checks:
1. **Slice-count audit** for SAHI 1536/0.2, 2048/0.2, 2048/0.5 (forced GREEDYNMM/IOU/0.5,
   slice imgsz 640) — explains why 2048 is overlap-invariant.
2. **Unsliced control** at imgsz {512,640,768,1024,1280} (plain full-page YOLO, conf 0.001,
   iou 0.7, max_det 3000), evaluated with the same evaluator, beside the Phase-2b SAHI rows.

Outputs (all new, under `results/phase2c/`):
- `20261219_033221/` — slice audit (`audit_<cfg>/audit.json|audit.csv`, `audit_summary.json`)
- `unsliced_20261219_034238/` — unsliced control (`unsliced_imgsz<N>/{predictions.json,metrics.json}`, `summary.json`)

Provenance note: an earlier background attempt (`unsliced_20261219_033446`) used a pre-fix
evaluator that returned `AP=None` and failed on imgsz 1024; it was discarded and is not
referenced. The authoritative control run is `unsliced_20261219_034238` (all 5 imgsz OK,
correct AP/AP50/macro). Both background jobs exited 0; only `034238` is cited.

Scripts (new): `scripts/phase2c_slice_audit.py`, `scripts/phase2c_unsliced_control.py`.

---

## 1. SLICE-COUNT AUDIT

Method: for each config, re-ran SAHI on the 10 val pages (new filenames) and recorded,
per page, the number of tile boxes SAHI actually used (`get_slice_bboxes`), whether SAHI
also ran its own full-image pass (`perform_standard_pred`), and the prediction count. The
reported `slices_per_page` was **independently recomputed** and cross-checked: 0 mismatches
in all three configs.

| id | WxH | long | n @1536/0.2 | n @2048/0.2 | n @2048/0.5 | std full-image pass |
|---:|-----|-----:|---:|---:|---:|:---:|
| 3  | 1141×1638 | 1638 | 2 | 1 | 1 | no |
| 15 | 1653×2339 | 2339 | 4 | 2 | 2 | no |
| 20 | 1458×917  | 1458 | 1 | 1 | 1 | no |
| 22 | 1052×340  | 1052 | 1 | 1 | 1 | no |
| 23 | 264×1390  | 1390 | 1 | 1 | 1 | no |
| 27 | 638×1108  | 1108 | 1 | 1 | 1 | no |
| 42 | 1243×2005 | 2005 | 2 | 1 | 1 | no |
| 50 | 1192×2336 | 2336 | 2 | 2 | 2 | no |
| 55 | 1000×1500 | 1500 | 1 | 1 | 1 | no |
| 57 | 1848×2500 | 2500 | 4 | 2 | 2 | no |
| **total** | | | **19** | **13** | **13** | |

`perform_standard_pred` = **False for every page and every config** (our `sahi_infer.py`
passes `perform_standard_pred=full_page_pass`, and `full_page_pass` defaults to False).
SAHI did **not** run its own full-image pass in these configs; the slice counts above are
pure tile counts.

### The 2048 overlap-invariance — root cause (confirmed, not assumed)

Prediction hashes prove it: at slice 2048, o0.2 = o0.4 = o0.5 **byte-identical**
(SHA `9fe5fea80b9cce74`); at 1024 and 1536 all overlaps differ; at 2560 o0.2=o0.4
(identical, 1 slice/page). So the invariance is **specific to slice 2048 on these pages**,
not a global "overlap ignored" bug.

Root cause is in SAHI's `get_slice_bboxes` (`sahi/slicing.py`, lines 77–91). The tiling
walks the height with `y_min = y_max - y_overlap` (line 91) but **clamps the final slice
flush to the bottom edge** (`y_min = max(0, y_max - slice_height)`, lines 82–86) whenever
the remainder is smaller than a slice. For a page of height H with slice S:

- If `H < 2S` (one slice + a small remainder), the walk produces **exactly 2 slices**:
  the top-anchored `[0, S]` and the bottom-anchored `[H-S, H]`. The overlap-driven
  `y_min = y_max - y_overlap` lands inside the remainder, so the next iteration trips the
  `y_max > H` clamp and snaps to `H - S` — **identical for every overlap**. Overlap only
  changes the tiling when there are ≥3 slices (i.e. `H ≥ 2S` with a large enough remainder
  to require an intermediate slice).

Concretely for the three tall pages:

| page | H | S=2048 | leftover H-S | slices @0.2 | slices @0.5 | identical? |
|---|---:|---:|---:|---:|---:|:---:|
| 57 | 2500 | 2048 | 452 | 2 (offsets 0, 452) | 2 (offsets 0, 452) | **yes** |
| 15 | 2339 | 2048 | 291 | 2 (offsets 0, 291) | 2 (offsets 0, 291) | **yes** |
| 50 | 2336 | 2048 | 288 | 2 (offsets 0, 288) | 2 (offsets 0, 288) | **yes** |

All three are `H < 2*2048 = 4096` with a remainder < one slice, so both overlaps collapse
to the same 2-slice edge-anchored tiling. This is **expected SAHI behaviour, not a defect
in our code** — but it means the "2048/0.4 and 2048/0.5" configs in the Phase-2b grid are
**not independently tested**; they are duplicates of 2048/0.2. The same applies to 2560
(1 slice/page, so any overlap is a no-op).

**Affected earlier results:** the Phase-2b grid's 2048 rows (o0.2/0.4/0.5) and 2560 rows
(o0.2/o0.4) should be read as **one distinct configuration each**, not three/four. The
best-config selection (2048/0.2 by AP50 0.4913) is unaffected — 2048/0.2 is the true
single-tiled result; 2048/0.4/0.5 are redundant duplicates. The 1536 configs are genuine
(4–6 slices on the tall pages, overlaps differ) and unaffected.

**Proposed fix (NOT applied — awaiting approval):** to genuinely test overlap at 2048, use
pages with `H ≥ ~2.5×S` or a slice size that yields ≥3 slices on the tall pages (e.g. 1536,
or 2048 only on pages taller than ~4100 — none here). Alternatively, pass an explicit
`auto_slice_resolution=False` / custom slice list that forces intermediate slices. Until
then, treat 2048/0.4 and 2048/0.5 as aliases of 2048/0.2 and do not credit them as
separate evidence.

---

## 2. UNSLICED CONTROL (plain full-page YOLO, no SAHI)

Same weights (`models/yolo/yolo26s_baseline_seed0/weights/best.pt`), conf 0.001, iou 0.7,
max_det 3000, evaluated with the same evaluator (maxDets [100,1000,3000], macro over pages
with GT, without-largest excludes pages {3,50} from **both** preds and GT). No imgsz ran
out of VRAM — all five completed.

| imgsz | scale* | AP | AP50 | macro/AP50 | AP50 w/o{3,50} | AR@3000 | preds | pages@maxdet | total sec (per page) | AP50 small/med/large |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.326 | 0.1476 | 0.3802 | 0.4369 | 0.4033 | 0.292 | 12,682 | 0 | 4.7 (0.47) | 0.153 / 0.287 / 0.577 |
| 640 | 0.408 | 0.2004 | 0.4717 | 0.4753 | 0.4990 | 0.370 | 16,862 | 1 | 1.4 (0.14) | 0.280 / 0.374 / 0.672 |
| 768 | 0.489 | 0.2195 | 0.4804 | 0.4551 | 0.4932 | 0.424 | 18,830 | 3 | 1.5 (0.15) | 0.259 / 0.456 / 0.656 |
| 1024 | 0.653 | 0.1851 | 0.3958 | 0.3933 | 0.4308 | 0.444 | 20,384 | 4 | 1.5 (0.15) | 0.213 / 0.520 / 0.604 |
| 1280 | 0.816 | 0.1336 | 0.2837 | 0.3016 | 0.3174 | 0.408 | 21,458 | 4 | 1.5 (0.15) | 0.174 / 0.506 / 0.454 |

\* `scale = imgsz / 1569` (val median long side). Runtime per page = total/10 pages.

**Next to the Phase-2b SAHI rows (same evaluator, same val pages):**

| config | AP | AP50 | macro/AP50 | AP50 w/o{3,50} | preds | pages@maxdet |
|---|---:|---:|---:|---:|---:|---:|
| unsliced 512 (baseline) | 0.1476 | 0.3802 | 0.4369 | 0.4033 | 12,682 | 0 |
| unsliced 640 | 0.2004 | 0.4717 | 0.4753 | 0.4990 | 16,862 | 1 |
| unsliced 768 | 0.2195 | 0.4804 | 0.4551 | 0.4932 | 18,830 | 3 |
| SAHI 1536/0.4 (Ph2b) | 0.2091 | 0.4499 | 0.4888 | 0.4031 | 11,354 | 0 |
| SAHI 2048/0.2 (Ph2b) | 0.2128 | 0.4913 | 0.4997 | 0.4950 | 8,807 | 0 |

Notes:
- The unsliced control's AP/AP50/macro/w-oL are the authoritative same-evaluator numbers.
- `size_terciles` in the evaluator is a mix of count buckets (`p33/p66`) and AP50 buckets
  (`small/medium/large`); the table reports the AP50 terciles.
- 1024/1280 show a clear **degradation** in AP/AP50/macro while predictions and
  AR@3000 keep rising — a resolution-too-high / over-tiling-like effect at inference, with
  3–4 pages hitting the 3000 cap (cap inflates their counts).

---

## 3. CONCLUSION — imgsz vs slicing (data only)

Using only the table above:

1. **The single biggest jump is imgsz 512→640**, not slicing.
   - AP 0.1476→0.2004 (**+0.0528**), AP50 0.3802→0.4717 (**+0.0915**), macro 0.4369→0.4753
     (**+0.0384**), AP50 w/o{3,50} 0.4033→0.4990 (**+0.0957**).
   - That one imgsz step moves the unsliced model most of the way to the SAHI numbers.

2. **SAHI 2048/0.2 vs unsliced 640 (the fair like-for-like: same weights, best unscaled
   resolution vs best SAHI tiling):**
   - AP 0.2004→0.2128 (**+0.0124**), AP50 0.4717→0.4913 (**+0.0196**), macro
     0.4753→0.4997 (**+0.0244**), AP50 w/o{3,50} 0.4990→0.4950 (**−0.0040**, i.e. flat).
   - So slicing on top of a properly-scaled unsliced run adds a **small** AP50 gain (~+0.02)
     and a small macro gain (~+0.02), but **does not** improve the without-largest-pages
     AP50 (0.4990→0.4950) and uses far fewer predictions (8,807 vs 16,862).

3. **Most of the apparent "SAHI gain" in the Phase-2b comparison is imgsz, not slicing.**
   The Phase-2b best (2048/0.2, AP50 0.4913) is only **+0.011 AP50** above unsliced 640
   (0.4717) and **+0.000** on the without-largest metric. The large Phase-2b gap vs the
   old 512 baseline (0.3802) is the 512→640 resolution effect, which slicing did not cause.

4. **Caveats (explicit, not assumptions):**
   - SAHI 2048/0.2 uses avg 1.3 slices/page (mostly 1, tall pages 2) vs unsliced 640's 1
     full-page pass — so "slicing" here is a small difference in tiling, not a large multi
     slice ensemble. The overlap-invariance in §1 means 2048/0.4/0.5 add no independent
     evidence.
   - 768 unsliced has the highest AP (0.2195) and AP50 (0.4804) but lower macro (0.4551)
     and 3 maxdet pages; its AP50 (0.4804) is still just below SAHI 2048/0.2 (0.4913).
   - No test split was touched; all numbers are validation-only, forced
     GREEDYNMM/IOU/0.5, conf 0.001, maxDets 3000.

**One-line summary:** from these numbers, imgsz (especially 512→640) explains most of the
gain; genuine slicing on top adds only a small AP50/macro increment (~+0.02) and no
without-largest improvement, and the 2048 "overlap" variants are duplicates by construction.

---

## PHASE 3 AMENDMENT (recorded only — NOT applied)

Pilot tile sizes **T ∈ {768, 1024}** (instead of {768, 1536}); overlap 0.2; imgsz 640;
seed 0. Run 1-epoch timing probe per tile; stop and ask if either projects above 90 min.
Evaluate each with SAHI (slice size = T, slice imgsz 640, postprocess forced) plus the
Stage-3 re-tune; compare to the best Phase-2b variant-A config on the same val pages
(per-source, per-page, small-size tercile). **Not started — awaiting approval.**