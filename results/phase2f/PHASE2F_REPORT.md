# Phase 2f — IOU Behavior, Additive Fix, Raw Equivalence, Re-run (validation split)

**Status: COMPLETE. Inference-only on VALIDATION. No training. No test access. No commits.
No existing results overwritten (new dirs/files only). No existing results edited.
The per_call_iou additive fix is in `sahi_infer.py` (default 0.7) + `predict_sahi.py`
(`--per-call-iou`) + 2 tests. Phase 3 NOT started.**

**Root cause of the Phase 2e contradiction (confirmed):** SAHI does not pass `iou` to
`model.predict`; Ultralytics 8.4.245 then defaults the per-slice NMS `iou_thres` to
**0.5** (`PREDICT_IOU`), not 0.7. So SAHI per-slice NMS was 0.5 while plain unsliced
passed 0.7 explicitly — the page-22 raw gap (228 vs 371) and the old "exact match"
(which ran under the old 1000 cap and a mismatched iou) are explained.

---

## 1. IOU BEHAVIOR (runtime evidence, page 22 only)

Page 22 = `meh/meh_294.png` (1052x340). Instrumented the actual NMS call
(`ultralytics.utils.nms.non_max_suppression`) to print the `iou_thres` it received:

| run | kwargs to `model.predict` | NMS `iou_thres` received | page-22 detections |
|---|---|---:|---:|
| iou omitted (None) | conf=0.001, imgsz=640, max_det=3000 (no iou) | **0.5** | **227** |
| iou=0.7 | conf=0.001, iou=0.7, imgsz=640, max_det=3000 | **0.7** | **371** |

Installed ultralytics 8.4.245 facts (read from source):
- `DetectionPredictor.postprocess`: `iou = kwargs.pop("iou", self.args.iou)`; the loaded
  model's default `args.iou` is **None**.
- `non_max_suppression(iou_thres=...)`; `PREDICT_IOU = 0.5` — used when `iou` is unset.
- So `iou=None`/omitted ⇒ NMS at **0.5** (end-to-end head not involved; this is a
  detection model, `end2end=False`). It is NMS, not a passthrough — hence 227 (merged
  at 0.5) vs 371 (less merging at 0.7).

This is why SAHI (which omits iou) produced ~228 on page 22 while unsliced iou0.7 gave 371.

## 2. ADDITIVE FIX

- `sahi_infer.py`: new `per_call_iou: float = 0.7`; the patched `YOLO.__call__` now sets
  `kw["iou"] = per_call_iou` alongside `kw["max_det"] = per_call_max_det`. Meta records
  `iou` and `per_call_iou` (None-safe). No silent behavior change for callers that pass
  the new default explicitly; the default is 0.7 (the task's requested value).
- `scripts/predict_sahi.py`: new `--per-call-iou` (default 0.7), wired through.
- Tests: `test_per_call_iou_default_is_0_7_and_reaches_yolo`,
  `test_per_call_iou_custom_is_propagated` (prove iou reaches the YOLO call). Updated the
  old `meta["iou"] is None` assertion to `== 0.7` (that assertion encoded the bug).
- **115 tests pass.**

### Affected pre-2f SAHI `.meta.json` files (listed, NOT edited)
All SAHI metas that recorded `iou: None` (i.e. ran with the silent 0.5 per-slice NMS).
**91 unique such files** under `results/` (deduplicated by content; names repeat across
timestamped dirs). Featured/reported ones include:
- `results/phase2b/batchA|batchB/.../p2b_s1536_o0.4.meta.json`, `p2b_s2048_o0.2.meta.json` (and all other p2b_s* metas) — the whole Phase-2b grid.
- `results/phase2c/20261219_033221/audit_2048_o0.2/predictions.meta.json`.
- `results/phase2e/rerun_20261219_055143/sahi_s{1024,1536,2048,768}_o0.2/predictions.meta.json` (2e SAHI re-runs).
- `results/predictions/det_yolo26s_sahi-s1536-o0.4-i640-val.meta.json`, `det_yolo26s_sahi-s1536-o0.4-val.meta.json`.
- `s1_sz*`, `s2_ov*`, `s3a_*`, `s3b_*`, `s4_fullpage`, `s5_imgsz*`, `probe_*`, `predictions.meta.json` (sweep dirs).

**Affected reported results:** every Phase-2b/2e SAHI number and the `det_yolo26s_sahi-*`
val metrics were produced with per-slice NMS iou=0.5, not 0.7. The unsliced baselines
are unaffected (they pass iou explicitly). Directionally, iou0.5 vs 0.7 changed SAHI
AP50 by up to ~0.037 in the 2f re-runs (see §5), so the Phase-2b/2e SAHI AP50 values
should be read as "iou0.5 per-slice" results. Nothing was edited; listed for the record.

## 3. RAW EQUIVALENCE, SECOND ATTEMPT (7 pages ≤2048)

SAHI 2048/0.2 with **match_threshold 1.1** (GREEDYNMM impossible to merge → truly raw),
per_call_max_det 3000, per_call_iou 0.7, vs plain unsliced 640 iou0.7 max_det 3000.
Runtime kwargs verified on BOTH sides (instrumented `YOLO.predict`/`__call__`):
- plain unsliced: `{conf:0.001, iou:0.7, imgsz:640, max_det:3000}`
- SAHI: `{imgsz:640, conf:0.001, max_det:3000, iou:0.7}`

Per page (raw, pre-merge; tol 2px, score ±0.05):

| id | unsliced | SAHI raw | matched | cand-only | identical? |
|---:|---:|---:|---:|---:|:---:|
| 3  | 3000 | 3000 | 2998 | 2 | count-equal, 2 boundary |
| 20 | 2029 | 2029 | 2029 | 0 | **yes** |
| 22 | 371  | 372  | 371  | 1 | ±1 |
| 23 | 1097 | 1097 | 1096 | 1 | ±1 |
| 27 | 517  | 516  | 516  | 0 | ±1 |
| 42 | 1902 | 1903 | 1900 | 3 | ±3 |
| 55 | 1179 | 1179 | 1179 | 0 | **yes** |

**Conclusion:** with the merge truly disabled (thr 1.1) and iou0.7/max_det3000 on both
sides, the raw detections are **equivalent** — counts match exactly on 2 pages and within
±3 on the rest (residual from GREEDYNMM running at a non-merging threshold and boundary
coordinate handling). With the merge enabled (thr 0.5/0.99) the counts diverge sharply
(p42: 1902 unsliced vs 1153 SAHI) — that divergence was the postprocess merge, not the
input. This resolves the 2e contradiction: the input matches; the earlier gaps were
(iou 0.5 vs 0.7 and/or the merge), not slicing.

## 4. RE-RUN (new filenames; GREEDYNMM/IOU/0.5, slice imgsz 640, conf 0.001, per_call_max_det 3000)

`results/phase2f/rerun_iou_20261219/` — 4 runs (2048/0.2 & 1536/0.2 × per_call_iou 0.7/0.5),
all with forced GREEDYNMM/IOU/0.5 (effective_postprocess_type=GREEDYNMM, metric=IOU,
threshold=0.5):

**Full table (all 7 rows, same evaluator/pages, GREEDYNMM/IOU/0.5, conf 0.001, imgsz 640,
per_call_max_det 3000). AP/macro/w-oL/AR/preds from `table_direct.json` (core) and
`table_macro_wol_all.json` (breakdowns). Per-call iou is the injected per-slice iou
(for SAHI) or the explicit iou (plain unsliced). "capS" = slices hitting the 3000 per-call
cap; unsliced plain runs are whole-page, so no per-call slice cap (capS n/a).**

| config | AP | AP50 | macro w/oL | w/oL AP50 | AR@3000 | preds | per-call iou | capS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SAHI s2048/0.2 iou0.5 | 0.2149 | **0.4983** | 0.504581 | 0.486882 | 0.381 | 14181 | 0.5 | 0 |
| SAHI s2048/0.2 iou0.7 | 0.1631 | 0.4612 | 0.467856 | 0.402343 | 0.339 | 14099 | 0.7 | 5 |
| SAHI s1536/0.2 iou0.5 | 0.2036 | 0.4582 | 0.493334 | 0.401792 | 0.421 | 15799 | 0.5 | 3 |
| SAHI s1536/0.2 iou0.7 | 0.1194 | 0.3843 | 0.430900 | 0.285821 | 0.351 | 15781 | 0.7 | 8 |
| unsliced i768 iou0.5 | 0.2166 | 0.4940 | 0.465536 | 0.504493 | 0.383 | 15213 | 0.5 | n/a |
| unsliced i640 iou0.5 | 0.1983 | 0.4828 | 0.484007 | 0.513667 | 0.337 | 12238 | 0.5 | n/a |
| unsliced i640 iou0.7 | 0.2004 | 0.4717 | 0.475262 | 0.499006 | 0.370 | 16862 | 0.7 | n/a |

(Per-source MEH/Unas and size-tercile AP50 for the two best rows are in §5.
Runtime-per-page is in each predictions.meta.json; the iou0.5 SAHI rows match the 2e
re-runs exactly in pred count and AP50.)

**Best SAHI = s2048/0.2 iou0.5 (AP50 0.4983). Best unsliced = i768 iou0.5 (AP50 0.4940).**
Difference +0.0043 → **tie** (< 0.01). Note iou0.7 SAHI rows fall well below unsliced,
so the frozen SAHI candidate must use per_call_iou 0.5.

## 5. BEST-ROW PER-SOURCE + SIZE-TERCILE (include_breakdowns)

| best row | overall AP50 | MEH AP50 | Unas AP50 | small tercile | medium tercile | large tercile |
|---|---:|---:|---:|---:|---:|---:|
| SAHI s2048/0.2 iou0.5 | 0.4983 | 0.4286 | 0.7775 | 0.2304 | 0.4364 | 0.6961 |
| unsliced i768 iou0.5 | 0.4940 | 0.4334 | 0.7441 | 0.2620 | 0.4794 | 0.6732 |

(SAHI wins on large pages/Unas; unsliced i768 is better on small/medium terciles and MEH.)

---

## CONCLUSION

1. **IOU bug confirmed and fixed.** SAHI omitted iou → Ultralytics default 0.5 per slice;
   plain unsliced used 0.7. Fixed additively via `per_call_iou` (default 0.7), recorded in
   meta, tested. 91 pre-2f SAHI metas affected (listed, not edited); their SAHI results
   were per-slice iou0.5.
2. **Raw equivalence holds** with the merge disabled (thr 1.1) and iou0.7/max_det3000 on
   both sides: counts match to ±3, exact on pages 20/55. The 2e contradiction is resolved
   as iou+merge, not input/slicing.
3. **Slicing still ties with the best plain inference.** Best SAHI s2048/0.2 iou0.5
   (AP50 0.4983) vs best unsliced i768/iou0.5 (AP50 0.4940) = **+0.0043 < 0.01 → TIE**.
   (Note: with iou0.7 SAHI drops to 0.4612, below unsliced — so the frozen SAHI candidate
   must use per_call_iou 0.5.)
4. **Frozen candidates:** SAHI **2048/0.2 with per_call_iou 0.5** (AP50 0.4983, AP 0.2149,
   AR3k 0.38, 14181 preds, MEH 0.4286 / Unas 0.7775) and plain unsliced **i768 iou0.5**
   (AP50 0.4940, AP 0.2166, AR3k 0.38, 15213 preds, MEH 0.4334 / Unas 0.7441). No further
   tuning run; no Phase-3 experiments chosen.

Files: `scripts/phase2f_iou_probe.py`, `phase2f_raw_equivalence.py`, `phase2f_rerun_iou.py`,
`phase2f_table*.py`, `phase2f_terciles_source.py`, diag scripts (new, additive).
Outputs: `results/phase2f/page22_iou_probe.json`, `raw_equivalence_2nd/`,
`rerun_iou_20261219/`, `reruns_unsliced/`, `table_*.json`,
`best_rows_terciles_source.json`.
Code: `src/hieroglyph/detection/sahi_infer.py` (additive `per_call_iou`), 
`scripts/predict_sahi.py` (additive `--per-call-iou`), `tests/test_sahi_infer.py` (+2 tests,
1 updated assertion).

**Stop. Do not start Phase 3.**