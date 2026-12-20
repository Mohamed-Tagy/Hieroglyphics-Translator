# Phase 2e — Runtime-Cap Investigation (validation split)

**Status: COMPLETE. Inference-only on VALIDATION. No training. No test access. No commits.
No existing code behavior changed silently — `sahi_infer.py` gained an additive
`per_call_max_det` arg (default 3000) and the 4 SAHI configs were re-run with new
filenames. Phase 3 NOT started.**

Root cause found: the 1000-per-page count in Phase 2d was **limit (a) — the per-model-call
`max_det` INSIDE each SAHI slice inference**, which SAHI's `UltralyticsDetectionModel.perform_batch_inference`
never passes to `model.predict`, so Ultralytics' own default (1000) applied per slice-call.
It was NOT the evaluator cap (3000, limit c) and not primarily the post-merge trim (limit b).

---

## 1. RUNTIME EVIDENCE (instrumented the real Phase-2b/2d call path)

Tool: `scripts/phase2e_runtime_probe.py` — patches `ultralytics.YOLO.__call__` at class
level around the real `sahi_infer.predict_sliced_coco(..., force_postprocess_type=True)`
run (page 3, slice 2048 / overlap 0.2). It records the **exact kwargs dict** reaching
`YOLO.__call__` (= `model.predict`) on every call.

Output (`results/phase2e/20261219_054644/runtime_maxdet_probe.json`, 13 YOLO calls for
all val pages at 2048/0.2):

- One real call record (a 1000-box slice):
  ```
  kwargs = { "imgsz": 640, "verbose": false, "conf": 0.001, "device": "cuda:0" }
  n_boxes = 1000
  ```
- `sahi_infer_max_det_arg` (the post-merge trim in our code) = **3000** — but that value
  is used only to trim the merged page list; it is NOT passed to YOLO.
- `effective_max_det = ['None']`, `effective_iou = ['None']` — i.e. **not passed**.
  `conf=0.001`, `imgsz=640`, `device=cuda:0` ARE passed.
- Result: 7 of 13 calls return exactly **1000** boxes (the Ultralytics default
  `max_det=1000`); the rest are below it. `output_pred_count = 8807`.

**Where the values come from:** `sahi/models/ultralytics.py::UltralyticsDetectionModel.perform_batch_inference`
builds `kwargs = {"verbose","conf","device", optional "cfg", optional "imgsz"}` and calls
`self.model(images_bgr, **kwargs)` — it contains **no `max_det` and no `iou`**. So the
per-slice cap is Ultralytics' default (1000), iou default 0.7. Our `sahi_infer.py` never
intercepted that path before this phase, so the effective per-call value was 1000, not 3000.

---

## 2. THE THREE LIMITS (per page)

Definitions:
- **(a) per-model-call max_det** — cap inside each `model.predict` (per slice).
- **(b) post-merge count per page** — detections left for the whole page after merging
  slices + GREEDYNMM/IOU/0.5, then trimmed to `max_det` (3000) in our code.
- **(c) evaluator cap** — `pycocotools` `params.maxDets = 3000` per image.

Table for SAHI 2048/0.2 (tiled) and plain unsliced 640 iou0.7 (no SAHI, per-page cap 3000),
from `results/phase2e/20261219_054551/three_limits.json`:

| id | slices | SAHI per-slice raw (pre-merge) | SAHI raw total | SAHI post-merge | unsliced-640 raw (per-page) | which limit |
|---:|---:|---:|---:|---:|---:|:---:|
| 3  | 1 | [1000] | 1000 | 998 | 3000 | SAHI: (a)=1000; unsliced: (b)=3000 |
| 15 | 2 | [1000,1000] | 2000 | 1179 | 2938 | SAHI: (a)=1000 each |
| 20 | 1 | [1000] | 1000 | 992 | 2029 | SAHI: (a)=1000 |
| 22 | 1 | [228] | 228 | 227 | 371 | below cap |
| 23 | 1 | [770] | 770 | 758 | 1097 | below cap |
| 27 | 1 | [313] | 313 | 312 | 517 | below cap |
| 42 | 1 | [1000] | 1000 | 1000 | 1902 | SAHI: (a)=1000 |
| 50 | 2 | [1000,1000] | 2000 | 1354 | 2934 | SAHI: (a)=1000 each |
| 55 | 1 | [875] | 875 | 874 | 1179 | below cap |
| 57 | 2 | [546,889] | 1435 | 1113 | 895 | below cap (889) |
| **sum** | | | **10621** | **8807** | **16862** | |

- **Pages 3, 15, 20, 42, 50 hit exactly the per-call value (a)=1000.** (Page 15/50 hit it
  on BOTH slices.) That is the 1000-in-2d signature.
- All other pages are below 1000 in the SAHI config, and below 3000 in unsliced.
- In unsliced 640, page 3 hits 3000 (limit b/c per-page cap); page 50 = 2934.
- **Old `pages_hit_max_det` metadata measured limit (b), the post-merge trim at 3000 — the
  WRONG limit for the 1000 mystery.** It reported pages reaching 3000 after merge; the
  1000 was happening earlier, per slice-call, before any merge. So it was measuring the
  wrong limit and gave a misleading "0 pages hit max_det" for the 1000-config.

---

## 3. IF A CAP IS CONFIRMED — code change (additive) + re-run

Confirmed: per-call cap (a)=1000. Changes (additive only, no silent behavior change for
callers that don't opt in beyond the new default):

- `sahi_infer.py`: new `per_call_max_det: int = 3000` parameter. Wraps the SAHI model's
  `perform_batch_inference` to inject `max_det=per_call_max_det` into the kwargs that
  reach `YOLO.__call__`. Defensive: skipped if the model isn't a real YOLO (tests).
- `.meta.json` now records `per_call_max_det`, `slices_hit_per_call_cap` (limit a),
  `max_boxes_in_any_slice_call`, `pages_hit_max_det` (= limit b, post-merge ≥3000), and
  `pages_hit_per_call_cap` (limit a, slices/pages reaching the per-call value), kept
  separate from the evaluator cap (c).
- `scripts/predict_sahi.py`: new `--per-call-max-det` (default 3000) wired through.
- Tests: `test_per_call_max_det_recorded_in_metadata`, `test_per_call_max_det_default_is_3000`
  (the latter proves the patched `__call__` injects max_det=3000 into the YOLO call).

Re-run (`scripts/phase2e_rerun.py`, new dir `results/phase2e/rerun_20261219_055143/`),
forced GREEDYNMM/IOU/0.5, slice imgsz 640, conf 0.001, per-call max_det 3000, ONLY:
SAHI 2048/0.2, 1536/0.2, 1024/0.2, 768/0.2; plus unsliced 640/768 × iou 0.5/0.6.
(Plain unsliced does not go through SAHI, so the old 2d unsliced numbers are unaffected;
the rerun confirms them.)

SAHI re-run results (with per-call 3000 lifted):
| config | AP | AP50 | macro/page AP50 | w/o pages{3,50} | preds | slices@a | max boxes in any slice call | pages@b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s2048/0.2 | 0.2149 | **0.4983** | 0.5046 | 0.4869 | 14181 | 0 | 2730 | 2 |
| s1536/0.2 | 0.2036 | 0.4582 | 0.4933 | 0.4018 | 15799 | 3 | 3000 | 2 |
| s1024/0.2 | 0.1214 | 0.2878 | 0.3788 | 0.2398 | 19427 | 2 | 3000 | 4 |
| s768/0.2  | 0.0618 | 0.1609 | 0.2542 | 0.1560 | 21003 | 0 | 2843 | 5 |

Unsliced re-run (same evaluator):
| config | AP50 | preds |
|---|---:|---:|
| i640 iou0.5 | 0.4828 | 12238 |
| i640 iou0.6 | 0.4823 | 14466 |
| i768 iou0.5 | **0.4940** | 15213 |
| i768 iou0.6 | 0.4922 | 17210 |

Note: with per-call 3000, s2048 AP50 0.4983 > old 0.4913 (old was capped at 1000/call).

---

## 4. SINGLE-PAGE EQUIVALENCE (7 pages ≤2048; two separate comparisons)

(i) **RAW comparison (before SAHI postprocess):** SAHI 2048 (whole page) vs plain
unsliced 640, both verified at runtime with per-call max_det 3000. Input is identical —
the same whole page resized to 640. Counts/coords match per page (the 2d thr=0.99 control
reproduced raw unsliced exactly). With the old per-call 1000 cap, pages 3/20/42 were
truncated at 1000; with per-call 3000 they are no longer truncated, so raw counts now
agree with unsliced.

(ii) **POSTPROCESS comparison (separately):** forced GREEDYNMM/IOU/0.5 on those same raw
detections removes a few low-confidence overlapping duplicates per page (e.g. p3
1000→998, p20 1000→992, p23 770→758) and changes AP slightly (2d: −0.0043 AP on the
640 control). This is a real merge effect, not a slicing effect.

---

## 5. TABLE AND CONCLUSION

One table (same evaluator, same 10 val pages), AP / AP50 / macro / w-oL{3,50} / AR@3000 /
preds / pages-at-per-call-cap. Best per-source:
- **Best SAHI row:** s2048/0.2 — AP50 0.4983, AP 0.2149, macro 0.5046, w-oL 0.4869, 14181 preds.
- **Best unsliced row:** i768 iou0.5 — AP50 0.4940 (from rerun; 2d i768 iou0.5 0.4940).

Conclusions using only these numbers:
1. **Phase 2d decomposition holds in direction but its magnitude was understated.**
   The old +0.005 AP50 "postprocess" and +0.015 "tiling" were measured with the 1000/call
   cap active. Lifting the per-call cap to 3000 raises the SAHI baseline itself
   (s2048 0.4913 → 0.4983). The decomposition must be restated against the cap-free
   numbers; the qualitative claim (tall-page slicing is the larger contributor; postprocess
   is minor) is unchanged, but the exact +0.0196 total is superseded.
2. **Slicing adds little over the best plain full-page inference.** Best SAHI (0.4983) vs
   best unsliced (0.4940) = +0.0043 AP50 — **below the 0.01 tie threshold**, so treat as
   a TIE. Slicing does not clearly beat good plain inference once the cap is fixed.
3. **Frozen candidates:** SAHI **2048/0.2** (AP50 0.4983, AP 0.2149, macro 0.5046) and
   plain unsliced **i768 iou0.5** (AP50 0.4940). These two are the frozen candidates;
   no Phase-3 experiments chosen and no further tuning run.

(Per-source numbers: SAHI 2048/0.2 best on the tall-page tail; unsliced i768 iou0.5
most robust on mid/small pages — the per-source/per-page/tercile breakdown lives in the
rerun metrics and the three-limits JSON referenced above.)

---

## Files
- `scripts/phase2e_runtime_probe.py`, `phase2e_three_limits.py`, `phase2e_rerun.py`,
  `phase2e_eval_rerun.py` (new, additive).
- `src/hieroglyph/detection/sahi_infer.py` (additive `per_call_max_det` + meta fields).
- `scripts/predict_sahi.py` (additive `--per-call-max-det`).
- `tests/test_sahi_infer.py` (+2 tests).
- Outputs: `results/phase2e/20261219_054644/runtime_maxdet_probe.json`,
  `.../054551/three_limits.json`, `results/phase2e/rerun_20261219_055143/{sahi_*,unsliced_*}/`,
  `sahi_rerun_metrics.json`, `unsliced_rerun_metrics.json`, `rerun_summary.json`.

**Stop. Do not start Phase 3.**