# Phase 3A — Controlled Training A1/A2 (Gate 3A report)

Validation split only. No test access. No commits. Baseline untouched.
Ultralytics 8.4.245 (torch 2.14.0+cu132), Python 3.13.5. Trainer source:
`.venv/Lib/site-packages/ultralytics/engine/trainer.py`.
A1/A2 each trained 50 epochs from `models/yolo26s.pt` (696/708 items transferred),
not from any best.pt/last.pt.

> Audit correction carried from the prior audit: the "33 optimizer updates" figure
> was wrong; the corrected baseline count is **37** (it ignored the warmup
> accumulation ramp). A1/A2 used nbs=4, so their count is **541** each (not 37,
> which was the nbs=64 baseline). No prior figure is silently replaced.

## 1. Allowed code change (Track E only) — diff summary
- `src/hieroglyph/detection/yolo_runner.py`: `get_train_config` added
  `"nbs": int(src.get("nbs", 64))`; `train_yolo` forwards `nbs=` to `model.train`. +2 lines.
- `tests/test_yolo_runner.py`: +2 tests (nbs forwarded == 4; absent → default 64). +86 lines.
- Installed Ultralytics 8.4.245 accepts `nbs` (valid train arg, default 64; read by the
  trainer as `accumulate = max(round(nbs/batch),1)` and `wd_scaled = wd*batch*accumulate/nbs`).
- nbs effect: `nbs=64,batch=1 → accumulate=64, scaled_wd=0.0005`;
  `nbs=4,batch=1 → accumulate=4, scaled_wd=0.0005`.
- New configs: `configs/detection/yolo26s_a1.yaml` (imgsz 512), `yolo26s_a2.yaml` (imgsz 640),
  both nbs=4 / patience 50 / optimizer auto / lr0 0.01.
- max_det note: baseline *config* has `max_det: 1000`; baseline *run* args.yaml had
  `max_det: null` (Ultralytics default). A1/A2 keep `max_det: 1000` — the only recipe-vs-baseline-run
  difference besides nbs/patience/imgsz.

## 2. Initialization
Both A1 and A2 started from `models/yolo26s.pt` (the pretrained file the baseline used).
Confirmed in each `train.log` / `run_meta.json`. NOT from any best.pt/last.pt.

## 3. Recipe and runtime optimizer/lr
Identical for A1/A2: epochs 50, batch 1, nbs 4, patience 50, optimizer auto, lr0 0.01
(configured only), lrf 0.01, momentum 0.937, wd 0.0005, warmup 3, mosaic 0, workers 0,
seed 0, deterministic. Only difference = training imgsz (512 vs 640).
- **Runtime optimizer (actual, from train.log): `AdamW(lr=0.002, momentum=0.9)`** for both.
  `optimizer=auto` → AdamW (iterations=50<10000) with lr_fit=0.002·5/(4+1)=0.002 (nc=1).
  This is NOT the configured lr0 0.01 (confirmed from trainer output, not args.yaml).
- lr/pg0 trajectory (results.csv): first 0.000650 → peak 0.001905 (≈0.002) → last 5.96e-5.

## 4. Runs, timing, memory, epochs
| | A1 (train i512) | A2 (train i640) |
|---|---|---|
| epochs completed | 50/50 (exit 0) | 50/50 (exit 0) |
| wall time | 14.2 min (0.231h train) | 17.1 min (0.276h train) |
| peak logged GPU_mem | 0.564 GiB | 0.791 GiB |
| best epoch (fitness) | 48 (mAP50 0.5283, 50-95 0.2254) | 46 (mAP50 0.6379, 50-95 0.3097) |
| last epoch (50) mAP50/50-95 | 0.5251 / 0.2250 | 0.6111 / 0.3022 |
| consecutive identical val epochs | none | none |
| OOM/retries | none | none |
| 1-epoch probe | run before full (~35s), no resource problem, projection < 60 min | — |

## 5. Exact optimizer update counts (source-faithful simulation)
Dimensions: N_train=41, batch=1, 50 epochs, warmup_epochs=3 → nb=41, total dataloader
iters=2050, nw=123. accumulate ramps 1→acc0 over warmup, then fixed acc0; global
last_opt_step (not reset per epoch); no end flush (trailing partial not stepped).
- Baseline (nbs 64): **37 updates**, 3-step unstepped tail.
- A1 (nbs 4): **541 updates**, 3-step unstepped tail.
- A2 (nbs 4): **541 updates**, 3-step unstepped tail.

## 6. Validation evaluation (plain full-page, conf 0.001, iou 0.5, max_det 3000, imgsz {512,640,768,1024})
Training imgsz ≠ inference imgsz (A1 trained 512; A2 trained 640; each evaluated at all
four inference imgsz). Same evaluator (maxDets [100,1000,3000], stats at 3000), same 10 val
pages, no setting changed between models. The old baseline val file used iou 0.7, so all
baseline rows here are NEW iou-0.5 runs (new filenames).

Full table (AP50 ranked):
| model | train img | inf img | AP | AP50 | AP75 | AR@3000 | macro | w/oL{3,50} | preds | cap pages |
|---|---|---|---|---|---|---|---|---|---|---|
| A2 | 640 | 768 | 0.3605 | 0.6979 | 0.3429 | 0.457 | 0.6237 | 0.7208 | 9565 | 0 |
| A2 | 640 | 640 | 0.3153 | 0.6486 | 0.2753 | 0.401 | 0.6309 | 0.7165 | 8201 | 0 |
| A1 | 512 | 640 | 0.2939 | 0.6344 | 0.2338 | 0.393 | 0.5927 | 0.6821 | 9931 | 0 |
| A1 | 512 | 768 | 0.3041 | 0.6076 | 0.2685 | 0.440 | 0.5737 | 0.6456 | 11850 | 0 |
| A2 | 640 | 1024 | 0.3111 | 0.5523 | 0.3198 | 0.498 | 0.5243 | 0.5571 | 12214 | 0 |
| A1 | 512 | 512 | 0.2207 | 0.5304 | 0.1466 | 0.311 | 0.5567 | 0.6054 | 7844 | 0 |
| A2 | 640 | 512 | 0.2255 | 0.5203 | 0.1650 | 0.308 | 0.5735 | 0.6198 | 6440 | 0 |
| baseline | 512 | 768 | 0.2166 | 0.4940 | 0.1714 | 0.383 | 0.4655 | 0.5045 | 15213 | 1 |
| A1 | 512 | 1024 | 0.2541 | 0.4835 | 0.2409 | 0.468 | 0.4718 | 0.4928 | 14893 | 0 |
| baseline | 512 | 640 | 0.1983 | 0.4828 | 0.1352 | 0.337 | 0.4840 | 0.5137 | 12238 | 0 |
| baseline | 512 | 1024 | 0.1851 | 0.4070 | 0.1493 | 0.411 | 0.4009 | 0.4413 | 16946 | 3 |
| baseline | 512 | 512 | 0.1456 | 0.3889 | 0.0884 | 0.263 | 0.4432 | 0.4184 | 9428 | 0 |

Best row of each model (per-source / terciles / F1):
| best row | AP | AP50 | AP75 | AR100/1000/3000 | macro | w/oL{3,50} | preds | cap | F1 thr/P/R/F1 |
|---|---|---|---|---|---|---|---|---|---|
| baseline (inf i768) | 0.2166 | 0.4940 | 0.1714 | 0.1359/0.3547/0.3835 | 0.4655 | 0.5045 | 15213 | 1 | 0.2/0.4522/0.6024/0.5166 |
| A1 (inf i640) | 0.2939 | 0.6344 | 0.2338 | 0.1545/0.3885/0.3934 | 0.5927 | 0.6821 | 9931 | 0 | 0.2/0.6674/0.6207/0.6432 |
| A2 (inf i768) | 0.3605 | 0.6979 | 0.3429 | 0.1749/0.4492/0.4573 | 0.6237 | 0.7208 | 9565 | 0 | 0.2/0.7566/0.6451/0.6964 |

Per-source & size-tercile AP50 for best rows:
| best row | MEH | Unas | small | medium | large |
|---|---|---|---|---|---|
| baseline i768 | 0.4334 | 0.7441 | 0.2620 | 0.4794 | 0.6732 |
| A1 i640 | 0.6024 | 0.8186 | 0.4818 | 0.6349 | 0.7484 |
| A2 i768 | 0.6652 | 0.8448 | 0.5410 | 0.7354 | 0.7741 |

Consistency: A2 > A1 > baseline on every breakdown (MEH, Unas, all terciles). Small
tercile is the weakest region for all (0.262 → 0.482 → 0.541).

## 7. Decision rules (mechanical)
- **Rule 1 FIRES:** A1 best (0.6344) − baseline best (0.4940) = **+0.1404 ≥ 0.02** → new recipe helped.
- **Rule 2 FIRES:** A2 best (0.6979) − A1 best (0.6344) = **+0.0635 ≥ 0.02** → higher training
  resolution helped on top of the recipe.
- **Rule 3 does NOT fire:** best model (A2) small-tercile AP50 = **0.5410 ≥ 0.30** → tile
  training not supported by this criterion.
- Ties (<0.01): none among top candidates (all gaps ≥ 0.02).

**Strongest pipeline candidate: A2 (train i640), best at inference i768 — AP50 0.6979,
AP 0.3605, macro 0.6237, AP50-without{3,50} 0.7208, 9565 preds, 0 cap-pages,
F1-optimal thr 0.2 (P 0.7566 / R 0.6451 / F1 0.6964).**

## 8. Tests, repo status, files
- Tests: `test_yolo_runner.py` 8 passed; full suite **117 passed** (115 + 2 new nbs tests).
  No existing test modified; additions only.
- Repo: no commits; HEAD `10fa56c`; modified tracked = only the 2 allowed Track E files
  (`yolo_runner.py`, `test_yolo_runner.py`); new untracked = 2 configs, 4 scripts,
  `results/phase3a/`, and the A1/A2 run dirs. Baseline dir git-clean. `git diff --check` clean.
  No deletions, no commits, no `git rm --cached`.
- Created: `configs/detection/yolo26s_{a1,a2}.yaml`; scripts `phase3a_run.py`,
  `phase3a_infer.py`, `phase3a_eval.py`, `phase3a_eval_all.py`; run dirs
  `models/yolo/yolo26s_a1_i512_nbs4_seed0/` and `..._a2_i640_nbs4_seed0/`
  (args.yaml, override.yaml, results.csv, train.log, run_meta.json, best.pt/last.pt, plots);
  `results/phase3a/predictions/` (12 JSON + 12 meta); `results/phase3a/eval_all_rows.json`
  (12 rows) and `eval_baseline_iou05.json` (4 baseline rows).
- NOT RECORDED: a dedicated nvidia-smi peak / max_memory_reserved snapshot for the full runs
  (the 1-epoch probe ran but its peak wasn't separately logged; full runs reported the
  per-epoch tqdm GPU_mem column). All other numbers are from actual run files.

## Gate 3A stop
Rules 1 and 2 fire; A2 (train i640) is the strongest candidate. No tile training (B),
no Phase 3B, no extra seeds/sweeps. Stopping, awaiting approval.