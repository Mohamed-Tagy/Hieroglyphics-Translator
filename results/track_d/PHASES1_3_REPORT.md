# Track D — Real Validation Inference & E2E Verification: Phases 1–3 Report (UPDATED)

Re-baselined to HEAD `b0dc90a` (confirmed intentional by user; not merged to main).
Branch `e/classifier-integration`. READ-ONLY for protected artifacts; new reports only under `results/track_d/`.

> STATUS UPDATE (Phase 4): The Phase 3 CLI defect was fixed with user authorization (minimal
> compatibility fix in `scripts/run_pipeline_e2e.py`), Phases 3–4 completed. See
> `results/track_d/PHASE4_FINAL_REPORT.md` for the consolidated final report.

## Phase 1 — Local-only backbone loading: PASS
- Loaded DINOv2-small from the exact local snapshot with `local_files_only=True` and offline envs (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`): no network/download.
- Snapshot: `.../models--facebook--dinov2-small/snapshots/ed25f3a31f01632728cabb09d1542f84ab7b0056/` (config.json, model.safetensors 88,249,960 B, preprocessor_config.json).
- Architecture: Dinov2Model, hidden 384, 12 layers, patch 14, image 518 — matches adapter assumptions.
- Weights verified == snapshot: 100/100 compared state_dict keys equal (223 keys total). No download.

## Checkpoint / mapping / preprocessing (verified)
- `d_dinov2-small-ft_p1_seed0.pt` — meta: P1, seed 0, `facebook/dinov2-small`, revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`, image_size 224, resize_mode `pad`, 751 classes.
- `class_mapping.json` (751), `labels.json` (817), `preprocessing.json` present.

## Phase 2 — Real Track D adapter inference (validation only): PASS
- Used the existing checkpoint + class mapping + preprocessing; adapter with the locally-loaded backbone injected (no download).
- Deterministic sample: first 32 val crops (`data/splits/crops.csv` where `split=="val"`, sorted by `crop_id`, under `data/processed/crops/`).
- Results: 32/32 classified. All labels ∈ 751-class mapping AND ∈ canonical 817. All scores finite in [0,1] (observed ~0.86–0.94). One prediction per crop. 23 distinct labels. Runtime ~1.90s on CPU.
- No test data used. Softmax not treated as empirically calibrated; no reject/unknown mechanism (model always predicts one of 751 classes).

## Phase 3 — E2E pipeline smoke test (validation only): PASS (after minimal CLI compatibility fix)
- Defect found: the CLI helper `_check_trackd_available()` accessed the obsolete `repo.repo_revision` (removed in `huggingface_hub 2.8.0`), falsely reporting BLOCKED even though the exact revision was cached.
- Fix (user-authorized, minimal): rewrote `_check_trackd_available()` to verify repo + exact revision commit_hash + required files via `repo.revisions` (2.8.0 `CachedRevisionInfo`); added repo/revision/files constants. NOT weakened to repo-name-only. `--allow-download`/no-download behavior unchanged. No Track A/model changes.
- After the fix: CLI `--classifier dino-ft` runs the real E2E on the precomputed val detections, offline, no download — exit 0, rows=12682, classified=12681, errors=1 (the known 0.42-pixel degenerate box).
- Validation of the output: all ok rows have labels in 751 mapping AND canonical 817, finite scores in [0,1], classifier scores separate from detector confidence, original bboxes preserved (12,681/12,681), one prediction per valid crop, invalid row retains explicit status; JSON valid.
- Added 7 focused tests (`tests/test_run_pipeline_e2e_trackd.py`) covering: repo+revision+files available, repo missing, exact revision missing (not weakened), missing required file, cache-inspection error, offline no-download, and a real-cache integration check — all pass.

## Status
Phases 1 PASS, 2 PASS, 3 PASS (after minimal fix), 4 (regression/report) complete. Full suite 530 passed. Frozen SHA intact `4be1e9cc…d011`. Track A + Track E artifacts unchanged. No downloads, no test access, no protected-artifact modifications, no commit/push/merge/branch-switch. Consolidated final report: `results/track_d/PHASE4_FINAL_REPORT.md`.