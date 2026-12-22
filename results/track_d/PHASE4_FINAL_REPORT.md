# Track D — Real Validation Inference & E2E Verification: Phase 4 Final Report

Re-baselined to HEAD `b0dc90a68b136606c78348bc02081cb4d0afc651` (confirmed intentional by user; not merged to main).
Branch: `e/classifier-integration`. All phases under the original strict rules (validation-only, no test-split access, no downloads/network, no protected-artifact or Track A changes, no model-directory modification, no commit/push/merge/branch-switch).

## Summary
- Phase 1 (local-only backbone load): PASS
- Phase 2 (real adapter inference on validation crops): PASS (32/32)
- Phase 3 (CLI dino-ft E2E smoke): PASS after minimal compatibility fix
- Phase 4 (regression/full suite/report): PASS
- **Real DINOv2 inference succeeded** (Phase 2: 32/32 val crops; Phase 3: full 12,682-row E2E via CLI, 12,681 classified).
- Minimal CLI fix applied (1 file: `scripts/run_pipeline_e2e.py`) + 7 new focused tests.

## Exact compatibility fix
`scripts/run_pipeline_e2e.py` — replaced the obsolete `repo.repo_revision` access (removed in `huggingface_hub 2.8.0`) with a revision-verifying check:
- Added constants: `TRACK_D_BACKBONE_REPO = "facebook/dinov2-small"`, `TRACK_D_BACKBONE_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"`, `TRACK_D_BACKBONE_FILES = {config.json, model.safetensors, preprocessor_config.json}`.
- `_check_trackd_available()` now uses `repo.revisions` (2.8.0 `CachedRevisionInfo.commit_hash`/`.files`) to verify: exact repo AND exact revision commit_hash AND required files present. NOT weakened to repo-name-only. Returns `(ok, detail)`; keeps the existing `except` defensive path and the `--allow-download` / no-download-by-default behavior unchanged.

## Tests added/updated
New file `tests/test_run_pipeline_e2e_trackd.py` (7 tests, all pass):
1. `test_repo_revision_and_files_available` — repo+revision+files -> True.
2. `test_repo_missing` — different repo -> False ("not in local HF cache").
3. `test_exact_revision_missing_not_weakened` — repo present, different revision -> False (revision NOT weakened).
4. `test_missing_required_file_rejected` — revision present but model.safetensors missing -> False ("missing files").
5. `test_cache_inspection_error_is_defensive` — scan_cache_dir raises -> False ("could not inspect HF cache").
6. `test_offline_env_no_download` — offline env resolves from cache, no download path.
7. `test_real_cache_has_exact_revision` — integration: actual on-disk cache contains exact revision + 3 files (skips if not cached).

## Real adapter inference results (Phase 2, validation only)
- Deterministic sample: first 32 val crops (`split=="val"`, sorted by `crop_id`), via the existing checkpoint + mapping + preprocessing with the locally-loaded backbone injected (no download).
- **32/32 classified**; all labels in 751 mapping AND canonical 817; all scores finite in [0,1] (~0.86–0.94); one prediction per crop; 23 distinct labels; ~1.90s CPU.

## E2E inference results (Phase 3, validation only)
- CLI: `python scripts/run_pipeline_e2e.py --detections results/predictions/det_yolo26s_unsliced-val.json --classifier dino-ft --out tmp/_e2e_dino_smoke.json` (offline, no `--allow-download`).
- **rows=12682, classified=12681, errors=1, exit 0.**
- The 1 error is the known 0.42-pixel degenerate box (image_id 23, status `invalid_box`, "empty pixel box after rounding"), original bbox/confidence preserved, no prediction.
- All 12,681 ok rows: labels in 751 mapping AND canonical 817; scores finite in [0,1] (0.0129–0.9612); classifier score != detection confidence (separate); original `bbox_xywh` matches source 12,681/12,681; `clipped_bbox_xywh` kept separate; detection_ids unique (one prediction per valid crop); rows == source dets.
- Output JSON validated (structured, all rows accounted for). Output location: `tmp/_e2e_dino_smoke.json`.

## Full test-suite results
- Focused cache-check: 7 passed. Track D adapter: 13 passed. E2E pipeline: 13 passed.
- **Full suite: 530 passed** (was 523; +7 new), 0 failed/skipped. `git diff --check` clean.
- Frozen detector config SHA-256 unchanged: `4be1e9cc174f600a492ac80c7852f3ab217092d28e1fef70e4e0768eda22d011`.
- Track A adapter and Track E e2e/matching/fine-tuned-adapter/pipeline-e2e files byte-identical to HEAD (unchanged). `models/` untouched (no diff). No test-split references in the new test.

## Validation-only limitations
- Only validation data used; no test-split access. No training/retrain. No preprocessing/class-mapping/checkpoint/revision changes (the CLI fix only changes cache-inspection logic).
- Real inference used the fixed Track A-compatible CLI; the adapter/model implementation was not modified.
- No network/downloads (offline envs; `--allow-download` not passed).

## Known DINOv2 limitations
- One P1 seed0 checkpoint (`d_dinov2-small-ft_p1_seed0.pt`).
- 751 output classes (subset of the 817 canonical; 66 classes absent from the model).
- No validated unknown/rejection mechanism — the model always predicts one of the 751 classes; scores are softmax, not empirically calibrated (no calibration/reliability claim).
- No empirical calibration claim; no reject/unknown validation.

## Exact changed files / final Git status
- Modified (tracked): `scripts/run_pipeline_e2e.py` (the minimal compatibility fix).
- New (untracked): `tests/test_run_pipeline_e2e_trackd.py` (7 tests); `results/track_d/PHASE0_PREFLIGHT.md`, `results/track_d/PHASES1_3_REPORT.md`, `results/track_d/PHASE4_FINAL_REPORT.md` (reports).
- Not committed/pushed/merged/branched (per restrictions). Working tree clean except the above new/untracked items and the single modified CLI file.
- Frozen config, checkpoints, Track A/Track E implementations, splits, matching, and model directories: unchanged.