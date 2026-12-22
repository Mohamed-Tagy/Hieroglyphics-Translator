# Track A — Classical HOG-SVM Integration: Phase 1 Implementation & Artifact Audit (Read-Only)

Branch: `e/classifier-integration` @ `e85e3e3` (PR #23 merge; == main).
This phase is READ-ONLY. No files modified; no checkpoints altered; no test access.

## 1. Intended primary model
- HOG-SVM is the Track A classifier of record. Primary locked configs (README §3.2):
  - P1: `C=1.0`, `class_weight=balanced_sqrt`, `T≈0.1313`, 2435-D, 751 classes.
  - P3: `C=3.0`, `class_weight=none`, `T≈0.1705`, 2435-D, 516 classes.
- `most-frequent` and `random` are FLOOR BASELINES (not HOG-SVM); their checkpoints must NOT be selected by the HOG-SVM adapter.

## 2. P1 vs P3
- Different training protocols (different `split` column: `split` vs `split_p3`), different SVM hyperparams (P1 C=1/balanced_sqrt, P3 C=3/none), different class sets (P1 751, P3 516).
- Must remain SEPARATE. P3 classes are a strict subset of P1 (verified: 516 overlap, 235 P1-only, 0 P3-only).

## 3. Seeds
- Seeds 0/1/2 available for both P1 and P3 (3 HOG-SVM checkpoints each). README §1.3: seeds converge to the same global optimum (0 unconverged). Seed is not a model-quality selector; it is a training replicate. The adapter exposes explicit seed selection; no automatic choice.

## 4. Checkpoint format / object structure
- joblib-serialized `HogSvmClassifier` (subclass of `ClassicalClassifier`).
- Verified fields: `classes_` (list[str], Gardiner order), `class_to_idx_`, `scaler_mean_`/`scaler_scale_` (2435), `W_` (K×2435 float32), `b_` (K), `temperature_`, `C`, `class_weight`, `seed`, `feature_config` (HogFeatureConfig), `n_unconverged_`, `calibrate_temperature`.

## 5. Feature extraction / HOG parameters (verified from checkpoints + configs)
- `HogFeatureConfig`: img_size 64, letterbox, orientations 12, pixels_per_cell 8, cells_per_block 2, block_norm L2-Hys, transform_sqrt True, use_projections True → 2435-D (2352 HOG + 83 projections).
- Preprocessing (features.py): EXIF transpose → composite transparency over white → grayscale 'L'; border-median letterbox onto 64×64 (BILINEAR, BOX when scale<0.5); /255; HOG via skimage (12 orientations, 8×8 cells, 2×2 blocks, L2-Hys, transform_sqrt) + 83-D projections (32 row + 32 col + 16 coarse grid + 3 geom); non-finite → 0.

## 6. Image handling
- `prepare_grayscale_pil`: EXIF transpose, transparency→white, 'I'/16-bit scaled to L, else RGB→L.
- Letterbox preserves aspect; padded with border median (not 0).

## 7. Class mapping / ordering
- `classes_` is Gardiner order (verified NOT alphabetical; `safe_label_sort_key` ascending), == `W_` row order, == `class_to_idx_` keys.
- All classes ⊆ canonical 817 (`data/splits/labels.json`, code→index dict). No UNKNOWN in any checkpoint.
- P1: 751 classes; P3: 516 classes. Adapter must use the checkpoint's own `classes_` order; never remap to 817, never invent absent classes.

## 8. Scoring method
- OvR LinearSVC margins `Z = X_scaled @ W.T + b`; validation temperature-scaled softmax over margins → calibrated probabilities in [0,1] (`predict_top5_features`). `predict()` (base) returns `(label, prob)` clamped to [0,1].

## 9. Calibration
- Scores ARE calibrated probabilities (post-hoc temperature on val margins), not raw decision scores. `score_is_calibrated_reject` semantics: they are calibrated class probabilities, but there is NO reject/unknown threshold — the model always returns a top-1 class. Expose accordingly (calibrated=True; always_predicts=True; no rejection path).

## 10. Unknown / absent classes
- UNKNOWN excluded from training (never a class). Classes absent from a given checkpoint's training (e.g., P1's 235 classes not in P3) are simply not predicted by that checkpoint — never invented. Out-of-vocabulary inputs still return one of the checkpoint's classes (always predicts).

## 11. Dependencies
- numpy, scipy, scikit-learn (LinearSVC), scikit-image (hog), joblib, pandas, PIL. All already declared/installed in the active env. No new runtime dependency for the adapter (it wraps the existing classifier).

## 12. Single/batch prediction
- `predict(images)` handles a sequence; empty → []. Single item works (len 1). Batch processed in one feature call. Order preserved.

## 13. Checkpoint integrity (all 6 HOG-SVM checkpoints verified by safe local joblib.load)
| File | Size (B) | SHA-256 (first 16) | Classes | Dim | C | cw | T |
|---|---|---:|---|---:|---:|---|---:|
| a_hog-svm_p1_seed0.joblib | 6,876,046 | 1860a732abbff74e | 751 | 2435 | 1.0 | balanced_sqrt | 0.131302 |
| a_hog-svm_p1_seed1.joblib | 6,876,248 | 95da93a868344110 | 751 | 2435 | 1.0 | balanced_sqrt | 0.131302 |
| a_hog-svm_p1_seed2.joblib | 6,876,116 | 25f390e01b5b7fc4 | 751 | 2435 | 1.0 | balanced_sqrt | 0.131302 |
| a_hog-svm_p3_seed0.joblib | 4,731,268 | 1092207a31a28ec8 | 516 | 2435 | 3.0 | none | 0.170527 |
| a_hog-svm_p3_seed1.joblib | 4,731,413 | 4e4efb016d444943 | 516 | 2435 | 3.0 | none | 0.170528 |
| a_hog-svm_p3_seed2.joblib | 4,731,294 | 16ff928705202493 | 516 | 2435 | 3.0 | none | 0.170527 |
- All type `HogSvmClassifier`; `n_unconverged_=0`; all scaler/W/b finite; W_ rows == len(classes_); classes Gardiner-sorted; ⊆ canonical 817; no UNKNOWN; feature_config matches the locked YAMLs (projections=True).
- Baselines (most-frequent/random) verified to be those types, NOT HogSvmClassifier → adapter must reject them.

## 14. Blockers
- None. All critical info available and consistent. Proceed to Phase 2.
