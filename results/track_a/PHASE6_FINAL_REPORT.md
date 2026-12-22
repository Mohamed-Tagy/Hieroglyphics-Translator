# Track A — Classical HOG-SVM Integration into the E2E Pipeline: Final Report (Phase 6)

Branch: `e/classifier-integration` @ `e85e3e3` (== main / PR #23), clean tracked tree at start.
No stage/commit/push/merge/branch-switch/reset/clean. No downloads, no inference on test, no test-split access.

## 1. Preflight status
- Branch `e/classifier-integration`; HEAD `e85e3e3` (descendant of == current main PR #23).
- Working tree: no tracked modifications/staged at start (only pre-existing gitignored `models/` untracked).
- Expected E2E files present (e2e.py, run_pipeline_e2e.py, fine_tuned_adapter.py, test_fine_tuned_adapter.py).
- Phase 0 PASS. No blockers.

## 2. Track A implementation findings
- `HogSvmClassifier` (classical/hog_svm.py): aspect-preserving border-median letterbox 64x64, 12-orientation 8x8 HOG (2352-D) + 83-D projections = 2435-D, train-only StandardScaler (1/sqrt(D)), OvR LinearSVC (squared_hinge, L2) with balanced_sqrt/long-tail sample weights, validation temperature-scaled softmax -> calibrated probabilities.
- `ClassicalClassifier.predict()` returns list[(label, prob)] clamped to [0,1]; empty -> [].
- Locked configs: P1 (C=1.0, balanced_sqrt, T~0.1313, 751 classes); P3 (C=3.0, none, T~0.1705, 516 classes). both projections=True.
- most-frequent/random are floor baselines (NOT HOG-SVM).

## 3. Checkpoint hashes/sizes (all 6 HOG-SVM, safe joblib.load)
P1 (751, 2435-D, C=1, balanced_sqrt, T~0.1313):
- seed0 6,876,046 B 1860a732abbff74e
- seed1 6,876,248 B 95da93a868344110
- seed2 6,876,116 B 25f390e01b5b7fc4
P3 (516, 2435-D, C=3, none, T~0.1705):
- seed0 4,731,268 B 1092207a31a28ec8
- seed1 4,731,413 B 4e4efb016d444943
- seed2 4,731,294 B 16ff928705202493
All: HogSvmClassifier, n_unconverged_=0, Gardiner-sorted classes, ⊆ canonical 817, no UNKNOWN, W_ rows==classes, finite scaler/W/b. Baselines (most-frequent/random) verified as those types, rejected by adapter.

## 4. Primary checkpoint & rationale
- No single "primary" is imposed by the spec; the adapter exposes EXPLICIT selection (default P1 seed0 = the locked P1 primary per README §3.2/§4.1, but this is a documented convenience default, not silent auto-selection). P1/P3 and seeds distinct.

## 5. P1/P3 & seed distinctions
- P1 vs P3 = different protocols/splits/hyperparams/class sets (P3 ⊂ P1: 516 overlap, 235 P1-only, 0 P3-only). Seeds 0/1/2 = training replicates (converge to same optimum). Adapter keeps them separate; --hog-checkpoint selects explicitly.

## 6. Preprocessing & class mapping
- Preprocessing delegated to HogSvmClassifier/features.py (no duplication). Class mapping = checkpoint's own classes_ (Gardiner order), validated: Gardiner order, no UNKNOWN, ⊆ 817. Never remapped to 817, never invent absent classes.

## 7. Adapter files created/modified
- NEW: src/hieroglyph/classification/classical/classical_hog_adapter.py (ClassicalHOGAdapter)
- MODIFIED: src/hieroglyph/classification/classical/__init__.py (export ClassicalHOGAdapter)
- NEW: tests/test_classical_hog_adapter.py (23 tests: 17 adapter + 6 CLI)
- NEW: results/track_a/PHASE1_AUDIT.md (Phase 1 report)

## 8. CLI changes & usage
- scripts/run_pipeline_e2e.py: added `--classifier hog-svm` (choices none/dino-ft/hog-svm) and `--hog-checkpoint` (default models/classical/a_hog-svm_p1_seed0.joblib). Missing/incompatible checkpoint -> BLOCKED/ERROR JSON + exit 2, no fallback. Updated docstring + notes (Track A: always-predicts, calibrated class probs, not calibrated-reject).
- Usage: `--classifier hog-svm` (default P1 s0) or `--hog-checkpoint <path>` for P3/other seed.

## 9. Focused test results
- tests/test_classical_hog_adapter.py: 23 passed.
- Existing test_classical.py: 28 passed (unchanged).
- test_fine_tuned_adapter.py: 13 passed (unchanged).
- test_pipeline_e2e.py: 13 passed (unchanged).

## 10. Full suite
- 523 passed, 0 failed, 0 skipped (was 500; +23 new). git diff --check clean.

## 11. Validation-only smoke (Phase 5)
- CLI on real val detections (no inference/test/download): hog-svm P1 s0 -> 12,681/12,682 classified, labels ⊆ 817, scores in [0,1], separate from detection confidence, 1 honest invalid_box. P3 s0 via --hog-checkpoint also classifies 12,681. dino-ft still BLOCKED exit 2 (unchanged). Missing checkpoint BLOCKED exit 2; baseline rejected ERROR exit 2; detection-only 0 labels/scores; hog-svm works with downloads hard-blocked (HF offline + hf_hub_download patched to raise) -> no download.
- Direct adapter smoke on 8 real val crops with P1 s0: real Gardiner predictions, all canonical, scores in [0,1].

## 12. Known limitations / blockers
- None blocking. Adapter rejects baselines and non-HogSvm checkpoints; always-predicts (no reject/unknown); scores are calibrated class probabilities, not an "is this a sign" rejection threshold. P1/P3/seed selection is explicit (default P1 s0 documented).

## 13. Exact changed-file list
MODIFIED (tracked):
- scripts/run_pipeline_e2e.py
- src/hieroglyph/classification/classical/__init__.py
NEW (untracked):
- src/hieroglyph/classification/classical/classical_hog_adapter.py
- tests/test_classical_hog_adapter.py
- results/track_a/PHASE1_AUDIT.md
(No other files touched; Track A checkpoints, frozen config, data/splits, evaluation code, test data unmodified.)

## 14. git diff --check
Clean.

## 15. Final git status --short
 M scripts/run_pipeline_e2e.py
 M src/hieroglyph/classification/classical/__init__.py
?? models/track-d-demo-model/   (pre-existing, gitignored)
?? models/yolo/                 (pre-existing, gitignored)
?? results/track_a/
?? src/hieroglyph/classification/classical/classical_hog_adapter.py
?? tests/test_classical_hog_adapter.py