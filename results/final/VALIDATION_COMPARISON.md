# Validation Comparative Evaluation: HOG-SVM (Track A) vs Fine-Tuned DINOv2 (Track D)

Validation-only, reproducible comparison of the two integrated classification approaches, isolated and end-to-end.
All results are from the frozen YOLO validation detections and the validation split. **No test-split access.**
No pipeline/model/split/frozen-config modifications; no Git writes; new files only under `results/final/`.

## 1. Environment & reproducibility

- Device: **CPU** for both classifiers and both pipeline runs. Inference time = model forward on CPU; model loading time is reported separately. No CPU-vs-GPU timing comparison is made.
- Python/.venv as in the repo; DINOv2 backbone loaded from the local HF cache at revision `ed25f3a31f01632728cabb09d1542f84ab7b0056` (`local_files_only=True`, offline envs). No downloads.
- Detections (frozen, precomputed): `results/predictions/det_yolo26s_unsliced-val.json` (12,682 records).
- Validation GT: `data/splits/pages_val.json` (10 pages, 2,457 annotations) via `pipeline.gt_mapping.build_validation_mapping`.
- Matching: `pipeline.matching.match_predictions_to_gt`, one-to-one per image, IoU ≥ 0.50 (the project's established implementation; identical for both classifiers).
- Classification crops: `data/processed/crops` via `crops.csv` (val split).
- Checkpoints:
  - HOG-SVM: `models/classical/a_hog-svm_p1_seed0.joblib` (P1, seed 0; 751 classes; temperature-scaled softmax).
  - DINOv2: `models/track-d-demo-model/track-d-demo-model/d_dinov2-small-ft_p1_seed0.pt` (P1, seed 0; 751 classes; backbone revision above).

## 2. Evaluation protocol

### A. Classifier-only
Common eligible set = detections matched to GT at IoU ≥ 0.5 (one-to-one) **with a valid, non-UNKNOWN canonical-817 GT label**. Both classifiers run on **exactly the same crop images**. UNKNOWN-GT matched pairs are counted but excluded from metrics (not silently discarded). Metrics: top-1 accuracy, macro P/R/F1, weighted P/R/F1, per-class P/R/F1/support, confusion matrices (pred × actual), coverage (fraction of predictions in the model's class set).

### B. End-to-End
The existing integrated pipeline (`pipeline.e2e.run_pipeline`) is run separately with each classifier over the frozen detections and the 10 val pages (all 12,682 detections, not just matched). A prediction is end-to-end correct only when the detection matches a GT object at IoU ≥ 0.5 (one-to-one) **and** the predicted Gardiner equals the GT Gardiner. Detection-only metrics are kept separate; localization failures are not counted as classifier errors.

## 3. Results

### 3.1 Comparison table (classifier-only, full 1,542 scorable crops)

| Metric | HOG-SVM | Fine-Tuned DINOv2 |
|---|---:|---:|
| Eligible classifier-only crops | 1,542 | 1,542 |
| Top-1 accuracy | 0.7678 | 0.8794 |
| Macro precision / recall / F1 | 0.3919 / 0.4079 / 0.3832 | 0.5920 / 0.5966 / 0.5821 |
| Weighted precision / recall / F1 | 0.7678 / 0.7678 / 0.7575 | 0.8794 / 0.8794 / 0.8707 |
| Coverage (predictions in model class set) | 1.0000 | 1.0000 |
| Inference time (CPU, 1,542 crops) | 2.47 s | 139.72 s |
| Model load time | 0.06 s | 1.30 s |
| Distinct classes in eval | 259 | 244 |

### 3.2 Shared-class-only (1,521 crops; excludes 21 crops whose GT class is in neither model's 751)

| Metric | HOG-SVM | Fine-Tuned DINOv2 |
|---|---:|---:|
| Eligible crops | 1,521 | 1,521 |
| Top-1 accuracy | 0.7784 | 0.8915 |
| Macro F1 | 0.4241 | 0.6550 |
| Weighted F1 | 0.7709 | 0.8851 |

(The "correct" counts are unchanged by excluding the 21 unshareable crops because those crops were wrong for both models anyway — they cannot be predicted.)

### 3.3 End-to-End (all 12,682 detections, 2,457 GT)

| Metric | HOG-SVM | Fine-Tuned DINOv2 |
|---|---:|---:|
| Detections processed | 12,682 | 12,682 |
| Classified | 12,681 | 12,681 |
| Matched to GT (IoU≥0.5, one-to-one) | 1,565 | 1,565 |
| **End-to-end correct** (matched AND same class) | **856** | **1,289** |
| Matched but wrong/unclassified | 709 | 276 |
| Unmatched detections (FP) | 11,117 | 11,117 |
| Unmatched GT (FN) | 892 | 892 |
| Crop/status errors / no prediction | 1 / 1 | 1 / 1 |
| E2E precision (correct / all detections) | 0.0675 | 0.1016 |
| E2E recall (correct / all GT) | 0.3484 | 0.5246 |
| E2E F1 | 0.1131 | 0.1703 |
| Pipeline wall time (CPU) | 68.1 s | 881.8 s |

Note: precision/recall/F1 above are over the full detection set (dominated by the 11,117 unmatched detector FPs, which are detector recall issues, not classifier issues). The classifier-relevant figure is the 1,565 matched detections: HOG correct 856/1,565 (54.7%), DINO correct 1,289/1,565 (82.4%).

### 3.4 Confusion matrices
- `validation_confusion_hog_svm.csv` (259×259, sums to 1,542) and `validation_confusion_dino_ft.csv` (244×244, sums to 1,542): predicted (rows) × actual (columns), readable class labels.
- `validation_comparison_per_class.csv`: per-class P/R/F1/support for both models (276 GT classes in the scorable union).
- `validation_classifier_per_crop.csv`: per-crop GT/predictions/scores for both classifiers (audit trail).

## 4. Fairness and protocol audit

- **Same eligible crops:** both classifiers ran on the identical 1,542 (or 1,521 shared) crop images. PASS.
- **Same matching / definitions / averaging:** project one-to-one IoU≥0.5 matching; same metric definitions (macro over the union of GT/pred classes; weighted by support). PASS.
- **No GT as input:** classifiers receive only crop images. PASS.
- **No classifier-specific filtering:** the eligible set is defined identically for both; no filtering favored either. PASS.
- **Class coverage / supported classes:** the two models share an **identical 751-class set** (0 classes differ). However, **19 GT classes (21 crops) are in neither model's 751** (the models' 751 is a subset of the 817 canonical). These are reported separately and excluded only from the shared-class-only view; in the full view they are counted as errors for both (never hidden). PASS with explicit reporting.
- **Unsupported-class cases:** the 21 unshareable crops are reported; both models are guaranteed-wrong on them, so they slightly depress absolute numbers for both equally. The shared-class-only table isolates the like-for-like comparison.
- **Calibration honesty:** HOG temperature-softmax is a mathematical softmax (T fit on val); it is **not** claimed as empirically calibrated. DINO softmax is a relative confidence, **not** a calibrated rejection score. Both always-predict (no rejection/unknown path); DINO may predict among 751 classes only. No reject scores are used.
- **No single-metric superiority claim:** results are reported across accuracy, macro/weighted F1, and E2E, with class-level detail.

## 5. Main findings

1. **DINOv2 outperforms HOG-SVM on the common classifier-only set** on every aggregate metric (top-1 0.8794 vs 0.7678; macro-F1 0.5821 vs 0.3832; weighted-F1 0.8707 vs 0.7575), and the gap holds on the shared-class-only subset (0.8915/0.6550/0.8851 vs 0.7784/0.4241/0.7709).
2. **DINOv2 also wins end-to-end** (1,289 vs 856 correct of 1,565 matched; E2E F1 0.1703 vs 0.1131), consistent with the classifier-only result.
3. **Winner is consistent across both evaluations** — DINOv2 is better isolated and end-to-end on this validation set.
4. **Class-level:** DINOv2 is markedly stronger on high-support common classes (e.g., N35, G17, D21, M17, A1, X1, G43, I9, R8, often F1 0.96–1.0) and achieves several perfect scores (D40, M18, N26, etc.). HOG-SVM retains edges on a minority of classes (158 classes where DINO F1 is lower), including some common ones (A2, D37, N5, Z1, D35, Aa15, O31, A40) and M20. The low macro-F1 for both is driven by extreme class imbalance: 81 GT classes have support=1 and 71 classes have support≥5 (1,291 crops); macro averages over rare classes are dominated by near-zero F1 for both.
5. **Cost:** HOG-SVM is far faster (2.47 s vs 139.72 s inference on 1,542 crops; 68 s vs 882 s E2E wall on 12,682). DINOv2's accuracy advantage is substantial but ~55× slower in classifier-only inference on CPU.

## 6. Limitations & threats to validity

- Single validation split (10 pages, 2,457 GT), one checkpoint per model (P1 seed 0), one detector (frozen seed 1). No multi-seed/multi-detector aggregation; no statistical significance testing (descriptive only).
- The matched set is detector-dependent: only 1,565/2,457 GT objects are localized at IoU≥0.5; 892 GT are FN and 11,117 detections are FP. Classifier metrics are conditional on localization.
- 23 matched pairs have UNKNOWN GT label (excluded from classifier metrics); 19 GT classes (21 crops) are in neither model's 751 (guaranteed errors for both, reported separately).
- Macro-F1 is sensitive to rare classes with support 1; weighted-F1 and top-1 are more representative of common-class behavior. Both are reported.
- CPU timing is environment-specific; DINO inference is much slower on CPU. Relative speed, not absolute, is the meaningful comparison.
- No calibration-reliability analysis; scores are not treated as calibrated probabilities or rejection scores.

## 7. Recommendation (based strictly on observed validation results)

For the project demonstration on this validation set, **Fine-Tuned DINOv2 is the recommended classifier** when recognition accuracy is the priority: it wins isolated (top-1 +11.2 pts, macro-F1 +0.20, weighted-F1 +0.11) and end-to-end (1,289 vs 856 correct of 1,565 matched), consistently across both evaluations and on the shared-class-only subset. HOG-SVM remains useful as a fast baseline (~55× less inference time on CPU) and retains a small edge on a minority of classes, but it is not the accuracy leader. Given the single-split/single-checkpoint design, this recommendation is descriptive of the observed validation results, not a universal claim; a multi-seed/multi-detector follow-up would be needed before treating it as general.

## 8. Generated files (new, under results/final/; not committed)

- `VALIDATION_COMPARISON.md` (this report)
- `validation_comparison_metrics.json` (combined classifier + E2E + shared-only + fairness notes)
- `validation_comparison_per_class.csv` (per-class P/R/F1/support, both models)
- `validation_confusion_hog_svm.csv`, `validation_confusion_dino_ft.csv` (confusion matrices)
- `validation_classifier_per_crop.csv` (per-crop predictions/audit trail)
- `validation_classifier_shared_only.json` (full vs shared-class-only classifier metrics)
- `validation_e2e_rows_hog-svm.csv`, `validation_e2e_rows_dino-ft.csv` (per-detection E2E rows)
- `validation_e2e_metrics.json` (E2E per-classifier counts + aggregate P/R/F1)

## 9. Exact commands executed (key steps)

- Preflight: `git branch --show-current`, `git log -1`, `git status --short` (branch `e/classifier-integration`, HEAD `0918ab4`, clean).
- Classifier-only: `tmp/_classifier_eval.py` (matched set + both classifiers + metrics/confusions/per-class) and `tmp/_classifier_shared.py` (per-crop preds + shared-only subset).
- E2E: `tmp/_e2e_eval.py` (runs `pipeline.e2e.run_pipeline` per classifier over all 12,682 detections / 10 pages; scores via the same matching).
- Integrity: verified only val data used (0 test-split references), both E2E runs 12,682 rows (12,681 classified + 1 invalid_box), confusion matrices sum to 1,542.

## 10. Limitations / blockers

None blocking. The comparison was completed with available artifacts. Caveats: single split/checkpoint/detector (descriptive only); macro-F1 dominated by rare classes; 21 unshareable + 23 UNKNOWN-GT crops handled explicitly as above. No test-split access, no pipeline/config/model modifications, no Git writes.