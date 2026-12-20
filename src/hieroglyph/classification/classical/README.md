# Track A — Classical Baselines, HOG + Linear SVM & Contour Sign Finder

Track A establishes the **CPU-only classical computer vision baselines** for both single-sign classification (Protocols P1, P2, and P3) and full-page sign detection, following [`GUIDELINES.md`](../../../../GUIDELINES.md) and [`docs/PROJECT_IDEA.md`](../../../../docs/PROJECT_IDEA.md).

---

## 1. Plain-Language Method & Poster Defense Guide

Every model in Track A fits strictly on the `train` split (excluding `UNKNOWN` labels), selects every hyperparameter strictly on the `val` split, and touches the held-out `test` split once.

### 1.1 `most-frequent` (Empirical Prior Floor)
- **How it works:** Counts every non-`UNKNOWN` Gardiner label in the `train` split of the protocol (`split == "train"` for P1, `split_p3 == "train"` for P3), breaks ties deterministically in Gardiner catalogue order (`A1, A2, ..., Z11, Aa1`), and predicts the single most common training sign for every test crop (`top5` holds the 5 most frequent training signs; `score` is the top-1 empirical training prior $N_{\text{max}} / N_{\text{train}}$).
- **Why we need it:** Because hieroglyphic text is heavily Zipf-distributed (common phonetic signs such as `N35`, `M17`, and `G17` appear thousands of times while 157 training classes appear only once in P1), a broken classifier could reach ~8–10% top-1 accuracy simply by guessing the majority sign while achieving near-zero Macro-F1 (`0.0003`).

### 1.2 `random` (Uniform Random Floor)
- **How it works:** Collects the sorted set of $K$ seen training classes (`751` in P1, `516` in P3) and, for each crop, draws 5 distinct codes without replacement using `np.random.default_rng(seed)` (`score` $= 1 / K$). Evaluated across 3 independent seeds (`0, 1, 2`).
- **Why we need it:** Quantifies the true chance floor (`~0.15%` on P1, `~0.27%` on P3) across hundreds of Gardiner classes.

### 1.3 `hog-svm` (Aspect-Preserving HOG + Spatial Projections + Tempered OvR Linear SVM)
- **Step 1 — Aspect-preserving border-median letterbox (`64x64`):** Hieroglyphs span extreme aspect ratios—from flat horizontal signs like `N35` (water ripple, ~5:1 wide) to tall thin signs like `M17` (reed leaf, ~1:4 tall). Naive square stretching distorts diagonal stroke angles and turns distinct signs into similar shapes (`+3.53` Macro-F1 points lost at `ppc=16`). Instead, we scale the longest side to `64 px` (using anti-aliased `BOX` area resampling when downsampling $< 0.5\times$, else `BILINEAR`) and center the crop on a `64x64` canvas padded with the **median intensity of the crop's 1-pixel outer border**, preventing artificial high-contrast step edges around the letterbox boundary.
- **Step 2 — 12-orientation `8x8` HOG + 83-D polarity-invariant projections (`2,435-D`):**
  - **HOG (`2,352-D`):** `skimage.feature.hog` with `12` orientation bins ($15^\circ$ resolution over $[0^\circ, 180^\circ)$), `8x8` pixel cells, `2x2` cell blocks (`7x7 = 49` overlapping blocks), `L2-Hys` block normalization, and power-law gamma compression (`transform_sqrt=True`).
  - **Spatial projections & intrinsic geometry (`83-D`):** Foreground deviation from the border median $f(x, y) = |I(x, y) - I_{\text{border}}| / (\max + 10^{-6})$ is pooled into a `32-D` horizontal row profile, a `32-D` vertical column profile, a `16-D` `4x4` coarse spatial density grid, and `3-D` intrinsic pre-resize aspect features $[\ln((W+1)/(H+1)), W/\max(W,H), H/\max(W,H)]$. Because $f(x, y)$ uses absolute deviation from the border background, it works identically whether a sign is dark ink on white paper or bright relief on dark stone.
- **Step 3 — Train-only $1/\sqrt{D}$ standardization & tempered long-tail weighting (`balanced_sqrt`):**
  - `StandardScaler` is fit **strictly on `X_train`** and divided by $\sqrt{D}$ so expected squared Euclidean vector norm $\mathbb{E}[\|x\|_2^2] = 1.0$ regardless of descriptor dimensionality $D$, making the SVM regularization constant $C$ well-conditioned and directly comparable across feature sizes.
  - Each training class $c$ with $N_c$ examples receives sample weight $w_c \propto N_c^{-\alpha}$ normalized to sample mean `1.0`. On P1 (`751` classes, strong multi-source long tail), square-root tempering `balanced_sqrt` ($\alpha = 0.5$) boosts validation Balanced Accuracy by `+5.46` points and Macro-F1 by `+2.07` points over unweighted `none` ($\alpha = 0$), while avoiding full `balanced` ($\alpha = 1.0$) over-predicting 1-shot classes and losing `-4.55` Macro-F1 points. On MMM-only P3, `none` ($\alpha = 0$, `C = 3.0`) strictly maximizes validation Macro-F1 (`0.861912`).
- **Step 4 — One-vs-Rest `LinearSVC` + validation temperature-scaled softmax:**
  - Fits $K$ parallel L2-regularized squared-hinge binary `LinearSVC` hyperplanes ($w_k^\top x + b_k$), permuting training rows by `seed` before coordinate descent (`0` unconverged binary subproblems across all seeds). Because each binary problem is strictly convex and solved to `tol = 1e-3`, seeds `0, 1, 2` converge to the same global optimum.
  - Why not `CalibratedClassifierCV` internal cross-validation? In P1 `train`, **157 classes have only 1 training example**, so $k$-fold Platt scaling is mathematically undefined on 1-shot classes. Instead, we fit a single post-hoc scalar temperature $T \in [0.02, 20.0]$ minimizing cross-entropy (NLL) on seen-class `val` margins (`T = 0.1313` on P1, `T = 0.1705` on P3). Monotonic scaling by $T > 0$ preserves 100% of SVM class predictions and top-5 rankings while yielding calibrated probabilities in `[0, 1]`.

### 1.4 Classical Contour Sign Detector (`det_contour_baseline`)
- **How it works:** Full-resolution grayscale loading via EXIF-aware PIL -> local contrast enhancement (`CLAHE`, clip `2.0`, `8x8` tiles) -> `3x3` Gaussian denoise -> **resolution-scaled Gaussian adaptive thresholding** (odd window size $\text{clamp}(\text{round}(\sqrt{WH} \cdot 0.020), 15, 101)$, offset $C = 8.0$, with automatic light-on-dark fallback when $>65\%$ of pixels trigger) -> **directional morphological opening subtraction** to erase long vertical/horizontal register dividers (`12%` of page height/width) -> **pre-close oversized connected-component stripping** (`>22%` of page width/height) so outer book frames cannot bridge onto nearby signs -> **`3x3` morphological close** to fuse multi-stroke glyphs -> `cv2.findContours(RETR_EXTERNAL)` -> geometric filtering + **$O(1)$ integral-image plausibility score** combining log-area prior, stroke-fill prior, and 95th-percentile-normalized Sobel edge contrast -> greedy IoU NMS (`0.35`) and inner-fragment containment suppression (`0.85`), keeping up to `max_det = 1000` boxes per page.
- **Why `3x3` close is the sweet spot:** Without closing (`k = 0`), multi-part signs split into fragments (`mAP@0.5(d1000) = 0.2803`); with large closing (`k = 5`), adjacent signs inside dense quadrats merge together (`0.2307`); `k = 3` peaks cleanly at `0.3157` `mAP@0.5(d1000)` and `0.1551` `mAP@0.5:0.95(d1000)` on `pages_val.json`.

### 1.5 Shared Track E Pipeline Interface
All three classifiers inherit from `ClassicalClassifier` and support both class-level and instance-level loading:
```python
from hieroglyph.classification.classical import HogSvmClassifier, load_classical_classifier

# Classmethod style, instance style, or generic loader all work identically:
clf = HogSvmClassifier.load("models/classical/a_hog-svm_p1_seed0.joblib")
preds = clf.predict(pil_images)  # -> list[tuple[str, float]], e.g. [("G17", 0.8421), ...]
```

---

## 2. Exact CLI Reproduction Commands

All commands run from the repository root:

```powershell
# 1. Download raw archives and build unified dataset (if data/processed/ is not yet populated)
python scripts/download_data.py
python scripts/build_dataset.py configs/data/data-v1.yaml

# 2. Validation-only ablation sweeps (never touches test split; writes to results/metrics/)
python scripts/run_classical.py --sweep configs/classical/hog_svm_sweep.yaml
python scripts/predict_contours.py --sweep configs/detection/contour_sweep.yaml
python scripts/predict_contours.py configs/detection/contour_baseline.yaml --split val

# 3. Locked one-shot test inference (requires explicit --allow-test; refuses to overwrite)
python scripts/run_classical.py configs/classical/most_frequent_p1.yaml --split test --allow-test
python scripts/run_classical.py configs/classical/most_frequent_p3.yaml --split test --allow-test
python scripts/run_classical.py configs/classical/random_p1.yaml --split test --allow-test
python scripts/run_classical.py configs/classical/random_p3.yaml --split test --allow-test
python scripts/run_classical.py configs/classical/hog_svm_p1.yaml --split test --allow-test
python scripts/run_classical.py configs/classical/hog_svm_p3.yaml --split test --allow-test

# 4. Official shared classifier scoring -> results/metrics/classification_{runs,summary}.csv
python scripts/score_predictions.py

# 5. Locked one-shot contour detector test inference
python scripts/predict_contours.py configs/detection/contour_baseline.yaml --split test --allow-test
```

---

## 3. Validation Ablation Summary (Selection Strictly on `val`)

### 3.1 HOG + SVM Stage 1 Representation Ablation (`results/metrics/a_hog_svm_val_ablation.csv`)
Evaluated at `C = 3.0`, `class_weight = balanced_sqrt`, `seed = 0`:

| Representation (`64x64`) | Dim | P1 `val` Top-1 | P1 `val` Macro-F1 | P1 `val` Bal Acc | P3 `val` Top-1 | P3 `val` Macro-F1 | P3 `val` Bal Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stretch_o9_ppc16_noproj` | 324 | 0.677905 | 0.598922 | 0.683828 | 0.847087 | 0.819133 | 0.858063 |
| `letterbox_o9_ppc16_noproj` | 324 | 0.723338 | 0.634169 | 0.693004 | 0.847087 | 0.819133 | 0.858063 |
| `letterbox_o9_ppc12_noproj` | 576 | 0.742229 | 0.653222 | 0.715122 | 0.867112 | 0.848678 | 0.883402 |
| `letterbox_o9_ppc12_proj` | 659 | 0.765184 | 0.668535 | 0.725024 | 0.874393 | 0.855484 | 0.890636 |
| `stretch_o9_ppc8_noproj` | 1,764 | 0.739359 | 0.661832 | 0.713377 | 0.867718 | 0.858749 | 0.885848 |
| `letterbox_o9_ppc8_noproj` | 1,764 | 0.768054 | 0.678547 | 0.722714 | 0.867718 | 0.858749 | 0.885848 |
| `letterbox_o9_ppc8_proj` | 1,847 | 0.778097 | 0.687871 | 0.730735 | 0.870752 | 0.859244 | 0.887003 |
| `letterbox_o12_ppc8_noproj` | 2,352 | 0.779053 | 0.693148 | 0.731933 | 0.870752 | 0.854311 | 0.884497 |
| **`letterbox_o12_ppc8_proj` (Winner)** | **2,435** | **0.787183** | **0.695884** | **0.738963** | **0.876820** | **0.860888** | **0.890066** |

### 3.2 HOG + SVM Stage 2 & 2b Regularization Bracket (`C` $\in [0.1, 8.0]$, `2,435-D`)

| Protocol | `C` | `class_weight` | Temp `T` | `val` Top-1 | `val` Macro-F1 | `val` Bal Acc | Decision |
|---|---:|---|---:|---:|---:|---:|---|
| P1 | 0.10 | `balanced_sqrt` | 0.0657 | 0.767336 | 0.671383 | 0.692826 | Under-fit |
| P1 | 0.25 | `balanced_sqrt` | 0.0910 | 0.780727 | 0.688819 | 0.722852 | Rising |
| P1 | 0.50 | `balanced_sqrt` | 0.1115 | 0.789813 | 0.697576 | 0.736466 | Near peak |
| P1 | 1.00 | `none` | 0.1297 | 0.786705 | 0.677892 | 0.684987 | Lower tail recall |
| **P1** | **1.00** | **`balanced_sqrt`** | **0.1313** | **0.791487** | **0.698565** | **0.739595** | **Locked (`hog_svm_p1.yaml`)** |
| P1 | 1.00 | `balanced` | 0.1072 | 0.734338 | 0.653136 | 0.745161 | Rare false positives |
| P1 | 3.00 | `balanced_sqrt` | 0.1598 | 0.787183 | 0.695884 | 0.738963 | Past peak |
| P1 | 8.00 | `balanced_sqrt` | 0.1823 | 0.777857 | 0.688588 | 0.726998 | Over-fit |
| P3 | 0.10 | `none` | 0.0673 | 0.771238 | 0.656682 | 0.657932 | Under-fit |
| P3 | 0.10 | `balanced_sqrt` | 0.0601 | 0.836165 | 0.818226 | 0.842443 | Under-fit |
| P3 | 0.25 | `none` | 0.0885 | 0.836165 | 0.793313 | 0.797883 | Rising |
| P3 | 0.25 | `balanced_sqrt` | 0.0898 | 0.861650 | 0.847714 | 0.877653 | Rising |
| P3 | 0.50 | `none` | 0.1106 | 0.859830 | 0.829511 | 0.840326 | Rising |
| P3 | 0.50 | `balanced_sqrt` | 0.1155 | 0.868932 | 0.848340 | 0.882506 | Rising |
| P3 | 1.00 | `none` | 0.1352 | 0.874393 | 0.854849 | 0.868993 | Near peak |
| P3 | 1.00 | `balanced_sqrt` | 0.1401 | 0.875607 | 0.858563 | 0.890504 | Peak Bal Acc |
| **P3** | **3.00** | **`none`** | **0.1705** | **0.878641** | **0.861912** | **0.880349** | **Locked (`hog_svm_p3.yaml`, max F1)** |
| P3 | 3.00 | `balanced_sqrt` | 0.1719 | 0.876820 | 0.860888 | 0.890066 | Runner-up (-0.0010 F1) |
| P3 | 3.00 | `balanced` | 0.1577 | 0.864684 | 0.846175 | 0.888842 | Lower precision |
| P3 | 8.00 | `none` | 0.1927 | 0.873180 | 0.860866 | 0.882933 | Past peak |
| P3 | 8.00 | `balanced_sqrt` | 0.1916 | 0.872573 | 0.859008 | 0.886552 | Past peak |

---

## 4. Official Final Test Split Results (`results/metrics/classification_summary.csv`)

Every number below is copied verbatim from `results/metrics/classification_summary.csv` produced by `python scripts/score_predictions.py` across the 14 Track A prediction CSVs in `results/predictions/`.

### 4.1 Protocol P1 — Standard Overall & Per-Source Test Scores

| Subset | `n_signs` | `n_classes` | Model | Seeds | Top-1 (mean ± std) | Macro-F1 (mean ± std) | Balanced Acc (mean ± std) |
|---|---:|---:|---|---:|---:|---:|---:|
| **`main`** | **7,224** | **512** | **`hog-svm`** | **3** | **0.746816 ± 0.000000** | **0.602726 ± 0.000000** | **0.634949 ± 0.000000** |
| `main` | 7,224 | 512 | `most-frequent` | 1 | 0.085271 | 0.000307 | 0.001953 |
| `main` | 7,224 | 512 | `random` | 3 | 0.001477 ± 0.000423 | 0.001076 ± 0.000208 | 0.001142 ± 0.000218 |
| `source_unas` | 782 | 101 | `hog-svm` | 3 | 0.895141 ± 0.000000 | 0.644473 ± 0.000000 | 0.653304 ± 0.000000 |
| `source_unas` | 782 | 101 | `most-frequent` | 1 | 0.066496 | 0.001235 | 0.009901 |
| `source_unas` | 782 | 101 | `random` | 3 | 0.003836 ± 0.002558 | 0.005789 ± 0.007193 | 0.003737 ± 0.004881 |
| `source_mmm` | 2,526 | 468 | `hog-svm` | 3 | 0.815123 ± 0.000000 | 0.780275 ± 0.000000 | 0.819019 ± 0.000000 |
| `source_mmm` | 2,526 | 468 | `most-frequent` | 1 | 0.067696 | 0.000271 | 0.002137 |
| `source_mmm` | 2,526 | 468 | `random` | 3 | 0.001452 ± 0.000229 | 0.001567 ± 0.001242 | 0.001650 ± 0.001225 |
| `source_meh` | 3,916 | 295 | `hog-svm` | 3 | 0.673136 ± 0.000000 | 0.314820 ± 0.000000 | 0.337550 ± 0.000000 |
| `source_meh` | 3,916 | 295 | `most-frequent` | 1 | 0.100358 | 0.000618 | 0.003390 |
| `source_meh` | 3,916 | 295 | `random` | 3 | 0.001021 ± 0.000676 | 0.000986 ± 0.000801 | 0.000821 ± 0.000690 |

### 4.2 Protocol P2 — Rare-Sign Breakdown (Grouped by P1 Training Examples per Class)

| Training Bin | `n_signs` | `n_classes` | Model | Top-1 (mean ± std) | Macro-F1 (mean ± std) | Balanced Acc (mean ± std) |
|---|---:|---:|---|---:|---:|---:|
| `train_0` (unseen) | 57 | 44 | `hog-svm` | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| `train_0` (unseen) | 57 | 44 | `most-frequent` | 0.000000 | 0.000000 | 0.000000 |
| `train_0` (unseen) | 57 | 44 | `random` | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| `train_1` (1-shot) | 32 | 24 | `hog-svm` | 0.031250 ± 0.000000 | 0.041667 ± 0.000000 | 0.041667 ± 0.000000 |
| `train_1` (1-shot) | 32 | 24 | `most-frequent` | 0.000000 | 0.000000 | 0.000000 |
| `train_1` (1-shot) | 32 | 24 | `random` | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| `train_2-5` | 202 | 116 | `hog-svm` | 0.534653 ± 0.000000 | 0.669171 ± 0.000000 | 0.681930 ± 0.000000 |
| `train_2-5` | 202 | 116 | `most-frequent` | 0.000000 | 0.000000 | 0.000000 |
| `train_2-5` | 202 | 116 | `random` | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| `train_6-20` | 684 | 221 | `hog-svm` | 0.529240 ± 0.000000 | 0.618916 ± 0.000000 | 0.658348 ± 0.000000 |
| `train_6-20` | 684 | 221 | `most-frequent` | 0.000000 | 0.000000 | 0.000000 |
| `train_6-20` | 684 | 221 | `random` | 0.001949 ± 0.001688 | 0.000900 ± 0.000805 | 0.001322 ± 0.001223 |
| `train_>20` | 6,306 | 151 | `hog-svm` | 0.780844 ± 0.000000 | 0.617162 ± 0.000000 | 0.658908 ± 0.000000 |
| `train_>20` | 6,306 | 151 | `most-frequent` | 0.097685 | 0.001041 | 0.006623 |
| `train_>20` | 6,306 | 151 | `random` | 0.001480 ± 0.000484 | 0.002331 ± 0.000945 | 0.001940 ± 0.001094 |

### 4.3 Protocol P3 — Cross-Style Generalization (Drawn/Font MMM -> Photographed Carved Stone `BAH` & `STN`)

| Subset | `n_signs` | `n_classes` | Model | Seeds | Top-1 (mean ± std) | Macro-F1 (mean ± std) | Balanced Acc (mean ± std) |
|---|---:|---:|---|---:|---:|---:|---:|
| **`main`** | **1,214** | **192** | **`hog-svm`** | **3** | **0.289951 ± 0.000000** | **0.080535 ± 0.000000** | **0.091034 ± 0.000000** |
| `main` | 1,214 | 192 | `most-frequent` | 1 | 0.102142 | 0.000965 | 0.005208 |
| `main` | 1,214 | 192 | `random` | 3 | 0.002746 ± 0.002648 | 0.003373 ± 0.002276 | 0.004156 ± 0.003156 |
| `style_BAH` | 360 | 103 | `hog-svm` | 3 | 0.144444 ± 0.000000 | 0.050893 ± 0.000000 | 0.056422 ± 0.000000 |
| `style_BAH` | 360 | 103 | `most-frequent` | 1 | 0.080556 | 0.001448 | 0.009709 |
| `style_BAH` | 360 | 103 | `random` | 3 | 0.001852 ± 0.001604 | 0.004854 ± 0.004854 | 0.004315 ± 0.004943 |
| `style_STN` | 854 | 150 | `hog-svm` | 3 | 0.351288 ± 0.000000 | 0.114295 ± 0.000000 | 0.122971 ± 0.000000 |
| `style_STN` | 854 | 150 | `most-frequent` | 1 | 0.111241 | 0.001335 | 0.006667 |
| `style_STN` | 854 | 150 | `random` | 3 | 0.003123 ± 0.003380 | 0.002062 ± 0.002012 | 0.002914 ± 0.004047 |

### 4.4 Classical Contour Sign Detector (`results/metrics/a_contour_detection_summary.csv`)

Locked configuration: `configs/detection/contour_baseline.yaml` (`adaptive_bf020_c8_k3`).

| Split | Pages | GT Boxes | Predictions | Preds/Page | `mAP@0.5` (`d=100`) | `mAP@0.5:0.95` (`d=100`) | `AR` (`d=100`) | `mAP@0.5` (`d=1000`) | `mAP@0.5:0.95` (`d=1000`) | `AR` (`d=1000`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` | 10 | 2,457 | 4,855 | 485.5 | 0.151665 | 0.074933 | 0.123565 | 0.315722 | 0.155137 | 0.311640 |
| **`test`** | **15** | **4,820** | **8,425** | **561.7** | **0.089465** | **0.034781** | **0.073050** | **0.214914** | **0.079600** | **0.215290** |
