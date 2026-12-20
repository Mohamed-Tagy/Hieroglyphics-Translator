"""HOG + Linear SVM One-vs-Rest classifier with validation temperature scaling for Track A."""

from __future__ import annotations

import gc
import math
import os
import warnings
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from hieroglyph.classification.classical.base import ClassicalClassifier, safe_label_sort_key
from hieroglyph.classification.classical.features import (
    HogFeatureConfig,
    extract_features_batch,
)
from hieroglyph.data.labels import UNKNOWN

_WEIGHT_ALPHA = {
    "none": 0.0,
    "balanced_sqrt": 0.5,
    "balanced": 1.0,
}


def compute_ovr_sample_weights(
    y_idx: np.ndarray,
    n_classes: int,
    mode: str = "balanced_sqrt",
) -> np.ndarray | None:
    """Compute sample weights ``w_c = N_c^{-alpha}`` normalized to sample mean ``1.0``."""
    if mode not in _WEIGHT_ALPHA:
        raise ValueError(
            f"Unknown class_weight mode '{mode}'; expected one of {sorted(_WEIGHT_ALPHA)}"
        )
    alpha = _WEIGHT_ALPHA[mode]
    if alpha == 0.0:
        return None

    counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    class_weights = np.power(counts, -alpha)
    sample_weights = class_weights[y_idx]
    mean_w = float(sample_weights.mean())
    if mean_w > 0.0:
        sample_weights = sample_weights / mean_w
    return sample_weights.astype(np.float64, copy=False)


def _fit_single_binary_svc(
    k: int,
    X_scaled_f64: np.ndarray,
    y_idx: np.ndarray,
    sample_weight: np.ndarray | None,
    C: float,
    tol: float,
    max_iter: int,
    seed: int,
) -> tuple[np.ndarray, float, bool]:
    """Fit binary One-vs-Rest ``LinearSVC`` for class index ``k``."""
    y_bin = np.where(y_idx == k, 1, -1)
    clf = LinearSVC(
        penalty="l2",
        loss="squared_hinge",
        C=float(C),
        dual="auto" if X_scaled_f64.shape[0] <= X_scaled_f64.shape[1] else True,
        tol=float(tol),
        max_iter=int(max_iter),
        random_state=int(seed) * 10000 + int(k),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(X_scaled_f64, y_bin, sample_weight=sample_weight)
    w_k = clf.coef_[0].astype(np.float32, copy=True)
    b_k = float(clf.intercept_[0])
    unconverged = bool(np.max(clf.n_iter_) >= int(max_iter))
    return w_k, b_k, unconverged


def _resolve_safe_ovr_threads(requested_jobs: int, n_samples: int, n_features: int) -> int:
    """Bound concurrent LIBLINEAR C++ ``feature_node`` allocations to stay under ~4.5 GB RAM."""
    cpu_total = os.cpu_count() or 4
    eff = cpu_total if requested_jobs < 0 else max(1, requested_jobs)
    if eff == 1:
        return 1
    # Each LIBLINEAR dense->feature_node allocation uses ~16 bytes per matrix entry.
    bytes_per_thread = int(n_samples) * int(n_features) * 16
    if bytes_per_thread <= 0:
        return eff
    max_budget_bytes = int(4.2 * (1024**3))
    max_safe = max(2, max_budget_bytes // bytes_per_thread)
    return min(eff, max_safe)


def fit_temperature_on_val(
    Z_val: np.ndarray,
    y_val_idx: np.ndarray,
    bounds: tuple[float, float] = (0.02, 20.0),
) -> float:
    """Fit scalar temperature ``T`` minimizing validation cross-entropy on seen classes."""
    if Z_val.shape[0] == 0 or Z_val.shape[1] <= 1:
        return 1.0

    Z64 = Z_val.astype(np.float64, copy=False)
    row_arange = np.arange(Z64.shape[0])

    def _nll(temp: float) -> float:
        scaled = Z64 / float(temp)
        lse = logsumexp(scaled, axis=1)
        true_logits = scaled[row_arange, y_val_idx]
        return float(np.mean(lse - true_logits))

    res = minimize_scalar(_nll, bounds=bounds, method="bounded")
    t_opt = float(res.x) if res.success and np.isfinite(res.x) else 1.0
    return float(np.clip(t_opt, bounds[0], bounds[1]))


class HogSvmClassifier(ClassicalClassifier):
    """Aspect-preserving HOG (+ optional spatial projections) with multi-thread OvR LinearSVC.

    Preprocessing (``StandardScaler`` normalized by ``1 / sqrt(D)`` so expected
    squared feature norm is ``1.0`` across all descriptor dimensionalities) and
    SVM weights are fitted strictly on ``train`` rows (``label != 'UNKNOWN'``).
    When validation features and labels are supplied, a scalar temperature ``T``
    is tuned on seen-class ``val`` margins to produce calibrated top-1
    probabilities in ``[0, 1]`` without altering class boundaries or rankings.
    """

    def __init__(
        self,
        feature_config: HogFeatureConfig | dict[str, Any] | None = None,
        *,
        C: float = 3.0,
        class_weight: str = "balanced_sqrt",
        tol: float = 1e-3,
        max_iter: int = 2000,
        calibrate_temperature: bool = True,
        seed: int = 0,
        n_jobs: int = -1,
    ) -> None:
        if isinstance(feature_config, HogFeatureConfig):
            self.feature_config = feature_config
        else:
            self.feature_config = HogFeatureConfig.from_dict(feature_config)

        if C <= 0.0:
            raise ValueError(f"C must be > 0, got {C}")
        if class_weight not in _WEIGHT_ALPHA:
            raise ValueError(
                f"class_weight must be one of {sorted(_WEIGHT_ALPHA)}, got '{class_weight}'"
            )

        self.C: float = float(C)
        self.class_weight: str = str(class_weight)
        self.tol: float = float(tol)
        self.max_iter: int = int(max_iter)
        self.calibrate_temperature: bool = bool(calibrate_temperature)
        self.seed: int = int(seed)
        self.n_jobs: int = int(n_jobs)

        self.classes_: list[str] = []
        self.class_to_idx_: dict[str, int] = {}
        self.scaler_mean_: np.ndarray | None = None
        self.scaler_scale_: np.ndarray | None = None
        self.W_: np.ndarray | None = None
        self.b_: np.ndarray | None = None
        self.temperature_: float = 1.0
        self.n_unconverged_: int = 0

    def fit_features(
        self,
        X_train: np.ndarray,
        y_train: Sequence[str],
        *,
        X_val: np.ndarray | None = None,
        y_val: Sequence[str] | None = None,
        valid_labels: Iterable[str] | None = None,
    ) -> HogSvmClassifier:
        """Fit ``StandardScaler`` + OvR ``LinearSVC`` strictly on ``X_train``, optional ``T`` on ``X_val``."""
        y_list = [str(lbl) for lbl in y_train]
        if any(lbl == UNKNOWN for lbl in y_list):
            raise ValueError("UNKNOWN labels must be excluded from y_train before fitting")
        if len(y_list) == 0:
            raise ValueError("Cannot fit HogSvmClassifier on empty training set")
        if X_train.shape[0] != len(y_list):
            raise ValueError(
                f"X_train has {X_train.shape[0]} rows but y_train has {len(y_list)} labels"
            )

        if valid_labels is not None:
            known = set(valid_labels)
            bad = set(y_list) - known
            if bad:
                raise ValueError(f"y_train contains labels outside labels.json: {sorted(bad)[:5]}")

        self.classes_ = sorted(set(y_list), key=safe_label_sort_key)
        self.class_to_idx_ = {c: idx for idx, c in enumerate(self.classes_)}
        n_classes = len(self.classes_)
        n_samples = int(X_train.shape[0])
        n_features = int(X_train.shape[1])
        sqrt_d = math.sqrt(max(n_features, 1))

        y_idx = np.asarray([self.class_to_idx_[lbl] for lbl in y_list], dtype=np.int32)

        # Permute row order deterministically by seed before scaling and LIBLINEAR CD
        perm = np.random.default_rng(self.seed).permutation(n_samples)
        X_train_perm = X_train[perm]
        y_idx = y_idx[perm]

        # Fit StandardScaler strictly on X_train and normalize in-place to avoid duplicate 480 MB copies
        scaler = StandardScaler(copy=True, with_mean=True, with_std=True)
        X_train_scaled_f64 = np.ascontiguousarray(
            scaler.fit_transform(X_train_perm), dtype=np.float64
        )
        del X_train_perm
        X_train_scaled_f64 *= 1.0 / sqrt_d
        self.scaler_mean_ = scaler.mean_.astype(np.float32, copy=True)
        self.scaler_scale_ = (scaler.scale_ * sqrt_d).astype(np.float32, copy=True)

        if n_classes == 1:
            self.W_ = np.zeros((1, n_features), dtype=np.float32)
            self.b_ = np.ones((1,), dtype=np.float32)
            self.temperature_ = 1.0
            self.n_unconverged_ = 0
            return self

        sample_weight = compute_ovr_sample_weights(y_idx, n_classes, mode=self.class_weight)
        eff_threads = _resolve_safe_ovr_threads(self.n_jobs, n_samples, n_features)

        if n_classes <= 4 or eff_threads == 1:
            fitted = [
                _fit_single_binary_svc(
                    k,
                    X_train_scaled_f64,
                    y_idx,
                    sample_weight,
                    self.C,
                    self.tol,
                    self.max_iter,
                    self.seed,
                )
                for k in range(n_classes)
            ]
        else:
            fitted = joblib.Parallel(n_jobs=eff_threads, prefer="threads")(
                joblib.delayed(_fit_single_binary_svc)(
                    k,
                    X_train_scaled_f64,
                    y_idx,
                    sample_weight,
                    self.C,
                    self.tol,
                    self.max_iter,
                    self.seed,
                )
                for k in range(n_classes)
            )

        del X_train_scaled_f64
        self.W_ = np.vstack([w_k for w_k, _, _ in fitted]).astype(np.float32, copy=False)
        self.b_ = np.asarray([b_k for _, b_k, _ in fitted], dtype=np.float32)
        self.n_unconverged_ = int(sum(1 for _, _, unc in fitted if unc))
        del fitted
        gc.collect()

        self.temperature_ = 1.0
        if self.calibrate_temperature and X_val is not None and y_val is not None:
            val_labels = [str(lbl) for lbl in y_val]
            if X_val.shape[0] != len(val_labels):
                raise ValueError("X_val and y_val must have identical row count")
            seen_mask = [lbl in self.class_to_idx_ for lbl in val_labels]
            if any(seen_mask):
                mask_arr = np.asarray(seen_mask, dtype=bool)
                X_val_seen = X_val[mask_arr]
                y_val_idx = np.asarray(
                    [self.class_to_idx_[lbl] for lbl, keep in zip(val_labels, seen_mask) if keep],
                    dtype=np.int32,
                )
                Z_val = self.decision_function_features(X_val_seen)
                self.temperature_ = fit_temperature_on_val(Z_val, y_val_idx)

        return self

    def fit(
        self,
        train_images: Sequence[Image.Image],
        y_train: Sequence[str],
        *,
        val_images: Sequence[Image.Image] | None = None,
        y_val: Sequence[str] | None = None,
        valid_labels: Iterable[str] | None = None,
    ) -> HogSvmClassifier:
        """Extract HOG features from PIL images and fit ``HogSvmClassifier``."""
        X_train = extract_features_batch(train_images, self.feature_config, n_jobs=self.n_jobs)
        X_val = (
            extract_features_batch(val_images, self.feature_config, n_jobs=self.n_jobs)
            if val_images is not None
            else None
        )
        return self.fit_features(
            X_train,
            y_train,
            X_val=X_val,
            y_val=y_val,
            valid_labels=valid_labels,
        )

    def _require_fitted(self) -> None:
        if (
            not self.classes_
            or self.scaler_mean_ is None
            or self.scaler_scale_ is None
            or self.W_ is None
            or self.b_ is None
        ):
            raise RuntimeError("HogSvmClassifier must be fitted or loaded before prediction")

    def decision_function_features(self, X: np.ndarray) -> np.ndarray:
        """Compute ``(N, K)`` float32 SVM margin matrix ``Z = X_scaled @ W.T + b``."""
        self._require_fitted()
        assert self.scaler_mean_ is not None
        assert self.scaler_scale_ is not None
        assert self.W_ is not None
        assert self.b_ is not None

        X_f32 = X.astype(np.float32, copy=False)
        X_scaled = (X_f32 - self.scaler_mean_) / self.scaler_scale_
        return (X_scaled @ self.W_.T) + self.b_

    def predict_top5_features(
        self,
        X: np.ndarray,
    ) -> list[tuple[str, float, list[str]]]:
        """Predict ``(pred_label, calibrated_prob, top5_labels)`` from pre-extracted features."""
        if X.shape[0] == 0:
            return []
        self._require_fitted()
        n_classes = len(self.classes_)
        if n_classes == 1:
            only = self.classes_[0]
            return [(only, 1.0, [only]) for _ in range(X.shape[0])]

        Z = self.decision_function_features(X)
        k_top = min(5, n_classes)

        if n_classes > 10:
            part = np.sort(np.argpartition(-Z, kth=k_top - 1, axis=1)[:, :k_top], axis=1)
            row_idx = np.arange(Z.shape[0])[:, None]
            sub_scores = Z[row_idx, part]
            sub_order = np.argsort(-sub_scores, axis=1, kind="mergesort")
            top_indices = part[row_idx, sub_order]
            # Guarantee Gardiner-order tie-breaking even if >= k_top+1 classes share the k_top margin
            kth_vals = sub_scores[np.arange(Z.shape[0]), sub_order[:, -1]][:, None]
            boundary_ties = np.sum(Z >= kth_vals, axis=1) > k_top
            if np.any(boundary_ties):
                top_indices[boundary_ties] = np.argsort(
                    -Z[boundary_ties], axis=1, kind="mergesort"
                )[:, :k_top]
        else:
            top_indices = np.argsort(-Z, axis=1, kind="mergesort")[:, :k_top]

        temp = max(float(self.temperature_), 1e-4)
        logits = Z.astype(np.float64) / temp
        max_logits = logits.max(axis=1, keepdims=True)
        denom = np.exp(logits - max_logits).sum(axis=1)
        top1_probs = np.clip(1.0 / np.maximum(denom, 1.0), 0.0, 1.0)

        classes = self.classes_
        results: list[tuple[str, float, list[str]]] = []
        for idx_row, prob in zip(top_indices.tolist(), top1_probs.tolist()):
            codes = [classes[i] for i in idx_row]
            score = round(float(prob), 6)
            results.append((codes[0], score, codes))
        return results

    def predict_top5(
        self,
        images: Sequence[Image.Image],
    ) -> list[tuple[str, float, list[str]]]:
        """Extract features and return ``(pred_label, score, top5_labels)`` per PIL image."""
        if len(images) == 0:
            return []
        self._require_fitted()
        X = extract_features_batch(images, self.feature_config, n_jobs=self.n_jobs)
        return self.predict_top5_features(X)
