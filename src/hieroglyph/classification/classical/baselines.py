"""Trivial floor baselines for Track A: Most-Frequent prior and Uniform Random guessing."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from PIL import Image

from hieroglyph.classification.classical.base import (
    ClassicalClassifier,
    filter_training_rows,
    safe_label_sort_key,
)
from hieroglyph.data.labels import UNKNOWN


class MostFrequentClassifier(ClassicalClassifier):
    """Predict the training majority Gardiner class and top-5 empirical priors.

    Fitted strictly on ``train`` rows with ``label != "UNKNOWN"``. Ties in class
    frequency are broken deterministically by Gardiner catalogue order.
    """

    def __init__(self) -> None:
        self.classes_: list[str] = []
        self.class_counts_: dict[str, int] = {}
        self.total_train_: int = 0
        self.top1_label_: str = ""
        self.top1_score_: float = 0.0
        self.top5_labels_: list[str] = []
        self.protocol_: str | None = None

    def fit(
        self,
        train_labels: Sequence[str],
        valid_labels: Iterable[str] | None = None,
    ) -> MostFrequentClassifier:
        """Fit empirical class frequency table from non-UNKNOWN training labels."""
        cleaned = [str(lbl) for lbl in train_labels if str(lbl) != UNKNOWN]
        if not cleaned:
            raise ValueError("Cannot fit MostFrequentClassifier on zero valid training labels")

        if valid_labels is not None:
            known = set(valid_labels)
            bad = set(cleaned) - known
            if bad:
                raise ValueError(f"Training labels not in labels.json: {sorted(bad)[:5]}")

        counts = Counter(cleaned)
        ordered = sorted(counts.keys(), key=lambda c: (-counts[c], safe_label_sort_key(c)))

        self.classes_ = ordered
        self.class_counts_ = {c: int(counts[c]) for c in ordered}
        self.total_train_ = len(cleaned)
        self.top1_label_ = ordered[0]
        self.top1_score_ = round(float(counts[ordered[0]] / self.total_train_), 6)
        self.top5_labels_ = list(ordered[: min(5, len(ordered))])
        return self

    def fit_from_crops(
        self,
        crops: pd.DataFrame,
        protocol: str,
        valid_labels: Iterable[str] | None = None,
    ) -> MostFrequentClassifier:
        """Fit strictly on ``(crops[split_col] == 'train') & (crops['label'] != 'UNKNOWN')``."""
        train_df = filter_training_rows(crops, protocol)
        self.protocol_ = protocol
        return self.fit(list(train_df["label"]), valid_labels=valid_labels)

    def _require_fitted(self) -> None:
        if not self.classes_ or not self.top1_label_:
            raise RuntimeError("MostFrequentClassifier must be fitted or loaded before prediction")

    def predict_n(self, n: int) -> list[tuple[str, float, list[str]]]:
        """Return ``n`` identical majority-class ``(pred_label, score, top5)`` predictions."""
        if n <= 0:
            return []
        self._require_fitted()
        top5 = list(self.top5_labels_)
        return [(self.top1_label_, float(self.top1_score_), list(top5)) for _ in range(n)]

    def predict_top5(
        self,
        images: Sequence[Image.Image],
    ) -> list[tuple[str, float, list[str]]]:
        """Predict majority class and top-5 frequent classes for each image."""
        return self.predict_n(len(images))


class RandomClassifier(ClassicalClassifier):
    """Uniform random guessing baseline over seen training classes (or all ``labels.json``).

    Fitted strictly on ``train`` rows with ``label != "UNKNOWN"``. Classes are
    sorted in Gardiner order before drawing ``k = min(5, len(classes))`` distinct
    codes per sample without replacement from ``np.random.default_rng(seed)``.
    """

    def __init__(self, seed: int = 0, candidate_pool: str = "seen_train") -> None:
        if candidate_pool not in ("seen_train", "all_labels"):
            raise ValueError(
                f"Invalid candidate_pool '{candidate_pool}'; expected 'seen_train' or 'all_labels'"
            )
        self.seed: int = int(seed)
        self.candidate_pool: str = candidate_pool
        self.classes_: list[str] = []
        self.uniform_score_: float = 0.0
        self.protocol_: str | None = None

    def fit(
        self,
        train_labels: Sequence[str],
        all_labels: Iterable[str] | None = None,
    ) -> RandomClassifier:
        """Fit the candidate class pool strictly from training labels (or ``all_labels``)."""
        cleaned = [str(lbl) for lbl in train_labels if str(lbl) != UNKNOWN]
        if not cleaned and self.candidate_pool == "seen_train":
            raise ValueError("Cannot fit RandomClassifier on zero valid training labels")

        known_list = list(all_labels) if all_labels is not None else None
        if known_list is not None:
            known_set = set(known_list)
            bad = set(cleaned) - known_set
            if bad:
                raise ValueError(f"Training labels not in labels.json: {sorted(bad)[:5]}")

        if self.candidate_pool == "all_labels":
            if not known_list:
                raise ValueError("all_labels must be provided when candidate_pool='all_labels'")
            pool = sorted(set(known_list), key=safe_label_sort_key)
        else:
            pool = sorted(set(cleaned), key=safe_label_sort_key)

        if not pool:
            raise ValueError("RandomClassifier candidate pool is empty")

        self.classes_ = pool
        self.uniform_score_ = round(float(1.0 / len(pool)), 6)
        return self

    def fit_from_crops(
        self,
        crops: pd.DataFrame,
        protocol: str,
        all_labels: Iterable[str] | None = None,
    ) -> RandomClassifier:
        """Fit strictly on ``(crops[split_col] == 'train') & (crops['label'] != 'UNKNOWN')``."""
        train_df = filter_training_rows(crops, protocol)
        self.protocol_ = protocol
        return self.fit(list(train_df["label"]), all_labels=all_labels)

    def _require_fitted(self) -> None:
        if not self.classes_:
            raise RuntimeError("RandomClassifier must be fitted or loaded before prediction")

    def predict_n(
        self,
        n: int,
        *,
        seed: int | None = None,
    ) -> list[tuple[str, float, list[str]]]:
        """Draw ``n`` deterministic uniform-random top-5 predictions using ``seed``."""
        if n <= 0:
            return []
        self._require_fitted()
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        pool_arr = np.asarray(self.classes_, dtype=object)
        n_classes = len(self.classes_)
        k = min(5, n_classes)
        score = float(self.uniform_score_)

        results: list[tuple[str, float, list[str]]] = []
        for _ in range(n):
            chosen_idx = rng.choice(n_classes, size=k, replace=False)
            chosen = [str(x) for x in pool_arr[chosen_idx].tolist()]
            results.append((chosen[0], score, chosen))
        return results

    def predict_top5(
        self,
        images: Sequence[Image.Image],
    ) -> list[tuple[str, float, list[str]]]:
        """Predict uniform-random Gardiner codes for each PIL image."""
        return self.predict_n(len(images))
