"""Shared base interface, seeding, persistence, and contract-checked CSV helpers for Track A."""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from hieroglyph.data.labels import UNKNOWN, label_sort_key
from hieroglyph.evaluation.predictions import COLUMNS, check_predictions, parse_run_name
from hieroglyph.evaluation.scoring import SPLIT_COLUMN, score_run
from hieroglyph.utils import paths


def set_classical_seed(seed: int) -> np.random.Generator:
    """Seed Python and NumPy global RNGs and return a fresh NumPy ``Generator``."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    return np.random.default_rng(seed_int)


def safe_label_sort_key(label: str) -> tuple[int, int, str]:
    """Order valid Gardiner codes by Gardiner order, with deterministic fallback for synthetic tests."""
    try:
        return label_sort_key(label)
    except Exception:
        return (999, 0, str(label))


def load_classical_classifier(checkpoint_path: str | Path) -> ClassicalClassifier:
    """Load any serialized ``ClassicalClassifier`` subclass from a joblib checkpoint."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Classifier checkpoint not found: {path}")
    loaded = joblib.load(path)
    if not isinstance(loaded, ClassicalClassifier):
        raise TypeError(
            f"Checkpoint at {path} holds {type(loaded).__name__}, expected ClassicalClassifier"
        )
    return loaded


class _DualLoadDescriptor:
    """Descriptor allowing both ``Cls.load(path)`` and ``clf = Cls(); clf.load(path)``."""

    def __get__(
        self,
        instance: ClassicalClassifier | None,
        owner: type[ClassicalClassifier],
    ) -> Callable[[str | Path], Any]:
        if instance is None:

            def _class_load(checkpoint_path: str | Path) -> ClassicalClassifier:
                loaded = load_classical_classifier(checkpoint_path)
                if not isinstance(loaded, owner):
                    raise TypeError(
                        f"Checkpoint at {checkpoint_path} holds {type(loaded).__name__}, "
                        f"expected {owner.__name__}"
                    )
                return loaded

            return _class_load

        def _instance_load(checkpoint_path: str | Path) -> ClassicalClassifier:
            loaded = load_classical_classifier(checkpoint_path)
            if not isinstance(loaded, type(instance)):
                raise TypeError(
                    f"Checkpoint at {checkpoint_path} holds {type(loaded).__name__}, "
                    f"expected {type(instance).__name__}"
                )
            instance.__dict__.clear()
            instance.__dict__.update(loaded.__dict__)
            return instance

        return _instance_load


class ClassicalClassifier(ABC):
    """Base class exposing the shared GUIDELINES.md section 6 classifier interface.

    Subclasses implement :meth:`predict_top5` and inherit:
    * ``load(checkpoint_path)`` working as both a classmethod and an instance method;
    * ``save(checkpoint_path)`` via ``joblib.dump``;
    * ``predict(images)`` returning ``list[tuple[str, float]]``.
    """

    load = _DualLoadDescriptor()

    def save(self, checkpoint_path: str | Path) -> Path:
        """Persist this fitted classifier to ``checkpoint_path`` via ``joblib.dump``."""
        out = Path(checkpoint_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out, compress=3)
        return out

    @abstractmethod
    def predict_top5(
        self,
        images: Sequence[Image.Image],
    ) -> list[tuple[str, float, list[str]]]:
        """Predict ``(pred_label, top1_score, top5_labels)`` for each PIL image."""

    def predict(self, images: Sequence[Image.Image]) -> list[tuple[str, float]]:
        """Predict ``(pred_label, score)`` pairs for a sequence of PIL images."""
        if len(images) == 0:
            return []
        top5_rows = self.predict_top5(images)
        results: list[tuple[str, float]] = []
        for pred_label, score, _ in top5_rows:
            s = float(score)
            if not math.isfinite(s):
                s = 0.0
            s = min(max(s, 0.0), 1.0)
            results.append((str(pred_label), s))
        return results


def filter_training_rows(crops: pd.DataFrame, protocol: str) -> pd.DataFrame:
    """Return strictly the ``train`` rows of ``protocol`` excluding ``UNKNOWN`` labels."""
    if protocol not in SPLIT_COLUMN:
        raise ValueError(f"Unknown protocol '{protocol}'; expected one of {sorted(SPLIT_COLUMN)}")
    col = SPLIT_COLUMN[protocol]
    return crops[(crops[col] == "train") & (crops["label"] != UNKNOWN)].copy()


def filter_split_rows(crops: pd.DataFrame, protocol: str, split: str) -> pd.DataFrame:
    """Return all rows of ``crops`` belonging to ``split`` under ``protocol`` (UNKNOWN included)."""
    if protocol not in SPLIT_COLUMN:
        raise ValueError(f"Unknown protocol '{protocol}'; expected one of {sorted(SPLIT_COLUMN)}")
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid split '{split}'; expected 'train', 'val', or 'test'")
    col = SPLIT_COLUMN[protocol]
    return crops[crops[col] == split].copy()


def build_predictions_dataframe(
    crop_ids: Sequence[str],
    top5_preds: Sequence[tuple[str, float, list[str]]],
) -> pd.DataFrame:
    """Build a ``[crop_id, pred_label, score, top5]`` DataFrame from ``predict_top5`` tuples."""
    if len(crop_ids) != len(top5_preds):
        raise ValueError(
            f"Length mismatch: {len(crop_ids)} crop_ids vs {len(top5_preds)} predictions"
        )
    rows: list[dict[str, Any]] = []
    for crop_id, (pred_label, score, top5_list) in zip(crop_ids, top5_preds):
        s = float(score)
        if not math.isfinite(s):
            raise ValueError(f"Non-finite prediction score for {crop_id}: {score}")
        s = round(min(max(s, 0.0), 1.0), 6)
        codes = [str(c) for c in top5_list[:5]]
        if not codes:
            codes = [str(pred_label)]
        rows.append(
            {
                "crop_id": str(crop_id),
                "pred_label": str(pred_label),
                "score": s,
                "top5": " ".join(codes),
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def write_predictions_csv(
    table: pd.DataFrame,
    output_path: str | Path,
    expected_ids: set[str],
    labels: Iterable[str],
    *,
    split: str = "test",
    allow_test: bool = False,
) -> Path:
    """Validate ``table`` in-memory against ``check_predictions`` and write CSV to disk."""
    out = Path(output_path)
    if split == "test" and not allow_test:
        raise ValueError("Refusing to write 'test' split predictions without allow_test=True")
    if split == "test" and out.exists():
        raise FileExistsError(f"Refusing to overwrite existing test prediction file: {out}")

    preds_root = (paths.results_dir() / "predictions").resolve()
    try:
        in_shared_predictions = out.resolve().parent == preds_root
    except Exception:
        in_shared_predictions = False

    if in_shared_predictions and split != "test":
        raise ValueError(
            f"Refusing to write non-test split ('{split}') CSV into {preds_root} "
            "because scripts/score_predictions.py globs all *.csv there"
        )
    if in_shared_predictions or split == "test":
        parse_run_name(out.name)

    valid_labels = list(labels)
    check_predictions(table, expected_ids, valid_labels)

    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.6f")
    return out


def score_split_predictions(
    crops: pd.DataFrame,
    predictions: pd.DataFrame,
    protocol: str,
    *,
    split: str = "val",
    labels: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Score ``predictions`` on ``split`` ('val' or 'test') using Track D's ``score_run``."""
    if protocol not in SPLIT_COLUMN:
        raise ValueError(f"Unknown protocol '{protocol}'")
    if split not in ("val", "test"):
        raise ValueError(f"Unsupported evaluation split '{split}'; expected 'val' or 'test'")

    col = SPLIT_COLUMN[protocol]
    expected_ids = set(crops.loc[crops[col] == split, "crop_id"])
    if labels is not None:
        check_predictions(predictions, expected_ids, list(labels))

    if split == "test":
        return score_run(crops, predictions, protocol)

    # Remap strictly in memory so 'train' stays 'train', 'val' is scored as 'test',
    # and the real 'test' split is masked out to 'unused' and never read.
    crops_eval = crops.copy()
    remap = {"train": "train", "val": "test", "test": "unused", "unused": "unused"}
    crops_eval[col] = crops_eval[col].map(lambda s: remap.get(s, "unused"))
    return score_run(crops_eval, predictions, protocol)
