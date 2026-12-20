"""Helpers shared by the Track D classifiers that work on saved features.

The prototype, k-NN and linear classifiers all read the same feature files,
use the same rows of ``crops.csv`` and write the same prediction files. The
parts they have in common live here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import yaml

from hieroglyph.classification.transformer.features import load_features
from hieroglyph.data.labels import UNKNOWN
from hieroglyph.evaluation.predictions import COLUMNS, check_predictions, parse_run_name
from hieroglyph.evaluation.scoring import SPLIT_COLUMN, expected_crop_ids
from hieroglyph.utils.paths import features_dir, results_dir

COMMON_KEYS = ["name", "track", "protocol", "data_tag", "features", "table"]


def read_config(path: Path, extra_keys: Sequence[str]) -> dict:
    """Read a classifier config and check that the common and the extra settings are there."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    missing = [key for key in [*COMMON_KEYS, *extra_keys] if key not in config]
    if missing:
        raise ValueError(f"config is missing: {', '.join(missing)}")
    if config["protocol"] not in SPLIT_COLUMN:
        raise ValueError(f"protocol must be p1 or p3, not {config['protocol']}")
    return config


def run_file_name(config: dict, seed: int | None = None) -> str:
    """Return the prediction file name of a run, checked against the contract.

    ``seed`` is taken from the config unless it is given (a config with several seeds).
    """
    seed = config["seed"] if seed is None else seed
    name = f"{config['track']}_{config['name']}_{config['protocol']}_seed{seed}.csv"
    parse_run_name(name)
    return name


def unit_rows(table: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so a dot product of two rows is their cosine similarity."""
    table = np.asarray(table, dtype=np.float64)
    lengths = np.linalg.norm(table, axis=1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("a feature row is all zeros, so it has no direction")
    return table / lengths


def split_rows(
    crops: pd.DataFrame, protocol: str, split: str, labelled_only: bool = False
) -> pd.DataFrame:
    """Return the rows of ``crops.csv`` in one split of a protocol.

    ``labelled_only`` leaves out the ``UNKNOWN`` signs. It is used for training.
    """
    rows = crops[crops[SPLIT_COLUMN[protocol]] == split]
    if labelled_only:
        rows = rows[rows["label"] != UNKNOWN]
    return rows.reset_index(drop=True)


def rank_classes(
    per_class: np.ndarray, classes: Sequence[str], top: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``top`` best classes of every row, best first, and their values.

    ``per_class`` has one row per sign and one column per class (a similarity, a
    number of votes or a probability). Equal values keep the label order, so the
    result never changes from run to run.
    """
    order = np.argsort(-per_class, axis=1, kind="stable")[:, :top]
    return np.array(list(classes))[order], np.take_along_axis(per_class, order, axis=1)


def prediction_frame(
    crop_ids: Sequence[str],
    labels: Sequence[str],
    scores: Sequence[float],
    top5: Sequence[Sequence[str]],
) -> pd.DataFrame:
    """Return predictions in the format of GUIDELINES.md section 6, one row per crop."""
    table = pd.DataFrame(
        {
            "crop_id": list(crop_ids),
            "pred_label": list(labels),
            "score": list(scores),
            "top5": [" ".join(codes) for codes in top5],
        }
    )
    return table[COLUMNS]


def load_feature_table(config: dict) -> tuple[list[str], np.ndarray, dict]:
    """Return the crop IDs, the feature table and the description that a config asks for."""
    crop_ids, features, meta = load_features(features_dir() / config["features"])
    if config["table"] not in features:
        raise ValueError(f"table must be one of {sorted(features)}, not {config['table']}")
    if meta.get("data_tag") != config["data_tag"]:
        raise ValueError(
            f"the features were made for {meta.get('data_tag')}, "
            f"the config asks for {config['data_tag']}"
        )
    return crop_ids, features[config["table"]], meta


def write_predictions(
    predictions: dict[str, pd.DataFrame],
    crops: pd.DataFrame,
    protocol: str,
    file_name: str,
    labels: Sequence[str],
    root: Path | None = None,
) -> list[Path]:
    """Check prediction tables and write them, one file per split.

    ``predictions`` maps ``val`` and/or ``test`` to a table. Validation files go
    to ``<root>/predictions/validation/``, test files to ``<root>/predictions/``
    (``root`` is the ``results`` folder unless given). Every table is checked the
    way the scoring script checks it before any file is written.
    """
    root = Path(root) if root is not None else results_dir()
    folders = {"val": root / "predictions" / "validation", "test": root / "predictions"}
    for split, table in predictions.items():
        check_predictions(table, expected_crop_ids(crops, protocol, split), labels, split)
    written = []
    for split, table in predictions.items():
        folders[split].mkdir(parents=True, exist_ok=True)
        table.to_csv(folders[split] / file_name, index=False, float_format="%.6f")
        written.append(folders[split] / file_name)
    return written
