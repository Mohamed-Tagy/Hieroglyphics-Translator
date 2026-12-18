"""Nearest-prototype classifier on saved DINOv2 features.

Nothing is trained. A prototype is the average feature of a set of training
signs of one class. A new sign gets the class of the prototype whose direction
is closest to its own feature (cosine similarity).

By default a class has one prototype. With ``prototype_per: [label, style]`` it
has one for each writing style it was seen in, and the best of them counts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import yaml

from hieroglyph.classification.transformer.features import select_rows
from hieroglyph.data.labels import UNKNOWN
from hieroglyph.evaluation.predictions import COLUMNS, parse_run_name
from hieroglyph.evaluation.scoring import SPLIT_COLUMN

CONFIG_KEYS = [
    "name",
    "track",
    "protocol",
    "seed",
    "data_tag",
    "features",
    "table",
    "prototype_per",
]


def load_config(path: Path) -> dict:
    """Read a prototype-classifier config and check that every setting is there."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    missing = [key for key in CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"config is missing: {', '.join(missing)}")
    if config["protocol"] not in SPLIT_COLUMN:
        raise ValueError(f"protocol must be p1 or p3, not {config['protocol']}")
    if not config["prototype_per"] or config["prototype_per"][0] != "label":
        raise ValueError("prototype_per must start with label, for example [label, style]")
    return config


def run_file_name(config: dict) -> str:
    """Return the prediction file name of a config, checked against the contract."""
    name = f"{config['track']}_{config['name']}_{config['protocol']}_seed{config['seed']}.csv"
    parse_run_name(name)
    return name


def unit_rows(table: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so a dot product of two rows is their cosine similarity."""
    table = np.asarray(table, dtype=np.float64)
    lengths = np.linalg.norm(table, axis=1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("a feature row is all zeros, so it has no direction")
    return table / lengths


def build_prototypes(
    features: np.ndarray, labels: Sequence[str], groups: Sequence[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Average the features of each class into one prototype (or one per group).

    Every feature row is first scaled to length 1, so each training sign counts
    the same. The average is scaled to length 1 again. Returns the prototypes
    (one row each) and the class of each prototype, sorted by class.
    """
    rows = unit_rows(features)
    groups = [""] * len(rows) if groups is None else list(groups)
    keys = list(zip(labels, groups))
    position = {key: i for i, key in enumerate(sorted(set(keys)))}

    sums = np.zeros((len(position), rows.shape[1]))
    np.add.at(sums, [position[key] for key in keys], rows)
    # The sum points the same way as the average, and only the direction is kept.
    return unit_rows(sums).astype(np.float32), [label for label, _ in position]


def predict(
    features: np.ndarray, prototypes: np.ndarray, prototype_labels: Sequence[str], top: int = 5
) -> tuple[list[str], list[float], list[list[str]]]:
    """Classify feature rows by their most similar prototype.

    Returns, per row: the predicted class, a score between 0 and 1, and the
    ``top`` most similar classes, best first. The score is ``(1 + cosine) / 2``:
    1 means the same direction as the prototype, 0.5 a right angle, 0 the opposite.
    A class with several prototypes counts once, with its best one.
    """
    similarity = unit_rows(features) @ unit_rows(prototypes).T
    owner = np.array(prototype_labels)
    classes = sorted(set(prototype_labels))
    per_class = np.stack([similarity[:, owner == c].max(axis=1) for c in classes], axis=1)

    # A stable sort keeps equal similarities in label order, so the result never changes.
    order = np.argsort(-per_class, axis=1, kind="stable")[:, :top]
    best = np.take_along_axis(per_class, order[:, :1], axis=1)[:, 0]
    top_labels = np.array(classes)[order]
    scores = np.clip((1.0 + best) / 2.0, 0.0, 1.0)
    return top_labels[:, 0].tolist(), scores.tolist(), top_labels.tolist()


def prediction_table(
    crop_ids: Sequence[str],
    features: np.ndarray,
    prototypes: np.ndarray,
    prototype_labels: Sequence[str],
) -> pd.DataFrame:
    """Return predictions in the format of GUIDELINES.md section 6, one row per crop."""
    labels, scores, top5 = predict(features, prototypes, prototype_labels)
    table = pd.DataFrame(
        {
            "crop_id": list(crop_ids),
            "pred_label": labels,
            "score": scores,
            "top5": [" ".join(codes) for codes in top5],
        }
    )
    return table[COLUMNS]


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


def prototype_groups(rows: pd.DataFrame, prototype_per: Sequence[str]) -> list[str] | None:
    """Name the group of each training row from the columns after ``label``.

    ``[label]`` gives no groups (one prototype per class). ``[label, style]``
    gives the style of each row (one prototype per class and style).
    """
    extra = list(prototype_per)[1:]
    if not extra:
        return None
    return rows[extra].astype(str).agg("|".join, axis=1).tolist()


def fit_and_predict(
    crops: pd.DataFrame,
    crop_ids: list[str],
    table: np.ndarray,
    protocol: str,
    prototype_per: Sequence[str],
    splits: Sequence[str],
) -> tuple[np.ndarray, list[str], dict[str, pd.DataFrame]]:
    """Build prototypes from the training signs and predict the asked splits.

    ``crop_ids`` and ``table`` are the saved features: one crop ID per feature row.
    Returns the prototypes, the class of each prototype, and one prediction
    table per split.
    """
    train = split_rows(crops, protocol, "train", labelled_only=True)
    prototypes, prototype_labels = build_prototypes(
        select_rows(crop_ids, table, train["crop_id"].tolist()),
        train["label"].tolist(),
        prototype_groups(train, prototype_per),
    )
    predictions = {}
    for split in splits:
        ids = split_rows(crops, protocol, split)["crop_id"].tolist()
        predictions[split] = prediction_table(
            ids, select_rows(crop_ids, table, ids), prototypes, prototype_labels
        )
    return prototypes, prototype_labels, predictions


def save_prototypes(path: Path, prototypes: np.ndarray, labels: Sequence[str], meta: dict) -> None:
    """Write prototypes, the class of each one and a description to one ``.npz`` file."""
    if len(prototypes) != len(labels):
        raise ValueError(f"{len(prototypes)} prototypes for {len(labels)} labels")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        prototypes=np.asarray(prototypes, dtype=np.float32),
        labels=np.array(list(labels)),
        meta=np.array(json.dumps(meta)),
    )


def load_prototypes(path: Path) -> tuple[np.ndarray, list[str], dict]:
    """Read back what ``save_prototypes`` wrote."""
    with np.load(Path(path)) as data:
        return data["prototypes"], data["labels"].tolist(), json.loads(str(data["meta"]))
