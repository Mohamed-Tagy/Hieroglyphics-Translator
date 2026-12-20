"""k-nearest-neighbour classifier on saved DINOv2 features.

Nothing is trained. A new sign is compared with every training sign (cosine
similarity). Its ``k`` most similar training signs vote for their class, and the
class with the most votes wins. With ``k = 1`` it is the class of the single
most similar training sign.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from hieroglyph.classification.transformer.common import (
    prediction_frame,
    rank_classes,
    read_config,
    split_rows,
    unit_rows,
)
from hieroglyph.classification.transformer.features import select_rows

WEIGHTINGS = ("uniform", "similarity")


def load_config(path: Path) -> dict:
    """Read a k-NN config and check its settings."""
    config = read_config(path, ["seed", "k", "weighting"])
    if isinstance(config["k"], bool) or not isinstance(config["k"], int) or config["k"] < 1:
        raise ValueError(f"k must be a whole number of 1 or more, not {config['k']}")
    if config["weighting"] not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    return config


def class_votes(
    features: np.ndarray,
    train_features: np.ndarray,
    train_labels: Sequence[str],
    k: int,
    weighting: str,
    chunk: int = 1024,
) -> tuple[list[str], np.ndarray]:
    """Let the ``k`` most similar training signs of every row vote for their class.

    ``uniform``: every neighbour has one vote. ``similarity``: a neighbour's vote
    is its cosine similarity, so a closer sign counts more (a sign that points
    away, with a negative cosine, gets no vote). Returns the class names and one
    row of votes per feature row. The rows are handled ``chunk`` at a time to
    keep the memory small.
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    train = unit_rows(train_features)
    queries = unit_rows(features)
    classes = sorted(set(train_labels))
    column = {name: i for i, name in enumerate(classes)}
    owner = np.array([column[label] for label in train_labels])
    k = min(k, len(train))

    votes = np.zeros((len(queries), len(classes)))
    for start in range(0, len(queries), chunk):
        similarity = queries[start : start + chunk] @ train.T
        # A stable sort: of two equally similar training signs the earlier one comes first.
        nearest = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
        weights = np.take_along_axis(similarity, nearest, axis=1)
        weights = np.ones_like(weights) if weighting == "uniform" else np.clip(weights, 0, None)
        rows = start + np.repeat(np.arange(len(similarity)), k)
        np.add.at(votes, (rows, owner[nearest].ravel()), weights.ravel())
    return classes, votes


def predict(
    features: np.ndarray,
    train_features: np.ndarray,
    train_labels: Sequence[str],
    k: int,
    weighting: str,
    top: int = 5,
    chunk: int = 1024,
) -> tuple[list[str], list[float], list[list[str]]]:
    """Classify feature rows by the vote of their ``k`` nearest training signs.

    Returns, per row: the winning class, its share of all votes (between 0 and
    1) and the classes that got a vote, best first, ``top`` at most.
    """
    classes, votes = class_votes(features, train_features, train_labels, k, weighting, chunk)
    labels, values = rank_classes(votes, classes, top)
    total = votes.sum(axis=1)
    scores = np.divide(values[:, 0], total, out=np.zeros(len(total)), where=total > 0)
    top5 = [
        [label for label, value in zip(row_labels, row_values) if value > 0] or [row_labels[0]]
        for row_labels, row_values in zip(labels.tolist(), values)
    ]
    return labels[:, 0].tolist(), scores.tolist(), top5


def fit_and_predict(
    crops: pd.DataFrame,
    crop_ids: list[str],
    table: np.ndarray,
    protocol: str,
    k: int,
    weighting: str,
    splits: Sequence[str],
) -> dict[str, pd.DataFrame]:
    """Predict the asked splits from the training signs of a protocol.

    ``crop_ids`` and ``table`` are the saved features: one crop ID per feature
    row. Returns one prediction table per split.
    """
    train = split_rows(crops, protocol, "train", labelled_only=True)
    train_features = select_rows(crop_ids, table, train["crop_id"].tolist())
    predictions = {}
    for split in splits:
        ids = split_rows(crops, protocol, split)["crop_id"].tolist()
        labels, scores, top5 = predict(
            select_rows(crop_ids, table, ids), train_features, train["label"].tolist(), k, weighting
        )
        predictions[split] = prediction_frame(ids, labels, scores, top5)
    return predictions
