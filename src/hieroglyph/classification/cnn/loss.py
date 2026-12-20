"""Cross-entropy loss of the CNN, with an optional weight per class."""

from __future__ import annotations

import math

import pandas as pd
import torch
import torch.nn as nn

from hieroglyph.classification.cnn.dataset import UNKNOWN, active_class_map, split_column_for

WEIGHT_MODES = ("inverse", "sqrt", "none")


def class_weights(
    class_map: dict[str, int], counts: dict, mode: str = "inverse", max_weight: float = 50.0
) -> torch.Tensor:
    """One weight per output of the network, so that rare signs count more in the loss.

    ``inverse``: one over the number of training rows of the class, divided by the mean
    over all outputs, then capped at ``max_weight``. An output without any training row
    keeps the raw value 1 before the division. This is the original Track B formula.

    ``sqrt``: one over the square root of the number of training rows, divided by the
    mean over the classes that have training rows, then capped. A milder version. An
    output without any training row gets 1; it is never a target, so the value is unused.
    """
    if mode not in ("inverse", "sqrt"):
        raise ValueError(f"class_weights must be one of {WEIGHT_MODES}, got {mode!r}.")
    weights = torch.ones(len(class_map), dtype=torch.float)
    trained = torch.zeros(len(class_map), dtype=torch.bool)
    for label, idx in class_map.items():
        count = counts.get(label, 0)
        if count > 0:
            weights[idx] = 1.0 / count if mode == "inverse" else 1.0 / math.sqrt(count)
            trained[idx] = True
    if mode == "inverse":
        mean = weights.mean()
        if mean > 0:
            weights = weights / mean
    elif trained.any():
        weights[trained] = weights[trained] / weights[trained].mean()
    return torch.clamp(weights, max=max_weight)


def get_weighted_cross_entropy_loss(
    csv_path, labels_map_path, max_weight=50.0, protocol="p1", mode="inverse"
) -> nn.CrossEntropyLoss:
    """Cross-entropy for one protocol. ``mode`` is ``inverse``, ``sqrt`` or ``none``.

    The counts come from the training rows of the protocol (``split`` for P1,
    ``split_p3`` for P3), without ``UNKNOWN``. A target of -1 (a label that is not in
    the class list) is ignored.
    """
    if mode not in WEIGHT_MODES:
        raise ValueError(f"class_weights must be one of {WEIGHT_MODES}, got {mode!r}.")
    if mode == "none":
        return nn.CrossEntropyLoss(ignore_index=-1)
    class_map = active_class_map(csv_path, labels_map_path, protocol)
    column = split_column_for(protocol)
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    train_df = df[(df[column] == "train") & (df["label"] != UNKNOWN)]
    counts = train_df["label"].value_counts().to_dict()
    return nn.CrossEntropyLoss(
        weight=class_weights(class_map, counts, mode, max_weight), ignore_index=-1
    )
