import json

import pandas as pd
import torch
import torch.nn as nn

from hieroglyph.classification.cnn.dataset import UNKNOWN, active_class_map, split_column_for


def _normalized_weights(class_map: dict[str, int], counts: dict, max_weight: float) -> torch.Tensor:
    """Inverse-frequency weights with mean 1, clipped at ``max_weight``.

    A code in the head that has no training row keeps weight 1 before the
    mean is removed. P3 does not hit that case: every active code occurs in
    P3 train. P1 does, for catalogue codes that never appear in P1 train.
    """
    weights = torch.ones(len(class_map), dtype=torch.float)
    for label, idx in class_map.items():
        cnt = counts.get(label, 0)
        if cnt > 0:
            weights[idx] = 1.0 / cnt
        else:
            weights[idx] = 1.0

    mean_weight = weights.mean()
    if mean_weight > 0:
        weights = weights / mean_weight
    return torch.clamp(weights, max=max_weight)


def get_weighted_cross_entropy_loss(csv_path, labels_map_path, max_weight=50.0, protocol="p1"):
    """Class-weighted cross-entropy for one protocol.

    P1 uses every code in ``labels.json`` and the counts in ``split == train``,
    excluding ``UNKNOWN``. P3 uses the shared train/test class map and the
    counts in ``split_p3 == train``. P3 also sets ``ignore_index=-1`` so a
    train or validation crop whose code is not in that shared space does not
    contribute a gradient. P1 does not set ``ignore_index``.
    """
    if protocol == "p1":
        # Load labels mapping
        with open(labels_map_path, "r") as f:
            labels_map = json.load(f)
        num_classes = len(labels_map)

        # Read splits and count frequencies in train split excluding UNKNOWN
        df = pd.read_csv(csv_path)
        train_df = df[(df["split"] == "train") & (df["label"] != "UNKNOWN")]

        counts = train_df["label"].value_counts().to_dict()

        # Compute weights
        weights = torch.ones(num_classes, dtype=torch.float)
        for label, idx in labels_map.items():
            cnt = counts.get(label, 0)
            if cnt > 0:
                weights[idx] = 1.0 / cnt
            else:
                # If a class is not present in the training set, give it a baseline weight
                weights[idx] = 1.0

        # Normalize weights so that mean weight is 1.0
        mean_weight = weights.mean()
        if mean_weight > 0:
            weights = weights / mean_weight

        # Clip weight values to avoid numerical instability on extremely rare classes
        weights = torch.clamp(weights, max=max_weight)

        return nn.CrossEntropyLoss(weight=weights)

    if protocol != "p3":
        raise ValueError(f"CNN protocol must be 'p1' or 'p3', got {protocol!r}.")

    class_map = active_class_map(csv_path, labels_map_path, protocol)
    column = split_column_for(protocol)
    df = pd.read_csv(csv_path)
    train_df = df[(df[column] == "train") & (df["label"] != UNKNOWN)]
    counts = train_df["label"].value_counts().to_dict()
    weights = _normalized_weights(class_map, counts, max_weight)
    return nn.CrossEntropyLoss(weight=weights, ignore_index=-1)
