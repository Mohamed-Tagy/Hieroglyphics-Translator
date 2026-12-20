"""One trained linear layer on top of saved DINOv2 features.

This is the only classifier of Track D that is trained. The DINOv2 network
stays frozen: its features are read from disk. One new layer turns the 384
numbers of a sign into one number per class, and training adjusts the weights
of that layer so that the right class gets the largest number.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from hieroglyph.classification.transformer.common import (
    prediction_frame,
    rank_classes,
    read_config,
    split_rows,
    unit_rows,
)
from hieroglyph.classification.transformer.features import select_rows
from hieroglyph.utils.seed import set_seed

TRAINING_KEYS = ["epochs", "learning_rate", "weight_decay", "batch_size"]


def load_config(path: Path) -> dict:
    """Read a linear-layer config and check that every setting is there."""
    return read_config(path, ["seeds", *TRAINING_KEYS])


def train_linear(
    features: np.ndarray,
    labels: Sequence[str],
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    seed: int,
    device: str = "cpu",
) -> tuple[torch.nn.Linear, list[str], list[float]]:
    """Train one linear layer to tell the classes apart.

    Every feature row is scaled to length 1 first. Each epoch goes through all
    training signs once, in a new random order, ``batch_size`` signs at a time.
    The loss is cross-entropy and the optimiser is AdamW. ``seed`` fixes the
    starting weights and the order of the signs. Returns the layer, the class
    names (one per output, sorted) and the average loss of every epoch.
    """
    set_seed(seed)
    classes = sorted(set(labels))
    column = {name: i for i, name in enumerate(classes)}
    x = torch.tensor(unit_rows(features), dtype=torch.float32, device=device)
    y = torch.tensor([column[label] for label in labels], device=device)

    model = torch.nn.Linear(x.shape[1], len(classes)).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_function = torch.nn.CrossEntropyLoss()
    shuffle = torch.Generator().manual_seed(seed)

    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=shuffle).to(device)
        total = 0.0
        for start in range(0, len(x), batch_size):
            rows = order[start : start + batch_size]
            optimiser.zero_grad()
            loss = loss_function(model(x[rows]), y[rows])
            loss.backward()
            optimiser.step()
            total += loss.item() * len(rows)
        losses.append(total / len(x))
    return model.eval(), classes, losses


def class_probabilities(model: torch.nn.Linear, features: np.ndarray) -> np.ndarray:
    """Return the probability of every class for every feature row (each row sums to 1)."""
    device = model.weight.device
    x = torch.tensor(unit_rows(features), dtype=torch.float32, device=device)
    with torch.inference_mode():
        return torch.softmax(model(x), dim=1).cpu().numpy()


def predict(
    model: torch.nn.Linear, classes: Sequence[str], features: np.ndarray, top: int = 5
) -> tuple[list[str], list[float], list[list[str]]]:
    """Classify feature rows with a trained layer.

    Returns, per row: the most probable class, its probability and the ``top``
    most probable classes, best first.
    """
    labels, values = rank_classes(class_probabilities(model, features), classes, top)
    return labels[:, 0].tolist(), values[:, 0].tolist(), labels.tolist()


def fit_and_predict(
    crops: pd.DataFrame,
    crop_ids: list[str],
    table: np.ndarray,
    protocol: str,
    settings: dict,
    seed: int,
    splits: Sequence[str],
    device: str = "cpu",
) -> tuple[torch.nn.Linear, list[str], dict[str, pd.DataFrame], list[float]]:
    """Train a layer on the training signs of a protocol and predict the asked splits.

    ``settings`` holds ``epochs``, ``learning_rate``, ``weight_decay`` and
    ``batch_size``. Returns the layer, its class names, one prediction table per
    split and the loss of every epoch.
    """
    train = split_rows(crops, protocol, "train", labelled_only=True)
    model, classes, losses = train_linear(
        select_rows(crop_ids, table, train["crop_id"].tolist()),
        train["label"].tolist(),
        seed=seed,
        device=device,
        **{key: settings[key] for key in TRAINING_KEYS},
    )
    predictions = {}
    for split in splits:
        ids = split_rows(crops, protocol, split)["crop_id"].tolist()
        labels, scores, top5 = predict(model, classes, select_rows(crop_ids, table, ids))
        predictions[split] = prediction_frame(ids, labels, scores, top5)
    return model, classes, predictions, losses


def save_linear(path: Path, model: torch.nn.Linear, classes: Sequence[str], meta: dict) -> None:
    """Write a trained layer, its class names and a description to one file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "weight": model.weight.detach().cpu(),
            "bias": model.bias.detach().cpu(),
            "classes": list(classes),
            "meta": meta,
        },
        path,
    )


def load_linear(path: Path) -> tuple[torch.nn.Linear, list[str], dict]:
    """Read back what ``save_linear`` wrote."""
    saved = torch.load(Path(path), weights_only=True)
    out_features, in_features = saved["weight"].shape
    model = torch.nn.Linear(in_features, out_features)
    with torch.no_grad():
        model.weight.copy_(saved["weight"])
        model.bias.copy_(saved["bias"])
    return model.eval(), saved["classes"], saved["meta"]
