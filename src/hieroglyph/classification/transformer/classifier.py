"""The classifier interface of GUIDELINES.md section 6 for Track D.

The pipeline and the demo use it like this::

    from hieroglyph.classification.transformer.classifier import DinoClassifier

    classifier = DinoClassifier().load("models/transformer/d_dinov2-small-linear_p1_seed0.pt")
    pairs = classifier.predict(list_of_pil_images)   # [(label, score), ...]

A checkpoint is a file written by ``scripts/run_linear.py`` (``.pt``, the trained
linear layer) or by ``scripts/run_prototypes.py`` (``.npz``, prototypes). It also
holds the settings of the features it was made from, so an image is prepared
here exactly as the training crops were. The k-NN model has no checkpoint (it
needs the features of every training sign) and is not offered here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from hieroglyph.classification.transformer import linear, prototypes
from hieroglyph.classification.transformer.features import embed_batch, load_backbone
from hieroglyph.classification.transformer.images import prepare_image


class DinoClassifier:
    """Frozen DINOv2 plus a trained linear layer or prototypes, for single images.

    ``device`` is ``cuda`` when a GPU is there, else ``cpu``. ``batch_size`` is how
    many images go through the network at once. ``backbone`` is only for tests:
    it replaces the DINOv2 network that ``load`` would otherwise fetch.
    """

    def __init__(
        self,
        device: str | None = None,
        batch_size: int = 64,
        backbone: torch.nn.Module | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.backbone = backbone
        self.kind: str | None = None

    def load(self, checkpoint_path: Path) -> "DinoClassifier":
        """Read a checkpoint and the DINOv2 network it was made with. Returns the classifier."""
        path = Path(checkpoint_path)
        if path.suffix == ".pt":
            self.layer, self.classes, meta = linear.load_linear(path)
            kind = "linear"
        elif path.suffix == ".npz":
            self.prototypes, self.prototype_labels, meta = prototypes.load_prototypes(path)
            kind = "prototypes"
        else:
            raise ValueError(
                f"{path.name}: a checkpoint must be a .pt file (linear layer) "
                "or a .npz file (prototypes)"
            )

        settings = meta.get("feature_settings")
        if not settings or "table" not in meta:
            raise ValueError(
                f"{path.name} has no feature_settings or table. "
                "Write it again with scripts/run_linear.py or scripts/run_prototypes.py."
            )
        self.table = meta["table"]
        self.image_size = settings["image_size"]
        self.resize_mode = settings["resize_mode"]
        if self.backbone is None:
            self.backbone = load_backbone(settings["model"], settings["revision"], self.device)
        self.kind = kind
        return self

    def features(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Run images through the frozen network. Returns one feature row per image."""
        rows = []
        for start in range(0, len(images), self.batch_size):
            batch = torch.stack(
                [
                    prepare_image(image, self.image_size, self.resize_mode)
                    for image in images[start : start + self.batch_size]
                ]
            )
            cls, patch_mean = embed_batch(self.backbone, batch.to(self.device))
            rows.append(cls if self.table == "cls" else patch_mean)
        return np.concatenate(rows)

    def predict(self, images: Sequence[Image.Image]) -> list[tuple[str, float]]:
        """Classify PIL images. Returns one ``(label, score)`` pair per image, in order.

        The score is the probability of the label (linear layer) or the cosine
        similarity to the nearest prototype mapped to 0..1 (prototypes).
        """
        if self.kind is None:
            raise RuntimeError("call load(checkpoint_path) first")
        images = list(images)
        if not images:
            return []
        features = self.features(images)
        if self.kind == "linear":
            labels, scores, _ = linear.predict(self.layer, self.classes, features)
        else:
            labels, scores, _ = prototypes.predict(features, self.prototypes, self.prototype_labels)
        return [(label, float(score)) for label, score in zip(labels, scores)]
