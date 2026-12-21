"""The CNN behind the interface that the pipeline and the demo use (guidelines, section 6)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from PIL import Image

from hieroglyph.classification.cnn.model import get_resnet50_model
from hieroglyph.classification.cnn.transforms import build_transform


class ResNetClassifier:
    """A fine-tuned ResNet-50 that names single-sign pictures.

    ``load(checkpoint_path)`` reads a checkpoint written by ``scripts/train_cnn.py``.
    ``predict(images)`` takes a list of PIL images and returns one
    ``(Gardiner code, score)`` pair per image; the score is the softmax probability
    of the code.
    """

    def __init__(self, device: str | None = None, batch_size: int = 64) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        self.model = None
        self.labels: list[str] = []
        self.transform = None

    def load(self, checkpoint_path: str | Path) -> "ResNetClassifier":
        checkpoint = torch.load(Path(checkpoint_path), map_location=self.device)
        class_to_idx = checkpoint.get("class_to_idx")
        if not class_to_idx:
            raise ValueError(
                f"{checkpoint_path} has no class_to_idx. Train it again with scripts/train_cnn.py, "
                "which stores the class list in the checkpoint."
            )
        self.labels = [label for label, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
        self.model = get_resnet50_model(num_classes=len(self.labels), pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()
        self.transform = build_transform(
            int(checkpoint.get("img_size", 224)), resize=checkpoint.get("resize", "stretch")
        )
        return self

    def predict(self, images: Sequence[Image.Image]) -> list[tuple[str, float]]:
        if self.model is None:
            raise RuntimeError("Call load(checkpoint_path) before predict(images).")
        answers: list[tuple[str, float]] = []
        with torch.no_grad():
            for start in range(0, len(images), self.batch_size):
                batch = [
                    self.transform(im.convert("RGB"))
                    for im in images[start : start + self.batch_size]
                ]
                probabilities = torch.softmax(self.model(torch.stack(batch).to(self.device)), dim=1)
                scores, indices = probabilities.max(dim=1)
                answers += [
                    (self.labels[int(i)], float(s)) for i, s in zip(indices.cpu(), scores.cpu())
                ]
        return answers
