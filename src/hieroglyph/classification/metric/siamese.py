"""Siamese MobileNetV2 trained with a contrastive loss, classified by nearest prototype (Track C).

How it works, in four steps:

1. **Embedding network.** MobileNetV2, pretrained on ImageNet, with its classifier
   removed. A single fully connected layer turns its 1280 numbers into a short
   embedding (128 by default), which is scaled to length 1 (L2 normalisation).
2. **Pairs.** Training shows the network two crops at a time. Half of the pairs
   are the same sign (positive), half are different signs (negative). Each crop
   gets a small random change first (see ``augment``).
3. **Contrastive loss on cosine similarity.** Both crops go through the *same*
   network (the two "copies" of a Siamese network share weights). The loss pulls
   a positive pair towards cosine similarity 1 and pushes a negative pair below
   a margin ``m``. A negative pair that is already below the margin costs nothing.
4. **Nearest prototype.** After training, the embeddings of the training signs
   of each class are averaged into one prototype. A new sign gets the class of
   the most similar prototype. This step reuses Track D's prototype code, so both
   tracks classify in exactly the same way and differ only in the embedding.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch import nn
from torchvision import models
from tqdm import tqdm

from hieroglyph.classification.transformer.images import IMAGENET_MEAN, IMAGENET_STD, pad_to_square
from hieroglyph.classification.transformer.prototypes import build_prototypes, predict
from hieroglyph.evaluation.scoring import SPLIT_COLUMN
from hieroglyph.utils.paths import data_dir, processed_dir

CONFIG_KEYS = [
    "name",
    "track",
    "protocol",
    "seed",
    "data_tag",
    "image_size",
    "embedding_size",
    "margin",
    "epochs",
    "pairs_per_epoch",
    "positive_fraction",
    "batch_size",
    "learning_rate",
]


def load_config(path: Path) -> dict:
    """Read a Siamese training config and check that every setting is there."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    missing = [key for key in CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"config is missing: {', '.join(missing)}")
    if config["protocol"] not in SPLIT_COLUMN:
        raise ValueError(f"protocol must be p1 or p3, not {config['protocol']}")
    if not -1.0 < config["margin"] < 1.0:
        raise ValueError("margin is a cosine similarity, so it must lie between -1 and 1")
    return config


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- images


def square_crop(path: Path, image_size: int) -> np.ndarray:
    """Open one crop, pad it to a square with its border colour (Track D's padding),
    resize it and return it as ``(image_size, image_size, 3)`` uint8 pixels."""
    with Image.open(path) as image:
        square = pad_to_square(image).resize((image_size, image_size), Image.Resampling.BICUBIC)
    return np.asarray(square, dtype=np.uint8)


def crop_cache(crops: pd.DataFrame, image_size: int) -> Path:
    """Return a ``.npy`` file with every crop of ``crops.csv`` padded and resized, row by row.

    Decoding and padding thousands of PNG files every epoch is slow, so it is done
    once and kept in ``data/interim/`` (not in Git). Row ``i`` of the file is row
    ``i`` of ``crops.csv``. The file is rebuilt if ``crops.csv`` has another length.
    """
    path = data_dir() / "interim" / f"metric_crops_{image_size}.npy"
    if path.exists() and len(np.load(path, mmap_mode="r")) == len(crops):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".part.npy")
    table = np.lib.format.open_memmap(
        partial, mode="w+", dtype=np.uint8, shape=(len(crops), image_size, image_size, 3)
    )
    for row, relative in enumerate(tqdm(crops["path"], desc=f"caching crops at {image_size}")):
        table[row] = square_crop(processed_dir() / "crops" / relative, image_size)
    table.flush()
    del table
    partial.replace(path)
    return path


def read_rows(table: np.ndarray, rows: Sequence[int], device: str) -> torch.Tensor:
    """Return rows of the crop cache as uint8 ``(n, 3, H, W)`` on ``device``, in the asked order."""
    rows = np.asarray(rows)
    order = np.argsort(rows, kind="stable")  # read the file front to back, then reorder
    pixels = np.empty((len(rows),) + table.shape[1:], dtype=np.uint8)
    pixels[order] = table[rows[order]]
    return torch.from_numpy(pixels).to(device).permute(0, 3, 1, 2)


_MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def to_input(pixels: torch.Tensor) -> torch.Tensor:
    """uint8 or [0, 1] float ``(n, 3, H, W)`` pixels to the input the ImageNet weights expect."""
    if pixels.dtype == torch.uint8:
        pixels = pixels.float() / 255.0
    return (pixels - _MEAN.to(pixels.device)) / _STD.to(pixels.device)


def augment(pixels: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Apply small random changes to a batch of crops, a different change for each crop.

    Rotation up to 8 degrees, zoom 0.9 to 1.1, shift up to 5% of the side,
    brightness and contrast 0.7 to 1.3, and a grey copy for one crop in five.
    These change how a sign looks, never which sign it is, so the network learns
    to ignore them. Uncovered corners take the colour of the nearest border pixel.
    Input uint8 ``(n, 3, H, W)``; output float in [0, 1], same shape.
    """
    n, device = len(pixels), pixels.device

    def uniform(low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(n, device=device, generator=generator)

    angle = torch.deg2rad(uniform(-8, 8))
    zoom = uniform(0.9, 1.1)
    shift_x, shift_y = uniform(-0.1, 0.1), uniform(-0.1, 0.1)  # 5% of a side spanning -1 to 1
    cos, sin = torch.cos(angle) / zoom, torch.sin(angle) / zoom
    matrix = torch.stack(
        [torch.stack([cos, -sin, shift_x], 1), torch.stack([sin, cos, shift_y], 1)], 1
    )
    images = pixels.float() / 255.0
    grid = F.affine_grid(matrix, list(images.shape), align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="border", align_corners=False)

    images = images * uniform(0.7, 1.3).view(n, 1, 1, 1)  # brightness
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    images = mean + (images - mean) * uniform(0.7, 1.3).view(n, 1, 1, 1)  # contrast
    grey = (images * torch.tensor([0.299, 0.587, 0.114], device=device).view(1, 3, 1, 1)).sum(
        dim=1, keepdim=True
    )
    make_grey = (uniform(0, 1) < 0.2).view(n, 1, 1, 1)
    images = torch.where(make_grey, grey.expand_as(images), images)
    return images.clamp(0.0, 1.0)


def sample_pairs(
    labels: Sequence[str], n_pairs: int, positive_fraction: float, rng: np.random.Generator
) -> np.ndarray:
    """Draw training pairs as rows ``(index_a, index_b, same)``.

    A positive pair takes two different crops of one class. A class with a single
    crop is paired with itself; the random changes of the training transform make
    the two copies look different. A negative pair takes two crops of different
    classes. The first crop of every pair is drawn uniformly over all crops.
    """
    labels = np.asarray(labels)
    members: dict[str, np.ndarray] = {
        label: np.flatnonzero(labels == label) for label in np.unique(labels)
    }
    if len(members) < 2:
        raise ValueError("negative pairs need at least two classes")

    first = rng.integers(0, len(labels), size=n_pairs)
    positive = rng.random(n_pairs) < positive_fraction
    second = np.empty(n_pairs, dtype=np.int64)
    for k, (a, is_positive) in enumerate(zip(first, positive)):
        if is_positive:
            same_class = members[labels[a]]
            others = same_class[same_class != a]
            second[k] = rng.choice(others) if len(others) else a
        else:
            b = rng.integers(0, len(labels))
            while labels[b] == labels[a]:
                b = rng.integers(0, len(labels))
            second[k] = b
    return np.stack([first, second, positive.astype(np.int64)], axis=1)


# ---------------------------------------------------------------- network and loss


class EmbeddingNet(nn.Module):
    """MobileNetV2 (ImageNet weights) + one linear layer + L2 normalisation."""

    def __init__(self, embedding_size: int = 128, pretrained: bool = True):
        super().__init__()
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.mobilenet_v2(weights=weights).features
        self.head = nn.Linear(1280, embedding_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Images ``(batch, 3, H, W)`` in, embeddings of length 1 ``(batch, embedding_size)`` out."""
        features = self.backbone(images)
        pooled = F.adaptive_avg_pool2d(features, 1).flatten(1)
        return F.normalize(self.head(pooled), dim=1)


def contrastive_loss(
    emb_a: torch.Tensor, emb_b: torch.Tensor, same: torch.Tensor, margin: float
) -> torch.Tensor:
    """Contrastive loss on cosine similarity, averaged over the batch.

    With ``s`` the cosine similarity of a pair:

    - same sign:      ``(1 - s)^2``           zero only when the two embeddings agree
    - different sign: ``max(0, s - margin)^2`` zero once the pair is below the margin
    """
    similarity = (emb_a * emb_b).sum(dim=1)  # both are length 1, so this is the cosine
    positive = (1.0 - similarity).pow(2)
    negative = F.relu(similarity - margin).pow(2)
    return torch.where(same > 0.5, positive, negative).mean()


@torch.inference_mode()
def embed(
    model: nn.Module, cache: Path, rows: Sequence[int], device: str, batch_size: int = 512
) -> np.ndarray:
    """Return one embedding per row of the crop cache, in the order of ``rows``.

    No random changes are applied: every crop is embedded as it is.
    """
    model.eval()
    table = np.load(cache, mmap_mode="r")
    parts = []
    for start in range(0, len(rows), batch_size):
        pixels = read_rows(table, rows[start : start + batch_size], device)
        with torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
            parts.append(model(to_input(pixels)).float().cpu().numpy())
    return np.concatenate(parts)


# ---------------------------------------------------------------- classifier interface


class SiameseClassifier:
    """The classifier interface of GUIDELINES.md section 6, for the pipeline and the demo.

    ``load(checkpoint_path)`` reads a checkpoint written by ``scripts/train_siamese.py``
    (network weights and prototypes). ``predict(images)`` takes PIL images and
    returns ``(label, score)`` pairs.
    """

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: EmbeddingNet | None = None

    def load(self, checkpoint_path: Path) -> "SiameseClassifier":
        checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        self.image_size = config["image_size"]
        self.model = EmbeddingNet(config["embedding_size"], pretrained=False)
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device).eval()
        self.prototypes = np.asarray(checkpoint["prototypes"], dtype=np.float32)
        self.prototype_labels = list(checkpoint["prototype_labels"])
        return self

    @torch.inference_mode()
    def predict(self, images: Sequence[Image.Image]) -> list[tuple[str, float]]:
        if self.model is None:
            raise RuntimeError("call load(checkpoint_path) first")
        if not images:
            return []
        size = (self.image_size, self.image_size)
        pixels = np.stack(
            [np.asarray(pad_to_square(i).resize(size, Image.Resampling.BICUBIC)) for i in images]
        )
        batch = to_input(torch.from_numpy(pixels).permute(0, 3, 1, 2))
        embeddings = self.model(batch.to(self.device)).float().cpu().numpy()
        labels, scores, _ = predict(embeddings, self.prototypes, self.prototype_labels)
        return list(zip(labels, scores))


__all__ = [
    "EmbeddingNet",
    "augment",
    "read_rows",
    "SiameseClassifier",
    "build_prototypes",
    "contrastive_loss",
    "crop_cache",
    "embed",
    "load_config",
    "sample_pairs",
    "set_seed",
]
