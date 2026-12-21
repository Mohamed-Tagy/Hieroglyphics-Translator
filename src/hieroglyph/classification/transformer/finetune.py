"""Fine-tune DINOv2 on the sign crops: the network itself is trained, not only a layer on top.

The other Track D models keep DINOv2 frozen and work on saved features. Here the
crops go through the network again in every epoch and all of its weights change
a little, so the features themselves adapt to hieroglyphs.

The model is DINOv2, then its summary token scaled to length 1, then one linear
layer. That is exactly the frozen model with the trained linear layer
(``linear.py``), and training starts from that layer, so before the first step
the model already gives the answers of the frozen one.

The interface of GUIDELINES.md section 6 is at the end of the file::

    from hieroglyph.classification.transformer.finetune import FineTunedDinoClassifier

    classifier = FineTunedDinoClassifier().load("models/transformer/d_dinov2-small-ft_p1_seed0.pt")
    pairs = classifier.predict(list_of_pil_images)   # [(label, score), ...]
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable, Sequence

# transformers would otherwise try to fetch optional compiled layers from the
# internet when a network is put in training mode. The plain PyTorch layers are used.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import torch
import torchvision.transforms.functional as TF
import yaml
from PIL import Image
from torchvision.transforms import InterpolationMode

from hieroglyph.classification.transformer import linear
from hieroglyph.classification.transformer.common import rank_classes
from hieroglyph.classification.transformer.images import (
    RESIZE_MODES,
    border_colour,
    pad_to_square,
    prepare_image,
)
from hieroglyph.evaluation.scoring import SPLIT_COLUMN

CONFIG_KEYS = [
    "name",
    "track",
    "protocol",
    "data_tag",
    "seeds",
    "model",
    "revision",
    "image_size",
    "resize_mode",
    "start_from",
    "epochs",
    "batch_size",
    "backbone_learning_rate",
    "head_learning_rate",
    "weight_decay",
    "label_smoothing",
    "warmup_epochs",
    "max_grad_norm",
    "half_precision",
    "augment",
]
AUGMENT_KEYS = ["rotation", "shift", "zoom", "brightness", "contrast"]
# Settings a saved model needs to prepare an image the way its training crops were.
MODEL_KEYS = ["model", "revision", "image_size", "resize_mode", "half_precision"]


def load_config(path: Path) -> dict:
    """Read a fine-tuning config and check that every setting is there."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    missing = [key for key in CONFIG_KEYS if key not in config]
    missing += [
        f"augment.{key}" for key in AUGMENT_KEYS if key not in (config.get("augment") or {})
    ]
    if missing:
        raise ValueError(f"config is missing: {', '.join(missing)}")
    if config["protocol"] not in SPLIT_COLUMN:
        raise ValueError(f"protocol must be p1 or p3, not {config['protocol']}")
    if config["resize_mode"] not in RESIZE_MODES:
        raise ValueError(f"resize_mode must be one of {RESIZE_MODES}")
    return config


def learning_rate_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Return what the learning rate is multiplied by at one training step.

    It rises in a straight line to 1 during the warm-up, so the first steps do not
    damage the pretrained weights. After that it falls along half a cosine wave to
    0 at the last step, so the last epochs only make small corrections.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    done = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * done))


def random_change(image: Image.Image, augment: dict, numbers: Sequence[float]) -> Image.Image:
    """Return a slightly changed copy of a training crop.

    ``numbers`` are six values between 0 and 1. They set, in this order: the turn
    (up to ``rotation`` degrees either way), the shift to the side and up or down
    (up to ``shift`` of the width or height), the zoom (1 minus to 1 plus ``zoom``),
    the brightness and the contrast (1 minus to 1 plus their setting). 0.5 means no
    change. Area that the turn or shift uncovers gets the border colour of the crop.
    There is no mirror flip: some Gardiner codes differ only by the way a sign faces.
    """

    def spread(number: float, width: float) -> float:
        return (2.0 * number - 1.0) * width

    width, height = image.size
    image = TF.affine(
        image,
        angle=spread(numbers[0], augment["rotation"]),
        translate=[
            round(spread(numbers[1], augment["shift"]) * width),
            round(spread(numbers[2], augment["shift"]) * height),
        ],
        scale=1.0 + spread(numbers[3], augment["zoom"]),
        shear=[0.0, 0.0],
        interpolation=InterpolationMode.BICUBIC,
        fill=list(border_colour(image)),
    )
    image = TF.adjust_brightness(image, 1.0 + spread(numbers[4], augment["brightness"]))
    return TF.adjust_contrast(image, 1.0 + spread(numbers[5], augment["contrast"]))


class CropDataset(torch.utils.data.Dataset):
    """Sign crops as network inputs, read from image files.

    Each item is ``(pixels, target)``: a float tensor of shape (3, size, size) and
    the class number. With ``augment`` (the settings of ``random_change``) every
    read of a crop gives a slightly different picture; that is for training only.
    """

    def __init__(
        self,
        files: Sequence[Path],
        targets: Sequence[int],
        image_size: int,
        resize_mode: str,
        augment: dict | None = None,
    ):
        self.files, self.targets = list(files), list(targets)
        self.image_size, self.resize_mode, self.augment = image_size, resize_mode, augment

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.files[index]) as image:
            image = image.convert("RGB")
        if self.augment:
            if self.resize_mode == "pad":
                image = pad_to_square(image)
            image = random_change(image, self.augment, torch.rand(6).tolist())
        return prepare_image(image, self.image_size, self.resize_mode), self.targets[index]


class FineTunedDino(torch.nn.Module):
    """DINOv2, then its summary token scaled to length 1, then one linear layer."""

    def __init__(self, backbone: torch.nn.Module, n_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = torch.nn.Linear(backbone.config.hidden_size, n_classes)

    def embed(self, pixels: torch.Tensor) -> torch.Tensor:
        """Return one feature row of length 1 per image (the summary token)."""
        summary = self.backbone(pixel_values=pixels).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(summary.float(), dim=1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Return one number per class for every image (before the softmax)."""
        return self.head(self.embed(pixels))


def load_pretrained(model_name: str, revision: str) -> torch.nn.Module:
    """Download (once) and return a DINOv2 network from Hugging Face, ready to be trained."""
    from transformers import AutoModel

    return AutoModel.from_pretrained(model_name, revision=revision)


def start_head(model: FineTunedDino, layer_path: Path, classes: Sequence[str]) -> None:
    """Copy the linear layer trained on frozen features into the model.

    A new layer would start with random weights, and its large first errors would
    disturb the pretrained network. With the trained layer the model starts as the
    frozen model and only has to improve on it. ``classes`` must be the classes of
    the layer, in the same order.
    """
    layer, layer_classes, _ = linear.load_linear(layer_path)
    if list(layer_classes) != list(classes):
        raise ValueError(f"{Path(layer_path).name} was trained for other classes")
    model.head.load_state_dict(layer.state_dict())


def _half(device: str, half_precision: bool) -> torch.autocast:
    """16-bit numbers inside the network on a GPU: about twice as fast, half the memory."""
    kind = torch.device(device).type
    return torch.autocast(kind, dtype=torch.bfloat16, enabled=half_precision and kind == "cuda")


def fine_tune(
    model: FineTunedDino,
    loader: torch.utils.data.DataLoader,
    settings: dict,
    device: str,
    validation_score: Callable[[FineTunedDino], float],
    keep: Callable[[FineTunedDino, int], None],
) -> list[dict]:
    """Train every weight of the model and keep the best epoch.

    ``loader`` gives batches of training crops. The loss is cross-entropy with
    label smoothing, the optimiser is AdamW with a small learning rate for the
    pretrained network and a larger one for the linear layer, and the learning
    rate follows ``learning_rate_factor``. After every epoch
    ``validation_score(model)`` is asked for a score on the validation signs;
    ``keep(model, epoch)`` is called when that score beats every earlier epoch.
    Returns one row per epoch (epoch 0 is the score before training).
    """
    model.to(device)
    optimiser = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": settings["backbone_learning_rate"]},
            {"params": model.head.parameters(), "lr": settings["head_learning_rate"]},
        ],
        weight_decay=settings["weight_decay"],
    )
    total_steps = settings["epochs"] * len(loader)
    warmup_steps = settings["warmup_epochs"] * len(loader)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda step: learning_rate_factor(step, warmup_steps, total_steps)
    )

    history = [{"epoch": 0, "score": validation_score(model)}]
    best = float("-inf")
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total, seen = 0.0, 0
        for pixels, targets in loader:
            pixels, targets = pixels.to(device), targets.to(device)
            with _half(device, settings["half_precision"]):
                outputs = model(pixels)
            loss = torch.nn.functional.cross_entropy(
                outputs.float(), targets, label_smoothing=settings["label_smoothing"]
            )
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"])
            optimiser.step()
            schedule.step()
            total += loss.item() * len(targets)
            seen += len(targets)
        score = validation_score(model)
        history.append({"epoch": epoch, "loss": total / seen, "score": score})
        if score > best:
            best = score
            keep(model, epoch)
    return history


def class_probabilities(
    model: FineTunedDino,
    files: Sequence[Path],
    image_size: int,
    resize_mode: str,
    device: str,
    batch_size: int = 256,
    workers: int = 0,
    half_precision: bool = False,
) -> np.ndarray:
    """Return the probability of every class for every crop file, in the order given."""
    data = CropDataset(files, [0] * len(files), image_size, resize_mode)
    loader = torch.utils.data.DataLoader(data, batch_size=batch_size, num_workers=workers)
    model.to(device).eval()
    parts = []
    with torch.inference_mode():
        for pixels, _ in loader:
            with _half(device, half_precision):
                outputs = model(pixels.to(device))
            parts.append(torch.softmax(outputs.float(), dim=1).cpu())
    return torch.cat(parts).numpy()


def save_checkpoint(path: Path, model: FineTunedDino, classes: Sequence[str], meta: dict) -> None:
    """Write the weights of a model, its class names and a description to one file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: weight.detach().cpu() for name, weight in model.state_dict().items()}
    torch.save({"state": state, "classes": list(classes), "meta": meta}, path)


def load_checkpoint(
    path: Path, backbone: torch.nn.Module | None = None
) -> tuple[FineTunedDino, list[str], dict]:
    """Read back what ``save_checkpoint`` wrote.

    ``backbone`` is only for tests. Without it the DINOv2 network named in the
    file is built first, then its weights are replaced by the saved ones.
    """
    saved = torch.load(Path(path), weights_only=True)
    meta = saved["meta"]
    if backbone is None:
        backbone = load_pretrained(meta["model"], meta["revision"])
    model = FineTunedDino(backbone, len(saved["classes"]))
    model.load_state_dict(saved["state"])
    return model.eval(), saved["classes"], meta


class FineTunedDinoClassifier:
    """A fine-tuned DINOv2 for single images (GUIDELINES.md section 6).

    ``device`` is ``cuda`` when a GPU is there, else ``cpu``. ``batch_size`` is how
    many images go through the network at once. ``backbone`` is only for tests.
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
        self.model: FineTunedDino | None = None

    def load(self, checkpoint_path: Path) -> "FineTunedDinoClassifier":
        """Read a checkpoint written by ``scripts/finetune_dinov2.py``. Returns the classifier."""
        self.model, self.classes, self.meta = load_checkpoint(checkpoint_path, self.backbone)
        self.model.to(self.device)
        return self

    def predict(self, images: Sequence[Image.Image]) -> list[tuple[str, float]]:
        """Classify PIL images. Returns one ``(label, probability)`` pair per image, in order."""
        if self.model is None:
            raise RuntimeError("call load(checkpoint_path) first")
        images = list(images)
        if not images:
            return []
        size, mode = self.meta["image_size"], self.meta["resize_mode"]
        parts = []
        with torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                batch = images[start : start + self.batch_size]
                pixels = torch.stack([prepare_image(image, size, mode) for image in batch])
                with _half(self.device, self.meta["half_precision"]):
                    outputs = self.model(pixels.to(self.device))
                parts.append(torch.softmax(outputs.float(), dim=1).cpu())
        labels, scores = rank_classes(torch.cat(parts).numpy(), self.classes, 1)
        return [(str(label), float(score)) for label, score in zip(labels[:, 0], scores[:, 0])]
