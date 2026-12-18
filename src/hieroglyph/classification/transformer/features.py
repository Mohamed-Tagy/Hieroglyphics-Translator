"""Run crops through a frozen DINOv2 network and keep the features on disk.

The network is never trained. Each crop goes through it once, and the numbers
that come out (the features) are saved. The classifiers of Track D (prototypes,
k-nearest neighbours, a linear layer) then work on the saved features, so they
run in seconds and never need the network again.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm

from hieroglyph.classification.transformer.images import RESIZE_MODES, prepare_image

CONFIG_KEYS = [
    "name",
    "data_tag",
    "model",
    "revision",
    "patch_size",
    "image_size",
    "resize_mode",
    "batch_size",
]


def load_config(path: Path) -> dict:
    """Read a feature-extraction config and check that every setting is there."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    missing = [key for key in CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"config is missing: {', '.join(missing)}")
    if config["image_size"] % config["patch_size"] != 0:
        raise ValueError(
            f"image_size must be a multiple of {config['patch_size']}, not {config['image_size']}"
        )
    if config["resize_mode"] not in RESIZE_MODES:
        raise ValueError(f"resize_mode must be one of {RESIZE_MODES}")
    return config


def freeze(model: torch.nn.Module) -> torch.nn.Module:
    """Put a network in evaluation mode and switch off training of every weight."""
    model.eval()
    for weight in model.parameters():
        weight.requires_grad_(False)
    return model


def exact_gpu_arithmetic() -> None:
    """Switch off TF32, a GPU shortcut that trades precision for speed.

    With the shortcut on, the same crop gave slightly different features in a
    batch of 32 than in a batch of 256 (differences up to 0.06). With it off, the
    features no longer depend on the batch size.
    """
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def load_backbone(model_name: str, revision: str, device: str) -> torch.nn.Module:
    """Download (once) and return a frozen DINOv2 network from Hugging Face."""
    from transformers import AutoModel

    exact_gpu_arithmetic()
    model = AutoModel.from_pretrained(model_name, revision=revision)
    return freeze(model).to(device)


def embed_batch(model: torch.nn.Module, batch: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return two feature tables for a batch of prepared images.

    The network turns each image into a row of tokens: first one summary token
    (called CLS), then one token per image patch. ``cls`` is the summary token.
    ``patch_mean`` is the average of the patch tokens. Both have one row per image.
    """
    with torch.inference_mode():
        tokens = model(pixel_values=batch).last_hidden_state
    cls = tokens[:, 0]
    patch_mean = tokens[:, 1:].mean(dim=1)
    return (
        cls.float().cpu().numpy().astype(np.float32),
        patch_mean.float().cpu().numpy().astype(np.float32),
    )


def extract_features(
    model: torch.nn.Module,
    image_paths: list[Path],
    image_size: int,
    resize_mode: str,
    batch_size: int,
    device: str = "cpu",
    progress: bool = False,
) -> dict[str, np.ndarray]:
    """Return ``{"cls": table, "patch_mean": table}`` with one row per image path, in order."""
    cls_parts, patch_parts = [], []
    starts = range(0, len(image_paths), batch_size)
    for start in tqdm(starts, disable=not progress, desc="batches"):
        images = []
        for path in image_paths[start : start + batch_size]:
            with Image.open(path) as image:
                images.append(prepare_image(image, image_size, resize_mode))
        cls, patch_mean = embed_batch(model, torch.stack(images).to(device))
        cls_parts.append(cls)
        patch_parts.append(patch_mean)
    return {"cls": np.concatenate(cls_parts), "patch_mean": np.concatenate(patch_parts)}


def save_features(
    folder: Path, crop_ids: list[str], features: dict[str, np.ndarray], meta: dict
) -> None:
    """Write feature tables, their crop IDs and a description to a folder.

    Files: one ``<name>.npy`` per table, ``crop_ids.txt`` (row order of the tables)
    and ``meta.json`` (the settings that produced them).
    """
    if len(set(crop_ids)) != len(crop_ids):
        raise ValueError("a crop is listed more than once")
    for name, table in features.items():
        if len(table) != len(crop_ids):
            raise ValueError(f"{name} has {len(table)} rows for {len(crop_ids)} crops")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in features.items():
        np.save(folder / f"{name}.npy", table.astype(np.float32))
    (folder / "crop_ids.txt").write_text("\n".join(crop_ids) + "\n", encoding="utf-8")
    first = next(iter(features.values()))
    meta = {
        **meta,
        "tables": sorted(features),
        "n_crops": len(crop_ids),
        "dimension": first.shape[1],
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_features(folder: Path) -> tuple[list[str], dict[str, np.ndarray], dict]:
    """Read back what ``save_features`` wrote: crop IDs, feature tables and the description."""
    folder = Path(folder)
    if not (folder / "meta.json").exists():
        raise FileNotFoundError(f"no features in {folder}. Run scripts/extract_features.py first.")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    crop_ids = (folder / "crop_ids.txt").read_text(encoding="utf-8").split()
    features = {name: np.load(folder / f"{name}.npy") for name in meta["tables"]}
    return crop_ids, features, meta


def select_rows(crop_ids: list[str], table: np.ndarray, wanted: list[str]) -> np.ndarray:
    """Return the rows of a feature table for the wanted crop IDs, in the wanted order."""
    row_of = {crop_id: row for row, crop_id in enumerate(crop_ids)}
    for crop_id in wanted:
        if crop_id not in row_of:
            raise ValueError(f"no features for crop: {crop_id}")
    return table[[row_of[crop_id] for crop_id in wanted]]
