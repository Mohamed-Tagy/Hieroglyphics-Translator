"""Training and unsliced COCO inference for Track E one-class YOLO."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from hieroglyph.detection.yolo_data import build_yolo_dataset
from hieroglyph.utils.paths import REPO_ROOT, data_dir, processed_dir, results_dir, splits_dir


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_detection_config(config_path: Path) -> dict[str, Any]:
    """Load a Track E detection YAML config."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_yolo(config_path: Path) -> Path:
    """Train a one-class YOLO detector from a YAML config and return best.pt."""
    cfg = load_detection_config(config_path)
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    yolo_dir = data_dir() / "interim" / "yolo"
    dataset_yaml = yolo_dir / "dataset.yaml"
    if not dataset_yaml.is_file():
        dataset_yaml, _ = build_yolo_dataset(output_dir=yolo_dir, splits=("train", "val"))

    models_root = REPO_ROOT / "models" / "yolo"
    models_root.mkdir(parents=True, exist_ok=True)

    model_name = str(cfg["model"])
    local_weights = REPO_ROOT / "models" / model_name
    weights_arg = str(local_weights) if local_weights.is_file() else model_name

    run_name = str(cfg.get("run_name", config_path.stem))
    model = YOLO(weights_arg)
    model.train(
        data=str(dataset_yaml),
        imgsz=int(cfg.get("imgsz", 640)),
        batch=int(cfg.get("batch", 4)),
        epochs=int(cfg.get("epochs", 50)),
        patience=int(cfg.get("patience", 15)),
        seed=seed,
        workers=int(cfg.get("workers", 2)),
        mosaic=float(cfg.get("mosaic", 1.0)),
        project=str(models_root),
        name=run_name,
        exist_ok=True,
    )

    best_pt = models_root / run_name / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected trained weights at {best_pt}")
    return best_pt


def predict_unsliced_coco(
    weights_path: Path,
    split: str = "val",
    conf: float = 0.25,
    imgsz: int = 640,
    max_det: int = 1000,
    output_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run unsliced YOLO inference on a COCO page split and save COCO predictions."""
    coco_path = splits_dir() / f"pages_{split}.json"
    with coco_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    # Match ground-truth category_id (1 for 'sign').
    category_id = int(coco["categories"][0]["id"])
    pages_root = processed_dir() / "pages"
    model = YOLO(str(weights_path))

    predictions: list[dict[str, Any]] = []
    for img in coco["images"]:
        img_path = pages_root / img["file_name"]
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing page image: {img_path}")

        res_list = model.predict(
            source=str(img_path),
            conf=conf,
            imgsz=imgsz,
            max_det=max_det,
            verbose=False,
        )
        res = res_list[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue

        xyxy = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        for box, score in zip(xyxy, scores):
            x1, y1, x2, y2 = (float(v) for v in box)
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            predictions.append(
                {
                    "image_id": int(img["id"]),
                    "category_id": category_id,
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "score": round(float(score), 6),
                }
            )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(predictions, f)

    return predictions


def default_unsliced_output_path(model_tag: str, split: str) -> Path:
    """Return standard prediction output path under results/predictions/."""
    suffix = "unsliced" if split == "test" else f"unsliced-{split}"
    return results_dir() / "predictions" / f"det_{model_tag}_{suffix}.json"
