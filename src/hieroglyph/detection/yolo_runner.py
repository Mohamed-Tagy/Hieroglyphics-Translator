"""Training and unsliced COCO inference for Track E one-class YOLO."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from hieroglyph.detection.yolo_data import build_yolo_dataset, get_sign_category_id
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


def get_train_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract training settings, supporting both nested and legacy flat configs."""
    section = cfg.get("train")
    src = section if isinstance(section, dict) else cfg
    return {
        "imgsz": int(src.get("imgsz", 512)),
        "batch": int(src.get("batch", 1)),
        "epochs": int(src.get("epochs", 50)),
        "patience": int(src.get("patience", 15)),
        "seed": int(src.get("seed", 0)),
        "workers": int(src.get("workers", 0)),
        "mosaic": float(src.get("mosaic", 0.0)),
        "max_det": int(src.get("max_det", 1000)),
        "nbs": int(src.get("nbs", 64)),
        "deterministic": bool(src.get("deterministic", True)),
    }


def get_inference_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract inference settings, supporting both nested and legacy flat configs."""
    section = cfg.get("inference")
    src = section if isinstance(section, dict) else cfg
    return {
        "imgsz": int(src.get("imgsz", 512)),
        "conf": float(src.get("conf", 0.25)),
        "map_conf": float(src.get("map_conf", 0.001)),
        "max_det": int(src.get("max_det", 1000)),
        "map_max_det": int(src.get("map_max_det", src.get("max_det", 3000))),
        "iou": float(src.get("iou", 0.7)),
    }


def select_inference_conf(inf_cfg: dict[str, Any], mode: str = "map") -> float:
    """Select confidence threshold explicitly by inference mode ('map' or 'demo')."""
    if mode == "map":
        return float(inf_cfg.get("map_conf", 0.001))
    if mode == "demo":
        return float(inf_cfg.get("conf", 0.25))
    raise ValueError(f"Unknown inference mode '{mode}'; expected 'map' or 'demo'")


def read_data_version(s_dir: Path | None = None) -> str | None:
    """Read data_tag from splits/summary.json if available, else return None."""
    summary_path = (s_dir or splits_dir()) / "summary.json"
    if not summary_path.is_file():
        return None
    try:
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
    except Exception:
        return None
    tag = summary.get("data_tag")
    return str(tag) if tag else None


def build_coco_predictions(
    xyxy_boxes: Iterable[Iterable[float]],
    scores: Iterable[float],
    image_id: int,
    category_id: int,
) -> list[dict[str, Any]]:
    """Build and validate COCO prediction records from xyxy boxes and scores."""
    records: list[dict[str, Any]] = []
    for box, score in zip(xyxy_boxes, scores):
        x1, y1, x2, y2 = (float(v) for v in box)
        s = float(score)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2, s)):
            raise ValueError(
                f"Non-finite prediction values for image_id={image_id}: box={box}, score={score}"
            )
        if not (0.0 <= s <= 1.0):
            raise ValueError(
                f"Prediction score out of [0, 1] for image_id={image_id}: {s}"
            )
        w = x2 - x1
        h = y2 - y1
        if w <= 0.0 or h <= 0.0:
            continue
        records.append(
            {
                "image_id": int(image_id),
                "category_id": int(category_id),
                "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                "score": round(s, 6),
            }
        )
    return records


def train_yolo(
    config_path: Path,
    *,
    project_dir: Path | None = None,
    run_name: str | None = None,
) -> Path:
    """Train a one-class YOLO detector from a YAML config and return best.pt."""
    cfg = load_detection_config(config_path)
    train_cfg = get_train_config(cfg)
    seed = int(train_cfg["seed"])
    set_seed(seed)

    yolo_dir = data_dir() / "interim" / "yolo"
    dataset_yaml, _ = build_yolo_dataset(output_dir=yolo_dir, splits=("train", "val"))

    models_root = project_dir or (REPO_ROOT / "models" / "yolo")
    models_root.mkdir(parents=True, exist_ok=True)

    model_name = str(cfg["model"])
    local_weights = REPO_ROOT / "models" / model_name
    weights_arg = str(local_weights) if local_weights.is_file() else model_name

    resolved_run_name = run_name or str(cfg.get("run_name", config_path.stem))
    model = YOLO(weights_arg)
    model.train(
        data=str(dataset_yaml),
        imgsz=train_cfg["imgsz"],
        batch=train_cfg["batch"],
        epochs=train_cfg["epochs"],
        patience=train_cfg["patience"],
        seed=seed,
        workers=train_cfg["workers"],
        mosaic=train_cfg["mosaic"],
        max_det=train_cfg["max_det"],
        nbs=train_cfg["nbs"],
        deterministic=train_cfg["deterministic"],
        project=str(models_root),
        name=resolved_run_name,
        exist_ok=True,
    )

    best_pt = models_root / resolved_run_name / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected trained weights at {best_pt}")
    return best_pt


def predict_unsliced_coco(
    weights_path: Path,
    split: str = "val",
    conf: float = 0.001,
    imgsz: int = 512,
    max_det: int = 1000,
    output_path: Path | None = None,
    *,
    iou: float = 0.7,
    mode: str = "map",
    model_name: str | None = None,
    seed: int | None = None,
    allow_test: bool = False,
) -> list[dict[str, Any]]:
    """Run unsliced YOLO inference on a COCO page split and save COCO predictions."""
    if split == "test" and not allow_test:
        raise ValueError(
            "Refusing to run inference on 'test' split without explicit allow_test=True"
        )
    if split == "test" and output_path is not None and output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing test prediction file: {output_path}"
        )

    coco_path = splits_dir() / f"pages_{split}.json"
    with coco_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    category_id = get_sign_category_id(coco, source_name=coco_path.name)
    pages_root = processed_dir() / "pages"
    model = YOLO(str(weights_path))

    predictions: list[dict[str, Any]] = []
    num_pages_hit_max_det = 0
    for img in coco["images"]:
        img_path = pages_root / img["file_name"]
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing page image: {img_path}")

        res_list = model.predict(
            source=str(img_path),
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            verbose=False,
        )
        res = res_list[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue

        if len(res.boxes) >= max_det:
            num_pages_hit_max_det += 1

        xyxy = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        predictions.extend(
            build_coco_predictions(
                xyxy_boxes=xyxy,
                scores=scores,
                image_id=int(img["id"]),
                category_id=category_id,
            )
        )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(predictions, f)

        meta_path = output_path.with_suffix(".meta.json")
        meta = {
            "weights_path": str(weights_path.resolve()),
            "model": model_name,
            "split": split,
            "mode": mode,
            "conf": float(conf),
            "iou": float(iou),
            "max_det": int(max_det),
            "imgsz": int(imgsz),
            "seed": int(seed) if seed is not None else None,
            "num_predictions": len(predictions),
            "num_pages_hit_max_det": num_pages_hit_max_det,
            "data_version": read_data_version(),
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    return predictions


def default_unsliced_output_path(model_tag: str, split: str) -> Path:
    """Return standard prediction output path under results/predictions/."""
    return results_dir() / "predictions" / f"det_{model_tag}_unsliced-{split}.json"
