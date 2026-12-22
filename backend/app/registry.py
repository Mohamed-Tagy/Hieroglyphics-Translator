import hashlib
import json
import os
import csv
from typing import Any, Callable

from PIL import Image

from .config import REVISION, RUNTIME, THRESHOLDS, Settings
from .schemas import Health, ModelOption, Models
from .services import APIError, load_glossary


def load_hog(settings: Settings) -> Any:
    """Load the trusted P1 seed-0 HOG model through its existing adapter."""
    from hieroglyph.classification.classical.classical_hog_adapter import ClassicalHOGAdapter

    adapter = ClassicalHOGAdapter(checkpoint=settings.hog, labels=settings.labels).load()
    if len(adapter.classes) != 751 or adapter.meta["seed"] != 0:
        raise ValueError("wrong HOG checkpoint")
    return adapter


def load_dino(settings: Settings) -> Any:
    """Verify the packaged checkpoint and offline backbone before loading."""
    if not settings.dino.is_file() or not settings.mapping.is_file():
        raise FileNotFoundError("DINO checkpoint or mapping missing")
    with settings.dino.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "cef9f9be49ec42ba576145733af41ca46360600c5c46e3254fc2a65c0b792bd0":
        raise ValueError("DINO checkpoint checksum mismatch")
    snapshot = settings.hf_home / "hub/models--facebook--dinov2-small/snapshots" / REVISION
    if not all(
        (snapshot / name).is_file()
        for name in ("config.json", "model.safetensors", "preprocessor_config.json")
    ):
        raise FileNotFoundError("DINOv2 cache incomplete")
    from hieroglyph.classification.transformer.fine_tuned_adapter import FineTunedDinoAdapter

    return FineTunedDinoAdapter(
        device=settings.device,
        batch_size=16,
        checkpoint=settings.dino,
        class_mapping=settings.mapping,
        labels=settings.labels,
    ).load()


def load_contour(settings: Settings) -> Callable[[Image.Image], list[dict]]:
    """Return an in-memory detector using the committed contour configuration."""
    import numpy as np
    import yaml
    from hieroglyph.detection.contours import ContourDetectorConfig, detect_signs_on_image
    from hieroglyph.utils.paths import REPO_ROOT

    with (REPO_ROOT / "configs/detection/contour_baseline.yaml").open() as stream:
        config = ContourDetectorConfig.from_dict(yaml.safe_load(stream)["detector"])

    def detect(image):
        boxes, scores = detect_signs_on_image(np.asarray(image.convert("L")), config)
        return [
            {"image_id": 1, "category_id": 1, "bbox": list(map(float, box)), "score": float(score)}
            for box, score in zip(boxes, scores)
        ]

    return detect


def load_yolo(settings: Settings) -> Callable[[Image.Image], list[dict]]:
    """Return the frozen plain YOLO detector only after checksum verification."""
    import yaml
    from hieroglyph.utils.paths import REPO_ROOT

    with (REPO_ROOT / "configs/detection/frozen_detection.yaml").open() as stream:
        config = yaml.safe_load(stream)
    if not settings.yolo.is_file():
        raise FileNotFoundError("frozen YOLO checkpoint missing")
    with settings.yolo.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != config["checkpoints"]["seed1"]["sha256"]:
        raise ValueError("frozen YOLO checkpoint checksum mismatch")
    from ultralytics import YOLO

    model = YOLO(str(settings.yolo))

    def detect(image):
        result = model.predict(
            image,
            imgsz=768,
            iou=0.5,
            max_det=3000,
            conf=0.001,
            device=settings.device,
            save=False,
            verbose=False,
        )[0]
        return [
            {
                "image_id": 1,
                "category_id": 1,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score),
            }
            for (x1, y1, x2, y2), score in zip(
                result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()
            )
        ]

    return detect


LOADERS = {"hog-svm": load_hog, "dino-ft": load_dino, "contour": load_contour, "yolo": load_yolo}


class Registry:
    """Load independent components once, exposing safe capability states."""

    def __init__(self, settings: Settings, loaders=None):
        self.settings = settings
        self.loaders = LOADERS if loaders is None else loaders
        self.components = {}
        self.options = {}
        self.labels = set()
        self.glossary = {}

    def load(self) -> None:
        self.components.clear()
        self.options.clear()
        self.glossary.clear()
        # Set before any model imports, since the HF library reads these at import time.
        os.environ["HF_HOME"] = str(self.settings.hf_home)
        os.environ["HF_HUB_CACHE"] = str(self.settings.hf_home / "hub")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ.setdefault("YOLO_CONFIG_DIR", str(RUNTIME / "ultralytics"))
        self.labels = set(json.loads(self.settings.labels.read_text(encoding="utf-8")))
        for name in LOADERS:
            reason = None
            try:
                self.components[name] = self.loaders[name](self.settings)
            except Exception as exc:
                reason = (
                    "Required local artifact or cache is missing."
                    if isinstance(exc, FileNotFoundError)
                    else f"Component failed to load ({type(exc).__name__})."
                )
            ready = name in self.components
            self.options[name] = ModelOption(
                id=name,
                available=ready,
                reason=reason,
                device=(
                    ("cpu" if name in ("hog-svm", "contour") else self.settings.device)
                    if ready
                    else None
                ),
                top5_available=False,
                default_threshold=THRESHOLDS.get(name),
            )
        try:
            self.glossary = load_glossary(self.settings.glossary, self.labels)
        except (OSError, ValueError, csv.Error):
            pass

    def models(self) -> Models:
        return Models(
            classifiers=[self.options[n] for n in ("hog-svm", "dino-ft")],
            detectors=[self.options[n] for n in ("contour", "yolo")],
            glossary_available=bool(self.glossary),
        )

    def health(self) -> Health:
        crop = any(n in self.components for n in ("hog-svm", "dino-ft"))
        page = crop and any(n in self.components for n in ("contour", "yolo"))
        return Health(
            status="ready" if len(self.components) == 4 else "degraded" if crop else "unavailable",
            crop_ready=crop,
            page_ready=page,
        )

    def require(self, name: str) -> Any:
        if name not in self.components:
            raise APIError(503, "model_unavailable", "Selected model is unavailable.")
        return self.components[name]
