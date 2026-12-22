from typing import Literal
from pydantic import BaseModel, Field

Classifier = Literal["hog-svm", "dino-ft"]
Detector = Literal["contour", "yolo"]
Box = tuple[float, float, float, float]


class ErrorDetail(BaseModel):
    code: str
    message: str


class Error(BaseModel):
    error: ErrorDetail


class Health(BaseModel):
    status: Literal["ready", "degraded", "unavailable"]
    crop_ready: bool
    page_ready: bool


class ModelOption(BaseModel):
    id: str
    available: bool
    reason: str | None
    device: str | None
    top5_available: bool
    default_threshold: float | None


class Models(BaseModel):
    classifiers: list[ModelOption]
    detectors: list[ModelOption]
    glossary_available: bool


class ImageSize(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class GlossaryEntry(BaseModel):
    label: str
    codepoint: str
    description: str
    function: str
    sound: str
    source: str


class Prediction(BaseModel):
    image_size: ImageSize
    classifier: Classifier
    latency_ms: float = Field(ge=0)
    disclaimer: str


class CropResult(Prediction):
    predicted_label: str
    classifier_score: float = Field(ge=0, le=1)
    glossary: GlossaryEntry | None
    top5: list[str] | None


class DetectionRow(BaseModel):
    id: str
    bbox_xywh: Box
    clipped_bbox_xywh: Box | None
    detection_confidence: float = Field(ge=0, le=1)
    predicted_label: str | None
    classifier_score: float | None = Field(ge=0, le=1)
    status: Literal["ok", "invalid_box", "missing_page", "classifier_error", "detection_only"]
    reason: str | None
    glossary: GlossaryEntry | None


class PageResult(Prediction):
    detector: Detector
    conf_threshold: float = Field(ge=0.001, le=1)
    total_detections: int = Field(ge=0)
    total_classified: int = Field(ge=0)
    total_errors: int = Field(ge=0)
    rejected_count: int = Field(ge=0)
    detections: list[DetectionRow]
