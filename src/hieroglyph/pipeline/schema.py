"""Intermediate data contract for the detector-to-crop pipeline (Track E).

This schema is classifier-agnostic. It describes two stages:

1. ``Detection``  -- one box from the frozen detector, in original-page
   pixel coordinates (COCO xywh).
2. ``Crop``       -- one extracted crop, derived from a detection, with a
   stable id and its source-page geometry preserved.

Nothing here knows about classifiers, labels, or model weights. Labels and
crop classification are added later by the adapter layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Detection:
    """One detector box on a page, in original-page pixel coordinates.

    ``bbox_xywh`` is ``[x, y, w, h]`` with the origin at the top-left of the
    page image, matching the frozen detector output (``build_coco_predictions``)
    and the ground-truth COCO boxes.
    """

    image_id: int
    detection_id: str
    bbox_xywh: tuple[float, float, float, float]
    confidence: float
    # Extra source metadata preserved from the detector (e.g. run name, model).
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        x, y, w, h = self.bbox_xywh
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"detection {self.detection_id!r} has non-positive area: {self.bbox_xywh}")
        if not all(map(lambda v: v == v and abs(v) != float("inf"), (x, y, w, h))):
            raise ValueError(f"detection {self.detection_id!r} has non-finite box: {self.bbox_xywh}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"detection {self.detection_id!r} confidence out of [0,1]: {self.confidence}")

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        x, y, w, h = self.bbox_xywh
        return (x, y, x + w, y + h)


@dataclass(frozen=True)
class Crop:
    """One extracted crop derived from a detection.

    Coordinates are the ORIGINAL-page box (``bbox_xywh``). The crop image (or
    its reference) is separate; the class never assumes a particular storage
    form (file path or in-memory image reference).
    """

    crop_id: str
    detection_id: str
    image_id: int
    page_id: str
    bbox_xywh: tuple[float, float, float, float]
    confidence: float
    # A path (str) or an in-memory reference (object); kept opaque.
    crop_ref: Any = None
    status: str = "ok"  # "ok" or an error/status token
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class MappingReport:
    """Statistics from the ground-truth mapping (validation only)."""

    n_annotations: int = 0
    n_matched: int = 0
    n_unmatched: int = 0
    n_unknown_label: int = 0
    n_invalid_label: int = 0
    n_duplicate_crop_id: int = 0
    n_missing_image: int = 0
    n_missing_crop_file: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def reliable(self) -> bool:
        """A mapping is reliable when every annotation matched a crop with a
        usable label and no structural anomalies were found."""
        return (
            self.n_annotations > 0
            and self.n_unmatched == 0
            and self.n_duplicate_crop_id == 0
            and self.n_missing_image == 0
            and self.n_missing_crop_file == 0
        )