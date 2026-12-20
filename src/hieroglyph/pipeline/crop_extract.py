"""Detector-to-crop extraction infrastructure (Track E, validation-ready).

Converts detector detections into classifier-ready crop records. This stage is
classifier-agnostic: it only needs page images and detector boxes. It does NOT
run a classifier and does NOT assume any preprocessing beyond an optional,
explicitly-documented resize/normalization hook.

Coordinate rules
----------------
Detector boxes are COCO xywh in ORIGINAL-page pixel coordinates (top-left
origin), the same convention as the ground truth and ``build_coco_predictions``.
The original box is preserved verbatim in every :class:`~hieroglyph.pipeline.schema.Crop`.
Boxes that extend past the page are CLIPPED to the page for extraction, but the
original coordinates remain in ``bbox_xywh`` and the clipped box is reported in
``extra["clipped_box"]``. Zero/negative-area boxes are rejected with
``status != "ok"`` rather than silently dropped.

Stable IDs
----------
``detection_id`` is deterministic from ``(image_id, bbox rounded to 2dp, score
rounded to 6dp)`` so reruns produce the same ids. ``crop_id`` is
``f"crop_{detection_id}"``.
"""

from __future__ import annotations

from PIL import Image
from pathlib import Path
from typing import Iterable, Sequence

from hieroglyph.pipeline.matching import assign_detection_ids
from hieroglyph.pipeline.schema import Crop, Detection
from hieroglyph.utils import paths


def make_detection_id(image_id: int, bbox_xywh: Sequence[float], confidence: float) -> str:
    """Deterministic, stable detection id from its content."""
    x, y, w, h = bbox_xywh
    return f"d{image_id}_{x:.2f}_{y:.2f}_{w:.2f}_{h:.2f}_{confidence:.6f}"


def detections_from_coco(
    records: Iterable[dict],
    *,
    default_image_id: int | None = None,
) -> list[Detection]:
    """Build :class:`Detection` objects from COCO-style prediction records.

    Each record needs ``bbox`` (xywh) and ``score``; ``image_id`` is taken from
    the record or ``default_image_id``. Invalid boxes raise ValueError.
    """
    detections: list[Detection] = []
    for rec in records:
        bbox = rec["bbox"]
        if len(bbox) != 4:
            raise ValueError(f"prediction bbox not length 4: {bbox}")
        score = float(rec.get("score", 0.0))
        image_id_raw = rec.get("image_id", default_image_id)
        if image_id_raw is None:
            raise ValueError(f"prediction missing image_id (and no default): {rec}")
        image_id = int(image_id_raw)
        # Provisional id; final collision-free ids assigned below.
        detections.append(Detection(image_id=image_id, detection_id="", bbox_xywh=tuple(float(v) for v in bbox), confidence=score))
    # Deterministic, collision-free ids (stable per content, suffixed for duplicates).
    return assign_detection_ids(detections)


def _clip_box(
    bbox_xywh: Sequence[float], width: int, height: int
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float] | None]:
    """Clip an xywh box to the page. Returns (clipped_box, original_if_clipped)."""
    x, y, w, h = bbox_xywh
    x1, y1 = x, y
    x2, y2 = x + w, y + h
    cx1, cy1 = max(0.0, x1), max(0.0, y1)
    cx2, cy2 = min(float(width), x2), min(float(height), y2)
    clipped = (cx1, cy1, max(0.0, cx2 - cx1), max(0.0, cy2 - cy1))
    if clipped == (x, y, w, h):
        return clipped, None
    return clipped, (x, y, w, h)


def extract_crops(
    detections: Iterable[Detection],
    pages: dict[int, Image.Image] | dict[int, tuple[int, int]],
    *,
    crop_root: Path | None = None,
    save_crops: bool = False,
    resize: int | None = None,
    normalize: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
) -> list[Crop]:
    """Extract one crop per detection.

    ``pages`` maps ``image_id -> PIL.Image`` or ``image_id -> (width, height)``.
    When PIL images are given and ``save_crops`` is True, crops are written to
    ``crop_root`` (default ``data/processed/crops/_pipeline``) as PNG. When only
    size tuples are given, crops are geometry-only (crop_ref=None).

    ``resize`` optionally resizes the extracted crop; ``normalize`` optionally
    applies ImageNet-style mean/std. Both are documented, optional, and do NOT
    encode any classifier assumption (caller decides).
    """
    detections = list(detections)
    root = crop_root or (paths.processed_dir() / "crops" / "_pipeline")
    if save_crops:
        root.mkdir(parents=True, exist_ok=True)

    crops: list[Crop] = []
    for det in detections:
        base_extra = dict(det.extra)
        page = pages.get(det.image_id)
        if page is None:
            crops.append(
                Crop(
                    crop_id=f"crop_{det.detection_id}",
                    detection_id=det.detection_id,
                    image_id=det.image_id,
                    page_id="",
                    bbox_xywh=det.bbox_xywh,
                    confidence=det.confidence,
                    status="missing_page",
                    error="no page image/size for image_id",
                    extra=base_extra,
                )
            )
            continue

        if isinstance(page, Image.Image):
            width, height = page.size
        else:
            width, height = page

        clipped, original = _clip_box(det.bbox_xywh, width, height)
        if clipped[2] <= 0.0 or clipped[3] <= 0.0:
            crops.append(
                Crop(
                    crop_id=f"crop_{det.detection_id}",
                    detection_id=det.detection_id,
                    image_id=det.image_id,
                    page_id="",
                    bbox_xywh=det.bbox_xywh,
                    confidence=det.confidence,
                    status="invalid_box",
                    error="box has zero area after clipping to page",
                    extra={**base_extra, "clipped_box": clipped, "original_box": original},
                )
            )
            continue

        extra = {**base_extra}
        if original is not None:
            extra["clipped_box"] = clipped
            extra["original_box"] = original

        crop_ref = None
        status = "ok"
        error = None
        if isinstance(page, Image.Image) and (save_crops or True):
            # Extract (optionally resize/normalize) the crop from the page.
            x, y, w, h = clipped
            pixel_box = (int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h)))
            pixel_box = (
                max(0, pixel_box[0]),
                max(0, pixel_box[1]),
                min(page.size[0], pixel_box[2]),
                min(page.size[1], pixel_box[3]),
            )
            if pixel_box[2] <= pixel_box[0] or pixel_box[3] <= pixel_box[1]:
                crops.append(
                    Crop(
                        crop_id=f"crop_{det.detection_id}",
                        detection_id=det.detection_id,
                        image_id=det.image_id,
                        page_id="",
                        bbox_xywh=det.bbox_xywh,
                        confidence=det.confidence,
                        status="invalid_box",
                        error="empty pixel box after rounding",
                        extra=extra,
                    )
                )
                continue
            img = page.crop(pixel_box)
            if resize is not None:
                img = img.resize((resize, resize))
            if normalize is not None:
                mean, std = normalize
                # Apply per-channel normalization to the in-memory RGB image.
                # Not baked into a saved PNG (avoid lossy re-encoding); the
                # caller can post-process a saved crop.
                import numpy as np

                arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
                arr = (arr - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
                img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode="RGB")
                extra["normalized"] = True
            if save_crops:
                out_path = root / f"crop_{det.detection_id}.png"
                img.save(out_path)
                crop_ref = str(out_path)
            else:
                crop_ref = img

        crops.append(
            Crop(
                crop_id=f"crop_{det.detection_id}",
                detection_id=det.detection_id,
                image_id=det.image_id,
                page_id="",
                bbox_xywh=det.bbox_xywh,  # ORIGINAL box preserved
                confidence=det.confidence,
                crop_ref=crop_ref,
                status=status,
                error=error,
                extra=extra,
            )
        )
    return crops