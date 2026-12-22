import csv
from io import BytesIO
import math
import struct
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps, JpegImagePlugin, PngImagePlugin, UnidentifiedImageError

from .config import MAX_BYTES, MAX_PIXELS, THRESHOLDS
from .schemas import CropResult, DetectionRow, GlossaryEntry, ImageSize, PageResult

DISCLAIMER = "Gardiner sign identification only. No sentence translation."


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def decode_image(data: bytes) -> Image.Image:
    """Decode an oriented JPEG or PNG to RGB, with bounded size."""
    if len(data) > MAX_BYTES:
        raise APIError(413, "image_too_large", "Image exceeds 10 MiB.")
    # Explicitly identify common unsupported image containers. Restrict Pillow's
    # decoders to the two formats we accept; third-party plug-ins may import
    # optional packages when probing arbitrary damaged bytes.
    if (
        data.startswith((b"GIF87a", b"GIF89a", b"BM", b"II*\x00", b"MM\x00*"))
        or data[8:12] == b"WEBP"
        or data[4:8] == b"ftyp"
    ):
        raise APIError(415, "unsupported_format", "Use JPEG or PNG.")
    if data.startswith(b"\xff\xd8"):
        decoder = JpegImagePlugin.JpegImageFile
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        decoder = PngImagePlugin.PngImageFile
    else:
        raise APIError(400, "invalid_image", "Image could not be decoded.")
    try:
        with decoder(BytesIO(data)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise APIError(413, "image_too_large", "Image exceeds 16 million pixels.")
            image = ImageOps.exif_transpose(image)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                return Image.alpha_composite(background, rgba).convert("RGB")
            return image.convert("RGB")
    except Image.DecompressionBombError:
        raise APIError(413, "image_too_large", "Image exceeds decoded size limit.")
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        struct.error,
        EOFError,
        IndexError,
        OverflowError,
        TypeError,
    ):
        raise APIError(400, "invalid_image", "Image could not be decoded.")


def load_glossary(path: Path, labels: set[str]) -> dict[str, GlossaryEntry]:
    """Read sourced glossary rows with canonical labels."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {}
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != set(GlossaryEntry.model_fields):
            raise ValueError("invalid glossary columns")
        for row in reader:
            if None in row:
                raise ValueError("invalid glossary row")
            entry = GlossaryEntry(**row)
            if entry.label not in labels or entry.label in rows:
                raise ValueError("invalid glossary labels")
            rows[entry.label] = entry
        if set(rows) != labels:
            raise ValueError("incomplete glossary")
        return rows


def crop_result(data: bytes, classifier: str, registry) -> CropResult:
    start = perf_counter()
    image = decode_image(data)
    adapter = registry.require(classifier)
    answers = adapter.predict([image])
    if len(answers) != 1 or answers[0][0] not in registry.labels:
        raise ValueError("invalid classifier output")
    label, score = answers[0]
    return CropResult(
        image_size=ImageSize(width=image.width, height=image.height),
        classifier=classifier,
        disclaimer=DISCLAIMER,
        predicted_label=label,
        classifier_score=score,
        glossary=registry.glossary.get(label),
        top5=None,
        latency_ms=(perf_counter() - start) * 1000,
    )


def page_result(
    data: bytes, detector: str, classifier: str, threshold: float | None, registry
) -> PageResult:
    from hieroglyph.pipeline.e2e import run_pipeline

    start = perf_counter()
    image = decode_image(data)
    adapter = registry.require(classifier)
    detect = registry.require(detector)
    effective = THRESHOLDS[detector] if threshold is None else threshold
    records = []
    rejected = 0
    for record in detect(image):
        try:
            box = record["bbox"]
            score = float(record["score"])
            if len(box) != 4 or not all(math.isfinite(v) for v in box):
                raise ValueError("bad geometry")
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("bad score")
            if score >= effective:
                records.append(record)
        except (KeyError, TypeError, ValueError):
            rejected += 1

    output = run_pipeline(
        {1: image}, records, classifier=adapter, classifier_name=classifier, classifier_loaded=True
    )
    detections = []
    for row in output.rows:
        if row.predicted_label is not None and row.predicted_label not in registry.labels:
            raise ValueError("invalid classifier label")
        detections.append(
            DetectionRow(
                id=row.detection_id,
                bbox_xywh=row.bbox_xywh,
                clipped_bbox_xywh=row.clipped_bbox_xywh,
                detection_confidence=row.detection_confidence,
                predicted_label=row.predicted_label,
                classifier_score=row.classifier_score,
                status=row.status,
                reason=row.reason,
                glossary=registry.glossary.get(row.predicted_label),
            )
        )
    return PageResult(
        image_size=ImageSize(width=image.width, height=image.height),
        classifier=classifier,
        disclaimer=DISCLAIMER,
        detector=detector,
        conf_threshold=effective,
        total_detections=len(detections),
        total_classified=output.n_classified,
        total_errors=output.n_with_errors + rejected,
        rejected_count=len(output.extra["rejected_records"]) + rejected,
        detections=detections,
        latency_ms=(perf_counter() - start) * 1000,
    )
