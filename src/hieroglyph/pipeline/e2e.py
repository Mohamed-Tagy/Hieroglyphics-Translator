"""End-to-end hieroglyph recognition pipeline: page -> detect -> crop -> classify.

Flow (GUIDELINES section 6 shape, implemented over the Track E primitives)::

    full page image
      -> frozen detector (Track E) boxes (COCO xywh, original page coords)
      -> one crop per detection (clipped to the page for extraction ONLY;
         the original box is preserved on the record)
      -> classifier adapter (Track D fine-tuned DINOv2 by default, or none)
      -> structured per-detection output

Design rules enforced here (see the task's strict rules):

* Every detector prediction gets exactly one output row. Nothing is silently
  discarded. A detection that cannot yield a usable crop keeps its row with an
  explicit ``status``/``reason`` (``missing_page``, ``invalid_box``, ...).
* Original detector coordinates and detection confidence are preserved
  separately from the extraction-time clipped box and any classifier score.
  Detection confidence and classifier probability are never combined.
* If the selected classifier is unavailable/blocked, the pipeline raises an
  actionable error (or, when ``classifier="none"`` is requested, runs
  detection-only). It never silently falls back to another classifier and never
  fabricates labels/scores.
* Tracks A/B/C are represented as explicitly unavailable unless real artifacts
  are supplied; no placeholder adapters are created.
* Loading is lazy: the classifier is imported/loaded only when a classifier is
  actually selected and needed.

The classifier is any object with the shared interface ``load(path)`` and
``predict(images) -> list[(label, score)]``. The Track D adapter
(:class:`~hieroglyph.classification.transformer.fine_tuned_adapter.FineTunedDinoAdapter`)
conforms to it.

This module does no model download and no inference by itself; it orchestrates
callers that supply a detector and (optionally) a loaded classifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from PIL import Image

from hieroglyph.pipeline.crop_extract import extract_crops
from hieroglyph.pipeline.schema import Detection

__all__ = [
    "DetectionResult",
    "PipelineOutput",
    "run_pipeline",
    "DETECTION_ONLY",
]


# Status tokens for a single detection's output row.
STATUS_OK = "ok"                       # detected + cropped + (classified or detection-only)
STATUS_NO_CLASSIFIER = "detection_only"  # detection kept; classifier disabled by request
STATUS_CLASSIFIER_ERROR = "classifier_error"
STATUS_MISSING_PAGE = "missing_page"
STATUS_INVALID_BOX = "invalid_box"


@dataclass
class DetectionResult:
    """Structured output for ONE detector prediction.

    Preserves the original detector box/confidence and, when classification
    ran, the predicted code and its separate score. ``status`` explains why a
    prediction is or is not present; ``reason`` is a human-readable cause.
    """

    image_id: int
    detection_id: str
    # Original detector geometry (unchanged from the detector output).
    bbox_xywh: tuple[float, float, float, float]
    detection_confidence: float
    # Extraction-time geometry (clipped to the page) -- differs from the above
    # only when the box extended past the page boundary.
    clipped_bbox_xywh: tuple[float, float, float, float] | None = None
    crop_status: str = "ok"
    crop_reason: str | None = None
    # Classification (only when a classifier ran and produced an answer).
    predicted_label: str | None = None
    classifier_score: float | None = None
    classifier_name: str | None = None
    status: str = STATUS_OK
    reason: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def classified(self) -> bool:
        return self.predicted_label is not None

    @property
    def detection_only(self) -> bool:
        return self.status == STATUS_NO_CLASSIFIER


@dataclass
class PipelineOutput:
    """The full output of one pipeline run over a set of pages."""

    rows: list[DetectionResult]
    classifier_name: str | None
    classification_enabled: bool
    # Aggregates for quick, honest reporting (no fabricated metrics).
    n_detections: int
    n_crops_ok: int
    n_classified: int
    n_detection_only: int
    n_with_errors: int
    extra: dict[str, Any] = field(default_factory=dict)


def _build_detections(
    records: Iterable[dict],
) -> tuple[list[Detection], list[str]]:
    """Convert COCO-style prediction records to ``Detection`` objects.

    Records need ``bbox`` (xywh) and ``score``; ``image_id`` is taken from the
    record. Returns the detections and any per-record error strings (invalid
    records are kept out of ``detections`` but reported, not dropped silently).
    """
    from hieroglyph.pipeline.crop_extract import detections_from_coco

    detections: list[Detection] = []
    errors: list[str] = []
    good_records: list[dict] = []
    for position, rec in enumerate(records):
        try:
            bbox = rec["bbox"]
            if len(bbox) != 4:
                raise ValueError("bbox not length 4")
            if float(bbox[2]) <= 0 or float(bbox[3]) <= 0:
                raise ValueError("non-positive width/height")
            if "image_id" not in rec or rec["image_id"] is None:
                raise ValueError("missing image_id")
            good_records.append(rec)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"record {position}: {exc}")
    detections = detections_from_coco(good_records)
    return detections, errors


def run_pipeline(
    page_images: dict[int, Image.Image],
    detection_records: Iterable[dict],
    *,
    classifier: Any | None = None,
    classifier_name: str | None = None,
    classifier_loaded: bool = False,
) -> PipelineOutput:
    """Run the full flow over in-memory page images.

    Parameters
    ----------
    page_images:
        ``image_id -> PIL.Image`` for the pages to process.
    detection_records:
        Detector output records (``image_id``, ``bbox`` xywh, ``score``).
    classifier:
        A loaded classifier exposing ``predict(images) -> list[(label, score)]``,
        or ``None`` for detection-only. When ``None``, the run is detection-only
        and every row is labelled accordingly (no classifier is selected).
    classifier_name:
        Human-readable name recorded in the output (e.g. ``"dino-ft"``).
    classifier_loaded:
        Whether ``classifier`` is a genuinely loaded model. If a classifier is
        supplied but not marked loaded, this is treated as unavailable and an
        actionable error is raised by the caller-facing helper
        :func:`require_classifier`; here we simply do not classify.

    Returns
    -------
    PipelineOutput
        One ``DetectionResult`` per input detection (plus per-record errors
        recorded in ``extra["rejected_records"]`` on the output; rejected input
        records never become rows and are reported, not silently dropped).

    Raises
    ------
    ValueError
        If a classifier is supplied but not loaded, or if the classifier
        returns a malformed result, so nothing is silently fabricated.
    """
    detections, rejected = _build_detections(detection_records)
    rows: list[DetectionResult] = []

    # Extract crops (one per detection). extract_crops preserves the original
    # box in Crop.bbox_xywh and reports the clipped box in extra["clipped_box"].
    crops = extract_crops(detections, page_images)

    crop_by_det = {crop.detection_id: crop for crop in crops}

    classification_enabled = classifier is not None

    # Batch the usable crops through the classifier once, preserving order.
    classified_by_crop: dict[str, tuple[str, float]] = {}
    if classification_enabled:
        if not classifier_loaded:
            raise ValueError(
                "a classifier was supplied but is not loaded; load it before "
                "running the pipeline (no inference without a loaded model)"
            )
        usable = [
            crop
            for crop in crops
            if crop.status == "ok" and isinstance(crop.crop_ref, Image.Image)
        ]
        if usable:
            answers = classifier.predict([crop.crop_ref for crop in usable])
            if len(answers) != len(usable):
                raise ValueError(
                    "classifier returned a different number of answers than crops"
                )
            for crop, (label, score) in zip(usable, answers):
                if not isinstance(label, str):
                    raise ValueError(
                        f"classifier returned a non-string label for {crop.crop_id}"
                    )
                if not (isinstance(score, (int, float)) and 0.0 <= float(score) <= 1.0):
                    raise ValueError(
                        f"classifier returned an out-of-range score for {crop.crop_id}"
                    )
                classified_by_crop[crop.crop_id] = (label, float(score))

    for det in detections:
        crop = crop_by_det.get(det.detection_id)
        row = DetectionResult(
            image_id=det.image_id,
            detection_id=det.detection_id,
            bbox_xywh=tuple(float(v) for v in det.bbox_xywh),
            detection_confidence=float(det.confidence),
            classifier_name=classifier_name if classification_enabled else None,
        )
        if crop is None:
            row.status = STATUS_MISSING_PAGE
            row.reason = "no crop record for detection"
            rows.append(row)
            continue

        # Preserve original (already on the row) and expose clipped box.
        clipped = crop.extra.get("clipped_box")
        row.clipped_bbox_xywh = tuple(float(v) for v in clipped) if clipped else None

        if crop.status != "ok":
            # The crop itself is the problem; report it precisely and keep the
            # detection's original coordinates intact. No silent discard.
            row.crop_status = crop.status
            row.crop_reason = crop.error
            if crop.status == "missing_page":
                row.status = STATUS_MISSING_PAGE
            else:
                row.status = STATUS_INVALID_BOX
            row.reason = crop.error or crop.status
            rows.append(row)
            continue

        # Crop ok.
        if not classification_enabled:
            row.status = STATUS_NO_CLASSIFIER
            row.reason = "classifier disabled (detection-only)"
            rows.append(row)
            continue

        answer = classified_by_crop.get(crop.crop_id)
        if answer is None:
            # Crop was ok but not classified (should not happen when enabled);
            # report explicitly rather than fabricate.
            row.status = STATUS_CLASSIFIER_ERROR
            row.reason = "no classifier answer for a usable crop"
            rows.append(row)
            continue

        label, score = answer
        row.predicted_label = label
        row.classifier_score = score
        row.status = STATUS_OK
        row.reason = None
        rows.append(row)

    # Surface any rejected input records without dropping them from the report.
    n_errors = sum(1 for r in rows if r.status not in (STATUS_OK, STATUS_NO_CLASSIFIER))

    return PipelineOutput(
        rows=rows,
        classifier_name=classifier_name if classification_enabled else None,
        classification_enabled=classification_enabled,
        n_detections=len(detections),
        n_crops_ok=sum(1 for r in rows if r.crop_status == "ok"),
        n_classified=sum(1 for r in rows if r.classified),
        n_detection_only=sum(1 for r in rows if r.detection_only),
        n_with_errors=n_errors + len(rejected),
        extra={"rejected_records": rejected},
    )


def require_classifier(
    classifier: Any | None, *, classifier_name: str, available: bool
) -> Any:
    """Return a loaded classifier or raise an actionable error.

    Tracks A/B/C are ``available=False`` until real artifacts exist; passing
    them here must raise, never silently substitute another classifier.
    """
    if not available:
        raise RuntimeError(
            f"classifier {classifier_name!r} is UNAVAILABLE: its trained artifacts "
            "are not present. Supply real artifacts, or run with "
            "classifier='none' for detection-only. No fallback was applied."
        )
    if classifier is None:
        raise RuntimeError(
            f"classifier {classifier_name!r} was not loaded; call load() first"
        )
    return classifier