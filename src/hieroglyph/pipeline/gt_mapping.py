"""Validation ground-truth mapping (Track E, validation-only).

Maps each annotation in ``pages_val.json`` to its ``crops.csv`` row (via the
shared ``crop_id``) and to the ``labels.json`` vocabulary. The annotation
carries the authoritative page-coordinate box (``bbox`` xywh) and the Gardiner
``label``; ``crops.csv`` carries the crop image path and the same label.

This module is deterministic, read-only, and validation-only. It never touches
the test split. It reports unmatched / duplicate / invalid / UNKNOWN records
instead of guessing.

Mapping keys and relationships
-----------------------------
``pages_val.json`` annotation : ``id``, ``image_id``, ``bbox`` (xywh, page px),
    ``crop_id``, ``label`` (Gardiner or UNKNOWN), ``category_id`` (always 1).
``crops.csv`` row             : ``crop_id`` (key), ``path`` (image under
    ``data/processed/crops/``), ``label``, ``page_id``, ``split``, ...
``labels.json``               : Gardiner string -> integer index (classes only;
    ``UNKNOWN`` is intentionally absent).

An annotation is "matched" when its ``crop_id`` exists exactly once in
``crops.csv``. Its label is "usable" when it is a known class in ``labels.json``
or the explicit ``UNKNOWN`` sentinel. Everything else is reported, not repaired.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from hieroglyph.data.labels import UNKNOWN
from hieroglyph.pipeline.schema import MappingReport
from hieroglyph.utils import paths


@dataclass(frozen=True)
class GtRecord:
    """One mapped validation annotation (ground truth)."""

    annotation_id: int
    image_id: int
    crop_id: str
    page_id: str
    bbox_xywh: tuple[float, float, float, float]
    label: str  # cleaned Gardiner code, or UNKNOWN
    label_known: bool  # True if in labels.json or == UNKNOWN sentinel
    crop_path: str | None  # relative path under data/processed/crops/
    note: str = ""


def _load_pages_val(path: Path | None = None) -> dict[str, Any]:
    path = path or (paths.splits_dir() / "pages_val.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_crops(path: Path | None = None) -> pd.DataFrame:
    path = path or (paths.splits_dir() / "crops.csv")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _load_labels(path: Path | None = None) -> dict[str, int]:
    path = path or (paths.splits_dir() / "labels.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _bbox_xywh(annotation: dict[str, Any]) -> tuple[float, float, float, float]:
    bbox = annotation["bbox"]
    if len(bbox) != 4:
        raise ValueError(f"annotation {annotation.get('id')} bbox not length 4: {bbox}")
    x, y, w, h = (float(v) for v in bbox)
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"annotation {annotation.get('id')} non-positive size: {bbox}")
    return (x, y, w, h)


def build_validation_mapping(
    pages_val_path: Path | None = None,
    crops_path: Path | None = None,
    labels_path: Path | None = None,
    crops_root: Path | None = None,
) -> tuple[list[GtRecord], MappingReport]:
    """Build the deterministic validation ground-truth mapping.

    Returns the list of mapped records and a :class:`MappingReport`. Never
    raises on data problems; it records them in the report so callers can
    decide. This is validation-only and read-only.
    """
    pages_val = _load_pages_val(pages_val_path)
    crops = _load_crops(crops_path)
    labels = _load_labels(labels_path)
    root = crops_root or (paths.processed_dir() / "crops")

    # Index crops.csv by crop_id, detecting duplicates.
    crops_by_id: dict[str, pd.Series] = {}
    duplicate_crop_ids: set[str] = set()
    for _, row in crops.iterrows():
        cid = row["crop_id"]
        if cid in crops_by_id:
            duplicate_crop_ids.add(cid)
        else:
            crops_by_id[cid] = row

    # Valid class labels = keys of labels.json. UNKNOWN is the sentinel, not a class.
    valid_classes = set(labels.keys())

    # image_id -> (width, height, file_name) for bounds checking
    image_meta = {im["id"]: im for im in pages_val.get("images", [])}

    report = MappingReport(n_annotations=len(pages_val.get("annotations", [])))
    records: list[GtRecord] = []

    for ann in pages_val.get("annotations", []):
        crop_id = ann.get("crop_id")
        label = ann.get("label", UNKNOWN)
        note_parts: list[str] = []

        # duplicate annotation crop_id?
        if crop_id is None or crop_id == "":
            report.n_unmatched += 1
            note_parts.append("missing_crop_id")
            continue
        if crop_id in duplicate_crop_ids:
            report.n_duplicate_crop_id += 1
            note_parts.append("duplicate_crop_id_in_crops_csv")

        row = crops_by_id.get(crop_id)
        if row is None:
            report.n_unmatched += 1
            note_parts.append("crop_id_not_in_crops_csv")
            continue

        # label handling
        if label == UNKNOWN:
            report.n_unknown_label += 1
            label_known = True  # sentinel is handled explicitly, not a class
        elif label in valid_classes:
            label_known = True
        else:
            report.n_invalid_label += 1
            label_known = False
            note_parts.append("label_not_in_labels_json")

        # image / crop-file presence
        image = image_meta.get(ann.get("image_id"))
        if image is None:
            report.n_missing_image += 1
            note_parts.append("image_id_not_in_pages_val")
        crop_path = row.get("path")
        if crop_path:
            if not (root / crop_path).exists():
                report.n_missing_crop_file += 1
                note_parts.append("crop_file_missing")

        try:
            bbox = _bbox_xywh(ann)
        except ValueError:
            report.n_unmatched += 1
            note_parts.append("invalid_bbox")
            continue

        records.append(
            GtRecord(
                annotation_id=int(ann["id"]),
                image_id=int(ann["image_id"]),
                crop_id=crop_id,
                page_id=str(row.get("page_id", "")),
                bbox_xywh=bbox,
                label=label,
                label_known=label_known,
                crop_path=crop_path,
                note="+".join(note_parts),
            )
        )

    report.n_matched = len(records)
    report.n_unmatched = report.n_annotations - report.n_matched
    return records, report


def gt_records_to_frame(records: list[GtRecord]) -> "pd.DataFrame":
    """Render mapped records as a DataFrame (same columns as the contract)."""
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "annotation_id": r.annotation_id,
                "image_id": r.image_id,
                "crop_id": r.crop_id,
                "page_id": r.page_id,
                "bbox_x": r.bbox_xywh[0],
                "bbox_y": r.bbox_xywh[1],
                "bbox_w": r.bbox_xywh[2],
                "bbox_h": r.bbox_xywh[3],
                "label": r.label,
                "label_known": r.label_known,
                "crop_path": r.crop_path,
                "note": r.note,
            }
            for r in records
        ]
    )