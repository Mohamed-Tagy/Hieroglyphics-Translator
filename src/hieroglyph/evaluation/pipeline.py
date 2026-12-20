"""Score pipeline prediction files: picture in, labelled boxes out.

A pipeline file ``pipe_<detector>_<classifier>.json`` lists the boxes a detector
found on the pages of one split, each with the Gardiner code a classifier gave
it. The score is the end-to-end F1 of GUIDELINES.md section 6: a predicted box
counts only if it overlaps a true box at IoU 0.5 or more and has the right code.

How one file is scored:

1. True boxes are split in two. *Scorable* boxes have a code with at least one
   training example. The others (``UNKNOWN``, or a class without training
   examples) are *ignored*, as in the ``main`` group of the classifier scores.
2. Predicted boxes are paired with scorable true boxes, one to one, by overlap
   only. The code plays no part in the pairing. The pairing is Track E's
   ``match_predictions_to_gt``: as many pairs as possible, then the largest
   total overlap.
3. A pair with the right code is a true positive.
4. A predicted box left without a partner is paired, by the same rule, with the
   ignored true boxes. If it finds one it is dropped: it is not a false alarm.
5. Every other predicted box is a false positive, and every scorable true box
   that is not a true positive is a false negative. A well-placed box with the
   wrong code is therefore both.

Next to the end-to-end numbers the table gives the detector on its own
(``det_*``: a pair counts whatever its code) and the share of pairs with the
right code (``label_accuracy``), so that
``recall = det_recall * label_accuracy``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from hieroglyph.data.labels import UNKNOWN
from hieroglyph.pipeline.matching import match_predictions_to_gt
from hieroglyph.pipeline.schema import Detection
from hieroglyph.utils import paths

IOU_THRESHOLD = 0.5
PIPELINE_NAME = re.compile(r"^pipe_([a-z0-9.\-]+)_([a-z0-9.\-]+)\.json$")
REQUIRED_KEYS = ["image_id", "category_id", "bbox", "score", "label"]

COUNT_COLUMNS = [
    "n_true",
    "n_true_ignored",
    "n_pred",
    "n_pred_ignored",
    "n_matched",
    "tp",
    "fp",
    "fn",
]
SCORE_NAMES = [
    "precision",
    "recall",
    "f1",
    "det_precision",
    "det_recall",
    "det_f1",
    "label_accuracy",
]
SCORE_COLUMNS = ["subset", "n_pages"] + COUNT_COLUMNS + SCORE_NAMES
RUN_COLUMNS = ["run", "detector", "classifier"] + SCORE_COLUMNS


@dataclass(frozen=True)
class TrueBox:
    """One annotated sign on a page. ``bbox_xywh`` is left, top, width, height."""

    annotation_id: int
    image_id: int
    bbox_xywh: tuple[float, float, float, float]
    label: str
    crop_id: str


def parse_pipeline_name(file_name: str) -> dict:
    """Split ``pipe_<detector>_<classifier>.json`` into its two names.

    Each name uses lower-case letters, digits, dots and hyphens, and no underscore.
    """
    match = PIPELINE_NAME.match(file_name)
    if match is None or file_name.endswith(".meta.json"):
        raise ValueError(
            "the file name must be pipe_<detector>_<classifier>.json, with lower-case "
            "letters, digits, dots and hyphens in each name and no underscore"
        )
    return {"detector": match.group(1), "classifier": match.group(2)}


def load_pages(split: str = "test", path: Path | None = None) -> dict:
    """Read the COCO file of the pages of one split, ``data/splits/pages_<split>.json``."""
    path = path or paths.splits_dir() / f"pages_{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_page_sources(path: Path | None = None) -> dict[int, str]:
    """Map every ``image_id`` of ``data/splits/pages.csv`` to its source."""
    path = path or paths.splits_dir() / "pages.csv"
    pages = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {int(image_id): source for image_id, source in zip(pages["image_id"], pages["source"])}


def true_boxes(pages: dict) -> list[TrueBox]:
    """Turn the annotations of a COCO pages file into ``TrueBox`` objects."""
    return [
        TrueBox(
            annotation_id=int(a["id"]),
            image_id=int(a["image_id"]),
            bbox_xywh=tuple(float(v) for v in a["bbox"]),
            label=str(a["label"]),
            crop_id=str(a["crop_id"]),
        )
        for a in pages["annotations"]
    ]


def read_pipeline_predictions(path: Path) -> object:
    """Read a pipeline file. The content is checked by ``check_pipeline_predictions``."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_pipeline_predictions(
    predictions: object, image_ids: Iterable[int], labels: Iterable[str], split: str = "test"
) -> None:
    """Raise ``ValueError`` if a pipeline file breaks the contract.

    ``image_ids`` are the pages of the split the file was made for, and
    ``labels`` the codes of ``labels.json``. A file may hold no box at all.
    """
    if not isinstance(predictions, list):
        raise ValueError("the file must hold a list of boxes")
    image_ids, labels = set(image_ids), set(labels)
    for position, box in enumerate(predictions):
        where = f"box {position}"
        if not isinstance(box, dict):
            raise ValueError(f"{where} is not an object with fields")
        for key in REQUIRED_KEYS:
            if key not in box:
                raise ValueError(f"{where} has no field '{key}'")
        if box["image_id"] not in image_ids:
            raise ValueError(
                f"{where}: image_id {box['image_id']} is not a page of the {split} split"
            )
        if box["category_id"] != 1:
            raise ValueError(f"{where}: category_id must be 1, found {box['category_id']}")
        bbox = box["bbox"]
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(_is_number(v) for v in bbox)):
            raise ValueError(f"{where}: bbox must be four numbers (left, top, width, height)")
        if bbox[2] <= 0 or bbox[3] <= 0:
            raise ValueError(f"{where}: bbox must have a positive width and height, found {bbox}")
        if not (_is_number(box["score"]) and 0 <= box["score"] <= 1):
            raise ValueError(
                f"{where}: score must be a number between 0 and 1, found {box['score']}"
            )
        if box["label"] not in labels:
            raise ValueError(f"{where}: label '{box['label']}' is not in labels.json")


def count_boxes(
    predictions: list[dict],
    truth: list[TrueBox],
    trained: Iterable[str],
    iou_threshold: float = IOU_THRESHOLD,
) -> dict[str, int]:
    """Pair predicted and true boxes and count the outcomes.

    ``trained`` holds the codes that have at least one training example. Returns
    the counts named in ``COUNT_COLUMNS``. See the module docstring for the rules.
    """
    trained = set(trained)
    scorable = [t for t in truth if t.label != UNKNOWN and t.label in trained]
    ignored = [t for t in truth if not (t.label != UNKNOWN and t.label in trained)]

    detections = [
        Detection(
            image_id=int(box["image_id"]),
            detection_id=f"p{position}",
            bbox_xywh=tuple(float(v) for v in box["bbox"]),
            confidence=float(box["score"]),
        )
        for position, box in enumerate(predictions)
    ]
    predicted_label = {f"p{position}": box["label"] for position, box in enumerate(predictions)}
    true_label = {t.annotation_id: t.label for t in scorable}

    # Step 2 and 3: pair with the scorable true boxes, then look at the codes.
    first = match_predictions_to_gt(detections, scorable, iou_threshold=iou_threshold)
    tp = sum(
        predicted_label[m.detection_id] == true_label[m.gt_annotation_id] for m in first.matches
    )

    # Step 4: a box without a partner that sits on an ignored true box is dropped.
    left_over = [d for d in detections if d.detection_id in first.fp_detection_ids]
    second = match_predictions_to_gt(left_over, ignored, iou_threshold=iou_threshold)

    n_pred = len(detections) - len(second.matches)
    return {
        "n_true": len(scorable),
        "n_true_ignored": len(ignored),
        "n_pred": n_pred,
        "n_pred_ignored": len(second.matches),
        "n_matched": len(first.matches),
        "tp": tp,
        "fp": n_pred - tp,
        "fn": len(scorable) - tp,
    }


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def scores_from_box_counts(counts: dict[str, int]) -> dict[str, float]:
    """Compute precision, recall and F1 from the counts of ``count_boxes``.

    F1 is ``2 * tp / (n_pred + n_true)``, which equals the usual
    ``2 * precision * recall / (precision + recall)``. A score whose
    denominator is zero is ``nan``.
    """
    n_true, n_pred, matched, tp = (counts[k] for k in ["n_true", "n_pred", "n_matched", "tp"])
    return {
        "precision": _ratio(tp, n_pred),
        "recall": _ratio(tp, n_true),
        "f1": _ratio(2 * tp, n_pred + n_true),
        "det_precision": _ratio(matched, n_pred),
        "det_recall": _ratio(matched, n_true),
        "det_f1": _ratio(2 * matched, n_pred + n_true),
        "label_accuracy": _ratio(tp, matched),
    }


def score_pipeline_run(
    predictions: list[dict],
    truth: list[TrueBox],
    trained: Iterable[str],
    sources: dict[int, str],
) -> pd.DataFrame:
    """Score one checked pipeline file. Returns one row per subset.

    ``sources`` maps the ``image_id`` of every page of the split to its source.
    The subsets are ``main`` (all pages) and ``source_<name>`` (the pages of one
    source).
    """
    trained = set(trained)
    subsets = {"main": set(sources)}
    for source in sorted(set(sources.values())):
        subsets[f"source_{source}"] = {i for i, s in sources.items() if s == source}

    rows = []
    for name, pages in subsets.items():
        counts = count_boxes(
            [box for box in predictions if box["image_id"] in pages],
            [t for t in truth if t.image_id in pages],
            trained,
        )
        rows.append(
            {"subset": name, "n_pages": len(pages), **counts, **scores_from_box_counts(counts)}
        )
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def score_pipeline_folder(
    folder: Path,
    pages: dict,
    trained: Iterable[str],
    labels: Iterable[str],
    sources: dict[int, str],
    split: str = "test",
) -> pd.DataFrame:
    """Check and score every ``pipe_*.json`` file in a folder.

    ``pages`` is the COCO pages file of the split the files were made for.
    ``sources`` may cover the pages of every split; only those of ``pages`` are
    used. Files named ``*.meta.json`` are notes and are skipped. The first file
    that breaks the contract stops everything, with its name in the message.
    """
    labels, trained = list(labels), set(trained)
    truth = true_boxes(pages)
    image_ids = {int(image["id"]) for image in pages["images"]}
    sources = {image_id: sources[image_id] for image_id in sorted(image_ids)}

    tables = []
    for path in sorted(Path(folder).glob("pipe_*.json")):
        if path.name.endswith(".meta.json"):
            continue
        try:
            run = parse_pipeline_name(path.name)
            predictions = read_pipeline_predictions(path)
            check_pipeline_predictions(predictions, image_ids, labels, split)
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error
        scores = score_pipeline_run(predictions, truth, trained, sources)
        scores.insert(0, "run", path.stem)
        scores.insert(1, "detector", run["detector"])
        scores.insert(2, "classifier", run["classifier"])
        tables.append(scores)
    if not tables:
        return pd.DataFrame(columns=RUN_COLUMNS)
    return pd.concat(tables, ignore_index=True)
