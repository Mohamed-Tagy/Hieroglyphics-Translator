"""Turn the boxes of a detector into a pipeline prediction file (Track D).

A detector file lists boxes on pages. This module cuts every box out of its
page, asks a classifier for its Gardiner code, and returns the boxes in the
pipeline format of GUIDELINES.md section 6: the detector's box and score, plus
``label``. The classifier's own confidence is kept in an extra field,
``label_score``.

The classifier can be any object with ``predict(images)`` that returns
``(label, score)`` pairs, so a detector or a classifier of another track can be
used the same way. A config names the kind of classifier in ``classifier_kind``:
the linear layer on frozen DINOv2 (the default), the fine-tuned DINOv2, or
Track A's HOG with an SVM.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from PIL import Image

from hieroglyph.evaluation.pipeline import parse_pipeline_name

CONFIG_KEYS = [
    "track",
    "data_tag",
    "detector",
    "classifier",
    "detections",
    "checkpoint",
    "min_score",
]

# The classifiers a config can ask for. ``scripts/run_pipeline.py`` builds them.
CLASSIFIER_KINDS = ["linear", "finetuned", "hog-svm"]


def load_config(path: Path) -> dict:
    """Read a pipeline config and check that every setting is there."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    missing = [key for key in CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"config is missing: {', '.join(missing)}")
    for key in ["detector", "classifier"]:
        try:
            parse_pipeline_name(f"pipe_{config[key]}_x.json")
        except ValueError:
            raise ValueError(
                f"{key} '{config[key]}' cannot be part of a file name: use lower-case "
                "letters, digits, dots and hyphens, and no underscore"
            ) from None
    config.setdefault("classifier_kind", "linear")
    if config["classifier_kind"] not in CLASSIFIER_KINDS:
        raise ValueError(
            f"classifier_kind '{config['classifier_kind']}' is not one of: "
            f"{', '.join(CLASSIFIER_KINDS)}"
        )
    if "val" not in (config["detections"] or {}):
        raise ValueError("detections needs a file for val: settings are chosen there")
    return config


def config_splits(config: dict) -> list[str]:
    """Return the page splits a config has a detector file for, validation first.

    A detector that was only run on the validation pages gives ``["val"]``.
    """
    return ["val", "test"] if "test" in config["detections"] else ["val"]


def pipeline_file_name(config: dict) -> str:
    """Return ``pipe_<detector>_<classifier>.json`` for a config."""
    name = f"pipe_{config['detector']}_{config['classifier']}.json"
    parse_pipeline_name(name)
    return name


def cut_box(page: Image.Image, bbox: list[float]) -> Image.Image | None:
    """Cut one box (left, top, width, height) out of a page.

    The corners are rounded to whole pixels and clipped to the page, then the
    box is cut with ``page.crop``, the way the dataset crops were cut. Returns
    ``None`` if no pixel of the box is on the page.
    """
    x, y, width, height = bbox
    left, top = max(0, round(x)), max(0, round(y))
    right, bottom = min(page.width, round(x + width)), min(page.height, round(y + height))
    if right <= left or bottom <= top:
        return None
    return page.crop((left, top, right, bottom))


def label_boxes(
    detections: list[dict], pages: dict[int, Path], classifier, min_score: float
) -> tuple[list[dict], dict[str, int]]:
    """Give every detector box with ``score >= min_score`` a Gardiner code.

    ``detections`` are the boxes of a detector file (``image_id``, ``bbox``,
    ``score``). ``pages`` maps each ``image_id`` to the picture file of its
    page. Returns the boxes in the pipeline format, in the order of the
    detector file, and counts of what was left out.
    """
    kept = [box for box in detections if box["score"] >= min_score]
    unknown = sorted({box["image_id"] for box in kept} - set(pages))
    if unknown:
        raise ValueError(f"no page for image_id {unknown[0]}")

    # Cut the boxes page by page, so every page is opened once.
    crops: dict[int, Image.Image] = {}
    for image_id in sorted({box["image_id"] for box in kept}):
        with Image.open(pages[image_id]) as page:
            page.load()
            for position, box in enumerate(kept):
                if box["image_id"] == image_id:
                    crop = cut_box(page, box["bbox"])
                    if crop is not None:
                        crops[position] = crop

    positions = sorted(crops)
    answers = classifier.predict([crops[position] for position in positions])
    labelled = []
    for position, (label, label_score) in zip(positions, answers):
        box = kept[position]
        labelled.append(
            {
                "image_id": box["image_id"],
                "category_id": 1,
                "bbox": box["bbox"],
                "score": box["score"],
                "label": label,
                "label_score": label_score,
            }
        )
    counts = {
        "n_detections": len(detections),
        "n_below_min_score": len(detections) - len(kept),
        "n_off_page": len(kept) - len(labelled),
        "n_written": len(labelled),
    }
    return labelled, counts
