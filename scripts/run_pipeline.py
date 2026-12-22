"""Label the boxes of a detector with a classifier and write pipeline files.

Usage:
    python scripts/run_pipeline.py --config configs/transformer/pipe_contour-baseline_dinov2-small-linear.yaml
    python scripts/run_pipeline.py --config <config> --validation-only

For the validation pages and then the test pages, the script reads the detector
file named in the config, keeps the boxes with ``score >= min_score``, cuts each
box out of its page, classifies it with the classifier the config names
(``classifier_kind``: ``linear``, ``finetuned`` or ``hog-svm``), and writes

* ``results/predictions/validation/pipe_<detector>_<classifier>.json`` and
* ``results/predictions/pipe_<detector>_<classifier>.json``,

each with a ``.meta.json`` note next to it. ``python scripts/score_predictions.py``
turns them into scores. ``--validation-only`` stops before the test pages; use it
while ``min_score`` is still being chosen. A config whose detector has no file
for the test pages is run on the validation pages only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hieroglyph.classification.transformer.classifier import DinoClassifier
from hieroglyph.classification.transformer.pipeline_file import (
    config_splits,
    label_boxes,
    load_config,
    pipeline_file_name,
)
from hieroglyph.evaluation.pipeline import check_pipeline_predictions, load_pages
from hieroglyph.evaluation.scoring import load_labels
from hieroglyph.utils import paths

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_classifier(kind: str, device: str | None):
    """Return an unloaded classifier of the kind a config names.

    Every kind has ``load(checkpoint_path)`` and ``predict(images)`` (GUIDELINES.md
    section 6). HOG with the SVM runs on the CPU and takes no device.
    """
    if kind == "linear":
        return DinoClassifier(device=device)
    if kind == "finetuned":
        from hieroglyph.classification.transformer.finetune import FineTunedDinoClassifier

        return FineTunedDinoClassifier(device=device)
    from hieroglyph.classification.classical.classical_hog_adapter import ClassicalHOGAdapter

    return ClassicalHOGAdapter()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--device", default=None, help="cuda or cpu; default: cuda if there is one")
    args = parser.parse_args()

    config = load_config(args.config)
    file_name = pipeline_file_name(config)
    labels = load_labels()
    classifier = build_classifier(config["classifier_kind"], args.device)
    classifier.load(REPO_ROOT / config["checkpoint"])

    for split in ["val"] if args.validation_only else config_splits(config):
        pages = load_pages(split)
        page_files = {
            int(image["id"]): paths.processed_dir() / "pages" / image["file_name"]
            for image in pages["images"]
        }
        detections = json.loads(
            (REPO_ROOT / config["detections"][split]).read_text(encoding="utf-8")
        )
        boxes, counts = label_boxes(detections, page_files, classifier, config["min_score"])
        check_pipeline_predictions(boxes, page_files, labels, split)

        folder = paths.results_dir() / "predictions" / ("validation" if split == "val" else "")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / file_name).write_text(json.dumps(boxes), encoding="utf-8")
        note = {"split": split, **config, **counts, "num_pages": len(page_files)}
        note_name = file_name.replace(".json", ".meta.json")
        (folder / note_name).write_text(json.dumps(note, indent=2), encoding="utf-8")
        print(f"{split}: {counts} -> {folder / file_name}")


if __name__ == "__main__":
    main()
