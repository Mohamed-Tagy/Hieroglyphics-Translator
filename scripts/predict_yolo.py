"""Run unsliced YOLO inference and save COCO-format predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

from hieroglyph.detection.yolo_runner import (
    default_unsliced_output_path,
    load_detection_config,
    predict_unsliced_coco,
)
from hieroglyph.utils.paths import REPO_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        type=Path,
        help="Path to detection YAML config",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="COCO split to run inference on (default: val)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional weights path; defaults to models/yolo/<run_name>/weights/best.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional COCO predictions output JSON path",
    )
    args = parser.parse_args()

    cfg = load_detection_config(args.config)
    run_name = str(cfg.get("run_name", args.config.stem))
    weights = args.weights or (
        REPO_ROOT / "models" / "yolo" / run_name / "weights" / "best.pt"
    )
    model_tag = Path(str(cfg["model"])).stem.replace("_", "-")
    output = args.output or default_unsliced_output_path(model_tag, args.split)

    preds = predict_unsliced_coco(
        weights_path=weights,
        split=args.split,
        conf=float(cfg.get("conf", 0.25)),
        imgsz=int(cfg.get("imgsz", 640)),
        output_path=output,
    )
    print(f"Saved {len(preds)} predictions on '{args.split}' to: {output}")


if __name__ == "__main__":
    main()
