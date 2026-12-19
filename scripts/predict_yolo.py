"""Run unsliced YOLO inference and save COCO-format predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hieroglyph.detection.yolo_runner import (
    default_unsliced_output_path,
    get_inference_config,
    get_train_config,
    load_detection_config,
    predict_unsliced_coco,
    select_inference_conf,
)
from hieroglyph.utils.paths import REPO_ROOT


def main(argv: list[str] | None = None) -> None:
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
        "--mode",
        choices=("map", "demo"),
        default="map",
        help="Inference mode: 'map' uses inference.map_conf, 'demo' uses inference.conf (default: map)",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Required explicit flag to permit inference on the held-out test split",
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
    args = parser.parse_args(argv)

    if args.split == "test" and not args.allow_test:
        parser.error("--split test requires explicit --allow-test flag")

    cfg = load_detection_config(args.config)
    train_cfg = get_train_config(cfg)
    inf_cfg = get_inference_config(cfg)
    conf = select_inference_conf(inf_cfg, mode=args.mode)

    run_name = str(cfg.get("run_name", args.config.stem))
    weights = args.weights or (
        REPO_ROOT / "models" / "yolo" / run_name / "weights" / "best.pt"
    )
    model_name = str(cfg["model"])
    model_tag = Path(model_name).stem.replace("_", "-")
    output = args.output or default_unsliced_output_path(model_tag, args.split)

    if args.split == "test" and output.exists():
        print(
            f"Error: refusing to overwrite existing test prediction output: {output}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    max_det = inf_cfg["map_max_det"] if args.mode == "map" else inf_cfg["max_det"]
    preds = predict_unsliced_coco(
        weights_path=weights,
        split=args.split,
        conf=conf,
        imgsz=inf_cfg["imgsz"],
        max_det=max_det,
        iou=inf_cfg["iou"],
        mode=args.mode,
        model_name=model_name,
        seed=train_cfg.get("seed"),
        allow_test=args.allow_test,
        output_path=output,
    )
    print(
        f"Saved {len(preds)} predictions on '{args.split}' (mode={args.mode}, conf={conf}) to: {output}"
    )


if __name__ == "__main__":
    main()
