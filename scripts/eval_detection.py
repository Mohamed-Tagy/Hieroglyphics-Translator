"""Evaluate COCO detection predictions using pycocotools and operating-point F1."""

from __future__ import annotations

import argparse
from pathlib import Path

from hieroglyph.detection.coco_eval import STAT_LABELS, evaluate_coco_predictions


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Path to COCO predictions JSON")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true", help="Required for test split")
    parser.add_argument("--output", type=Path, default=None, help="Optional metrics JSON path")
    args = parser.parse_args(argv)

    if args.split == "test" and not args.allow_test:
        parser.error("--split test requires --allow-test")

    report = evaluate_coco_predictions(
        args.predictions,
        split=args.split,
        allow_test=args.allow_test,
        output_path=args.output,
    )

    if report["cap_warning"]:
        print(
            f"WARNING: max_predictions_per_image ({report['max_predictions_per_image']}) "
            f"exceeds maxDets[-1] ({report['maxDets'][-1]}); COCOeval truncates excess detections!"
        )
    print(f"Total predictions: {report['total_predictions']} | max/img: {report['max_predictions_per_image']} | pages at cap: {report['pages_at_max_dets_cap']}")
    for key, desc in STAT_LABELS:
        print(f"  {key:10s} = {report['coco_metrics'][key]:.4f}  ({desc})")
    best = report["f1_optimal_operating_point"]
    print(f"F1-optimal threshold: {best['threshold']} -> P={best['precision']:.4f}, R={best['recall']:.4f}, F1={best['f1']:.4f}")


if __name__ == "__main__":
    main()
