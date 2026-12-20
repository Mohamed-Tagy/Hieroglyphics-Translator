"""Run SAHI sliced YOLO inference and save COCO-format predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hieroglyph.detection.sahi_infer import (
    default_sliced_output_path,
    predict_sliced_coco,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Path to YOLO weights (.pt)")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--slice-size", type=int, default=1024)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--slice-imgsz", type=int, default=512)
    parser.add_argument("--postprocess-type", default="GREEDYNMM")
    parser.add_argument("--match-metric", default="IOU")
    parser.add_argument("--match-threshold", type=float, default=0.5)
    parser.add_argument("--full-page-pass", action="store_true")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--max-det", type=int, default=3000)
    parser.add_argument(
        "--per-call-max-det",
        type=int,
        default=3000,
        help=(
            "max_det passed to each model.predict call (per slice). Default 3000. "
            "SAHI previously did not pass it, so Ultralytics default 1000 applied per slice."
        ),
    )
    parser.add_argument(
        "--per-call-iou",
        type=float,
        default=0.7,
        help=(
            "NMS iou passed to each model.predict call (per slice). Default 0.7. "
            "SAHI previously did not pass iou, so Ultralytics default 0.5 applied per slice."
        ),
    )
    parser.add_argument(
        "--allow-silent-postprocess",
        action="store_true",
        help=(
            "Allow SAHI to silently replace GREEDYNMM/IOS with NMS/IOU when conf < 0.1. "
            "By default (force_postprocess_type=True) the requested postprocess is used."
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.split == "test" and not args.allow_test:
        parser.error("--split test requires --allow-test")

    output = args.output or default_sliced_output_path(
        "yolo26s", args.slice_size, args.overlap, args.split
    )
    if args.split == "test" and output.exists():
        print(f"Error: refusing to overwrite existing test output: {output}", file=sys.stderr)
        raise SystemExit(1)

    preds, meta = predict_sliced_coco(
        weights_path=args.weights,
        split=args.split,
        slice_size=args.slice_size,
        overlap=args.overlap,
        slice_imgsz=args.slice_imgsz,
        postprocess_type=args.postprocess_type,
        match_metric=args.match_metric,
        match_threshold=args.match_threshold,
        full_page_pass=args.full_page_pass,
        conf=args.conf,
        max_det=args.max_det,
        per_call_max_det=args.per_call_max_det,
        per_call_iou=args.per_call_iou,
        allow_test=args.allow_test,
        output_path=output,
        force_postprocess_type=not args.allow_silent_postprocess,
    )
    print(
        f"Saved {len(preds)} SAHI predictions on '{args.split}' "
        f"({meta['runtime_per_page_sec']}s/page) to: {output}"
    )
    print(
        f"postprocess: requested={meta['requested_postprocess_type']}/{meta['requested_match_metric']} "
        f"effective={meta['effective_postprocess_type']}/{meta['effective_match_metric']} "
        f"(force_postprocess_type={meta['force_postprocess_type']})"
    )


if __name__ == "__main__":
    main()
