"""Train a one-class YOLO detector from a Track E detection YAML config."""

from __future__ import annotations

import argparse
from pathlib import Path

from hieroglyph.detection.yolo_runner import train_yolo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        type=Path,
        help="Path to detection YAML config (e.g. configs/detection/yolo26s_baseline.yaml)",
    )
    args = parser.parse_args()
    best_pt = train_yolo(args.config)
    print(f"Training complete. Best weights saved to: {best_pt}")


if __name__ == "__main__":
    main()
