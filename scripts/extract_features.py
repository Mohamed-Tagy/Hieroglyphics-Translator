"""Run every crop through a frozen DINOv2 network and save the features.

    python scripts/extract_features.py --config configs/transformer/dinov2-small.yaml

Output, in data/processed/features/<name>/ (not in Git):
    cls.npy          one row per crop: the summary token of the network
    patch_mean.npy   one row per crop: the average of the patch tokens
    crop_ids.txt     the crop ID of each row
    meta.json        the settings and library versions that produced the files
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import time
from datetime import date
from pathlib import Path

import pandas as pd
import torch
import transformers

from hieroglyph.classification.transformer.features import (
    extract_features,
    load_backbone,
    load_config,
    save_features,
)
from hieroglyph.utils.paths import features_dir, processed_dir, splits_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    crops_file = splits_dir() / "crops.csv"
    crops = pd.read_csv(crops_file, dtype=str, keep_default_na=False)
    paths = [processed_dir() / "crops" / path for path in crops["path"]]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise SystemExit(
            f"{len(missing)} crop images are missing, for example {missing[0]}. "
            "Build the dataset first (data/README.md)."
        )

    print(f"{len(paths)} crops, model {config['model']}, device {args.device}")
    model = load_backbone(config["model"], config["revision"], args.device)
    started = time.time()
    features = extract_features(
        model,
        paths,
        image_size=config["image_size"],
        resize_mode=config["resize_mode"],
        batch_size=config["batch_size"],
        device=args.device,
        progress=True,
    )
    seconds = round(time.time() - started, 1)

    meta = {
        **config,
        "crops_csv_sha256": hashlib.sha256(crops_file.read_bytes()).hexdigest(),
        "date": date.today().isoformat(),
        "device": args.device,
        "seconds": seconds,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    out = features_dir() / config["name"]
    save_features(out, crops["crop_id"].tolist(), features, meta)
    print(f"Saved {features['cls'].shape} features to {out} in {seconds} s")


if __name__ == "__main__":
    main()
