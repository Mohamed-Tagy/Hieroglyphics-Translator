"""Train one linear layer on the saved features and write the prediction files.

    python scripts/run_linear.py --config configs/transformer/dinov2-small-linear_p1.yaml
    python scripts/run_linear.py --config <config> --validation-only

The DINOv2 network stays frozen: only the new layer is trained, on the training
signs of the protocol, once for every seed in the config. It needs the features
saved by scripts/extract_features.py and runs on a CPU in under a minute per seed.

Output, for every seed:
    results/predictions/validation/<run>.csv   predictions for the validation signs
    results/predictions/<run>.csv              predictions for the test signs
    models/transformer/<run>.pt                the trained layer (not in Git)

With --validation-only the test signs are not touched. Scores come from
scripts/score_predictions.py (add --split val for the validation files).
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from hieroglyph.classification.transformer.common import (
    load_feature_table,
    run_file_name,
    write_predictions,
)
from hieroglyph.classification.transformer.linear import (
    fit_and_predict,
    load_config,
    save_linear,
)
from hieroglyph.evaluation.scoring import load_crops, load_labels
from hieroglyph.utils.paths import models_dir

FEATURE_SETTINGS = ["model", "revision", "patch_size", "image_size", "resize_mode"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        file_names = {seed: run_file_name(config, seed) for seed in config["seeds"]}
        crop_ids, table, feature_meta = load_feature_table(config)
    except ValueError as error:
        raise SystemExit(str(error))

    crops = load_crops()
    labels = load_labels()
    splits = ["val"] if args.validation_only else ["val", "test"]
    for seed, file_name in file_names.items():
        model, classes, predictions, losses = fit_and_predict(
            crops, crop_ids, table, config["protocol"], config, seed, splits, args.device
        )
        print(
            f"seed {seed}: {len(classes)} classes, loss {losses[0]:.3f} -> {losses[-1]:.3f} "
            f"after {len(losses)} epochs"
        )
        for path in write_predictions(predictions, crops, config["protocol"], file_name, labels):
            print(f"  predictions written to {path}")
        meta = {
            **config,
            "seed": seed,
            "date": date.today().isoformat(),
            "losses": [round(loss, 5) for loss in losses],
            "feature_settings": {key: feature_meta.get(key) for key in FEATURE_SETTINGS},
        }
        out = models_dir() / "transformer" / file_name.replace(".csv", ".pt")
        save_linear(out, model, classes, meta)
        print(f"  layer saved to {out}")


if __name__ == "__main__":
    main()
