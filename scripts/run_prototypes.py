"""Classify crops by their nearest prototype and write the prediction files.

    python scripts/run_prototypes.py --config configs/transformer/dinov2-small-proto_p1.yaml
    python scripts/run_prototypes.py --config <config> --validation-only

Nothing is trained. The prototypes are built from the training signs of the
protocol, using the features saved by scripts/extract_features.py.

Output:
    results/predictions/validation/<run>.csv   predictions for the validation signs
    results/predictions/<run>.csv              predictions for the test signs
    models/transformer/<run>.npz               the prototypes (not in Git)

With --validation-only the test signs are not touched and only the first file
is written. Use it while choosing settings. Scores come from
scripts/score_predictions.py (add --split val for the validation file).
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from hieroglyph.classification.transformer.features import load_features
from hieroglyph.classification.transformer.prototypes import (
    fit_and_predict,
    load_config,
    run_file_name,
    save_prototypes,
)
from hieroglyph.evaluation.predictions import check_predictions
from hieroglyph.evaluation.scoring import expected_crop_ids, load_crops, load_labels
from hieroglyph.utils.paths import features_dir, models_dir, results_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    file_name = run_file_name(config)
    protocol = config["protocol"]

    crop_ids, features, feature_meta = load_features(features_dir() / config["features"])
    if config["table"] not in features:
        raise SystemExit(f"table must be one of {sorted(features)}, not {config['table']}")
    if feature_meta.get("data_tag") != config["data_tag"]:
        raise SystemExit(
            f"the features were made for {feature_meta.get('data_tag')}, "
            f"the config asks for {config['data_tag']}"
        )

    crops = load_crops()
    splits = ["val"] if args.validation_only else ["val", "test"]
    prototypes, prototype_labels, predictions = fit_and_predict(
        crops, crop_ids, features[config["table"]], protocol, config["prototype_per"], splits
    )
    print(
        f"{len(prototypes)} prototypes for {len(set(prototype_labels))} classes "
        f"({protocol}, table {config['table']})"
    )

    labels = load_labels()
    folders = {
        "val": results_dir() / "predictions" / "validation",
        "test": results_dir() / "predictions",
    }
    for split, table in predictions.items():
        # The same check the scoring script runs. A wrong file is never written.
        check_predictions(table, expected_crop_ids(crops, protocol, split), labels, split)
        folders[split].mkdir(parents=True, exist_ok=True)
        table.to_csv(folders[split] / file_name, index=False, float_format="%.6f")
        print(f"{len(table)} {split} predictions written to {folders[split] / file_name}")

    meta = {
        **config,
        "date": date.today().isoformat(),
        "feature_settings": {
            key: feature_meta.get(key)
            for key in ["model", "revision", "patch_size", "image_size", "resize_mode"]
        },
    }
    out = models_dir() / "transformer" / file_name.replace(".csv", ".npz")
    save_prototypes(out, prototypes, prototype_labels, meta)
    print(f"Prototypes saved to {out}")


if __name__ == "__main__":
    main()
