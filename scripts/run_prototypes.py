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

from hieroglyph.classification.transformer.common import (
    load_feature_table,
    run_file_name,
    write_predictions,
)
from hieroglyph.classification.transformer.prototypes import (
    fit_and_predict,
    load_config,
    save_prototypes,
)
from hieroglyph.evaluation.scoring import load_crops, load_labels
from hieroglyph.utils.paths import models_dir

FEATURE_SETTINGS = ["model", "revision", "patch_size", "image_size", "resize_mode"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        file_name = run_file_name(config)
        crop_ids, table, feature_meta = load_feature_table(config)
    except ValueError as error:
        raise SystemExit(str(error))

    crops = load_crops()
    splits = ["val"] if args.validation_only else ["val", "test"]
    prototypes, prototype_labels, predictions = fit_and_predict(
        crops, crop_ids, table, config["protocol"], config["prototype_per"], splits
    )
    print(
        f"{len(prototypes)} prototypes for {len(set(prototype_labels))} classes "
        f"({config['protocol']}, table {config['table']})"
    )
    for path in write_predictions(predictions, crops, config["protocol"], file_name, load_labels()):
        print(f"predictions written to {path}")

    meta = {
        **config,
        "date": date.today().isoformat(),
        "feature_settings": {key: feature_meta.get(key) for key in FEATURE_SETTINGS},
    }
    out = models_dir() / "transformer" / file_name.replace(".csv", ".npz")
    save_prototypes(out, prototypes, prototype_labels, meta)
    print(f"Prototypes saved to {out}")


if __name__ == "__main__":
    main()
