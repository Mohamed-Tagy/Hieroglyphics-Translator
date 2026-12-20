"""Classify crops by their k nearest training signs and write the prediction files.

    python scripts/run_knn.py --config configs/transformer/dinov2-small-knn_p1.yaml
    python scripts/run_knn.py --config <config> --validation-only

Nothing is trained. Every sign is compared with the training signs of the
protocol, using the features saved by scripts/extract_features.py.

Output:
    results/predictions/validation/<run>.csv   predictions for the validation signs
    results/predictions/<run>.csv              predictions for the test signs

With --validation-only the test signs are not touched. Scores come from
scripts/score_predictions.py (add --split val for the validation file).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hieroglyph.classification.transformer.common import (
    load_feature_table,
    run_file_name,
    write_predictions,
)
from hieroglyph.classification.transformer.knn import fit_and_predict, load_config
from hieroglyph.evaluation.scoring import load_crops, load_labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        file_name = run_file_name(config)
        crop_ids, table, _ = load_feature_table(config)
    except ValueError as error:
        raise SystemExit(str(error))

    crops = load_crops()
    splits = ["val"] if args.validation_only else ["val", "test"]
    predictions = fit_and_predict(
        crops, crop_ids, table, config["protocol"], config["k"], config["weighting"], splits
    )
    print(f"k = {config['k']}, {config['weighting']} votes ({config['protocol']})")
    for path in write_predictions(predictions, crops, config["protocol"], file_name, load_labels()):
        print(f"predictions written to {path}")


if __name__ == "__main__":
    main()
