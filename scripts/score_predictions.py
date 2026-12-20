"""Score every classifier and pipeline prediction file and write the score tables.

Usage:
    python scripts/score_predictions.py
    python scripts/score_predictions.py --split val
    python scripts/score_predictions.py --predictions some/folder --out other/folder

Reads ``results/predictions/*.csv`` and writes two files to ``results/metrics/``:

* ``classification_runs.csv``: one row per run and group of test signs.
* ``classification_summary.csv``: the same, averaged over the seeds of a model.

With ``--split val`` it scores validation predictions instead, by the same rules:
it reads ``results/predictions/validation/*.csv`` and writes the two files to
``results/metrics/validation/``. Those numbers are for choosing settings. They
are not results of the report.

If the folder also holds pipeline files (``pipe_<detector>_<classifier>.json``),
their end-to-end scores are written to ``pipeline_runs.csv`` in the same place.
The rules are in ``src/hieroglyph/evaluation/pipeline.py``.

A file that breaks the contract of GUIDELINES.md section 6 stops the script
with a message that names the file. Nothing is written in that case.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hieroglyph.evaluation.pipeline import load_page_sources, load_pages, score_pipeline_folder
from hieroglyph.evaluation.scoring import (
    load_crops,
    load_labels,
    score_folder,
    summarise_runs,
    training_counts,
)
from hieroglyph.utils import paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    # Validation files live one folder down, so they can never be mixed with test files.
    sub = "validation" if args.split == "val" else ""
    args.predictions = args.predictions or paths.results_dir() / "predictions" / sub
    args.out = args.out or paths.results_dir() / "metrics" / sub

    crops, labels = load_crops(), load_labels()
    try:
        runs = score_folder(args.predictions, crops, labels, args.split)
        # A sign can be labelled right only if its class has a P1 training example.
        pipeline = score_pipeline_folder(
            args.predictions,
            load_pages(args.split),
            training_counts(crops, "p1"),
            labels,
            load_page_sources(),
            args.split,
        )
    except ValueError as error:
        raise SystemExit(f"Not scored. {error}")
    if runs.empty:
        raise SystemExit(f"No prediction files (*.csv) in {args.predictions}")

    args.out.mkdir(parents=True, exist_ok=True)
    summary = summarise_runs(runs)
    runs.to_csv(args.out / "classification_runs.csv", index=False, float_format="%.6f")
    summary.to_csv(args.out / "classification_summary.csv", index=False, float_format="%.6f")

    main_rows = summary[summary["subset"] == "main"]
    columns = ["track", "model", "protocol", "n_seeds", "n_signs"]
    columns += ["top1_mean", "macro_f1_mean", "balanced_accuracy_mean"]
    print(main_rows[columns].to_string(index=False, float_format="%.4f"))
    print(f"\n{runs['run'].nunique()} run(s) scored on the {args.split} split.")
    if not pipeline.empty:
        pipeline.to_csv(args.out / "pipeline_runs.csv", index=False, float_format="%.6f")
        columns = ["detector", "classifier", "n_true", "n_pred", "tp", "precision", "recall", "f1"]
        print()
        print(
            pipeline[pipeline["subset"] == "main"][columns].to_string(
                index=False, float_format="%.4f"
            )
        )
        print(f"\n{pipeline['run'].nunique()} pipeline file(s) scored on the {args.split} split.")
    print(f"Tables written to {args.out}")


if __name__ == "__main__":
    main()
