"""Score every classifier prediction file and write the score tables.

Usage:
    python scripts/score_predictions.py
    python scripts/score_predictions.py --predictions some/folder --out other/folder

Reads ``results/predictions/*.csv`` and writes two files to ``results/metrics/``:

* ``classification_runs.csv``: one row per run and group of test signs.
* ``classification_summary.csv``: the same, averaged over the seeds of a model.

A file that breaks the contract of GUIDELINES.md section 6 stops the script
with a message that names the file. Nothing is written in that case.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from hieroglyph.evaluation.scoring import load_crops, load_labels, score_folder, summarise_runs
from hieroglyph.utils import paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, default=paths.results_dir() / "predictions")
    parser.add_argument("--out", type=Path, default=paths.results_dir() / "metrics")
    args = parser.parse_args()

    try:
        runs = score_folder(args.predictions, load_crops(), load_labels())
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
    print(f"\n{runs['run'].nunique()} run(s) scored. Tables written to {args.out}")


if __name__ == "__main__":
    main()
