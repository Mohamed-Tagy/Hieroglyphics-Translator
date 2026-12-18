"""Turn prediction files into the score tables of the report.

One prediction file is one run. For each run the scores are computed on
several groups of test signs ("subsets"):

* ``main``: every test sign whose class has at least one training example.
  ``UNKNOWN`` signs are never scored.
* P1 only, ``source_unas`` / ``source_mmm`` / ``source_meh``: the main signs of
  one source.
* P1 only, ``train_0`` / ``train_1`` / ``train_2-5`` / ``train_6-20`` /
  ``train_>20``: the test signs grouped by how many training examples their
  class has. These five rows are protocol P2. The four groups with training
  examples split the classes of ``main``: each class keeps the recall and F1 it
  has in ``main``, so a wrong prediction on a common sign still lowers the F1
  of the rare class it was mistaken for.
* P3 only, ``style_BAH`` / ``style_STN``: the main signs of one test style.

The rules come from GUIDELINES.md, sections 5 and 6.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import json

import pandas as pd

from hieroglyph.data.build import examples_bin
from hieroglyph.data.labels import UNKNOWN
from hieroglyph.evaluation.metrics import per_class_counts, scores_from_counts
from hieroglyph.evaluation.predictions import check_predictions, parse_run_name, read_predictions
from hieroglyph.utils import paths

METRICS = ["top1", "macro_f1", "balanced_accuracy"]
BINS = ["0", "1", "2-5", "6-20", ">20"]
SCORE_COLUMNS = ["subset", "n_signs", "n_classes"] + METRICS
RUN_COLUMNS = ["run", "track", "model", "protocol", "seed"] + SCORE_COLUMNS

# The column of crops.csv that holds the split of each protocol.
SPLIT_COLUMN = {"p1": "split", "p3": "split_p3"}


def load_crops(path: Path | None = None) -> pd.DataFrame:
    """Read ``data/splits/crops.csv`` with every column as text."""
    path = path or paths.splits_dir() / "crops.csv"
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_labels(path: Path | None = None) -> list[str]:
    """Read the Gardiner codes of ``data/splits/labels.json``."""
    path = path or paths.splits_dir() / "labels.json"
    return list(json.loads(path.read_text(encoding="utf-8")))


def expected_crop_ids(crops: pd.DataFrame, protocol: str, split: str = "test") -> set[str]:
    """Return the crops a prediction file of this protocol must cover.

    ``split`` is ``test`` for the files of the report, or ``val`` for files that
    are only used to choose settings.
    """
    column = SPLIT_COLUMN[protocol]
    return set(crops.loc[crops[column] == split, "crop_id"])


def training_counts(crops: pd.DataFrame, protocol: str) -> dict[str, int]:
    """Count the training examples of each class. ``UNKNOWN`` is not a class."""
    column = SPLIT_COLUMN[protocol]
    train = crops[(crops[column] == "train") & (crops["label"] != UNKNOWN)]
    return train["label"].value_counts().to_dict()


def score_counts(name: str, counts: dict[str, tuple[int, int, int]]) -> dict:
    """Make one row of the score table from per-class counts.

    An empty group keeps its row, without scores.
    """
    n_signs = sum(n_true for n_true, _, _ in counts.values())
    row = {"subset": name, "n_signs": n_signs, "n_classes": len(counts)}
    scores = scores_from_counts(counts) if counts else {metric: float("nan") for metric in METRICS}
    return {**row, **scores}


def score_subset(name: str, rows: pd.DataFrame) -> dict:
    """Score one group of test signs as a test set of its own."""
    if rows.empty:
        return score_counts(name, {})
    return score_counts(name, per_class_counts(list(rows["label"]), list(rows["pred_label"])))


def score_run(
    crops: pd.DataFrame, predictions: pd.DataFrame, protocol: str, split: str = "test"
) -> pd.DataFrame:
    """Score one checked prediction table. Returns one row per subset.

    With ``split="val"`` the validation signs are scored by the same rules.
    """
    column = SPLIT_COLUMN[protocol]
    test = crops[(crops[column] == split) & (crops["label"] != UNKNOWN)]
    test = test.merge(predictions[["crop_id", "pred_label"]], on="crop_id", how="left")

    counts = training_counts(crops, protocol)
    n_train = test["label"].map(counts).fillna(0).astype(int)
    main = test[n_train > 0]

    rows = [score_subset("main", main)]
    if protocol == "p1":
        for source in sorted(test["source"].unique()):
            rows.append(score_subset(f"source_{source}", main[main["source"] == source]))
        # P2. Signs of a class without training examples are a test set of their own.
        rows.append(score_subset("train_0", test[n_train == 0]))
        # The other groups share out the classes of the main scores.
        main_counts = (
            per_class_counts(list(main["label"]), list(main["pred_label"])) if len(main) else {}
        )
        for name in BINS[1:]:
            group = {c: v for c, v in main_counts.items() if examples_bin(counts[c]) == name}
            rows.append(score_counts(f"train_{name}", group))
    else:
        for style in sorted(test["style"].unique()):
            rows.append(score_subset(f"style_{style}", main[main["style"] == style]))
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def score_folder(
    folder: Path, crops: pd.DataFrame, labels: Iterable[str], split: str = "test"
) -> pd.DataFrame:
    """Check and score every ``.csv`` file in a folder of prediction files.

    Returns one row per run and subset. The first file that breaks the
    contract stops everything, with the file name in the error message.
    ``split`` says which crops the files hold: ``test`` or ``val``.
    """
    labels = list(labels)
    tables = []
    for path in sorted(Path(folder).glob("*.csv")):
        try:
            run = parse_run_name(path.name)
            predictions = read_predictions(path)
            expected = expected_crop_ids(crops, run["protocol"], split)
            check_predictions(predictions, expected, labels, split)
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error
        scores = score_run(crops, predictions, run["protocol"], split)
        scores.insert(0, "run", path.stem)
        for position, key in enumerate(["track", "model", "protocol", "seed"], start=1):
            scores.insert(position, key, run[key])
        tables.append(scores)
    if not tables:
        return pd.DataFrame(columns=RUN_COLUMNS)
    return pd.concat(tables, ignore_index=True)


def summarise_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Average the runs of one model over its seeds.

    Returns one row per track, model, protocol and subset, with the number of
    seeds and, for each metric, the mean and the sample standard deviation.
    A model with one run has no standard deviation.
    """
    keys = ["track", "model", "protocol", "subset"]
    grouped = runs.groupby(keys, sort=False)
    summary = grouped.agg(
        n_seeds=("seed", "nunique"), n_signs=("n_signs", "first"), n_classes=("n_classes", "first")
    )
    for metric in METRICS:
        summary[f"{metric}_mean"] = grouped[metric].mean()
        summary[f"{metric}_std"] = grouped[metric].std()
    return summary.reset_index()
