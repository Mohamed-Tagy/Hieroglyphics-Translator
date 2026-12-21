"""Confusion tables: which sign a model takes for which.

A score such as top-1 says how often a model is wrong. A confusion table says
*how* it is wrong: row = the true sign, column = the answer, cell = how many
test signs. With several hundred classes the full table cannot be read, so two
smaller views are offered: by Gardiner category (the letter of the code: all
birds are G, all water and sky signs N) and by a chosen list of signs.

The rows are the test signs of the ``main`` group of the scoring script, so the
counts add up to the number of signs behind the headline scores.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import pandas as pd

from hieroglyph.data.labels import UNKNOWN
from hieroglyph.evaluation.scoring import SPLIT_COLUMN, training_counts

OTHER = "other"


def category_of(label: str) -> str:
    """Return the Gardiner category of a code: its letter part (``G17`` -> ``G``, ``Aa1`` -> ``Aa``)."""
    return "Aa" if label.startswith("Aa") else label[0]


def sort_categories(categories: Sequence[str]) -> list[str]:
    """Order categories as Gardiner's list does: A to Z, then Aa."""
    return sorted(set(categories), key=lambda name: (name == "Aa", name))


def main_pairs(
    crops: pd.DataFrame, predictions: pd.DataFrame, protocol: str, split: str = "test"
) -> pd.DataFrame:
    """Return the true and the predicted code of every sign of the ``main`` group.

    These are the signs of one split whose label is known and whose class has at
    least one training example, as in the scoring script. Columns: ``crop_id``,
    ``label``, ``pred_label``, in the order of ``crops.csv``.
    """
    trained = set(training_counts(crops, protocol))
    rows = crops[
        (crops[SPLIT_COLUMN[protocol]] == split)
        & (crops["label"] != UNKNOWN)
        & crops["label"].isin(trained)
    ]
    answers = predictions.set_index("crop_id")["pred_label"]
    missing = [crop_id for crop_id in rows["crop_id"] if crop_id not in answers.index]
    if missing:
        raise ValueError(f"no prediction for {len(missing)} signs, for example {missing[0]}")
    pairs = rows[["crop_id", "label"]].reset_index(drop=True)
    pairs["pred_label"] = answers.loc[pairs["crop_id"]].to_numpy()
    return pairs


def confusion_table(
    true: Sequence[str], predicted: Sequence[str], names: Sequence[str]
) -> pd.DataFrame:
    """Count how often each true name was answered with each name.

    Rows are the true names and columns the answers, both in the order of
    ``names``. Signs whose true name is not in ``names`` are left out. Answers
    that are not in ``names`` are counted in one extra last column, ``other``,
    which is only added when it is needed.
    """
    names = list(names)
    known = set(names)
    counts = Counter((t, p if p in known else OTHER) for t, p in zip(true, predicted) if t in known)
    columns = names + ([OTHER] if any(p == OTHER for _, p in counts) else [])
    table = pd.DataFrame(0, index=names, columns=columns, dtype=int)
    for (t, p), n in counts.items():
        table.loc[t, p] = n
    return table


def category_confusion(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the confusion table of the Gardiner categories for the output of ``main_pairs``.

    A sign answered with another sign of its own category counts on the diagonal.
    The categories are those of the true signs and of the answers, in Gardiner's order.
    """
    true = [category_of(label) for label in pairs["label"]]
    predicted = [category_of(label) for label in pairs["pred_label"]]
    return confusion_table(true, predicted, sort_categories(true + predicted))


def row_shares(counts: pd.DataFrame) -> pd.DataFrame:
    """Divide every row by its sum: the share of a true name that got each answer.

    A row without signs stays zero.
    """
    totals = counts.sum(axis=1)
    return counts.div(totals.where(totals > 0, 1), axis=0)


def most_confused(
    true: Sequence[str], predicted: Sequence[str], top: int = 10
) -> list[tuple[str, str, int]]:
    """Return the most frequent mistakes as ``(true, answer, count)``, most frequent first.

    Equal counts are ordered by the two names, so the list never changes from run to run.
    """
    counts = Counter((t, p) for t, p in zip(true, predicted) if t != p)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [(t, p, n) for (t, p), n in ordered[:top]]
