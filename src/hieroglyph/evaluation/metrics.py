"""The three classification scores every track is measured with.

All three take two lists of the same length: the true label of each sign and
the label the model predicted for it.

* top-1 accuracy: the share of signs that got the right label. Common signs
  dominate it, because there are more of them.
* balanced accuracy: the recall of each class, averaged over the classes.
  A class with 2 signs counts as much as a class with 2,000.
* macro-F1: the F1 score of each class, averaged over the classes. F1 also
  punishes a class that is predicted too often, which recall alone does not.

Balanced accuracy and macro-F1 average over the classes that appear in the
true labels. A class that is only ever predicted has no recall, so it gets no
term of its own; its wrong predictions still lower the scores of the classes
they were taken from. This way every model is averaged over the same classes.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence


def _check(true: Sequence[str], pred: Sequence[str]) -> None:
    if len(true) != len(pred):
        raise ValueError(f"{len(true)} true labels but {len(pred)} predictions")
    if len(true) == 0:
        raise ValueError("cannot score an empty list")


def top1_accuracy(true: Sequence[str], pred: Sequence[str]) -> float:
    """Return the share of predictions that equal the true label."""
    _check(true, pred)
    correct = sum(t == p for t, p in zip(true, pred))
    return correct / len(true)


def per_class_counts(true: Sequence[str], pred: Sequence[str]) -> dict[str, tuple[int, int, int]]:
    """Count, for each true class: signs it has, times it was predicted, times both.

    Returns ``{label: (n_true, n_predicted, n_correct)}``.
    """
    _check(true, pred)
    n_true = Counter(true)
    n_predicted = Counter(pred)
    n_correct = Counter(t for t, p in zip(true, pred) if t == p)
    return {label: (n_true[label], n_predicted[label], n_correct[label]) for label in n_true}


def scores_from_counts(counts: dict[str, tuple[int, int, int]]) -> dict[str, float]:
    """Compute the three scores from per-class counts.

    ``counts`` is ``{label: (n_true, n_predicted, n_correct)}`` as returned by
    ``per_class_counts``, or a part of it (the classes of one P2 group).

    For one class, recall = correct / signs of the class, precision = correct /
    times predicted, and F1 = 2 * precision * recall / (precision + recall).
    That simplifies to 2 * correct / (signs of the class + times predicted).
    A class with no correct prediction has recall 0 and F1 0.
    """
    if not counts:
        raise ValueError("cannot score an empty list")
    n_signs = sum(n_true for n_true, _, _ in counts.values())
    n_correct_all = sum(n_correct for _, _, n_correct in counts.values())
    recalls = [n_correct / n_true for n_true, _, n_correct in counts.values()]
    f1s = [
        2 * n_correct / (n_true + n_predicted) for n_true, n_predicted, n_correct in counts.values()
    ]
    return {
        "top1": n_correct_all / n_signs,
        "macro_f1": sum(f1s) / len(f1s),
        "balanced_accuracy": sum(recalls) / len(recalls),
    }


def balanced_accuracy(true: Sequence[str], pred: Sequence[str]) -> float:
    """Return the mean recall over the true classes."""
    return scores_from_counts(per_class_counts(true, pred))["balanced_accuracy"]


def macro_f1(true: Sequence[str], pred: Sequence[str]) -> float:
    """Return the mean F1 score over the true classes."""
    return scores_from_counts(per_class_counts(true, pred))["macro_f1"]
