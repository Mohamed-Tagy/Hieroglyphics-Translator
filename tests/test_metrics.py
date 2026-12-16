"""Tests for the three classification scores, on examples small enough to do by hand."""

import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score

from hieroglyph.evaluation.metrics import balanced_accuracy, macro_f1, top1_accuracy

# Seven signs. A is common, B less so, C appears once. D is predicted once but
# is never a true label.
TRUE = ["A", "A", "A", "A", "B", "B", "C"]
PRED = ["A", "A", "A", "B", "B", "C", "D"]


def test_top1_is_the_share_of_correct_predictions():
    assert top1_accuracy(TRUE, PRED) == pytest.approx(4 / 7)


def test_balanced_accuracy_is_the_mean_recall_of_the_true_classes():
    # Recall: A 3/4, B 1/2, C 0/1.
    assert balanced_accuracy(TRUE, PRED) == pytest.approx((0.75 + 0.5 + 0.0) / 3)


def test_macro_f1_is_the_mean_f1_of_the_true_classes():
    # A: precision 3/3, recall 3/4 -> F1 6/7. B: precision 1/2, recall 1/2 -> F1 1/2.
    # C: no correct prediction -> F1 0. D is not a true class and has no term.
    assert macro_f1(TRUE, PRED) == pytest.approx((6 / 7 + 0.5 + 0.0) / 3)


def test_perfect_predictions_score_one_on_every_metric():
    assert top1_accuracy(TRUE, TRUE) == 1.0
    assert balanced_accuracy(TRUE, TRUE) == 1.0
    assert macro_f1(TRUE, TRUE) == 1.0


def test_always_predicting_the_common_class_gets_high_top1_but_low_balanced_accuracy():
    pred = ["A"] * len(TRUE)
    assert top1_accuracy(TRUE, pred) == pytest.approx(4 / 7)
    assert balanced_accuracy(TRUE, pred) == pytest.approx(1 / 3)


@pytest.mark.filterwarnings("ignore:y_pred contains classes not in y_true")
def test_scores_agree_with_scikit_learn():
    classes = sorted(set(TRUE))
    assert balanced_accuracy(TRUE, PRED) == pytest.approx(balanced_accuracy_score(TRUE, PRED))
    assert macro_f1(TRUE, PRED) == pytest.approx(
        f1_score(TRUE, PRED, labels=classes, average="macro", zero_division=0)
    )


def test_an_empty_list_has_no_score():
    with pytest.raises(ValueError):
        top1_accuracy([], [])


def test_lists_of_different_length_are_rejected():
    with pytest.raises(ValueError):
        macro_f1(["A", "B"], ["A"])
