"""Tests for the confusion tables (which sign is taken for which)."""

import pandas as pd
import pytest

from hieroglyph.evaluation import confusion


def crops_table() -> pd.DataFrame:
    rows = [
        # crop_id, label, split
        ("t1", "G17", "train"),
        ("t2", "G1", "train"),
        ("t3", "N35", "train"),
        ("t4", "Aa1", "train"),
        ("e1", "G17", "test"),
        ("e2", "G17", "test"),
        ("e3", "G1", "test"),
        ("e4", "N35", "test"),
        ("e5", "Aa1", "test"),
        ("e6", "UNKNOWN", "test"),  # never scored
        ("e7", "Z1", "test"),  # no training example: not in the main group
        ("v1", "G17", "val"),
    ]
    table = pd.DataFrame(rows, columns=["crop_id", "label", "split"])
    table["split_p3"] = "unused"
    return table


def predictions_table() -> pd.DataFrame:
    answers = {
        "e1": "G17",
        "e2": "G1",
        "e3": "G1",
        "e4": "G17",
        "e5": "Aa1",
        "e6": "G1",
        "e7": "G1",
    }
    return pd.DataFrame({"crop_id": list(answers), "pred_label": list(answers.values())})


def test_category_is_the_letter_part_of_a_code():
    assert confusion.category_of("G17") == "G"
    assert confusion.category_of("N35A") == "N"
    assert confusion.category_of("Aa1") == "Aa"
    assert confusion.category_of("A1") == "A"


def test_categories_are_in_gardiner_order_with_aa_last():
    assert confusion.sort_categories(["Aa", "G", "A", "Z", "N"]) == ["A", "G", "N", "Z", "Aa"]


def test_main_pairs_leave_out_unknown_and_untrained_signs():
    pairs = confusion.main_pairs(crops_table(), predictions_table(), "p1")
    assert pairs["crop_id"].tolist() == ["e1", "e2", "e3", "e4", "e5"]
    assert pairs["label"].tolist() == ["G17", "G17", "G1", "N35", "Aa1"]
    assert pairs["pred_label"].tolist() == ["G17", "G1", "G1", "G17", "Aa1"]


def test_main_pairs_need_a_prediction_for_every_sign():
    with pytest.raises(ValueError, match="e5"):
        confusion.main_pairs(crops_table(), predictions_table().iloc[:4], "p1")


def test_confusion_table_counts_true_rows_against_predicted_columns():
    table = confusion.confusion_table(
        ["G17", "G17", "G1", "N35"], ["G17", "G1", "G1", "G17"], ["G1", "G17", "N35"]
    )
    assert table.index.tolist() == ["G1", "G17", "N35"]
    assert table.columns.tolist() == ["G1", "G17", "N35"]
    assert table.loc["G17"].tolist() == [1, 1, 0]
    assert table.loc["G1"].tolist() == [1, 0, 0]
    assert table.loc["N35"].tolist() == [0, 1, 0]
    assert int(table.to_numpy().sum()) == 4


def test_confusion_table_puts_other_names_in_one_extra_column():
    table = confusion.confusion_table(["G17", "G17", "N35"], ["G17", "Z1", "G17"], ["G17"])
    assert table.index.tolist() == ["G17"]
    assert table.columns.tolist() == ["G17", "other"]
    assert table.loc["G17"].tolist() == [1, 1]


def test_category_confusion_groups_codes_by_their_letter():
    pairs = confusion.main_pairs(crops_table(), predictions_table(), "p1")
    table = confusion.category_confusion(pairs)
    assert table.index.tolist() == ["G", "N", "Aa"]
    assert table.loc["G", "G"] == 3  # G17 as G1 stays inside the category
    assert table.loc["N", "G"] == 1
    assert table.loc["Aa", "Aa"] == 1


def test_row_shares_sum_to_one_and_empty_rows_stay_zero():
    counts = pd.DataFrame([[3, 1], [0, 0]], index=["a", "b"], columns=["a", "b"])
    shares = confusion.row_shares(counts)
    assert shares.loc["a"].tolist() == [0.75, 0.25]
    assert shares.loc["b"].tolist() == [0.0, 0.0]


def test_most_confused_lists_wrong_pairs_most_frequent_first():
    true = ["G17", "G17", "G17", "N35", "N35", "G1"]
    said = ["G1", "G1", "G17", "G17", "N35", "G1"]
    assert confusion.most_confused(true, said, top=5) == [("G17", "G1", 2), ("N35", "G17", 1)]
    assert confusion.most_confused(true, said, top=1) == [("G17", "G1", 2)]
