"""Tests for reading prediction files and turning them into score tables."""

import math

import pandas as pd
import pytest

from hieroglyph.evaluation.predictions import (
    check_predictions,
    parse_run_name,
    read_predictions,
)
from hieroglyph.evaluation.scoring import (
    expected_crop_ids,
    score_folder,
    score_run,
    summarise_runs,
    training_counts,
)

LABELS = ["A1", "B1", "C1", "D1", "E1"]


def make_crops() -> pd.DataFrame:
    """A tiny crops table: 25 A1, 3 B1 and 1 C1 for training, 7 test signs."""
    rows = []

    def add(crop_id, label, source, split, split_p3="unused", style=None):
        rows.append(
            {
                "crop_id": crop_id,
                "label": label,
                "source": source,
                "style": style or source,
                "split": split,
                "split_p3": split_p3,
            }
        )

    for i in range(25):
        add(f"tr_a{i}", "A1", "meh", "train")
    for i in range(3):
        add(f"tr_b{i}", "B1", "unas", "train")
    add("tr_c0", "C1", "meh", "train")
    add("tr_x0", "UNKNOWN", "meh", "train")
    add("va_a0", "A1", "meh", "val")

    add("te_a0", "A1", "meh", "test")
    add("te_a1", "A1", "unas", "test")
    add("te_b0", "B1", "unas", "test")
    add("te_b1", "B1", "unas", "test")
    add("te_c0", "C1", "meh", "test")
    add("te_d0", "D1", "meh", "test")  # D1 has no training example
    add("te_x0", "UNKNOWN", "meh", "test")

    # Style-shift rows: train on style ABD, test on style STN.
    add("p3_tr0", "A1", "mmm", "train", "train", "ABD")
    add("p3_tr1", "B1", "mmm", "train", "train", "ABD")
    add("p3_te0", "A1", "mmm", "train", "test", "STN")
    add("p3_te1", "B1", "mmm", "val", "test", "STN")
    return pd.DataFrame(rows)


def make_predictions(pairs: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "crop_id": list(pairs),
            "pred_label": list(pairs.values()),
            "score": [0.9] * len(pairs),
            "top5": list(pairs.values()),
        }
    )


P1_PREDICTIONS = {
    "te_a0": "A1",
    "te_a1": "A1",
    "te_b0": "B1",
    "te_b1": "A1",
    "te_c0": "A1",
    "te_d0": "A1",
    "te_x0": "A1",
}


def row(table: pd.DataFrame, subset: str) -> pd.Series:
    found = table[table["subset"] == subset]
    assert len(found) == 1, f"expected one row for {subset}"
    return found.iloc[0]


# ---------------------------------------------------------------- file names


def test_run_name_is_split_into_track_model_protocol_and_seed():
    assert parse_run_name("c_siamese-mnv2_p1_seed0.csv") == {
        "track": "c",
        "model": "siamese-mnv2",
        "protocol": "p1",
        "seed": 0,
    }


@pytest.mark.parametrize(
    "name",
    [
        "siamese_p1_seed0.csv",
        "c_siamese_p2_seed0.csv",
        "c_siamese_p1.csv",
        "c_my_model_p1_seed0.csv",
    ],
)
def test_a_file_name_that_breaks_the_pattern_is_rejected(name):
    with pytest.raises(ValueError):
        parse_run_name(name)


# ------------------------------------------------------------- file contents


def test_expected_ids_for_p1_are_all_rows_of_the_test_split():
    ids = expected_crop_ids(make_crops(), "p1")
    assert sorted(ids) == sorted(P1_PREDICTIONS)


def test_expected_ids_for_p3_are_the_rows_of_the_p3_test_split():
    assert sorted(expected_crop_ids(make_crops(), "p3")) == ["p3_te0", "p3_te1"]


def test_a_complete_prediction_table_passes_the_check():
    check_predictions(make_predictions(P1_PREDICTIONS), set(P1_PREDICTIONS), LABELS)


def test_a_missing_crop_is_reported():
    pairs = dict(P1_PREDICTIONS)
    del pairs["te_c0"]
    with pytest.raises(ValueError, match="missing"):
        check_predictions(make_predictions(pairs), set(P1_PREDICTIONS), LABELS)


def test_a_crop_that_is_not_in_the_test_split_is_reported():
    pairs = dict(P1_PREDICTIONS, tr_a0="A1")
    with pytest.raises(ValueError, match="not in the test split"):
        check_predictions(make_predictions(pairs), set(P1_PREDICTIONS), LABELS)


def test_a_crop_listed_twice_is_reported():
    table = make_predictions(P1_PREDICTIONS)
    table = pd.concat([table, table.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="more than once"):
        check_predictions(table, set(P1_PREDICTIONS), LABELS)


def test_a_predicted_label_outside_labels_json_is_reported():
    pairs = dict(P1_PREDICTIONS, te_a0="ZZ9")
    with pytest.raises(ValueError, match="labels.json"):
        check_predictions(make_predictions(pairs), set(P1_PREDICTIONS), LABELS)


def test_a_score_outside_zero_to_one_is_reported():
    table = make_predictions(P1_PREDICTIONS)
    table.loc[0, "score"] = 1.5
    with pytest.raises(ValueError, match="between 0 and 1"):
        check_predictions(table, set(P1_PREDICTIONS), LABELS)


def test_more_than_five_top5_codes_are_reported():
    table = make_predictions(P1_PREDICTIONS)
    table.loc[0, "top5"] = "A1 B1 C1 D1 E1 A1"
    with pytest.raises(ValueError, match="top5"):
        check_predictions(table, set(P1_PREDICTIONS), LABELS)


def test_a_top5_that_does_not_start_with_the_prediction_is_reported():
    table = make_predictions(P1_PREDICTIONS)
    table.loc[0, "top5"] = "B1 A1"
    with pytest.raises(ValueError, match="top5"):
        check_predictions(table, set(P1_PREDICTIONS), LABELS)


def test_a_file_without_a_required_column_is_rejected(tmp_path):
    path = tmp_path / "d_model_p1_seed0.csv"
    make_predictions(P1_PREDICTIONS).drop(columns="score").to_csv(path, index=False)
    with pytest.raises(ValueError, match="score"):
        read_predictions(path)


# ------------------------------------------------------------------- scoring


def test_training_counts_ignore_unknown_and_other_splits():
    counts = training_counts(make_crops(), "p1")
    # A1: 25 plus the two style-shift rows whose P1 split is train. B1: 3 plus one.
    # Validation rows and UNKNOWN rows do not count.
    assert counts == {"A1": 27, "B1": 4, "C1": 1}


def test_training_counts_for_p3_use_the_p3_split():
    assert training_counts(make_crops(), "p3") == {"A1": 1, "B1": 1}


def test_main_scores_leave_out_unknown_signs_and_signs_without_training_examples():
    table = score_run(make_crops(), make_predictions(P1_PREDICTIONS), "p1")
    main = row(table, "main")
    assert main["n_signs"] == 5
    assert main["n_classes"] == 3
    assert main["top1"] == pytest.approx(3 / 5)
    # Recall: A1 2/2, B1 1/2, C1 0/1.
    assert main["balanced_accuracy"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    # A1: precision 2/4, recall 1 -> 2/3. B1: precision 1, recall 1/2 -> 2/3. C1: 0.
    assert main["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 0.0) / 3)


def test_p1_scores_are_also_given_per_source():
    table = score_run(make_crops(), make_predictions(P1_PREDICTIONS), "p1")
    assert row(table, "source_meh")["n_signs"] == 2  # te_a0 and te_c0
    assert row(table, "source_meh")["top1"] == pytest.approx(1 / 2)
    assert row(table, "source_unas")["n_signs"] == 3
    assert row(table, "source_unas")["top1"] == pytest.approx(2 / 3)


def test_p2_groups_test_signs_by_training_examples_of_their_class():
    table = score_run(make_crops(), make_predictions(P1_PREDICTIONS), "p1")
    assert row(table, "train_0")["n_signs"] == 1  # D1
    assert row(table, "train_0")["top1"] == 0.0
    assert row(table, "train_1")["n_signs"] == 1  # C1
    assert row(table, "train_2-5")["n_signs"] == 2  # B1
    assert row(table, "train_2-5")["top1"] == pytest.approx(1 / 2)
    assert row(table, "train_>20")["n_signs"] == 2  # A1
    assert row(table, "train_>20")["top1"] == 1.0


def test_p2_macro_f1_counts_wrong_predictions_made_on_signs_of_other_groups():
    table = score_run(make_crops(), make_predictions(P1_PREDICTIONS), "p1")
    # A1 is predicted for both of its own signs, and also for one B1 and one C1
    # sign from other groups: precision 2/4, recall 2/2 -> F1 2/3, not 1.
    assert row(table, "train_>20")["macro_f1"] == pytest.approx(2 / 3)
    # The A1 prediction on the D1 sign is outside the main scores and not counted.


def test_p2_groups_average_back_to_the_main_macro_f1():
    table = score_run(make_crops(), make_predictions(P1_PREDICTIONS), "p1")
    groups = table[table["subset"].isin(["train_1", "train_2-5", "train_6-20", "train_>20"])]
    groups = groups[groups["n_signs"] > 0]
    weighted = (groups["macro_f1"] * groups["n_classes"]).sum() / groups["n_classes"].sum()
    assert weighted == pytest.approx(row(table, "main")["macro_f1"])


def test_an_empty_group_keeps_its_row_with_no_score():
    table = score_run(make_crops(), make_predictions(P1_PREDICTIONS), "p1")
    empty = row(table, "train_6-20")
    assert empty["n_signs"] == 0
    assert math.isnan(empty["top1"])


def test_p3_scores_are_given_overall_and_per_test_style():
    predictions = make_predictions({"p3_te0": "A1", "p3_te1": "A1"})
    table = score_run(make_crops(), predictions, "p3")
    assert row(table, "main")["n_signs"] == 2
    assert row(table, "main")["top1"] == pytest.approx(1 / 2)
    assert row(table, "style_STN")["n_signs"] == 2
    assert "train_0" not in set(table["subset"])


# ------------------------------------------------------------ folder of runs


def write_run(folder, name, pairs):
    make_predictions(pairs).to_csv(folder / name, index=False)


def test_every_prediction_file_in_a_folder_is_scored(tmp_path):
    write_run(tmp_path, "d_proto_p1_seed0.csv", P1_PREDICTIONS)
    write_run(tmp_path, "d_proto_p3_seed0.csv", {"p3_te0": "A1", "p3_te1": "B1"})
    runs = score_folder(tmp_path, make_crops(), LABELS)
    assert set(runs["protocol"]) == {"p1", "p3"}
    p3_main = runs[(runs["protocol"] == "p3") & (runs["subset"] == "main")].iloc[0]
    assert p3_main["top1"] == 1.0
    assert p3_main["run"] == "d_proto_p3_seed0"


def test_a_bad_file_stops_the_scoring_and_names_the_file(tmp_path):
    pairs = dict(P1_PREDICTIONS)
    del pairs["te_a0"]
    write_run(tmp_path, "d_proto_p1_seed0.csv", pairs)
    with pytest.raises(ValueError, match="d_proto_p1_seed0.csv"):
        score_folder(tmp_path, make_crops(), LABELS)


def test_the_summary_gives_mean_and_spread_over_seeds(tmp_path):
    good = dict(P1_PREDICTIONS)  # main top-1 = 3/5
    better = dict(P1_PREDICTIONS, te_b1="B1")  # main top-1 = 4/5
    write_run(tmp_path, "b_resnet_p1_seed0.csv", good)
    write_run(tmp_path, "b_resnet_p1_seed1.csv", better)
    summary = summarise_runs(score_folder(tmp_path, make_crops(), LABELS))
    main = summary[summary["subset"] == "main"].iloc[0]
    assert main["n_seeds"] == 2
    assert main["top1_mean"] == pytest.approx(0.7)
    # Sample standard deviation of 0.6 and 0.8.
    assert main["top1_std"] == pytest.approx(0.1 * math.sqrt(2))


def test_a_single_run_has_no_spread(tmp_path):
    write_run(tmp_path, "d_proto_p1_seed0.csv", P1_PREDICTIONS)
    summary = summarise_runs(score_folder(tmp_path, make_crops(), LABELS))
    main = summary[summary["subset"] == "main"].iloc[0]
    assert main["n_seeds"] == 1
    assert math.isnan(main["top1_std"])


# --------------------------------------------------------- validation split


def test_expected_ids_can_be_asked_for_the_validation_split():
    assert sorted(expected_crop_ids(make_crops(), "p1", split="val")) == ["p3_te1", "va_a0"]


def test_validation_predictions_are_scored_with_the_same_rules():
    predictions = make_predictions({"va_a0": "A1", "p3_te1": "A1"})
    table = score_run(make_crops(), predictions, "p1", split="val")
    main = row(table, "main")
    assert main["n_signs"] == 2
    assert main["top1"] == pytest.approx(1 / 2)
    assert row(table, "source_mmm")["top1"] == 0.0
    # Still grouped by the number of TRAINING examples: A1 has 26, B1 has 4.
    assert row(table, "train_>20")["n_signs"] == 1
    assert row(table, "train_2-5")["n_signs"] == 1


def test_a_folder_of_validation_files_is_scored_against_the_validation_split(tmp_path):
    write_run(tmp_path, "d_proto_p1_seed0.csv", {"va_a0": "A1", "p3_te1": "B1"})
    runs = score_folder(tmp_path, make_crops(), LABELS, split="val")
    assert runs[runs["subset"] == "main"].iloc[0]["top1"] == 1.0


def test_a_test_file_in_a_validation_folder_is_refused_and_the_message_names_the_split(tmp_path):
    write_run(tmp_path, "d_proto_p1_seed0.csv", P1_PREDICTIONS)
    with pytest.raises(ValueError, match="crop not in the val split"):
        score_folder(tmp_path, make_crops(), LABELS, split="val")
