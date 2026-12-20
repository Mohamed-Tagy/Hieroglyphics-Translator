"""Tests for the nearest-prototype classifier on saved features (Track D)."""

import numpy as np
import pandas as pd
import pytest

from hieroglyph.classification.transformer.prototypes import (
    build_prototypes,
    fit_and_predict,
    load_config,
    load_prototypes,
    predict,
    prediction_table,
    prototype_groups,
    run_file_name,
    save_prototypes,
    split_rows,
    unit_rows,
)
from hieroglyph.evaluation.predictions import COLUMNS, check_predictions
from hieroglyph.evaluation.scoring import expected_crop_ids

CONFIG = """
name: dinov2-small-proto
track: d
protocol: p1
seed: 0
data_tag: data-v1
features: dinov2-small
table: cls
prototype_per: [label]
"""


def write_config(tmp_path, text=CONFIG):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def make_crops() -> pd.DataFrame:
    """Two classes in two styles, plus rows that must never reach training."""
    rows = [
        # crop_id, label, style, split, split_p3
        ("tr_a_pen", "A1", "PEN", "train", "train"),
        ("tr_a_stone", "A1", "STONE", "train", "unused"),
        ("tr_b_pen", "B1", "PEN", "train", "train"),
        ("tr_x", "UNKNOWN", "PEN", "train", "train"),
        ("va_a", "A1", "PEN", "val", "val"),
        ("te_a", "A1", "STONE", "test", "test"),
        ("te_b", "B1", "PEN", "test", "unused"),
        ("te_x", "UNKNOWN", "PEN", "test", "unused"),
    ]
    return pd.DataFrame(rows, columns=["crop_id", "label", "style", "split", "split_p3"])


# One feature row per crop of make_crops(), in the same order.
FEATURES = np.array(
    [
        [1.0, 0.0, 0.0],  # tr_a_pen
        [0.0, 1.0, 0.0],  # tr_a_stone
        [0.0, 0.0, 1.0],  # tr_b_pen
        [0.0, 0.0, 5.0],  # tr_x      (UNKNOWN: must not become a prototype)
        [0.9, 0.1, 0.0],  # va_a
        [0.1, 0.9, 0.1],  # te_a
        [0.1, 0.0, 0.9],  # te_b
        [0.3, 0.3, 0.3],  # te_x
    ],
    dtype=np.float32,
)


def test_rows_are_scaled_to_length_one():
    assert np.allclose(unit_rows(np.array([[3.0, 4.0], [0.0, 2.0]])), [[0.6, 0.8], [0.0, 1.0]])


def test_a_row_of_zeros_is_refused():
    with pytest.raises(ValueError, match="all zeros"):
        unit_rows(np.array([[1.0, 0.0], [0.0, 0.0]]))


def test_there_is_one_prototype_per_class_in_label_order():
    features = np.array([[0.0, 2.0], [1.0, 0.0], [0.0, 1.0]])
    prototypes, labels = build_prototypes(features, ["B1", "A1", "B1"])

    assert labels == ["A1", "B1"]
    assert np.allclose(prototypes, [[1.0, 0.0], [0.0, 1.0]])


def test_a_prototype_is_the_average_direction_so_a_long_row_does_not_count_more():
    features = np.array([[10.0, 0.0], [0.0, 1.0]])
    prototypes, _ = build_prototypes(features, ["A1", "A1"])

    assert np.allclose(prototypes, [[0.5**0.5, 0.5**0.5]])


def test_prototypes_have_length_one():
    features = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 3.0]])
    prototypes, _ = build_prototypes(features, ["A1", "A1", "B1"])

    assert np.allclose(np.linalg.norm(prototypes, axis=1), 1.0)


def test_with_groups_each_class_gets_one_prototype_per_group():
    features = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0]])
    prototypes, labels = build_prototypes(
        features, ["A1", "A1", "A1", "B1"], groups=["PEN", "STONE", "STONE", "PEN"]
    )

    assert labels == ["A1", "A1", "B1"]
    assert np.allclose(prototypes, [[1.0, 0.0], [0.0, 1.0], [0.5**0.5, 0.5**0.5]])


def test_the_predicted_class_is_the_one_with_the_most_similar_prototype():
    prototypes = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels, _, _ = predict(np.array([[0.9, 0.1], [0.2, 0.7]]), prototypes, ["A1", "B1"])

    assert labels == ["A1", "B1"]


def test_similarity_is_the_angle_so_the_length_of_a_feature_row_does_not_matter():
    # Cosine of [6, 8] with [1, 0] is 0.6, whatever the length of the row.
    _, scores, _ = predict(np.array([[6.0, 8.0], [0.06, 0.08]]), np.array([[1.0, 0.0]]), ["A1"])

    assert scores == pytest.approx([0.8, 0.8])


def test_a_long_prototype_does_not_win_because_of_its_length():
    prototypes = np.array([[10.0, 0.0], [0.6, 0.8]])
    labels, _, _ = predict(np.array([[0.6, 0.8]]), prototypes, ["A1", "B1"])

    assert labels == ["B1"]


def test_the_score_maps_cosine_similarity_to_zero_to_one():
    prototypes = np.array([[1.0, 0.0]])
    _, scores, _ = predict(np.array([[2.0, 0.0], [0.0, 3.0], [-1.0, 0.0]]), prototypes, ["A1"])

    assert scores == pytest.approx([1.0, 0.5, 0.0])


def test_top5_lists_the_five_most_similar_classes_best_first():
    prototypes = np.eye(6)
    names = ["A1", "B1", "C1", "D1", "E1", "F1"]
    feature = np.array([[0.1, 0.6, 0.3, 0.5, 0.2, 0.4]])
    labels, _, top5 = predict(feature, prototypes, names)

    assert top5 == [["B1", "D1", "F1", "C1", "E1"]]
    assert labels == ["B1"]


def test_top5_is_shorter_when_there_are_fewer_than_five_classes():
    _, _, top5 = predict(np.array([[0.2, 0.9]]), np.eye(2), ["A1", "B1"])

    assert top5 == [["B1", "A1"]]


def test_a_class_with_several_prototypes_counts_once_with_its_best_one():
    prototypes = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    labels, scores, top5 = predict(np.array([[0.0, 1.0]]), prototypes, ["A1", "A1", "B1"])

    assert labels == ["A1"]
    assert scores == pytest.approx([1.0])
    assert top5 == [["A1", "B1"]]


def test_equal_similarities_go_to_the_first_class_in_label_order():
    labels, _, _ = predict(np.array([[1.0, 1.0]]), np.eye(2)[::-1], ["B1", "A1"])

    assert labels == ["A1"]


def test_the_prediction_table_follows_the_contract():
    table = prediction_table(
        ["te_1", "te_0"], np.array([[0.0, 1.0], [1.0, 0.0]]), np.eye(2), ["A1", "B1"]
    )

    assert list(table.columns) == COLUMNS
    assert table["crop_id"].tolist() == ["te_1", "te_0"]
    assert table["pred_label"].tolist() == ["B1", "A1"]
    assert table["top5"].tolist() == ["B1 A1", "A1 B1"]
    check_predictions(table, {"te_0", "te_1"}, ["A1", "B1"])


def test_training_rows_leave_out_unknown_signs_and_other_splits():
    rows = split_rows(make_crops(), "p1", "train", labelled_only=True)

    assert rows["crop_id"].tolist() == ["tr_a_pen", "tr_a_stone", "tr_b_pen"]


def test_rows_of_the_p3_protocol_come_from_the_p3_split_column():
    rows = split_rows(make_crops(), "p3", "train", labelled_only=True)

    assert rows["crop_id"].tolist() == ["tr_a_pen", "tr_b_pen"]


def test_test_rows_keep_the_unknown_signs():
    rows = split_rows(make_crops(), "p1", "test")

    assert rows["crop_id"].tolist() == ["te_a", "te_b", "te_x"]


def test_no_groups_when_a_prototype_is_per_class_only():
    assert prototype_groups(make_crops(), ["label"]) is None


def test_groups_are_built_from_the_extra_columns():
    rows = make_crops().head(3)

    assert prototype_groups(rows, ["label", "style"]) == ["PEN", "STONE", "PEN"]


def test_a_run_builds_prototypes_from_training_rows_and_predicts_the_asked_splits():
    crops = make_crops()
    prototypes, labels, predictions = fit_and_predict(
        crops, crops["crop_id"].tolist(), FEATURES, "p1", ["label"], ["val", "test"]
    )

    assert labels == ["A1", "B1"]  # UNKNOWN is not a class
    assert predictions["val"]["crop_id"].tolist() == ["va_a"]
    assert predictions["test"]["crop_id"].tolist() == ["te_a", "te_b", "te_x"]
    assert predictions["test"]["pred_label"].tolist()[:2] == ["A1", "B1"]
    check_predictions(predictions["test"], expected_crop_ids(crops, "p1"), ["A1", "B1"])


def test_a_run_with_style_prototypes_keeps_one_per_class_and_style():
    crops = make_crops()
    prototypes, labels, _ = fit_and_predict(
        crops, crops["crop_id"].tolist(), FEATURES, "p1", ["label", "style"], ["val"]
    )

    assert labels == ["A1", "A1", "B1"]
    assert np.allclose(prototypes[:2], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def test_features_are_matched_to_crops_by_id_not_by_position():
    crops = make_crops()
    shuffled = list(reversed(range(len(crops))))
    crop_ids = [crops["crop_id"][i] for i in shuffled]
    _, _, predictions = fit_and_predict(
        crops, crop_ids, FEATURES[shuffled], "p1", ["label"], ["test"]
    )

    assert predictions["test"]["pred_label"].tolist()[:2] == ["A1", "B1"]


def test_prototypes_can_be_saved_and_read_back(tmp_path):
    prototypes = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    path = tmp_path / "sub" / "proto.npz"
    save_prototypes(path, prototypes, ["A1", "B1"], {"table": "cls"})
    loaded, labels, meta = load_prototypes(path)

    assert np.array_equal(loaded, prototypes)
    assert labels == ["A1", "B1"]
    assert meta == {"table": "cls"}


def test_saving_refuses_a_label_list_of_the_wrong_length(tmp_path):
    with pytest.raises(ValueError, match="2 prototypes for 1 labels"):
        save_prototypes(tmp_path / "proto.npz", np.eye(2), ["A1"], {})


def test_the_config_is_read(tmp_path):
    config = load_config(write_config(tmp_path))

    assert config["table"] == "cls"
    assert config["prototype_per"] == ["label"]


def test_a_config_with_a_missing_setting_is_refused(tmp_path):
    with pytest.raises(ValueError, match="config is missing: table"):
        load_config(write_config(tmp_path, CONFIG.replace("table: cls\n", "")))


def test_a_config_with_an_unknown_protocol_is_refused(tmp_path):
    with pytest.raises(ValueError, match="protocol must be p1 or p3"):
        load_config(write_config(tmp_path, CONFIG.replace("protocol: p1", "protocol: p2")))


def test_prototype_per_must_start_with_the_label(tmp_path):
    text = CONFIG.replace("prototype_per: [label]", "prototype_per: [style]")
    with pytest.raises(ValueError, match="prototype_per must start with label"):
        load_config(write_config(tmp_path, text))


def test_the_run_file_name_follows_the_contract(tmp_path):
    assert run_file_name(load_config(write_config(tmp_path))) == "d_dinov2-small-proto_p1_seed0.csv"


def test_a_model_name_that_breaks_the_file_name_pattern_is_refused(tmp_path):
    text = CONFIG.replace("name: dinov2-small-proto", "name: dinov2_small_proto")
    with pytest.raises(ValueError, match="does not follow"):
        run_file_name(load_config(write_config(tmp_path, text)))
