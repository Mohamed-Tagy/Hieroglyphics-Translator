"""Tests for the shared helpers, the k-NN classifier and the linear layer (Track D)."""

import random

import numpy as np
import pandas as pd
import pytest
import torch

from hieroglyph.classification.transformer import knn, linear
from hieroglyph.classification.transformer.common import (
    prediction_frame,
    rank_classes,
    read_config,
    write_predictions,
)
from hieroglyph.evaluation.predictions import COLUMNS, check_predictions
from hieroglyph.utils.seed import set_seed

COMMON = """
name: dinov2-small-knn
track: d
protocol: p1
data_tag: data-v1
features: dinov2-small
table: cls
"""
KNN_CONFIG = COMMON + "seed: 0\nk: 3\nweighting: similarity\n"
LINEAR_CONFIG = COMMON.replace("knn", "linear") + (
    "seeds: [0, 1, 2]\nepochs: 60\nlearning_rate: 0.01\nweight_decay: 0.0\nbatch_size: 256\n"
)


def write_config(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def make_crops() -> pd.DataFrame:
    """Three training classes on the three axes, and rows that must never reach training."""
    rows = [
        # crop_id, label, split, split_p3
        ("tr_a0", "A1", "train", "train"),
        ("tr_a1", "A1", "train", "train"),
        ("tr_b0", "B1", "train", "train"),
        ("tr_b1", "B1", "train", "unused"),
        ("tr_c0", "C1", "train", "unused"),
        ("tr_x0", "UNKNOWN", "train", "train"),
        ("va_a0", "A1", "val", "val"),
        ("va_d0", "D1", "val", "val"),  # D1 has no training example
        ("te_a0", "A1", "test", "test"),
        ("te_b0", "B1", "test", "test"),
        ("te_c0", "C1", "test", "unused"),
        ("te_x0", "UNKNOWN", "test", "unused"),
    ]
    return pd.DataFrame(rows, columns=["crop_id", "label", "split", "split_p3"])


# One feature row per crop of make_crops(), in the same order.
FEATURES = np.array(
    [
        [1.0, 0.1, 0.0],  # tr_a0
        [1.0, 0.0, 0.1],  # tr_a1
        [0.1, 1.0, 0.0],  # tr_b0
        [0.0, 1.0, 0.1],  # tr_b1
        [0.0, 0.1, 1.0],  # tr_c0
        [0.0, 0.0, 9.0],  # tr_x0  (UNKNOWN: right on top of class C1)
        [0.9, 0.2, 0.0],  # va_a0
        [0.5, 0.5, 0.5],  # va_d0
        [0.8, 0.1, 0.1],  # te_a0
        [0.1, 0.9, 0.1],  # te_b0
        [0.0, 0.0, 1.0],  # te_c0
        [0.3, 0.3, 0.3],  # te_x0
    ],
    dtype=np.float32,
)
LABELS = ["A1", "B1", "C1", "D1"]


# ------------------------------------------------------------------- the seed


def test_the_same_seed_gives_the_same_random_numbers_everywhere():
    set_seed(7)
    first = (random.random(), np.random.rand(), torch.rand(1).item())
    set_seed(7)
    second = (random.random(), np.random.rand(), torch.rand(1).item())

    assert first == second


def test_another_seed_gives_other_random_numbers():
    set_seed(7)
    first = (random.random(), np.random.rand(), torch.rand(1).item())
    set_seed(8)
    second = (random.random(), np.random.rand(), torch.rand(1).item())

    assert all(a != b for a, b in zip(first, second))


# ------------------------------------------------------------- shared helpers


def test_classes_are_ranked_best_first_with_their_values():
    per_class = np.array([[0.1, 0.7, 0.2], [0.5, 0.2, 0.3]])
    labels, values = rank_classes(per_class, ["A1", "B1", "C1"], top=2)

    assert labels.tolist() == [["B1", "C1"], ["A1", "C1"]]
    assert np.allclose(values, [[0.7, 0.2], [0.5, 0.3]])


def test_equal_values_are_ranked_in_label_order():
    labels, _ = rank_classes(np.array([[0.5, 0.5, 0.5]]), ["A1", "B1", "C1"])

    assert labels.tolist() == [["A1", "B1", "C1"]]


def test_the_prediction_frame_follows_the_contract():
    table = prediction_frame(["te_1", "te_0"], ["B1", "A1"], [0.9, 0.4], [["B1", "A1"], ["A1"]])

    assert list(table.columns) == COLUMNS
    assert table["top5"].tolist() == ["B1 A1", "A1"]
    check_predictions(table, {"te_0", "te_1"}, ["A1", "B1"])


def test_a_config_is_read_and_checked_for_its_settings(tmp_path):
    config = read_config(write_config(tmp_path, KNN_CONFIG), ["seed", "k", "weighting"])

    assert config["k"] == 3


def test_a_config_without_one_of_the_asked_settings_is_refused(tmp_path):
    with pytest.raises(ValueError, match="config is missing: k"):
        read_config(write_config(tmp_path, KNN_CONFIG.replace("k: 3\n", "")), ["seed", "k"])


def test_a_config_with_an_unknown_protocol_is_refused(tmp_path):
    with pytest.raises(ValueError, match="protocol must be p1 or p3"):
        read_config(write_config(tmp_path, KNN_CONFIG.replace("protocol: p1", "protocol: p9")), [])


def test_validation_and_test_files_go_to_their_own_folders(tmp_path):
    crops = make_crops()
    table = lambda ids: prediction_frame(
        ids, ["A1"] * len(ids), [0.5] * len(ids), [["A1"]] * len(ids)
    )
    predictions = {
        "val": table(["va_a0", "va_d0"]),
        "test": table(["te_a0", "te_b0", "te_c0", "te_x0"]),
    }
    written = write_predictions(predictions, crops, "p1", "d_demo_p1_seed0.csv", LABELS, tmp_path)

    assert written == [
        tmp_path / "predictions" / "validation" / "d_demo_p1_seed0.csv",
        tmp_path / "predictions" / "d_demo_p1_seed0.csv",
    ]
    assert len(pd.read_csv(written[1])) == 4


def test_a_prediction_table_that_misses_a_crop_is_not_written(tmp_path):
    crops = make_crops()
    table = prediction_frame(["te_a0"], ["A1"], [0.5], [["A1"]])

    with pytest.raises(ValueError, match="test crop missing"):
        write_predictions({"test": table}, crops, "p1", "d_demo_p1_seed0.csv", LABELS, tmp_path)
    assert not (tmp_path / "predictions" / "d_demo_p1_seed0.csv").exists()


# ------------------------------------------------------------------------ k-NN

TRAIN = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.6, 0.8], [0.7, 0.7]])
TRAIN_LABELS = ["A1", "A1", "B1", "C1", "C1"]


def test_with_k_1_a_sign_gets_the_class_of_its_most_similar_training_sign():
    labels, scores, top5 = knn.predict(np.array([[0.1, 2.0]]), TRAIN, TRAIN_LABELS, 1, "uniform")

    assert labels == ["B1"]
    assert scores == pytest.approx([1.0])
    assert top5 == [["B1"]]


def test_nearest_means_smallest_angle_not_largest_dot_product():
    train = np.array([[10.0, 0.0], [0.6, 0.8]])
    labels, _, _ = knn.predict(np.array([[0.6, 0.8]]), train, ["A1", "B1"], 1, "uniform")

    assert labels == ["B1"]


def test_with_uniform_votes_the_most_common_class_among_the_k_nearest_wins():
    # Nearest three of [0.8, 0.6]: one A1 sign ([0.9, 0.1]) and the two C1 signs.
    labels, scores, top5 = knn.predict(np.array([[0.8, 0.6]]), TRAIN, TRAIN_LABELS, 3, "uniform")

    assert labels == ["C1"]
    assert scores == pytest.approx([2 / 3])
    assert top5 == [["C1", "A1"]]


def test_with_similarity_votes_a_very_close_sign_can_outvote_two_far_ones():
    train = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    query = np.array([[1.0, 0.05]])  # cosine about 1.0 with A1, about 0.05 with each B1 sign

    uniform, _, _ = knn.predict(query, train, ["A1", "B1", "B1"], 3, "uniform")
    weighted, scores, _ = knn.predict(query, train, ["A1", "B1", "B1"], 3, "similarity")

    assert uniform == ["B1"]
    assert weighted == ["A1"]
    assert scores[0] == pytest.approx(0.9988 / (0.9988 + 2 * 0.0499), abs=1e-3)


def test_only_classes_that_got_a_vote_are_listed():
    _, _, top5 = knn.predict(np.array([[1.0, 0.0]]), TRAIN, TRAIN_LABELS, 2, "uniform")

    assert top5 == [["A1"]]


def test_k_larger_than_the_training_set_uses_every_training_sign():
    labels, scores, _ = knn.predict(np.array([[0.0, 1.0]]), TRAIN, TRAIN_LABELS, 50, "uniform")

    assert labels == ["A1"]  # A1 and C1 have two signs each; label order decides
    assert scores == pytest.approx([2 / 5])


def test_large_inputs_are_handled_in_chunks_with_the_same_result():
    rng = np.random.default_rng(0)
    queries = rng.normal(size=(7, 2))
    whole = knn.predict(queries, TRAIN, TRAIN_LABELS, 3, "similarity")
    chunked = knn.predict(queries, TRAIN, TRAIN_LABELS, 3, "similarity", chunk=2)

    assert whole[0] == chunked[0]
    assert whole[1] == pytest.approx(chunked[1])


def test_an_unknown_weighting_is_refused():
    with pytest.raises(ValueError, match="weighting must be one of"):
        knn.predict(np.array([[1.0, 0.0]]), TRAIN, TRAIN_LABELS, 1, "magic")


def test_a_knn_run_uses_training_rows_only_and_predicts_the_asked_splits():
    crops = make_crops()
    predictions = knn.fit_and_predict(
        crops, crops["crop_id"].tolist(), FEATURES, "p1", 1, "uniform", ["val", "test"]
    )

    assert predictions["val"]["crop_id"].tolist() == ["va_a0", "va_d0"]
    # te_c0 lies right on the UNKNOWN training sign; it must still get C1, never UNKNOWN.
    assert predictions["test"]["pred_label"].tolist()[:3] == ["A1", "B1", "C1"]
    check_predictions(predictions["test"], {"te_a0", "te_b0", "te_c0", "te_x0"}, LABELS)


def test_a_p3_knn_run_only_knows_the_p3_training_classes():
    crops = make_crops()
    predictions = knn.fit_and_predict(
        crops, crops["crop_id"].tolist(), FEATURES, "p3", 1, "uniform", ["test"]
    )

    assert set(predictions["test"]["pred_label"]) <= {"A1", "B1"}


def test_knn_config_checks_k_and_weighting(tmp_path):
    assert knn.load_config(write_config(tmp_path, KNN_CONFIG))["weighting"] == "similarity"
    with pytest.raises(ValueError, match="k must be a whole number of 1 or more"):
        knn.load_config(write_config(tmp_path, KNN_CONFIG.replace("k: 3", "k: 0")))
    with pytest.raises(ValueError, match="weighting must be one of"):
        knn.load_config(write_config(tmp_path, KNN_CONFIG.replace("similarity", "magic")))


# ---------------------------------------------------------------- linear layer


def toy_data(n_per_class: int = 30):
    """Three classes around three directions in four dimensions."""
    rng = np.random.default_rng(0)
    centres = np.array([[1.0, 0.0, 0.0, 0.2], [0.0, 1.0, 0.0, 0.2], [0.0, 0.0, 1.0, 0.2]])
    features = np.concatenate([c + 0.05 * rng.normal(size=(n_per_class, 4)) for c in centres])
    labels = ["A1"] * n_per_class + ["B1"] * n_per_class + ["C1"] * n_per_class
    return features.astype(np.float32), labels


def train_toy(seed: int = 0, epochs: int = 40, features=None, labels=None):
    if features is None:
        features, labels = toy_data()
    return linear.train_linear(
        features,
        labels,
        epochs=epochs,
        learning_rate=0.05,
        weight_decay=0.0,
        batch_size=16,
        seed=seed,
    )


def test_training_learns_classes_that_are_easy_to_separate():
    features, labels = toy_data()
    model, classes, _ = train_toy()
    predicted, _, _ = linear.predict(model, classes, features)

    assert classes == ["A1", "B1", "C1"]
    assert predicted == labels


def test_the_loss_goes_down_during_training():
    _, _, losses = train_toy()

    assert len(losses) == 40
    assert losses[-1] < 0.5 * losses[0]


def test_the_layer_has_one_output_per_class_and_one_input_per_feature():
    model, _, _ = train_toy(epochs=1)

    assert (model.in_features, model.out_features) == (4, 3)


def test_the_same_seed_gives_the_same_layer():
    first, _, _ = train_toy(seed=3, epochs=5)
    second, _, _ = train_toy(seed=3, epochs=5)

    assert torch.equal(first.weight, second.weight)


def test_another_seed_gives_another_layer():
    first, _, _ = train_toy(seed=3, epochs=5)
    second, _, _ = train_toy(seed=4, epochs=5)

    assert not torch.equal(first.weight, second.weight)


def test_the_score_is_the_probability_of_the_predicted_class():
    features, _ = toy_data()
    model, classes, _ = train_toy()
    probabilities = linear.class_probabilities(model, features)
    _, scores, top5 = linear.predict(model, classes, features)

    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert scores == pytest.approx(probabilities.max(axis=1).tolist())
    assert all(len(codes) == 3 for codes in top5)  # three classes, so three codes at most
    assert top5[0][0] == "A1"


def test_features_are_scaled_to_length_one_before_the_layer():
    features, _ = toy_data()
    model, _, _ = train_toy(epochs=5)

    assert np.allclose(
        linear.class_probabilities(model, features),
        linear.class_probabilities(model, 10.0 * features),
        atol=1e-6,
    )


def test_a_linear_run_trains_on_training_rows_only():
    crops = make_crops()
    model, classes, predictions, _ = linear.fit_and_predict(
        crops,
        crops["crop_id"].tolist(),
        FEATURES,
        "p1",
        {"epochs": 200, "learning_rate": 0.1, "weight_decay": 0.0, "batch_size": 4},
        seed=0,
        splits=["val", "test"],
    )

    assert classes == ["A1", "B1", "C1"]  # no UNKNOWN, and no D1 (validation only)
    assert predictions["test"]["pred_label"].tolist()[:3] == ["A1", "B1", "C1"]
    check_predictions(predictions["test"], {"te_a0", "te_b0", "te_c0", "te_x0"}, LABELS)


def test_a_trained_layer_can_be_saved_and_read_back(tmp_path):
    features, _ = toy_data()
    model, classes, _ = train_toy(epochs=5)
    path = tmp_path / "sub" / "layer.pt"
    linear.save_linear(path, model, classes, {"table": "cls"})
    loaded, loaded_classes, meta = linear.load_linear(path)

    assert loaded_classes == classes
    assert meta == {"table": "cls"}
    assert np.array_equal(
        linear.class_probabilities(loaded, features), linear.class_probabilities(model, features)
    )


def test_linear_config_needs_its_training_settings(tmp_path):
    config = linear.load_config(write_config(tmp_path, LINEAR_CONFIG))
    assert config["seeds"] == [0, 1, 2]

    with pytest.raises(ValueError, match="config is missing: epochs"):
        linear.load_config(write_config(tmp_path, LINEAR_CONFIG.replace("epochs: 60\n", "")))


# ------------------------------------------------- no leak from other splits


def leak_crops():
    """One training class. The validation and test signs belong to classes never trained on."""
    crops = pd.DataFrame(
        [
            ("tr_a0", "A1", "train", "train"),
            ("tr_a1", "A1", "train", "train"),
            ("va_d0", "D1", "val", "val"),
            ("te_e0", "E1", "test", "test"),
        ],
        columns=["crop_id", "label", "split", "split_p3"],
    )
    features = np.array([[1.0, 0.0], [0.9, 0.1], [0.7, 0.7], [0.0, 1.0]], dtype=np.float32)
    return crops, features


def test_knn_never_uses_validation_or_test_signs_as_neighbours():
    crops, features = leak_crops()
    predictions = knn.fit_and_predict(
        crops, crops["crop_id"].tolist(), features, "p1", 1, "uniform", ["val", "test"]
    )

    # Each of these signs is its own nearest neighbour. Only a leak could answer D1 or E1.
    assert predictions["val"]["pred_label"].tolist() == ["A1"]
    assert predictions["test"]["pred_label"].tolist() == ["A1"]


def test_the_linear_layer_never_learns_from_validation_or_test_signs():
    crops, features = leak_crops()
    settings = {"epochs": 3, "learning_rate": 0.1, "weight_decay": 0.0, "batch_size": 2}
    _, classes, predictions, _ = linear.fit_and_predict(
        crops, crops["crop_id"].tolist(), features, "p1", settings, seed=0, splits=["val", "test"]
    )

    assert classes == ["A1"]
    assert predictions["val"]["pred_label"].tolist() == ["A1"]
    assert predictions["test"]["pred_label"].tolist() == ["A1"]


def test_the_seed_also_sets_the_starting_weights():
    same_a, _, _ = train_toy(seed=3, epochs=0)
    same_b, _, _ = train_toy(seed=3, epochs=0)
    other, _, _ = train_toy(seed=4, epochs=0)

    assert torch.equal(same_a.weight, same_b.weight)
    assert not torch.equal(same_a.weight, other.weight)
