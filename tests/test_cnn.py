"""Tests for Track B's CNN code: class lists, data rows, loss weights, names, classifier."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from hieroglyph.classification.cnn.classifier import ResNetClassifier
from hieroglyph.classification.cnn.dataset import HieroglyphCropDataset, active_class_map
from hieroglyph.classification.cnn.loss import class_weights, get_weighted_cross_entropy_loss
from hieroglyph.classification.cnn.model import get_resnet50_model
from hieroglyph.classification.cnn.runs import checkpoint_dir, model_tag, prediction_name
from hieroglyph.classification.cnn.transforms import build_transform
from hieroglyph.classification.transformer.images import pad_to_square

LABELS = {"A1": 0, "B1": 1, "C1": 2, "D1": 3}
RUN_NAME = re.compile(r"^([a-e])_([a-z0-9][a-z0-9.\-]*)_(p1|p3)_seed(\d+)\.csv$")


def _data(tmp_path: Path, rows: list[tuple[str, str, str, str]]) -> tuple[str, str, Path]:
    """Write a tiny crops.csv, labels.json and one picture per row.

    Each row is (crop_id, label, split, split_p3).
    """
    root = tmp_path / "crops"
    root.mkdir()
    table = []
    for crop_id, label, split, split_p3 in rows:
        Image.new("RGB", (12, 30), (200, 200, 200)).save(root / f"{crop_id}.png")
        table.append(
            {
                "crop_id": crop_id,
                "path": f"{crop_id}.png",
                "label": label,
                "split": split,
                "split_p3": split_p3,
            }
        )
    csv_path = tmp_path / "crops.csv"
    pd.DataFrame(table).to_csv(csv_path, index=False)
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(LABELS), encoding="utf-8")
    return str(csv_path), str(labels_path), root


# ---- class lists -------------------------------------------------------------------


def test_p1_class_list_is_labels_json(tmp_path):
    csv_path, labels_path, _ = _data(tmp_path, [("a", "B1", "train", "unused")])
    assert active_class_map(csv_path, labels_path, "p1") == LABELS


def test_p3_class_list_comes_from_the_training_rows_only(tmp_path):
    """The test rows must not decide which classes the network can answer."""
    csv_path, labels_path, _ = _data(
        tmp_path,
        [
            ("a", "B1", "unused", "train"),
            ("b", "A1", "unused", "train"),
            ("c", "B1", "unused", "test"),
            ("d", "C1", "unused", "test"),
        ],
    )
    class_map = active_class_map(csv_path, labels_path, "p3")
    assert class_map == {"A1": 0, "B1": 1}
    assert "C1" not in class_map


def test_p3_class_list_is_the_same_whatever_the_test_rows_are(tmp_path):
    rows = [("a", "B1", "unused", "train"), ("b", "D1", "unused", "train")]
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    csv_1, labels_1, _ = _data(first, rows + [("c", "B1", "unused", "test")])
    csv_2, labels_2, _ = _data(
        second, rows + [("c", "D1", "unused", "test"), ("d", "A1", "unused", "test")]
    )
    assert active_class_map(csv_1, labels_1, "p3") == active_class_map(csv_2, labels_2, "p3")


def test_p3_class_list_leaves_out_unknown_and_other_splits(tmp_path):
    csv_path, labels_path, _ = _data(
        tmp_path,
        [
            ("a", "A1", "unused", "train"),
            ("b", "UNKNOWN", "unused", "train"),
            ("c", "C1", "unused", "val"),
            ("d", "D1", "train", "unused"),
        ],
    )
    assert active_class_map(csv_path, labels_path, "p3") == {"A1": 0}


# ---- data rows ---------------------------------------------------------------------


def test_training_rows_drop_unknown_and_test_rows_keep_it(tmp_path):
    csv_path, labels_path, root = _data(
        tmp_path,
        [
            ("a", "A1", "train", "unused"),
            ("b", "UNKNOWN", "train", "unused"),
            ("c", "A1", "test", "unused"),
            ("d", "UNKNOWN", "test", "unused"),
        ],
    )
    train = HieroglyphCropDataset(csv_path, labels_path, "train", crops_root=root)
    test = HieroglyphCropDataset(csv_path, labels_path, "test", crops_root=root)
    assert list(train.df["crop_id"]) == ["a"]
    assert list(test.df["crop_id"]) == ["c", "d"]


def test_validation_rows_can_keep_unknown_for_a_prediction_file(tmp_path):
    csv_path, labels_path, root = _data(
        tmp_path, [("a", "A1", "val", "unused"), ("b", "UNKNOWN", "val", "unused")]
    )
    for_training = HieroglyphCropDataset(csv_path, labels_path, "val", crops_root=root)
    for_file = HieroglyphCropDataset(
        csv_path, labels_path, "val", crops_root=root, keep_unknown=True
    )
    assert len(for_training) == 1
    assert list(for_file.df["crop_id"]) == ["a", "b"]


def test_a_label_outside_the_class_list_gets_index_minus_one(tmp_path):
    csv_path, labels_path, root = _data(
        tmp_path,
        [
            ("a", "A1", "unused", "train"),
            ("b", "C1", "unused", "test"),
            ("c", "A1", "unused", "test"),
        ],
    )
    test = HieroglyphCropDataset(csv_path, labels_path, "test", protocol="p3", crops_root=root)
    assert int(test[0]["label_idx"]) == -1
    assert int(test[1]["label_idx"]) == 0
    assert test[0]["crop_id"] == "b"


def test_a_row_is_read_from_the_crop_folder_and_transformed(tmp_path):
    csv_path, labels_path, root = _data(tmp_path, [("a", "B1", "train", "unused")])
    data = HieroglyphCropDataset(
        csv_path, labels_path, "train", transform=build_transform(16), crops_root=root
    )
    item = data[0]
    assert tuple(item["image"].shape) == (3, 16, 16)
    assert int(item["label_idx"]) == LABELS["B1"]
    assert item["label_str"] == "B1"


# ---- pictures ----------------------------------------------------------------------


def _two_colour_picture() -> Image.Image:
    picture = Image.new("RGB", (40, 10), (255, 255, 255))
    picture.paste((0, 0, 0), (0, 0, 20, 10))
    return picture


def test_stretch_and_pad_agree_on_a_square_and_differ_on_a_wide_picture():
    square = Image.new("RGB", (20, 20), (10, 200, 30))
    wide = _two_colour_picture()
    stretch = build_transform(16, resize="stretch")
    pad = build_transform(16, resize="pad")
    assert torch.equal(stretch(square), pad(square))
    assert not torch.equal(stretch(wide), pad(wide))


def test_pad_is_track_d_padding_followed_by_the_resize():
    wide = _two_colour_picture()
    pad = build_transform(16, resize="pad")
    stretch = build_transform(16, resize="stretch")
    assert torch.equal(pad(wide), stretch(pad_to_square(wide)))


def test_training_pictures_without_flip_and_rotation_equal_test_pictures():
    wide = _two_colour_picture()
    plain = build_transform(16, train=False)
    training = build_transform(16, train=True, hflip=False, rotation=0)
    assert torch.equal(plain(wide), training(wide))


def test_an_unknown_resize_name_is_refused():
    with pytest.raises(ValueError, match="resize"):
        build_transform(16, resize="crop")


# ---- loss weights ------------------------------------------------------------------


def test_inverse_weights_are_one_over_the_count_with_mean_one():
    weights = class_weights(
        {"a": 0, "b": 1, "c": 2}, {"a": 1, "b": 4}, mode="inverse", max_weight=50.0
    )
    # raw values 1, 1/4 and 1 (a class without training rows keeps 1); their mean is 0.75
    assert weights.tolist() == pytest.approx([1 / 0.75, 0.25 / 0.75, 1 / 0.75])


def test_sqrt_weights_are_one_over_the_root_with_mean_one_over_trained_classes():
    weights = class_weights(
        {"a": 0, "b": 1, "c": 2}, {"a": 1, "b": 4}, mode="sqrt", max_weight=50.0
    )
    # raw values 1 and 1/2 for the trained classes; their mean is 0.75. The untrained class gets 1.
    assert weights.tolist() == pytest.approx([1 / 0.75, 0.5 / 0.75, 1.0])


def test_weights_are_capped():
    weights = class_weights({"a": 0, "b": 1}, {"a": 1, "b": 10000}, mode="inverse", max_weight=1.5)
    assert float(weights.max()) == pytest.approx(1.5)


def test_an_unknown_weight_mode_is_refused():
    with pytest.raises(ValueError, match="class_weights"):
        class_weights({"a": 0}, {"a": 1}, mode="cube", max_weight=50.0)


def test_the_loss_follows_the_mode(tmp_path):
    csv_path, labels_path, _ = _data(
        tmp_path,
        [
            ("a", "A1", "train", "unused"),
            ("b", "B1", "train", "unused"),
            ("c", "B1", "train", "unused"),
        ],
    )
    plain = get_weighted_cross_entropy_loss(csv_path, labels_path, 50.0, "p1", mode="none")
    weighted = get_weighted_cross_entropy_loss(csv_path, labels_path, 50.0, "p1", mode="inverse")
    assert plain.weight is None
    assert weighted.weight.shape == (len(LABELS),)
    assert float(weighted.weight[LABELS["A1"]]) == pytest.approx(
        2 * float(weighted.weight[LABELS["B1"]])
    )
    assert plain.ignore_index == -1 and weighted.ignore_index == -1


def test_p3_loss_counts_the_p3_training_rows(tmp_path):
    csv_path, labels_path, _ = _data(
        tmp_path,
        [
            ("a", "A1", "train", "train"),
            ("b", "B1", "train", "train"),
            ("c", "B1", "train", "unused"),
            ("d", "B1", "train", "unused"),
        ],
    )
    loss = get_weighted_cross_entropy_loss(csv_path, labels_path, 50.0, "p3", mode="inverse")
    assert loss.weight.tolist() == pytest.approx([1.0, 1.0])


# ---- names of a run ----------------------------------------------------------------


def test_names_of_a_run_follow_the_prediction_contract():
    config = {
        "model_name": "resnet50",
        "protocol": "p3",
        "saving": {"checkpoint_root": "models/cnn"},
    }
    assert model_tag(config) == "resnet50"
    assert prediction_name(config, 2) == "b_resnet50_p3_seed2.csv"
    assert RUN_NAME.match(prediction_name(config, 2))
    assert checkpoint_dir(config, 2) == Path("models/cnn/resnet50_p3_seed2")


def test_a_variant_is_part_of_the_model_name():
    config = {
        "model_name": "resnet50",
        "variant": "pad",
        "saving": {"checkpoint_root": "models/cnn"},
    }
    assert model_tag(config) == "resnet50-pad"
    assert prediction_name(config, 0) == "b_resnet50-pad_p1_seed0.csv"
    assert RUN_NAME.match(prediction_name(config, 0))


def test_a_variant_with_an_underscore_is_refused():
    with pytest.raises(ValueError, match="variant"):
        model_tag({"model_name": "resnet50", "variant": "no_weights"})


# ---- the class the pipeline and the demo use --------------------------------------


def _checkpoint(
    tmp_path: Path, class_to_idx: dict[str, int], favourite: int | None = None, **extra
) -> Path:
    torch.manual_seed(0)
    model = get_resnet50_model(num_classes=len(class_to_idx), pretrained=False)
    if favourite is not None:
        with torch.no_grad():
            model.fc.weight.zero_()
            model.fc.bias.fill_(-20.0)
            model.fc.bias[favourite] = 20.0
    state = {
        "model_state_dict": model.state_dict(),
        "class_to_idx": class_to_idx,
        "img_size": 32,
        "resize": "pad",
    }
    state.update(extra)
    path = tmp_path / "best_checkpoint.pth"
    torch.save(state, path)
    return path


def test_classifier_gives_one_label_and_score_per_picture(tmp_path):
    path = _checkpoint(tmp_path, {"A1": 0, "B1": 1, "C1": 2})
    classifier = ResNetClassifier(device="cpu").load(path)
    pictures = [
        Image.new("RGB", (30, 12), (255, 0, 0)),
        Image.new("L", (9, 40), 128),
        _two_colour_picture(),
    ]
    answers = classifier.predict(pictures)
    assert len(answers) == 3
    for label, score in answers:
        assert label in {"A1", "B1", "C1"}
        assert isinstance(score, float) and 0.0 <= score <= 1.0


def test_classifier_turns_the_output_number_into_the_right_code(tmp_path):
    path = _checkpoint(tmp_path, {"A1": 0, "B1": 1, "C1": 2}, favourite=2)
    answers = ResNetClassifier(device="cpu").load(path).predict([_two_colour_picture()] * 2)
    assert [label for label, _ in answers] == ["C1", "C1"]
    assert all(score > 0.99 for _, score in answers)


def test_classifier_answers_do_not_depend_on_the_batch(tmp_path):
    path = _checkpoint(tmp_path, {"A1": 0, "B1": 1, "C1": 2})
    pictures = [
        Image.new("RGB", (30, 12), (255, 0, 0)),
        _two_colour_picture(),
        Image.new("RGB", (8, 8), (0, 0, 255)),
    ]
    together = ResNetClassifier(device="cpu", batch_size=8).load(path).predict(pictures)
    one_by_one = ResNetClassifier(device="cpu", batch_size=1).load(path).predict(pictures)
    assert [label for label, _ in together] == [label for label, _ in one_by_one]
    assert [score for _, score in together] == pytest.approx(
        [score for _, score in one_by_one], abs=1e-5
    )


def test_classifier_with_no_pictures_gives_an_empty_list(tmp_path):
    path = _checkpoint(tmp_path, {"A1": 0, "B1": 1})
    assert ResNetClassifier(device="cpu").load(path).predict([]) == []


def test_classifier_refuses_a_checkpoint_without_its_class_list(tmp_path):
    torch.manual_seed(0)
    model = get_resnet50_model(num_classes=2, pretrained=False)
    path = tmp_path / "old.pth"
    torch.save({"model_state_dict": model.state_dict()}, path)
    with pytest.raises(ValueError, match="class_to_idx"):
        ResNetClassifier(device="cpu").load(path)


def test_classifier_must_be_loaded_before_it_predicts():
    with pytest.raises(RuntimeError, match="load"):
        ResNetClassifier(device="cpu").predict([_two_colour_picture()])
