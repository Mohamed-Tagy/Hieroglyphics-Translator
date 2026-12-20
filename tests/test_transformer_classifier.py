"""Tests for the load / predict class of Track D (GUIDELINES.md section 6).

A small stand-in network replaces DINOv2, so no test downloads anything.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from hieroglyph.classification.transformer import classifier as classifier_module
from hieroglyph.classification.transformer import linear
from hieroglyph.classification.transformer.classifier import DinoClassifier
from hieroglyph.classification.transformer.images import prepare_image
from hieroglyph.classification.transformer.prototypes import build_prototypes, save_prototypes

RED, GREEN, BLUE = (220, 30, 30), (30, 200, 40), (40, 50, 230)
SETTINGS = {
    "model": "fake/network",
    "revision": "abc123",
    "patch_size": 14,
    "image_size": 28,
    "resize_mode": "pad",
}


class FakeBackbone(torch.nn.Module):
    """Stands in for DINOv2: one summary token, then one token per image quarter.

    A patch token holds the mean colour of its quarter. The summary token holds the
    mean colour of the whole image plus 100, so the two kinds cannot be mixed up.
    """

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(3, 3)
        self.shapes = []
        self.grad_was_on = []

    def forward(self, pixel_values):
        self.shapes.append(tuple(pixel_values.shape))
        self.grad_was_on.append(torch.is_grad_enabled())
        half = pixel_values.shape[-1] // 2
        whole = pixel_values.mean(dim=(2, 3)) + 100.0
        quarters = [
            pixel_values[:, :, rows, cols].mean(dim=(2, 3))
            for rows in (slice(0, half), slice(half, None))
            for cols in (slice(0, half), slice(half, None))
        ]
        return SimpleNamespace(last_hidden_state=torch.stack([whole, *quarters], dim=1))


def solid(colour, size=(20, 12)) -> Image.Image:
    return Image.new("RGB", size, colour)


def expected_features(images, table="cls", size=28, mode="pad") -> np.ndarray:
    """The features the class should compute, worked out here step by step."""
    batch = torch.stack([prepare_image(image, size, mode) for image in images])
    tokens = FakeBackbone()(batch).last_hidden_state
    chosen = tokens[:, 0] if table == "cls" else tokens[:, 1:].mean(dim=1)
    return chosen.numpy()


def prototype_checkpoint(tmp_path, table="cls", settings=SETTINGS, images=None, name="proto.npz"):
    images = images or [solid(RED), solid(GREEN), solid(BLUE)]
    features = expected_features(images, table, settings["image_size"], settings["resize_mode"])
    prototypes, labels = build_prototypes(features, ["A1", "B1", "C1"][: len(images)])
    path = tmp_path / name
    save_prototypes(path, prototypes, labels, {"table": table, "feature_settings": settings})
    return path


def linear_checkpoint(tmp_path):
    shades = [
        (220, 30, 30),
        (200, 60, 50),
        (30, 200, 40),
        (60, 180, 70),
        (40, 50, 230),
        (70, 80, 200),
    ]
    labels = ["A1", "A1", "B1", "B1", "C1", "C1"]
    features = expected_features([solid(c) for c in shades])
    model, classes, _ = linear.train_linear(
        features, labels, epochs=200, learning_rate=0.1, weight_decay=0.0, batch_size=6, seed=0
    )
    path = tmp_path / "layer.pt"
    linear.save_linear(path, model, classes, {"table": "cls", "feature_settings": SETTINGS})
    return path, model, classes


def test_a_prototype_checkpoint_classifies_images_in_the_order_given(tmp_path):
    classifier = DinoClassifier(backbone=FakeBackbone()).load(prototype_checkpoint(tmp_path))
    result = classifier.predict([solid(GREEN), solid(RED), solid(BLUE)])

    assert [label for label, _ in result] == ["B1", "A1", "C1"]
    assert [score for _, score in result] == pytest.approx([1.0, 1.0, 1.0], abs=1e-5)


def test_a_linear_checkpoint_gives_the_same_answers_as_the_layer_on_the_features(tmp_path):
    path, model, classes = linear_checkpoint(tmp_path)
    images = [solid(BLUE), solid((210, 40, 40)), solid((50, 190, 60))]
    labels, scores, _ = linear.predict(model, classes, expected_features(images))

    result = DinoClassifier(backbone=FakeBackbone()).load(path).predict(images)

    assert labels == ["C1", "A1", "B1"]
    assert [label for label, _ in result] == labels
    assert [score for _, score in result] == pytest.approx(scores, abs=1e-6)


def test_the_result_is_one_label_and_score_pair_per_image(tmp_path):
    classifier = DinoClassifier(backbone=FakeBackbone()).load(prototype_checkpoint(tmp_path))
    result = classifier.predict([solid(RED), solid(BLUE)])

    assert len(result) == 2
    for label, score in result:
        assert isinstance(label, str)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0


def test_no_images_give_no_answers_and_the_network_is_not_run(tmp_path):
    backbone = FakeBackbone()
    classifier = DinoClassifier(backbone=backbone).load(prototype_checkpoint(tmp_path))

    assert classifier.predict([]) == []
    assert backbone.shapes == []


def test_predicting_before_loading_is_an_error():
    with pytest.raises(RuntimeError, match="call load"):
        DinoClassifier(backbone=FakeBackbone()).predict([solid(RED)])


def test_a_checkpoint_of_an_unknown_kind_is_refused(tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="must be a .pt file .* or a .npz file"):
        DinoClassifier(backbone=FakeBackbone()).load(path)


def test_a_checkpoint_without_feature_settings_is_refused(tmp_path):
    path = tmp_path / "old.npz"
    save_prototypes(path, np.eye(3, dtype=np.float32), ["A1", "B1", "C1"], {"table": "cls"})
    with pytest.raises(ValueError, match="feature_settings"):
        DinoClassifier(backbone=FakeBackbone()).load(path)


def test_the_feature_table_named_in_the_checkpoint_is_used(tmp_path):
    path = prototype_checkpoint(tmp_path, table="patch_mean")
    result = DinoClassifier(backbone=FakeBackbone()).load(path).predict([solid(GREEN)])

    # With the summary token instead, the similarity would be far below 1.
    assert result[0][0] == "B1"
    assert result[0][1] == pytest.approx(1.0, abs=1e-5)


def test_the_image_size_of_the_checkpoint_is_used(tmp_path):
    backbone = FakeBackbone()
    path = prototype_checkpoint(tmp_path, settings={**SETTINGS, "image_size": 42})
    DinoClassifier(backbone=backbone).load(path).predict([solid(RED), solid(BLUE)])

    assert backbone.shapes == [(2, 3, 42, 42)]


def test_the_resize_mode_of_the_checkpoint_is_used(tmp_path):
    # A wide red image with a blue block: padding adds red bands, stretching does not.
    image = Image.new("RGB", (40, 10), RED)
    image.paste(BLUE, (15, 2, 25, 8))
    settings = {**SETTINGS, "resize_mode": "stretch"}
    path = prototype_checkpoint(tmp_path, settings=settings, images=[image])

    result = DinoClassifier(backbone=FakeBackbone()).load(path).predict([image])
    padded = expected_features([image], mode="pad")
    stretched = expected_features([image], mode="stretch")

    assert not np.allclose(padded, stretched, atol=1e-3)  # the two modes really differ here
    assert result[0][1] == pytest.approx(1.0, abs=1e-7)


def test_grey_and_tall_images_are_accepted(tmp_path):
    classifier = DinoClassifier(backbone=FakeBackbone()).load(prototype_checkpoint(tmp_path))
    result = classifier.predict([Image.new("L", (9, 30), 120), Image.new("RGBA", (16, 16))])

    assert len(result) == 2


def test_many_images_go_through_the_network_in_batches_with_the_same_answers(tmp_path):
    path = prototype_checkpoint(tmp_path)
    images = [solid(c) for c in (RED, GREEN, BLUE, GREEN, RED)]
    backbone = FakeBackbone()

    in_batches = DinoClassifier(backbone=backbone, batch_size=2).load(path).predict(images)
    at_once = DinoClassifier(backbone=FakeBackbone(), batch_size=64).load(path).predict(images)

    assert [shape[0] for shape in backbone.shapes] == [2, 2, 1]
    assert [label for label, _ in in_batches] == [label for label, _ in at_once]
    assert [s for _, s in in_batches] == pytest.approx([s for _, s in at_once], abs=1e-6)


def test_the_network_runs_without_gradients(tmp_path):
    backbone = FakeBackbone()
    DinoClassifier(backbone=backbone).load(prototype_checkpoint(tmp_path)).predict([solid(RED)])

    assert backbone.grad_was_on == [False]


def test_without_a_given_network_the_one_named_in_the_checkpoint_is_loaded(tmp_path, monkeypatch):
    asked = []

    def fake_load_backbone(model_name, revision, device):
        asked.append((model_name, revision, device))
        return FakeBackbone()

    monkeypatch.setattr(classifier_module, "load_backbone", fake_load_backbone)
    classifier = DinoClassifier(device="cpu").load(prototype_checkpoint(tmp_path))

    assert asked == [("fake/network", "abc123", "cpu")]
    assert classifier.predict([solid(BLUE)])[0][0] == "C1"
