"""Tests for fine-tuning DINOv2 (Track D).

A small stand-in network replaces DINOv2, so no test downloads anything and
every test runs on a CPU in a moment.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from hieroglyph.classification.transformer import finetune, linear
from hieroglyph.classification.transformer.images import prepare_image

RED, BLUE = (220, 30, 30), (40, 50, 230)
AUGMENT = {"rotation": 10, "shift": 0.06, "zoom": 0.12, "brightness": 0.25, "contrast": 0.25}
SETTINGS = {
    "name": "fake-ft",
    "track": "d",
    "protocol": "p1",
    "data_tag": "data-v1",
    "seeds": [0],
    "model": "fake/network",
    "revision": "abc123",
    "image_size": 28,
    "resize_mode": "pad",
    "start_from": "fake-linear",
    "epochs": 3,
    "batch_size": 4,
    "backbone_learning_rate": 0.05,
    "head_learning_rate": 0.05,
    "weight_decay": 0.0,
    "label_smoothing": 0.0,
    "warmup_epochs": 1,
    "max_grad_norm": 1.0,
    "half_precision": False,
    "augment": AUGMENT,
}


class FakeBackbone(torch.nn.Module):
    """Stands in for DINOv2: the summary token is a trained mix of the mean colour."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=3)
        self.mix = torch.nn.Linear(3, 3)

    def forward(self, pixel_values):
        summary = self.mix(pixel_values.mean(dim=(2, 3)))
        return SimpleNamespace(last_hidden_state=torch.stack([summary, summary], dim=1))


def solid(colour, size=(20, 12)) -> Image.Image:
    return Image.new("RGB", size, colour)


def left_mark() -> Image.Image:
    """A dark picture with a bright block on its left side."""
    image = Image.new("RGB", (40, 40), (20, 20, 20))
    image.paste((240, 240, 240), (4, 10, 16, 30))
    return image


def saved_crops(tmp_path) -> tuple[list, list[int]]:
    files, targets = [], []
    for i in range(8):
        path = tmp_path / f"crop{i}.png"
        solid(RED if i % 2 == 0 else BLUE).save(path)
        files.append(path)
        targets.append(i % 2)
    return files, targets


def new_model(seed=0) -> finetune.FineTunedDino:
    torch.manual_seed(seed)
    return finetune.FineTunedDino(FakeBackbone(), n_classes=2)


# --- config ---------------------------------------------------------------------------


def test_load_config_reads_a_full_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(SETTINGS), encoding="utf-8")
    assert finetune.load_config(path)["epochs"] == 3


def test_load_config_names_a_missing_setting(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({k: v for k, v in SETTINGS.items() if k != "epochs"}))
    with pytest.raises(ValueError, match="epochs"):
        finetune.load_config(path)


def test_load_config_names_a_missing_augment_setting(tmp_path):
    path = tmp_path / "config.yaml"
    broken = {**SETTINGS, "augment": {k: v for k, v in AUGMENT.items() if k != "zoom"}}
    path.write_text(yaml.safe_dump(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="zoom"):
        finetune.load_config(path)


# --- learning rate ----------------------------------------------------------------------


def test_learning_rate_rises_during_warm_up_then_falls_to_zero():
    factors = [finetune.learning_rate_factor(step, 10, 50) for step in range(50)]
    assert factors[0] == pytest.approx(0.1)
    assert factors[9] == pytest.approx(1.0)
    assert all(a < b for a, b in zip(factors[:9], factors[1:10]))
    assert all(a > b for a, b in zip(factors[10:], factors[11:]))
    assert max(factors) == pytest.approx(1.0)
    assert factors[-1] < 0.01


# --- random change of a training crop -------------------------------------------------


def test_random_change_with_middle_numbers_leaves_the_picture_alone():
    image = left_mark()
    changed = finetune.random_change(image, AUGMENT, [0.5] * 6)
    difference = np.abs(np.asarray(changed, dtype=int) - np.asarray(image, dtype=int))
    assert difference.max() <= 1


def test_random_change_never_mirrors_the_sign():
    generator = torch.Generator().manual_seed(0)
    for _ in range(40):
        numbers = torch.rand(6, generator=generator).tolist()
        pixels = np.asarray(finetune.random_change(left_mark(), AUGMENT, numbers), dtype=float)
        assert pixels[:, :20].mean() > pixels[:, 20:].mean()


def test_random_change_fills_new_area_with_the_border_colour():
    image = solid((10, 200, 30), size=(30, 30))
    changed = finetune.random_change(image, {**AUGMENT, "brightness": 0, "contrast": 0}, [0.0] * 6)
    assert np.abs(np.asarray(changed, dtype=int) - np.array([10, 200, 30])).max() <= 1


# --- dataset --------------------------------------------------------------------------


def test_dataset_without_changes_prepares_a_crop_like_the_frozen_model(tmp_path):
    files, targets = saved_crops(tmp_path)
    pixels, target = finetune.CropDataset(files, targets, 28, "pad")[1]
    assert target == 1
    assert torch.equal(pixels, prepare_image(solid(BLUE), 28, "pad"))


def test_dataset_with_changes_keeps_the_shape_and_varies(tmp_path):
    path = tmp_path / "mark.png"
    left_mark().save(path)
    data = finetune.CropDataset([path], [0], 28, "pad", AUGMENT)
    torch.manual_seed(0)
    first, second = data[0][0], data[0][0]
    assert first.shape == (3, 28, 28)
    assert not torch.equal(first, second)


# --- model ----------------------------------------------------------------------------


def test_model_scales_the_summary_token_to_length_one():
    model = new_model()
    pixels = torch.rand(5, 3, 28, 28)
    assert torch.allclose(model.embed(pixels).norm(dim=1), torch.ones(5), atol=1e-6)
    assert model(pixels).shape == (5, 2)


def test_start_head_copies_the_trained_linear_layer(tmp_path):
    layer = torch.nn.Linear(3, 2)
    linear.save_linear(tmp_path / "layer.pt", layer, ["A1", "B1"], {})
    model = new_model()
    finetune.start_head(model, tmp_path / "layer.pt", ["A1", "B1"])
    assert torch.equal(model.head.weight, layer.weight)
    assert torch.equal(model.head.bias, layer.bias)


def test_start_head_refuses_a_layer_for_other_classes(tmp_path):
    linear.save_linear(tmp_path / "layer.pt", torch.nn.Linear(3, 2), ["A1", "B1"], {})
    with pytest.raises(ValueError, match="classes"):
        finetune.start_head(new_model(), tmp_path / "layer.pt", ["A1", "C1"])


# --- training -------------------------------------------------------------------------


def toy_loader(tmp_path):
    files, targets = saved_crops(tmp_path)
    data = finetune.CropDataset(files, targets, 28, "pad")
    return files, torch.utils.data.DataLoader(data, batch_size=4, shuffle=True)


def test_fine_tune_changes_the_network_itself_and_learns(tmp_path):
    files, loader = toy_loader(tmp_path)
    model = new_model()
    before = model.backbone.mix.weight.detach().clone()
    settings = {**SETTINGS, "epochs": 30}
    history = finetune.fine_tune(model, loader, settings, "cpu", lambda m: 0.0, lambda m, e: None)
    assert not torch.equal(model.backbone.mix.weight, before)
    assert history[-1]["loss"] < history[1]["loss"]
    probabilities = finetune.class_probabilities(model, files, 28, "pad", "cpu")
    assert probabilities.argmax(axis=1).tolist() == [0, 1] * 4


def test_fine_tune_keeps_only_epochs_that_beat_every_earlier_one(tmp_path):
    _, loader = toy_loader(tmp_path)
    scores = iter([0.1, 0.2, 0.5, 0.4])  # before training, then epochs 1, 2, 3
    kept = []
    history = finetune.fine_tune(
        new_model(), loader, SETTINGS, "cpu", lambda m: next(scores), lambda m, e: kept.append(e)
    )
    assert kept == [1, 2]
    assert [row["epoch"] for row in history] == [0, 1, 2, 3]
    assert [row["score"] for row in history] == [0.1, 0.2, 0.5, 0.4]


def test_class_probabilities_keep_the_order_and_sum_to_one(tmp_path):
    files, _ = toy_loader(tmp_path)
    model = new_model()
    whole = finetune.class_probabilities(model, files, 28, "pad", "cpu", batch_size=3)
    assert whole.shape == (8, 2)
    assert np.allclose(whole.sum(axis=1), 1.0, atol=1e-6)
    one = finetune.class_probabilities(model, files[5:6], 28, "pad", "cpu")
    assert np.allclose(whole[5], one[0], atol=1e-6)


# --- checkpoint and the load / predict class ---------------------------------------------


def test_checkpoint_gives_back_the_same_model(tmp_path):
    files, _ = toy_loader(tmp_path)
    model = new_model(seed=3)
    finetune.save_checkpoint(tmp_path / "model.pt", model, ["A1", "B1"], {**SETTINGS, "epoch": 2})
    loaded, classes, meta = finetune.load_checkpoint(tmp_path / "model.pt", FakeBackbone())
    assert classes == ["A1", "B1"]
    assert meta["epoch"] == 2
    assert np.allclose(
        finetune.class_probabilities(model, files, 28, "pad", "cpu"),
        finetune.class_probabilities(loaded, files, 28, "pad", "cpu"),
    )


def test_classifier_returns_a_label_and_a_score_for_every_image(tmp_path):
    files, _ = toy_loader(tmp_path)
    model = new_model(seed=3)
    finetune.save_checkpoint(tmp_path / "model.pt", model, ["A1", "B1"], SETTINGS)
    classifier = finetune.FineTunedDinoClassifier(device="cpu", backbone=FakeBackbone())
    pairs = classifier.load(tmp_path / "model.pt").predict([solid(RED), solid(BLUE), solid(RED)])
    expected = finetune.class_probabilities(model, files[:3], 28, "pad", "cpu")
    assert [label for label, _ in pairs] == [["A1", "B1"][i] for i in expected.argmax(axis=1)]
    assert [score for _, score in pairs] == pytest.approx(expected.max(axis=1).tolist(), abs=1e-6)
    assert classifier.predict([]) == []


def test_classifier_must_be_loaded_first():
    with pytest.raises(RuntimeError, match="load"):
        finetune.FineTunedDinoClassifier(device="cpu").predict([solid(RED)])
