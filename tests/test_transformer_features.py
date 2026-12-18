"""Tests for the crop preparation and the feature cache of Track D.

No test downloads DINOv2. A tiny stand-in network is used instead, so the tests
run in seconds on any machine.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from hieroglyph.classification.transformer.features import (
    embed_batch,
    exact_gpu_arithmetic,
    extract_features,
    freeze,
    load_config,
    load_features,
    save_features,
    select_rows,
)
from hieroglyph.classification.transformer.images import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    border_colour,
    pad_to_square,
    prepare_image,
)

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
BLUE = (0, 0, 255)


def framed(width: int, height: int, frame, inside) -> Image.Image:
    """An image of one colour with a one-pixel frame of another colour."""
    image = Image.new("RGB", (width, height), frame)
    image.paste(Image.new("RGB", (width - 2, height - 2), inside), (1, 1))
    return image


class FakeBackbone(torch.nn.Module):
    """Stands in for DINOv2: one summary token, then one token per image quarter.

    A patch token holds the mean colour of its quarter. The summary token holds the
    mean colour of the whole image plus 100, so the two kinds cannot be mixed up.
    """

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(3, 3)
        self.calls = 0
        self.grad_was_on = []

    def forward(self, pixel_values):
        self.calls += 1
        self.grad_was_on.append(torch.is_grad_enabled())
        half = pixel_values.shape[-1] // 2
        whole = pixel_values.mean(dim=(2, 3)) + 100.0  # stands out from the patch tokens
        quarters = [
            pixel_values[:, :, rows, cols].mean(dim=(2, 3))
            for rows in (slice(0, half), slice(half, None))
            for cols in (slice(0, half), slice(half, None))
        ]
        tokens = torch.stack([whole, *quarters], dim=1)
        return SimpleNamespace(last_hidden_state=tokens)


# --- preparing one image ------------------------------------------------------


def test_border_colour_is_the_colour_of_the_frame():
    assert border_colour(framed(12, 8, RED, BLUE)) == RED


def test_wide_image_is_padded_to_a_square_with_the_sign_in_the_middle():
    square = pad_to_square(framed(40, 10, WHITE, BLACK))
    assert square.size == (40, 40)
    assert square.getpixel((20, 20)) == BLACK  # the sign is still there
    assert square.getpixel((20, 2)) == WHITE  # above it: padding in the border colour
    assert square.getpixel((20, 37)) == WHITE


def test_tall_image_is_padded_left_and_right():
    square = pad_to_square(framed(10, 40, WHITE, BLACK))
    assert square.size == (40, 40)
    assert square.getpixel((20, 20)) == BLACK
    assert square.getpixel((2, 20)) == WHITE
    assert square.getpixel((37, 20)) == WHITE


def test_square_image_is_not_changed():
    image = framed(16, 16, RED, BLUE)
    assert np.array_equal(np.asarray(pad_to_square(image)), np.asarray(image))


def test_grey_image_becomes_three_channel():
    grey = Image.new("L", (30, 12), 200)
    square = pad_to_square(grey)
    assert square.mode == "RGB"
    assert square.getpixel((15, 15)) == (200, 200, 200)


def test_prepared_image_has_the_asked_size_and_imagenet_scaling():
    tensor = prepare_image(Image.new("RGB", (20, 20), WHITE), size=28, resize_mode="pad")
    assert tensor.shape == (3, 28, 28)
    assert tensor.dtype == torch.float32
    for channel in range(3):
        expected = (1.0 - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel]
        assert tensor[channel].mean().item() == pytest.approx(expected, abs=1e-5)


def test_pad_keeps_the_shape_of_the_sign_and_stretch_does_not():
    wide = framed(40, 10, WHITE, BLACK)
    padded = prepare_image(wide, size=28, resize_mode="pad")
    stretched = prepare_image(wide, size=28, resize_mode="stretch")
    # Row 5 of 28 lies in the padding for "pad", but inside the sign for "stretch".
    assert padded[0, 5, 14].item() > 1.5  # white
    assert stretched[0, 5, 14].item() < -1.5  # black


def test_unknown_resize_mode_is_refused():
    with pytest.raises(ValueError, match="resize_mode"):
        prepare_image(Image.new("RGB", (8, 8)), size=28, resize_mode="crop")


# --- running the network ------------------------------------------------------


def test_freeze_stops_training_of_every_weight():
    model = freeze(FakeBackbone())
    assert not model.training
    assert all(not weight.requires_grad for weight in model.parameters())


def test_exact_gpu_arithmetic_switches_off_the_low_precision_shortcut():
    torch.backends.cudnn.allow_tf32 = True
    exact_gpu_arithmetic()
    assert torch.backends.cudnn.allow_tf32 is False
    assert torch.backends.cuda.matmul.allow_tf32 is False


def test_embed_batch_returns_summary_token_and_mean_of_patch_tokens():
    batch = torch.zeros(2, 3, 4, 4)
    batch[1, :, :2, :2] = 8.0  # second image: top-left quarter is bright
    cls, patch_mean = embed_batch(FakeBackbone(), batch)
    assert cls.shape == (2, 3) and patch_mean.shape == (2, 3)
    assert cls.dtype == np.float32
    assert cls[0].tolist() == [100.0, 100.0, 100.0]
    assert cls[1].tolist() == [102.0, 102.0, 102.0]  # mean of the whole image, plus 100
    assert patch_mean[1].tolist() == [2.0, 2.0, 2.0]  # mean of quarters 8, 0, 0, 0


def test_extract_features_keeps_the_order_and_handles_a_last_small_batch(tmp_path):
    paths = []
    for number in range(7):
        path = tmp_path / f"crop_{number}.png"
        Image.new("L", (12, 12), number * 30).save(path)
        paths.append(path)
    model = FakeBackbone()

    features = extract_features(model, paths, image_size=28, resize_mode="pad", batch_size=3)

    assert set(features) == {"cls", "patch_mean"}
    assert features["cls"].shape == (7, 3)
    assert model.calls == 3  # batches of 3, 3 and 1
    assert model.grad_was_on == [False, False, False]
    brightness = features["cls"][:, 0]
    assert all(brightness[i] < brightness[i + 1] for i in range(6))  # same order as the paths


# --- the cache on disk --------------------------------------------------------


def make_features(n: int = 4) -> dict:
    values = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    return {"cls": values, "patch_mean": values + 100}


def test_saved_features_are_read_back_unchanged(tmp_path):
    ids = ["unas_1", "mmm_2", "meh_3", "meh_4"]
    save_features(tmp_path / "demo", ids, make_features(), {"model": "fake", "image_size": 28})

    crop_ids, features, meta = load_features(tmp_path / "demo")

    assert crop_ids == ids
    assert np.array_equal(features["cls"], make_features()["cls"])
    assert np.array_equal(features["patch_mean"], make_features()["patch_mean"])
    assert meta["model"] == "fake"
    assert meta["n_crops"] == 4 and meta["dimension"] == 3


def test_saving_refuses_a_table_with_the_wrong_number_of_rows(tmp_path):
    with pytest.raises(ValueError, match="rows"):
        save_features(tmp_path / "demo", ["a", "b"], make_features(4), {})


def test_saving_refuses_a_crop_listed_twice(tmp_path):
    with pytest.raises(ValueError, match="more than once"):
        save_features(tmp_path / "demo", ["a", "b", "b", "c"], make_features(4), {})


def test_select_rows_follows_the_asked_order():
    table = make_features()["cls"]
    picked = select_rows(["a", "b", "c", "d"], table, ["d", "b"])
    assert picked.tolist() == [table[3].tolist(), table[1].tolist()]


def test_select_rows_names_a_crop_that_has_no_features():
    with pytest.raises(ValueError, match="no features for crop: x9"):
        select_rows(["a", "b", "c", "d"], make_features()["cls"], ["a", "x9"])


# --- the config file ----------------------------------------------------------

CONFIG = """
name: dinov2-small
data_tag: data-v1
model: facebook/dinov2-small
revision: abc123
patch_size: 14
image_size: 224
resize_mode: pad
batch_size: 64
"""


def test_config_is_read(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    config = load_config(path)
    assert config["model"] == "facebook/dinov2-small"
    assert config["image_size"] == 224


def test_config_with_a_missing_setting_is_refused(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(CONFIG.replace("revision: abc123\n", ""), encoding="utf-8")
    with pytest.raises(ValueError, match="revision"):
        load_config(path)


def test_image_size_must_be_a_whole_number_of_patches(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(CONFIG.replace("image_size: 224", "image_size: 230"), encoding="utf-8")
    with pytest.raises(ValueError, match="multiple of 14"):
        load_config(path)
