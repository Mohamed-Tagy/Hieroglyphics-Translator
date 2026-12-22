"""Tests for turning detector boxes into a pipeline prediction file (Track D)."""

import numpy as np
import pytest
from PIL import Image

from hieroglyph.classification.transformer.pipeline_file import (
    config_splits,
    cut_box,
    label_boxes,
    load_config,
)
from hieroglyph.evaluation.pipeline import check_pipeline_predictions


def make_page(width=40, height=30, mirrored=False) -> Image.Image:
    """A page whose pixel at column x, row y has the value x + 100 in red and y in green.

    A mirrored page counts the columns from the right, so the two pages differ.
    """
    columns = np.arange(width)[::-1] if mirrored else np.arange(width)
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[..., 0] = columns[None, :] + 100
    pixels[..., 1] = np.arange(height)[:, None]
    return Image.fromarray(pixels, mode="RGB")


class FakeClassifier:
    """Stands in for a classifier: the code depends on the left edge of the crop."""

    def __init__(self):
        self.sizes = []

    def predict(self, images):
        self.sizes += [image.size for image in images]
        answers = []
        for image in images:
            left_edge = image.getpixel((0, 0))[0] - 100
            answers.append(("A1", 0.75) if left_edge < 20 else ("B1", 0.5))
        return answers


def detection(image_id, bbox, score):
    return {"image_id": image_id, "category_id": 1, "bbox": list(bbox), "score": score}


# --- cutting one box --------------------------------------------------------------


def test_a_box_is_cut_the_way_the_dataset_crops_were_cut():
    page = make_page()
    crop = cut_box(page, [5, 7, 10, 4])
    assert crop.size == (10, 4)
    assert np.array_equal(np.asarray(crop), np.asarray(page.crop((5, 7, 15, 11))))


def test_fractional_corners_are_rounded_to_the_nearest_pixel():
    page = make_page()
    crop = cut_box(page, [4.6, 7.4, 10.0, 4.0])  # corners 4.6, 7.4, 14.6, 11.4
    assert np.array_equal(np.asarray(crop), np.asarray(page.crop((5, 7, 15, 11))))


def test_a_box_that_leaves_the_page_is_clipped_to_the_page():
    page = make_page(40, 30)
    crop = cut_box(page, [35, 25, 20, 20])
    assert crop.size == (5, 5)
    crop = cut_box(page, [-3, -2, 10, 10])
    assert crop.size == (7, 8)


@pytest.mark.parametrize("bbox", [[50, 5, 10, 10], [5, 40, 10, 10], [5.1, 5, 0.2, 10]])
def test_a_box_with_no_pixel_on_the_page_gives_nothing(bbox):
    assert cut_box(make_page(40, 30), bbox) is None


# --- labelling the boxes of a detector file -------------------------------------------


@pytest.fixture
def pages(tmp_path):
    """Two different page files on disk, and the map from image_id to file."""
    make_page().save(tmp_path / "one.png")
    make_page(mirrored=True).save(tmp_path / "two.png")
    return {1: tmp_path / "one.png", 2: tmp_path / "two.png"}


DETECTIONS = [
    detection(1, [0, 0, 10, 10], 0.9),  # page one, left edge 0: A1
    detection(2, [5, 5, 8, 6], 0.6),  # page two is mirrored, left edge 34: B1 (A1 on page one)
    detection(1, [25, 0, 10, 10], 0.2),  # left edge 25: B1; below the threshold in most tests
]


def test_each_kept_box_gets_the_code_and_score_of_the_classifier(pages):
    boxes, _ = label_boxes(DETECTIONS, pages, FakeClassifier(), min_score=0.5)
    assert boxes == [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9}
        | {"label": "A1", "label_score": 0.75},
        {"image_id": 2, "category_id": 1, "bbox": [5, 5, 8, 6], "score": 0.6}
        | {"label": "B1", "label_score": 0.5},
    ]


def test_boxes_below_the_score_threshold_are_left_out(pages):
    boxes, counts = label_boxes(DETECTIONS, pages, FakeClassifier(), min_score=0.5)
    assert len(boxes) == 2
    assert counts == {"n_detections": 3, "n_below_min_score": 1, "n_off_page": 0, "n_written": 2}


def test_a_box_exactly_at_the_threshold_is_kept(pages):
    boxes, _ = label_boxes(DETECTIONS, pages, FakeClassifier(), min_score=0.6)
    assert [box["score"] for box in boxes] == [0.9, 0.6]


def test_the_classifier_sees_the_crop_of_the_right_box(pages):
    classifier = FakeClassifier()
    label_boxes(DETECTIONS, pages, classifier, min_score=0.0)
    assert sorted(classifier.sizes) == [(8, 6), (10, 10), (10, 10)]


def test_the_boxes_keep_the_order_of_the_detector_file(pages):
    boxes, _ = label_boxes(DETECTIONS, pages, FakeClassifier(), min_score=0.0)
    assert [(box["image_id"], box["label"]) for box in boxes] == [(1, "A1"), (2, "B1"), (1, "B1")]


def test_a_box_with_no_pixel_on_the_page_is_left_out_and_counted(pages):
    detections = DETECTIONS[:1] + [detection(1, [500, 500, 10, 10], 0.9)]
    boxes, counts = label_boxes(detections, pages, FakeClassifier(), min_score=0.5)
    assert len(boxes) == 1
    assert (counts["n_off_page"], counts["n_written"]) == (1, 1)


def test_a_box_on_an_unknown_page_is_an_error(pages):
    with pytest.raises(ValueError, match="image_id 9"):
        label_boxes([detection(9, [0, 0, 5, 5], 0.9)], pages, FakeClassifier(), min_score=0.0)


def test_the_result_passes_the_check_of_the_scoring_code(pages):
    boxes, _ = label_boxes(DETECTIONS, pages, FakeClassifier(), min_score=0.0)
    check_pipeline_predictions(boxes, {1, 2}, ["A1", "B1"])


def test_a_file_without_boxes_gives_an_empty_result(pages):
    boxes, counts = label_boxes([], pages, FakeClassifier(), min_score=0.5)
    assert boxes == [] and counts["n_written"] == 0


# --- the config ---------------------------------------------------------------------

CONFIG = """
track: d
data_tag: data-v1
detector: contour-baseline
classifier: dinov2-small-linear
detections:
  val: results/predictions/det_contour_baseline-val.json
  test: results/predictions/det_contour_baseline-test.json
checkpoint: models/transformer/d_dinov2-small-linear_p1_seed0.pt
min_score: 0.5
"""


def test_a_complete_config_is_read(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    config = load_config(path)
    assert config["min_score"] == 0.5
    assert config["detections"]["test"].endswith("det_contour_baseline-test.json")


@pytest.mark.parametrize("key", ["detector", "classifier", "detections", "checkpoint", "min_score"])
def test_a_config_without_a_required_setting_is_rejected(tmp_path, key):
    lines = [line for line in CONFIG.splitlines() if not line.startswith(key)]
    if key == "detections":
        lines = [line for line in lines if not line.startswith("  ")]
    path = tmp_path / "config.yaml"
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_config(path)


@pytest.mark.parametrize("name", ["contour_baseline", "Contour"])
def test_a_detector_name_that_cannot_be_part_of_a_file_name_is_rejected(tmp_path, name):
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG.replace("contour-baseline", name), encoding="utf-8")
    with pytest.raises(ValueError, match="detector"):
        load_config(path)


# --- which classifier and which pages a config asks for ---------------------------------


def read(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return load_config(path)


def test_a_config_that_names_no_kind_of_classifier_means_the_linear_layer(tmp_path):
    assert read(tmp_path, CONFIG)["classifier_kind"] == "linear"


@pytest.mark.parametrize("kind", ["linear", "finetuned", "hog-svm"])
def test_the_kind_of_classifier_is_read_from_the_config(tmp_path, kind):
    assert read(tmp_path, CONFIG + f"classifier_kind: {kind}\n")["classifier_kind"] == kind


def test_an_unknown_kind_of_classifier_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="classifier_kind 'resnet'.*finetuned"):
        read(tmp_path, CONFIG + "classifier_kind: resnet\n")


def test_a_config_with_both_detector_files_runs_validation_then_test(tmp_path):
    assert config_splits(read(tmp_path, CONFIG)) == ["val", "test"]


def test_a_config_without_a_test_detector_file_runs_validation_only(tmp_path):
    lines = [line for line in CONFIG.splitlines() if not line.startswith("  test:")]
    assert config_splits(read(tmp_path, "\n".join(lines))) == ["val"]


def test_a_config_without_a_validation_detector_file_is_rejected(tmp_path):
    lines = [line for line in CONFIG.splitlines() if not line.startswith("  val:")]
    with pytest.raises(ValueError, match="detections.*val"):
        read(tmp_path, "\n".join(lines))
