"""Tests for the end-to-end pipeline score (shared scoring code, Track D)."""

import json
import math

import pytest

from hieroglyph.evaluation.pipeline import (
    RUN_COLUMNS,
    TrueBox,
    check_pipeline_predictions,
    count_boxes,
    parse_pipeline_name,
    score_pipeline_folder,
    score_pipeline_run,
    scores_from_box_counts,
    true_boxes,
)

LABELS = ["A1", "B1", "C1", "Z9"]
TRAINED = {"A1", "B1", "C1"}  # Z9 is a class without training examples.


def true(annotation_id, image_id, bbox, label):
    return TrueBox(
        annotation_id, image_id, tuple(float(v) for v in bbox), label, f"c{annotation_id}"
    )


def pred(image_id, bbox, label, score=0.9):
    return {
        "image_id": image_id,
        "category_id": 1,
        "bbox": list(bbox),
        "score": score,
        "label": label,
    }


# Three true boxes on page 1, far apart, 10 by 10 pixels each.
BOX_A = (0, 0, 10, 10)
BOX_B = (100, 0, 10, 10)
BOX_C = (200, 0, 10, 10)
TRUTH = [true(1, 1, BOX_A, "A1"), true(2, 1, BOX_B, "B1"), true(3, 1, BOX_C, "C1")]


def counts(predictions, truth=TRUTH):
    return count_boxes(predictions, truth, TRAINED)


# --- file names ---------------------------------------------------------------


def test_a_pipeline_file_name_gives_detector_and_classifier():
    run = parse_pipeline_name("pipe_contour-baseline_dinov2-small-linear.json")
    assert run == {"detector": "contour-baseline", "classifier": "dinov2-small-linear"}


@pytest.mark.parametrize(
    "name",
    [
        "pipe_yolo.json",
        "pipe_yolo_linear_seed0.json",
        "pipe_YOLO_linear.json",
        "det_yolo_linear.json",
        "pipe_yolo_linear.csv",
        "pipe_yolo_linear.meta.json",
    ],
)
def test_a_pipeline_file_name_that_breaks_the_pattern_is_rejected(name):
    with pytest.raises(ValueError, match="pipe_<detector>_<classifier>.json"):
        parse_pipeline_name(name)


# --- the check of a file --------------------------------------------------------


def check(predictions, split="test"):
    check_pipeline_predictions(predictions, {1, 2}, LABELS, split)


def test_a_well_formed_pipeline_file_passes_the_check():
    check([pred(1, BOX_A, "A1"), pred(2, BOX_B, "B1", score=0.0)])


def test_an_empty_list_of_boxes_passes_the_check():
    check([])


def test_a_file_that_is_not_a_list_of_boxes_is_reported():
    with pytest.raises(ValueError, match="list"):
        check({"boxes": []})


@pytest.mark.parametrize("key", ["image_id", "category_id", "bbox", "score", "label"])
def test_a_box_without_a_required_field_is_reported(key):
    box = pred(1, BOX_A, "A1")
    del box[key]
    with pytest.raises(ValueError, match=key):
        check([box])


def test_a_box_on_a_page_of_another_split_is_reported():
    with pytest.raises(ValueError, match="not a page of the val split"):
        check([pred(7, BOX_A, "A1")], split="val")


def test_a_category_other_than_one_is_reported():
    box = pred(1, BOX_A, "A1")
    box["category_id"] = 2
    with pytest.raises(ValueError, match="category_id"):
        check([box])


@pytest.mark.parametrize(
    "bbox", [(0, 0, 10), (0, 0, 0, 10), (0, 0, 10, -1), (0, 0, float("nan"), 10), "0 0 1 1"]
)
def test_a_box_that_is_not_four_numbers_with_a_positive_size_is_reported(bbox):
    box = pred(1, BOX_A, "A1")
    box["bbox"] = bbox if isinstance(bbox, str) else list(bbox)
    with pytest.raises(ValueError, match="bbox"):
        check([box])


@pytest.mark.parametrize("score", [-0.1, 1.5, float("nan"), "high"])
def test_a_score_outside_zero_to_one_is_reported(score):
    with pytest.raises(ValueError, match="score"):
        check([pred(1, BOX_A, "A1", score=score)])


def test_a_label_outside_labels_json_is_reported():
    with pytest.raises(ValueError, match="Q99"):
        check([pred(1, BOX_A, "Q99")])


def test_the_message_says_which_box_is_wrong():
    with pytest.raises(ValueError, match="box 1"):
        check([pred(1, BOX_A, "A1"), pred(1, BOX_B, "Q99")])


# --- counting --------------------------------------------------------------------


def test_every_box_found_with_the_right_code_is_a_perfect_score():
    c = counts([pred(1, BOX_A, "A1"), pred(1, BOX_B, "B1"), pred(1, BOX_C, "C1")])
    assert (c["n_true"], c["n_pred"], c["n_matched"], c["tp"]) == (3, 3, 3, 3)
    s = scores_from_box_counts(c)
    assert s["precision"] == s["recall"] == s["f1"] == 1.0
    assert s["det_f1"] == 1.0 and s["label_accuracy"] == 1.0


def test_a_right_box_with_a_wrong_code_is_a_false_alarm_and_a_miss():
    c = counts([pred(1, BOX_A, "A1"), pred(1, BOX_B, "C1"), pred(1, BOX_C, "C1")])
    assert (c["n_matched"], c["tp"], c["fp"], c["fn"]) == (3, 2, 1, 1)
    s = scores_from_box_counts(c)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["f1"] == pytest.approx(2 / 3)
    # The detector did nothing wrong; the classifier is right two times out of three.
    assert s["det_precision"] == s["det_recall"] == s["det_f1"] == 1.0
    assert s["label_accuracy"] == pytest.approx(2 / 3)


def test_a_box_that_overlaps_too_little_is_not_paired():
    # Shifted by 6 of 10 pixels: overlap 4 x 10 = 40, union 160, IoU 0.25.
    c = counts([pred(1, (6, 0, 10, 10), "A1")])
    assert (c["n_matched"], c["tp"], c["fp"], c["fn"]) == (0, 0, 1, 3)


def test_an_overlap_of_exactly_one_half_is_enough():
    # The upper half of box A: overlap 50, union 100, IoU 0.5.
    c = counts([pred(1, (0, 0, 10, 5), "A1")])
    assert (c["n_matched"], c["tp"]) == (1, 1)


def test_a_true_box_is_paired_with_one_predicted_box_only():
    c = counts([pred(1, BOX_A, "A1"), pred(1, (0, 0, 10, 9), "A1")])
    assert (c["n_pred"], c["n_matched"], c["tp"], c["fp"]) == (2, 1, 1, 1)


def test_boxes_are_paired_by_overlap_without_looking_at_the_code():
    # Two predictions on box A. The better-placed one has the wrong code. Pairing
    # by overlap takes it, so the sign counts as mislabelled, not as found.
    c = counts([pred(1, BOX_A, "B1"), pred(1, (0, 0, 10, 6), "A1")])
    assert (c["n_matched"], c["tp"], c["fp"], c["fn"]) == (1, 0, 2, 3)


def test_boxes_on_different_pages_are_never_paired():
    c = counts([pred(2, BOX_A, "A1")])
    assert (c["n_matched"], c["tp"], c["fp"], c["fn"]) == (0, 0, 1, 3)


def test_the_pairing_keeps_as_many_pairs_as_possible():
    # Prediction p overlaps both true boxes, prediction q only the first one.
    # Giving p its best box (the first) would leave q without a partner.
    truth = [true(1, 1, (0, 0, 10, 10), "A1"), true(2, 1, (5, 0, 10, 10), "B1")]
    p = pred(1, (2, 0, 10, 10), "B1")  # IoU 2/3 with the first box, 7/13 with the second.
    q = pred(1, (0, 0, 10, 6), "A1")  # IoU 0.6 with the first box, 0.23 with the second.
    c = counts([p, q], truth)
    assert (c["n_matched"], c["tp"]) == (2, 2)


def test_a_file_without_boxes_scores_zero_and_has_no_precision():
    c = counts([])
    assert (c["n_pred"], c["tp"], c["fn"]) == (0, 0, 3)
    s = scores_from_box_counts(c)
    assert math.isnan(s["precision"]) and math.isnan(s["label_accuracy"])
    assert s["recall"] == 0.0 and s["f1"] == 0.0


def test_the_detector_scores_count_a_pair_whatever_its_code():
    # Four predictions for three true boxes: two are paired, one of them with the wrong code.
    far = [pred(1, (300, 0, 10, 10), "C1"), pred(1, (400, 0, 10, 10), "C1")]
    c = counts([pred(1, BOX_A, "A1"), pred(1, BOX_B, "A1")] + far)
    assert (c["n_pred"], c["n_true"], c["n_matched"], c["tp"]) == (4, 3, 2, 1)
    s = scores_from_box_counts(c)
    assert s["det_precision"] == pytest.approx(2 / 4)
    assert s["det_recall"] == pytest.approx(2 / 3)
    assert s["det_f1"] == pytest.approx(4 / 7)
    assert s["precision"] == pytest.approx(1 / 4)
    assert s["recall"] == pytest.approx(1 / 3)
    assert s["f1"] == pytest.approx(2 / 7)


def test_recall_is_detector_recall_times_label_accuracy():
    c = counts([pred(1, BOX_A, "A1"), pred(1, BOX_B, "A1"), pred(1, (300, 0, 10, 10), "C1")])
    s = scores_from_box_counts(c)
    assert s["recall"] == pytest.approx(s["det_recall"] * s["label_accuracy"])
    assert s["precision"] == pytest.approx(s["det_precision"] * s["label_accuracy"])


# --- true boxes that cannot be scored ----------------------------------------------

UNKNOWN_BOX = true(4, 1, (300, 0, 10, 10), "UNKNOWN")
UNTRAINED_BOX = true(5, 1, (400, 0, 10, 10), "Z9")


@pytest.mark.parametrize("box", [UNKNOWN_BOX, UNTRAINED_BOX])
def test_a_true_box_that_cannot_be_scored_is_not_a_miss(box):
    c = counts([], TRUTH + [box])
    assert (c["n_true"], c["n_true_ignored"], c["fn"]) == (3, 1, 3)


@pytest.mark.parametrize("box", [UNKNOWN_BOX, UNTRAINED_BOX])
def test_a_prediction_on_a_box_that_cannot_be_scored_is_not_a_false_alarm(box):
    c = counts([pred(1, BOX_A, "A1"), pred(1, box.bbox_xywh, "A1")], TRUTH + [box])
    assert (c["n_pred"], c["n_pred_ignored"], c["tp"], c["fp"]) == (1, 1, 1, 0)


def test_a_prediction_goes_to_a_scorable_box_before_an_ignored_one():
    # The prediction overlaps the ignored box more (IoU 0.8) than the scorable one (0.6).
    truth = [true(1, 1, (0, 0, 10, 6), "A1"), true(2, 1, (0, 0, 10, 8), "UNKNOWN")]
    c = counts([pred(1, (0, 0, 10, 10), "A1")], truth)
    assert (c["n_matched"], c["tp"], c["n_pred_ignored"], c["fn"]) == (1, 1, 0, 0)


def test_only_one_prediction_is_dropped_for_each_ignored_box():
    box = UNKNOWN_BOX.bbox_xywh
    c = counts([pred(1, box, "A1"), pred(1, box, "B1", score=0.5)], TRUTH + [UNKNOWN_BOX])
    assert (c["n_pred"], c["n_pred_ignored"], c["fp"]) == (1, 1, 1)


# --- one run, per source ------------------------------------------------------------

SOURCES = {1: "meh", 2: "unas"}
TWO_PAGES = TRUTH + [true(6, 2, BOX_A, "A1"), true(7, 2, BOX_B, "B1")]


def run_rows(predictions):
    table = score_pipeline_run(predictions, TWO_PAGES, TRAINED, SOURCES)
    return {row["subset"]: row for _, row in table.iterrows()}


def test_a_run_is_scored_on_all_pages_and_per_source():
    rows = run_rows([pred(1, BOX_A, "A1"), pred(2, BOX_A, "A1"), pred(2, BOX_B, "A1")])
    assert list(rows) == ["main", "source_meh", "source_unas"]
    assert (rows["main"]["n_pages"], rows["main"]["n_true"], rows["main"]["tp"]) == (2, 5, 2)
    assert (rows["source_meh"]["n_pages"], rows["source_meh"]["n_true"]) == (1, 3)
    assert (rows["source_unas"]["tp"], rows["source_unas"]["fp"], rows["source_unas"]["fn"]) == (
        1,
        1,
        1,
    )
    assert rows["source_unas"]["f1"] == pytest.approx(0.5)


def test_the_counts_of_the_sources_add_up_to_the_main_row():
    rows = run_rows([pred(1, BOX_A, "A1"), pred(1, BOX_C, "A1"), pred(2, BOX_B, "B1")])
    for key in ["n_pages", "n_true", "n_pred", "n_matched", "tp", "fp", "fn"]:
        assert rows["main"][key] == rows["source_meh"][key] + rows["source_unas"][key]


# --- reading the ground truth and a folder --------------------------------------------


def make_pages() -> dict:
    """A COCO file of two pages in the layout of data/splits/pages_test.json."""
    images = [{"id": 1, "file_name": "meh/a.jpg"}, {"id": 2, "file_name": "unas/b.jpg"}]
    annotations = [
        {"id": t.annotation_id, "image_id": t.image_id, "bbox": list(t.bbox_xywh), "label": t.label}
        | {"crop_id": t.crop_id, "category_id": 1}
        for t in TWO_PAGES
    ]
    return {"images": images, "annotations": annotations}


def test_true_boxes_are_read_from_the_coco_file():
    boxes = true_boxes(make_pages())
    assert boxes == TWO_PAGES


def write_file(folder, name, predictions):
    (folder / name).write_text(json.dumps(predictions), encoding="utf-8")


def test_every_pipeline_file_in_a_folder_is_scored(tmp_path):
    write_file(tmp_path, "pipe_yolo_linear.json", [pred(1, BOX_A, "A1")])
    write_file(tmp_path, "pipe_contour_linear.json", [pred(2, BOX_A, "A1"), pred(2, BOX_B, "B1")])
    # Files of other kinds in the same folder are left alone.
    write_file(tmp_path, "pipe_yolo_linear.meta.json", {"min_score": 0.3})
    write_file(tmp_path, "det_yolo_unsliced.json", [{"image_id": 1}])
    (tmp_path / "d_proto_p1_seed0.csv").write_text("crop_id\n", encoding="utf-8")

    runs = score_pipeline_folder(tmp_path, make_pages(), TRAINED, LABELS, SOURCES)
    assert list(runs.columns) == RUN_COLUMNS
    assert sorted(runs["run"].unique()) == ["pipe_contour_linear", "pipe_yolo_linear"]
    main = runs[runs["subset"] == "main"].set_index("detector")
    assert main.loc["yolo", "classifier"] == "linear"
    assert (main.loc["yolo", "tp"], main.loc["contour", "tp"]) == (1, 2)


def test_pages_of_other_splits_are_not_counted(tmp_path):
    write_file(tmp_path, "pipe_yolo_linear.json", [pred(1, BOX_A, "A1")])
    sources = {**SOURCES, 3: "meh", 4: "mmm"}  # pages.csv lists the pages of every split
    runs = score_pipeline_folder(tmp_path, make_pages(), TRAINED, LABELS, sources)
    assert list(runs["subset"]) == ["main", "source_meh", "source_unas"]
    assert list(runs["n_pages"]) == [2, 1, 1]


def test_a_bad_pipeline_file_stops_the_scoring_and_names_the_file(tmp_path):
    write_file(tmp_path, "pipe_yolo_linear.json", [pred(1, BOX_A, "A1")])
    write_file(tmp_path, "pipe_zzz_linear.json", [pred(1, BOX_A, "Q99")])
    with pytest.raises(ValueError, match="pipe_zzz_linear.json.*Q99"):
        score_pipeline_folder(tmp_path, make_pages(), TRAINED, LABELS, SOURCES)


def test_a_pipeline_file_with_a_bad_name_stops_the_scoring(tmp_path):
    write_file(tmp_path, "pipe_yolo_linear_seed0.json", [])
    with pytest.raises(ValueError, match="pipe_yolo_linear_seed0.json"):
        score_pipeline_folder(tmp_path, make_pages(), TRAINED, LABELS, SOURCES)


def test_a_folder_without_pipeline_files_gives_an_empty_table(tmp_path):
    runs = score_pipeline_folder(tmp_path, make_pages(), TRAINED, LABELS, SOURCES)
    assert runs.empty and list(runs.columns) == RUN_COLUMNS
