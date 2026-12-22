"""Offline tests for the end-to-end pipeline orchestrator (mocks only).

These tests use synthetic pages and a FakeClassifier. They prove orchestration,
association, boundary handling, structured output, detection-only mode, missing-
classifier errors, lazy loading and coordinate/confidence preservation. They do
NOT run the real detector or the real Track D model (both require downloads /
real artifacts not exercised here).
"""

import pytest
from PIL import Image

from hieroglyph.pipeline.e2e import (
    STATUS_CLASSIFIER_ERROR,
    STATUS_MISSING_PAGE,
    STATUS_NO_CLASSIFIER,
    STATUS_OK,
    require_classifier,
    run_pipeline,
)


def make_page(width=60, height=40, colour=(200, 200, 200)) -> Image.Image:
    return Image.new("RGB", (width, height), colour)


def rec(image_id, bbox, score):
    return {"image_id": image_id, "bbox": list(bbox), "score": score}


class FakeClassifier:
    """Stands in for a classifier: label from crop size, score fixed."""

    def __init__(self):
        self.seen = []

    def predict(self, images):
        self.seen.append([im.size for im in images])
        return [(f"L{i}", 0.42 + 0.01 * i) for i in range(len(images))]


def test_one_output_row_per_detection_with_original_coords_and_conf():
    pages = {1: make_page()}
    detections = [rec(1, [5, 6, 10, 8], 0.91), rec(1, [20, 20, 12, 9], 0.77)]
    out = run_pipeline(pages, detections, classifier=None, classifier_name=None)

    assert out.n_detections == 2
    assert len(out.rows) == 2
    for row, det in zip(out.rows, detections):
        assert row.bbox_xywh == tuple(det["bbox"])           # original preserved
        assert row.detection_confidence == det["score"]       # original conf preserved
        assert row.status == STATUS_NO_CLASSIFIER             # detection-only
        assert row.predicted_label is None
        assert row.classifier_score is None
    assert out.classification_enabled is False
    assert out.n_detection_only == 2


def test_clipping_reports_clipped_box_but_keeps_original():
    # Box extends past the right/bottom edge.
    pages = {1: make_page(width=50, height=40)}
    detections = [rec(1, [40, 30, 30, 20], 0.8)]  # right=70>50, bottom=50>40
    out = run_pipeline(pages, detections, classifier=None)
    row = out.rows[0]
    # original untouched
    assert row.bbox_xywh == (40, 30, 30, 20)
    # clipped box reported separately, inside page
    assert row.clipped_bbox_xywh == (40, 30, 10, 10)
    assert row.crop_status == "ok"
    assert row.status == STATUS_NO_CLASSIFIER


def test_classifier_invocation_and_label_score_separation():
    pages = {1: make_page()}
    detections = [rec(1, [5, 5, 10, 10], 0.93)]
    clf = FakeClassifier()
    out = run_pipeline(
        pages, detections, classifier=clf, classifier_name="fake", classifier_loaded=True
    )
    assert clf.seen == [[(10, 10)]]  # got one crop of the right size
    row = out.rows[0]
    assert row.status == STATUS_OK
    assert row.predicted_label == "L0"
    assert row.classifier_score == pytest.approx(0.42)
    assert row.detection_confidence == 0.93           # detection conf untouched
    assert row.classifier_score != row.detection_confidence  # separate fields
    assert row.classified is True


def test_detection_only_does_not_touch_classifier():
    # Detection-only is signalled by classifier=None (no classifier selected).
    out = run_pipeline({1: make_page()}, [rec(1, [1, 1, 5, 5], 0.5)],
                      classifier=None, classifier_name=None)
    assert out.n_detection_only == 1
    assert not out.classification_enabled
    assert out.rows[0].status == STATUS_NO_CLASSIFIER


def test_missing_page_recorded_not_dropped():
    # Detection references image_id 2, but only page 1 exists.
    pages = {1: make_page()}
    out = run_pipeline(pages, [rec(2, [1, 1, 5, 5], 0.6)], classifier=None)
    row = out.rows[0]
    assert row.image_id == 2
    assert row.status == STATUS_MISSING_PAGE
    assert row.predicted_label is None


def test_classifier_returning_wrong_count_raises():
    class WrongCount:
        def predict(self, images):
            return [("A1", 0.5)]  # one answer for two crops

    pages = {1: make_page()}
    detections = [rec(1, [1, 1, 5, 5], 0.9), rec(1, [20, 20, 5, 5], 0.8)]
    with pytest.raises(ValueError, match="different number of answers"):
        run_pipeline(pages, detections, classifier=WrongCount(),
                     classifier_name="w", classifier_loaded=True)


def test_classifier_returning_bad_score_raises():
    class BadScore:
        def predict(self, images):
            return [("A1", 1.5)]  # out of range

    pages = {1: make_page()}
    with pytest.raises(ValueError, match="out-of-range"):
        run_pipeline(pages, [rec(1, [1, 1, 5, 5], 0.9)], classifier=BadScore(),
                     classifier_name="b", classifier_loaded=True)


def test_classifier_not_loaded_raises():
    class Unloaded:
        def predict(self, images):
            return [("A1", 0.5)]

    with pytest.raises(ValueError, match="not loaded"):
        run_pipeline({1: make_page()}, [rec(1, [1, 1, 5, 5], 0.9)],
                     classifier=Unloaded(), classifier_name="u", classifier_loaded=False)


def test_unavailable_classifier_raises_actionable_error():
    with pytest.raises(RuntimeError, match="UNAVAILABLE"):
        require_classifier(None, classifier_name="a-b-c", available=False)


def test_unloaded_classifier_raises():
    with pytest.raises(RuntimeError, match="not loaded"):
        require_classifier(None, classifier_name="dino-ft", available=True)


def test_tracks_abc_are_unavailable_by_default():
    # A/B/C must never be silently available; requesting them raises.
    for name in ["a-classical", "b-cnn", "c-siamese"]:
        with pytest.raises(RuntimeError, match="UNAVAILABLE"):
            require_classifier(None, classifier_name=name, available=False)


def test_rejected_input_record_reported_in_extra():
    # A record missing bbox is rejected and surfaced, not silently dropped.
    pages = {1: make_page()}
    out = run_pipeline(pages, [{"image_id": 1, "score": 0.5}], classifier=None)
    assert out.extra["rejected_records"], "rejected record should be reported"
    assert out.n_detections == 0


def test_aggregate_counts_are_consistent():
    pages = {1: make_page()}
    detections = [rec(1, [1, 1, 5, 5], 0.9), rec(1, [30, 30, 5, 5], 0.8)]
    clf = FakeClassifier()
    out = run_pipeline(pages, detections, classifier=clf,
                      classifier_name="f", classifier_loaded=True)
    assert out.n_detections == 2
    assert out.n_crops_ok == 2
    assert out.n_classified == 2
    assert out.n_with_errors == 0