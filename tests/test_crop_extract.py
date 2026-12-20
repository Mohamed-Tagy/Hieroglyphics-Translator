"""Tests for detector-to-crop extraction (Track E, classifier-agnostic)."""

from __future__ import annotations

from PIL import Image

from hieroglyph.pipeline.crop_extract import detections_from_coco, extract_crops, make_detection_id
from hieroglyph.pipeline.schema import Detection


def _fake_pages():
    # image_id 1: 100x100 white; image_id 2: 50x80
    return {1: Image.new("RGB", (100, 100), 255), 2: Image.new("RGB", (50, 80), 128)}


def test_stable_detection_id_deterministic():
    a = make_detection_id(1, (10, 20, 30, 40), 0.5)
    b = make_detection_id(1, (10, 20, 30, 40), 0.5)
    assert a == b
    assert a.startswith("d1_")


def test_detections_from_coco():
    recs = [
        {"image_id": 1, "bbox": [1, 2, 3, 4], "score": 0.9},
        {"image_id": 1, "bbox": [5, 6, 7, 8], "score": 0.8},
    ]
    dets = detections_from_coco(recs)
    assert len(dets) == 2
    assert dets[0].bbox_xywh == (1, 2, 3, 4)
    assert dets[0].confidence == 0.9
    # New ID contract: full-precision content id (9dp), collision-safe.
    assert dets[0].detection_id.startswith("d1_1.000000000_2.000000000_3.000000000_4.000000000_0.900000000")
    assert len({d.detection_id for d in dets}) == 2  # unique


def test_detections_from_coco_requires_image_id():
    import pytest

    with pytest.raises(ValueError):
        detections_from_coco([{"bbox": [1, 2, 3, 4], "score": 0.5}])  # no image_id, no default


def test_detection_rejects_zero_area():
    import pytest

    with pytest.raises(ValueError):
        Detection(image_id=1, detection_id="d", bbox_xywh=(0, 0, 0, 10), confidence=0.5)


def test_detection_rejects_conf_out_of_range():
    import pytest

    with pytest.raises(ValueError):
        Detection(image_id=1, detection_id="d", bbox_xywh=(0, 0, 10, 10), confidence=1.5)


def test_extract_preserves_original_box_and_produces_crop():
    pages = _fake_pages()
    dets = [Detection(image_id=1, detection_id="d1_10_10_20_20_0.900000", bbox_xywh=(10, 10, 20, 20), confidence=0.9)]
    crops = extract_crops(dets, pages, save_crops=False)
    assert len(crops) == 1
    c = crops[0]
    assert c.status == "ok"
    assert c.bbox_xywh == (10, 10, 20, 20)  # original preserved
    assert c.crop_ref is not None  # in-memory image


def test_extract_clips_out_of_bounds_but_preserves_original():
    pages = {1: Image.new("RGB", (100, 100), 255)}
    # box extends past right/bottom edge
    dets = [Detection(image_id=1, detection_id="d", bbox_xywh=(90, 90, 50, 50), confidence=0.9)]
    crops = extract_crops(dets, pages, save_crops=False)
    c = crops[0]
    assert c.status == "ok"
    assert c.bbox_xywh == (90, 90, 50, 50)  # original preserved
    assert "clipped_box" in c.extra
    assert "original_box" in c.extra


def test_extract_zero_area_after_clip_marks_invalid():
    pages = {1: Image.new("RGB", (100, 100), 255)}
    # box entirely outside page -> clipped to zero area
    dets = [Detection(image_id=1, detection_id="d", bbox_xywh=(500, 500, 10, 10), confidence=0.9)]
    crops = extract_crops(dets, pages, save_crops=False)
    c = crops[0]
    assert c.status == "invalid_box"


def test_extract_missing_page_status():
    pages = _fake_pages()  # no image_id 99
    dets = [Detection(image_id=99, detection_id="d", bbox_xywh=(1, 2, 3, 4), confidence=0.5)]
    crops = extract_crops(dets, pages, save_crops=False)
    assert crops[0].status == "missing_page"


def test_extract_empty_detections_returns_empty():
    crops = extract_crops([], _fake_pages(), save_crops=False)
    assert crops == []


def test_extract_saves_files_when_requested(tmp_path):
    pages = {1: Image.new("RGB", (100, 100), 255)}
    dets = [Detection(image_id=1, detection_id="d1_0_0_10_10_0.700000", bbox_xywh=(0, 0, 10, 10), confidence=0.7)]
    crops = extract_crops(dets, pages, save_crops=True, crop_root=tmp_path)
    assert crops[0].status == "ok"
    assert (tmp_path / f"crop_{crops[0].detection_id}.png").exists()


def test_extract_resize_and_normalize_flagged():
    pages = {1: Image.new("RGB", (100, 100), 255)}
    dets = [Detection(image_id=1, detection_id="d", bbox_xywh=(10, 10, 20, 20), confidence=0.8)]
    crops = extract_crops(dets, pages, save_crops=False, resize=32, normalize=((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    assert crops[0].status == "ok"
    assert crops[0].extra.get("normalized") is True
    img = crops[0].crop_ref
    assert img.size == (32, 32)


def test_crop_id_stable_and_derived():
    dets = [Detection(image_id=2, detection_id="xyz", bbox_xywh=(1, 2, 3, 4), confidence=0.5)]
    crops = extract_crops(dets, {2: (50, 50)}, save_crops=False)  # size-only, no PIL
    assert crops[0].crop_id == f"crop_{dets[0].detection_id}"
    assert crops[0].status == "ok"  # geometry-only works with size tuple


def test_detection_ids_collision_free_and_deterministic():
    """Near-identical boxes/scores that collide under coarse rounding get distinct
    stable ids (content base + deterministic suffix), never merged/overwritten."""
    from hieroglyph.pipeline.matching import assign_detection_ids

    d1 = Detection(1, "x", (10.0, 20.0, 30.0, 40.0), 0.5)
    d2 = Detection(1, "x", (10.004, 20.0, 30.0, 40.0), 0.5)  # collide at 2dp
    d3 = Detection(1, "x", (10.0, 20.0, 30.0, 40.0), 0.5)  # genuine content dup
    a = assign_detection_ids([d1, d2, d3])
    ids = [d.detection_id for d in a]
    assert len(set(ids)) == 3
    # deterministic: same input order -> same ids
    assert [d.detection_id for d in assign_detection_ids([d1, d2, d3])] == ids
    # input order preserved
    assert [d.bbox_xywh for d in a] == [(10.0, 20.0, 30.0, 40.0), (10.004, 20.0, 30.0, 40.0), (10.0, 20.0, 30.0, 40.0)]


def test_predictions_do_not_reuse_gt_crop_ids():
    """Predicted crop ids are prefixed 'crop_' from detection ids and never equal
    a GT dataset crop_id (which are dataset strings like 'unas_070000')."""
    from hieroglyph.pipeline.crop_extract import extract_crops

    dets = [Detection(1, "d1_1.000000000_2.000000000_3.000000000_4.000000000_0.500000000", (1, 2, 3, 4), 0.9)]
    crops = extract_crops(dets, {1: (100, 100)}, save_crops=False)
    gt_like_ids = {"unas_070000", "meh_106_1_0000", "mmm_ABI_0001"}
    assert crops[0].crop_id not in gt_like_ids
    assert crops[0].crop_id.startswith("crop_")