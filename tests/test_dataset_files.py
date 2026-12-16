"""Checks on the split files stored in Git (data/splits/).

They need only the CSV and JSON files, not the images, so they run on any
machine. They are skipped while the files do not exist yet.
"""

import csv
import json
from collections import defaultdict

import pytest

from hieroglyph.data.labels import UNKNOWN, clean_label
from hieroglyph.utils import paths

SPLIT_DIR = paths.splits_dir()
pytestmark = pytest.mark.skipif(
    not (SPLIT_DIR / "crops.csv").exists(), reason="data/splits/crops.csv has not been built"
)


def read_csv(name):
    with (SPLIT_DIR / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def crops():
    return read_csv("crops.csv")


@pytest.fixture(scope="module")
def pages():
    return read_csv("pages.csv")


def test_crop_ids_are_unique(crops):
    ids = [crop["crop_id"] for crop in crops]
    assert len(ids) == len(set(ids))


def test_no_group_is_in_two_splits(crops):
    splits_of_group = defaultdict(set)
    for crop in crops:
        splits_of_group[crop["group"]].add(crop["split"])
    assert all(len(splits) == 1 for splits in splits_of_group.values())


def test_every_sign_of_a_page_is_in_the_page_split(crops, pages):
    split_of_page = {page["page_id"]: page["split"] for page in pages}
    for crop in crops:
        if crop["page_id"]:
            assert crop["split"] == split_of_page[crop["page_id"]]


def test_labels_are_clean_and_listed(crops):
    known = json.loads((SPLIT_DIR / "labels.json").read_text(encoding="utf-8"))
    assert sorted(known.values()) == list(range(len(known)))
    for crop in crops:
        if crop["label"] != UNKNOWN:
            assert crop["label"] in known
            assert clean_label(crop["label"]) == (crop["label"], "")


def test_the_unas_copy_inside_mmm_is_left_out(crops):
    assert not any(crop["style"] == "GLH" for crop in crops)


def test_p3_uses_only_mmm_and_keeps_styles_apart(crops):
    train_styles = {crop["style"] for crop in crops if crop["split_p3"] in ("train", "val")}
    test_styles = {crop["style"] for crop in crops if crop["split_p3"] == "test"}
    assert train_styles.isdisjoint(test_styles)
    assert test_styles == {"BAH", "STN"}
    for crop in crops:
        if crop["split_p3"] != "unused":
            assert crop["source"] == "mmm"
        if crop["split_p3"] == "val":
            assert crop["split"] == "val"
        if crop["split_p3"] == "train":
            assert crop["split"] in ("train", "test")


def test_coco_files_match_pages_csv(pages):
    for split in ("train", "val", "test"):
        coco = json.loads((SPLIT_DIR / f"pages_{split}.json").read_text(encoding="utf-8"))
        expected = {int(page["image_id"]) for page in pages if page["split"] == split}
        assert {image["id"] for image in coco["images"]} == expected
        assert coco["categories"] == [{"id": 1, "name": "sign"}]
        boxes = sum(int(page["boxes"]) for page in pages if page["split"] == split)
        assert len(coco["annotations"]) == boxes
        for box in coco["annotations"]:
            assert box["image_id"] in expected
            assert box["bbox"][2] > 0 and box["bbox"][3] > 0
