"""Tests for the two split rules."""

import pytest

from hieroglyph.data.splits import split_by_group, split_by_order


def test_group_split_gives_every_group_exactly_one_split():
    sizes = {f"page{i}": 400 + i for i in range(10)}
    result = split_by_group(sizes)
    assert set(result) == set(sizes)
    assert set(result.values()) == {"train", "val", "test"}


def test_group_split_with_three_groups_fills_all_three_splits():
    result = split_by_group({"a": 177, "b": 118, "c": 65})
    assert result == {"a": "train", "b": "test", "c": "val"}


def test_group_split_is_close_to_the_target_shares():
    sizes = {f"page{i}": 420 for i in range(10)}
    result = split_by_group(sizes)
    counts = {name: list(result.values()).count(name) for name in ("train", "val", "test")}
    assert counts == {"train": 7, "val": 1, "test": 2}


def test_group_split_is_repeatable():
    sizes = {f"doc{i}": 100 for i in range(8)}
    assert split_by_group(sizes, seed=0) == split_by_group(sizes, seed=0)


def test_group_split_refuses_fewer_than_three_groups():
    with pytest.raises(ValueError):
        split_by_group({"a": 10, "b": 5})


def test_order_split_keeps_reading_order():
    names = split_by_order(10)
    assert names == ["train"] * 7 + ["val"] + ["test"] * 2


def test_order_split_always_returns_one_name_per_item():
    for count in (1, 2, 3, 7, 627, 2934):
        assert len(split_by_order(count)) == count
