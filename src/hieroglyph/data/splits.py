"""Decide which rows go to train, validation and test.

Two rules are used, and both avoid a random split of single signs. A random
split would put neighbouring signs from the same line of text in both train
and test, and the test score would then look better than it should.

* ``split_by_group``: whole groups (a picture, a document, a page) go to one
  split. Used when there are at least three groups.
* ``split_by_order``: one long document is cut by reading order. The first
  part is train, the next validation, the last test. Used when a style comes
  from a single document.
"""

from __future__ import annotations

import random

SPLITS = ("train", "val", "test")


def split_by_group(
    sizes: dict[str, int],
    fractions: tuple[float, float, float] = (0.7, 0.1, 0.2),
    seed: int = 0,
) -> dict[str, str]:
    """Give every group one split. Returns ``{group: split}``.

    ``sizes`` maps each group to its number of signs. ``fractions`` are the
    target shares of signs for train, validation and test.

    Method: sort the groups from largest to smallest (the seed only decides
    the order of groups with the same size). The three largest go to train,
    test and validation, so no split is empty. Every later group goes to the
    split that is furthest below its target number of signs.
    """
    if len(sizes) < 3:
        raise ValueError("split_by_group needs at least three groups")
    groups = sorted(sizes)
    random.Random(seed).shuffle(groups)
    groups.sort(key=lambda group: sizes[group], reverse=True)

    total = sum(sizes.values())
    target = {split: share * total for split, share in zip(SPLITS, fractions)}
    filled = {split: 0 for split in SPLITS}
    assignment: dict[str, str] = {}

    for position, group in enumerate(groups):
        if position < 3:
            split = ("train", "test", "val")[position]
        else:
            split = max(SPLITS, key=lambda name: target[name] - filled[name])
        assignment[group] = split
        filled[split] += sizes[group]
    return assignment


def split_by_order(
    count: int, fractions: tuple[float, float, float] = (0.7, 0.1, 0.2)
) -> list[str]:
    """Return a split name for each of ``count`` items kept in reading order.

    The first ``fractions[0]`` of the items are train, the next
    ``fractions[1]`` validation, and the rest test.
    """
    n_train = round(fractions[0] * count)
    n_val = round(fractions[1] * count)
    n_test = count - n_train - n_val
    return ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
