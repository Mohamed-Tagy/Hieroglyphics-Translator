import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from hieroglyph.utils import paths

# Protocol P3 (style shift) is frozen with data-v1. These are the row counts
# of split_p3 in data/splits/crops.csv, UNKNOWN rows included. P3 train and
# validation happen to contain no UNKNOWN rows. P3 test is every split_p3
# test row (1214), which is what a prediction file must cover.
P3_SPLIT_COUNTS = {"train": 9123, "val": 1648, "test": 1214}
P3_TRAIN_STYLES = {"ABD", "BIO", "DEN", "MED", "SPL", "STH", "UNC"}
P3_TEST_STYLES = {"BAH", "STN"}
UNKNOWN = "UNKNOWN"


def protocol_from_config(config: dict) -> str:
    """Return ``p1`` or ``p3`` from a CNN config.

    P1 is the default so ``configs/cnn/resnet50_p1.yaml`` keeps working.
    P3 must name ``split_p3`` and must not fall back to the P1 ``split`` column.
    """
    protocol = str(config.get("protocol", "p1")).lower()
    if protocol not in ("p1", "p3"):
        raise ValueError(f"CNN protocol must be 'p1' or 'p3', got {protocol!r}.")
    if protocol == "p3":
        column = config.get("data", {}).get("split_column", "split_p3")
        if column != "split_p3":
            raise ValueError(
                "Protocol P3 reads the split_p3 column only. " f"The config asked for {column!r}."
            )
    return protocol


def split_column_for(protocol: str) -> str:
    """Column of crops.csv that selects rows for this protocol."""
    if protocol == "p1":
        return "split"
    if protocol == "p3":
        return "split_p3"
    raise ValueError(f"CNN protocol must be 'p1' or 'p3', got {protocol!r}.")


def load_official_label_map(labels_map_path: str) -> dict[str, int]:
    """Read ``labels.json``. Every track uses this file and no other label list."""
    with open(labels_map_path, "r", encoding="utf-8") as handle:
        label_map = json.load(handle)
    if not isinstance(label_map, dict) or not label_map:
        raise ValueError(f"{labels_map_path} does not contain a label map.")
    return {str(label): int(index) for label, index in label_map.items()}


def active_class_map(csv_path: str, labels_map_path: str, protocol: str = "p1") -> dict[str, int]:
    """Map a Gardiner code to the index of the CNN's output neuron.

    P1 returns ``labels.json`` unchanged (817 codes, official indices).

    P3 returns the codes that occur at least once in ``split_p3 == train``,
    excluding ``UNKNOWN``. The codes stay in ``labels.json`` order and are
    renumbered from 0. On data-v1 that is 516 codes.

    The test rows are not read here. An earlier version kept only the codes
    that also occur in the P3 test rows (192). That told the network which
    answers the test can contain, which no other track knows, so it was
    removed (guidelines, section 2, rule 2).
    """
    official = load_official_label_map(labels_map_path)
    if protocol == "p1":
        return official
    if protocol != "p3":
        raise ValueError(f"CNN protocol must be 'p1' or 'p3', got {protocol!r}.")

    crops = pd.read_csv(csv_path)
    train_labels = set(
        crops.loc[
            (crops["split_p3"] == "train") & (crops["label"] != UNKNOWN),
            "label",
        ].astype(str)
    )
    missing = sorted(label for label in train_labels if label not in official)
    if missing:
        raise ValueError("P3 training labels are missing from labels.json: " + ", ".join(missing))
    ordered = sorted(train_labels, key=lambda label: official[label])
    return {label: index for index, label in enumerate(ordered)}


def check_p3_contract(csv_path: str) -> dict[str, int]:
    """Check the frozen P3 row counts and the held-out styles. Return the counts.

    Train and validation counts include only rows with ``split_p3`` equal to
    that name. They are not filtered down to the active class space. Test
    count is every ``split_p3 == test`` row, which is the prediction file.
    """
    crops = pd.read_csv(csv_path)
    counts = {name: int((crops["split_p3"] == name).sum()) for name in ("train", "val", "test")}
    if counts != P3_SPLIT_COUNTS:
        raise ValueError(
            "P3 split counts do not match data-v1. " f"Expected {P3_SPLIT_COUNTS}, found {counts}."
        )

    def styles(name: str) -> set[str]:
        return set(crops.loc[crops["split_p3"] == name, "style"].astype(str))

    train_styles = styles("train")
    val_styles = styles("val")
    test_styles = styles("test")
    if train_styles != P3_TRAIN_STYLES:
        raise ValueError(
            f"P3 train styles must be {sorted(P3_TRAIN_STYLES)}, found {sorted(train_styles)}."
        )
    if not val_styles or not val_styles <= P3_TRAIN_STYLES:
        raise ValueError(
            "P3 validation styles must be a subset of the training styles. "
            f"Found {sorted(val_styles)}."
        )
    if test_styles != P3_TEST_STYLES:
        raise ValueError(
            "P3 held-out test styles must be BAH and STN. " f"Found {sorted(test_styles)}."
        )
    if (crops.loc[crops["split_p3"] != "unused", "source"] != "mmm").any():
        raise ValueError("P3 rows must come from MMM only. Unas and MEH stay unused.")
    return counts


class HieroglyphCropDataset(Dataset):
    """One hieroglyph crop, labelled for P1 or for the P3 style shift.

    ``split`` is ``train``, ``val`` or ``test``. P1 reads the ``split`` column.
    P3 reads ``split_p3`` and never ``split``. Train and validation drop
    ``UNKNOWN``. Test keeps every row of that protocol, including ``UNKNOWN``,
    because the prediction file must cover them. ``keep_unknown=True`` keeps
    them for validation too, for a validation prediction file. A label outside
    the active class map gets index ``-1``, which the loss ignores.

    Pictures are read from ``data/processed/crops`` unless ``crops_root`` names
    another folder.
    """

    def __init__(
        self,
        csv_path,
        labels_map_path,
        split,
        transform=None,
        protocol="p1",
        class_map=None,
        keep_unknown=None,
        crops_root=None,
    ):
        self.transform = transform
        self.split = split
        self.protocol = protocol
        self.split_column = split_column_for(protocol)
        self.crops_root = Path(crops_root) if crops_root else paths.processed_dir() / "crops"

        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        self.df = df[df[self.split_column] == split].reset_index(drop=True)

        if keep_unknown is None:
            keep_unknown = split == "test"
        if not keep_unknown:
            self.df = self.df[self.df["label"] != UNKNOWN].reset_index(drop=True)

        if class_map is None:
            class_map = active_class_map(csv_path, labels_map_path, protocol)
        self.class_map = class_map

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        crop_id = row["crop_id"]

        image = Image.open(self.crops_root / row["path"]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label_str = row["label"]
        if label_str in self.class_map:
            label_idx = self.class_map[label_str]
        else:
            # UNKNOWN, or a label with no training row in this protocol.
            # The loss ignores index -1 and the scoring script skips these rows.
            label_idx = -1

        return {
            "image": image,
            "label_idx": torch.tensor(label_idx, dtype=torch.long),
            "crop_id": crop_id,
            "label_str": label_str,
        }
