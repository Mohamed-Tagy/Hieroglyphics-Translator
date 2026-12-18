"""Read a classifier prediction file and check that it follows the contract.

The contract is in GUIDELINES.md section 6. A file is named
``<track>_<model>_<protocol>_seed<n>.csv`` and has the columns ``crop_id``,
``pred_label``, ``score`` and ``top5``, with one row for every test crop.

Every problem raises ``ValueError`` with a message that says what is wrong. A
file is never repaired or partly scored: a wrong file gives no numbers.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

COLUMNS = ["crop_id", "pred_label", "score", "top5"]

# Track letter, model name (lower-case letters, digits, dots, hyphens), protocol, seed.
_RUN_NAME = re.compile(r"^([a-e])_([a-z0-9][a-z0-9.\-]*)_(p1|p3)_seed(\d+)\.csv$")


def parse_run_name(file_name: str) -> dict:
    """Split ``c_siamese-mnv2_p1_seed0.csv`` into track, model, protocol and seed.

    P2 has no files of its own: its numbers are read from the P1 files.
    """
    match = _RUN_NAME.match(file_name)
    if match is None:
        raise ValueError(
            f"'{file_name}' does not follow <track>_<model>_<protocol>_seed<n>.csv "
            "(track a to e; model in lower-case letters, digits, dots and hyphens; "
            "protocol p1 or p3)"
        )
    track, model, protocol, seed = match.groups()
    return {"track": track, "model": model, "protocol": protocol, "seed": int(seed)}


def read_predictions(path: Path) -> pd.DataFrame:
    """Read a prediction file as text columns, with ``score`` as a number."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [column for column in COLUMNS if column not in table.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    table["score"] = pd.to_numeric(table["score"], errors="coerce")
    return table[COLUMNS]


def _some(values: Iterable[str], limit: int = 5) -> str:
    """Show the first few values of a list, for an error message."""
    values = sorted(values)
    shown = ", ".join(values[:limit])
    return shown if len(values) <= limit else f"{shown}, ... ({len(values)} in total)"


def check_predictions(
    table: pd.DataFrame, expected_ids: set[str], labels: Iterable[str], split: str = "test"
) -> None:
    """Raise ``ValueError`` unless the table has exactly one valid row per expected crop.

    ``expected_ids`` are the crops of the protocol in the split named by
    ``split`` (used in the error messages). ``labels`` are the codes of
    ``labels.json``.
    """
    ids = table["crop_id"]
    repeated = ids[ids.duplicated()]
    if len(repeated):
        raise ValueError(f"crop listed more than once: {_some(set(repeated))}")

    extra = set(ids) - expected_ids
    if extra:
        raise ValueError(f"crop not in the {split} split: {_some(extra)}")

    missing = expected_ids - set(ids)
    if missing:
        raise ValueError(f"{split} crop missing from the file: {_some(missing)}")

    known = set(labels)
    unknown = set(table["pred_label"]) - known
    if unknown:
        raise ValueError(f"predicted label not in labels.json: {_some(unknown)}")

    score = table["score"]
    if score.isna().any() or (score < 0).any() or (score > 1).any():
        raise ValueError("score must be a number between 0 and 1 in every row")

    for crop_id, pred_label, top5 in zip(ids, table["pred_label"], table["top5"]):
        codes = top5.split()
        if not 1 <= len(codes) <= 5:
            raise ValueError(f"top5 of {crop_id} must hold one to five codes")
        if codes[0] != pred_label:
            raise ValueError(f"top5 of {crop_id} must start with its pred_label")
        if set(codes) - known:
            raise ValueError(f"top5 of {crop_id} has a code that is not in labels.json")
