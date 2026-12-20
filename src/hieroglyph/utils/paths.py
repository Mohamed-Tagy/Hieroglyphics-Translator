"""One place for every folder path, so no script hard-codes a laptop path.

By default the data folder is ``<repository>/data``. On Colab or Kaggle, set the
environment variable ``HIEROGLYPH_DATA`` to a mounted drive folder instead.
"""

from __future__ import annotations

import os
from pathlib import Path

# src/hieroglyph/utils/paths.py -> parents[3] is the repository root.
REPO_ROOT = Path(__file__).resolve().parents[3]


def data_dir() -> Path:
    """Return the data folder (``data/`` in the repository unless overridden)."""
    override = os.environ.get("HIEROGLYPH_DATA")
    return Path(override) if override else REPO_ROOT / "data"


def raw_dir() -> Path:
    """Downloads, exactly as they arrive. Not stored in Git."""
    return data_dir() / "raw"


def processed_dir() -> Path:
    """The unified crops and pages. Not stored in Git."""
    return data_dir() / "processed"


def features_dir() -> Path:
    """Features computed from the crops by a frozen network. Not stored in Git."""
    return processed_dir() / "features"


def splits_dir() -> Path:
    """crops.csv, pages.csv, labels.json and the COCO files. Stored in Git."""
    return REPO_ROOT / "data" / "splits"


def models_dir() -> Path:
    """Trained weights and saved prototypes. Not stored in Git."""
    return REPO_ROOT / "models"


def results_dir() -> Path:
    """Prediction files, score tables and figures. Stored in Git."""
    return REPO_ROOT / "results"
