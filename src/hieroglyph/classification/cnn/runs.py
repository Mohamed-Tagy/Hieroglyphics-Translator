"""Names of one CNN run: the model name in the prediction file and the checkpoint folder."""

from __future__ import annotations

import re
from pathlib import Path

_PART = re.compile(r"^[a-z0-9][a-z0-9.\-]*$")


def model_tag(config: dict) -> str:
    """Model name as it appears in a prediction file, for example ``resnet50`` or ``resnet50-pad``.

    ``variant`` in the config marks a trial run with other settings. The prediction
    contract allows lower-case letters, digits, dots and hyphens, and no underscore.
    """
    name = str(config.get("model_name", "resnet50")).lower()
    variant = str(config.get("variant", "") or "")
    if variant and not _PART.match(variant):
        raise ValueError(
            f"variant {variant!r} may hold lower-case letters, digits, dots and hyphens only."
        )
    tag = f"{name}-{variant}" if variant else name
    if not _PART.match(tag):
        raise ValueError(f"model name {tag!r} does not fit the prediction file contract.")
    return tag


def protocol_of(config: dict) -> str:
    """``p1`` or ``p3``; ``p1`` when the config does not say."""
    return str(config.get("protocol", "p1")).lower()


def prediction_name(config: dict, seed: int) -> str:
    """File name of the prediction file of one seed, as guidelines section 6 asks."""
    return f"b_{model_tag(config)}_{protocol_of(config)}_seed{int(seed)}.csv"


def checkpoint_dir(config: dict, seed: int) -> Path:
    """Folder that holds the checkpoints of one seed."""
    root = Path(config.get("saving", {}).get("checkpoint_root", "models/cnn"))
    return root / f"{model_tag(config)}_{protocol_of(config)}_seed{int(seed)}"
