"""Track D adapter: the recovered fine-tuned DINOv2 classifier (GUIDELINES s6).

This adapter exposes the recovered fine-tuned DINOv2 checkpoint
(``d_dinov2-small-ft_p1_seed0.pt``) through the shared classifier interface of
GUIDELINES.md section 6::

    adapter = FineTunedDinoAdapter()
    adapter.load(checkpoint_path)
    pairs = adapter.predict(list_of_pil_images)   # [(Gardiner code, probability), ...]

It wraps :class:`hieroglyph.classification.transformer.finetune.FineTunedDinoClassifier`
and adds the integration concerns the wrapper is responsible for:

* the checkpoint's **authoritative 751-class mapping** is validated against
  ``class_mapping.json`` (exact order) and against the canonical 817 labels;
* the preprocessing contract is the model's own (``preprocessing.json`` /
  checkpoint meta), never re-implemented here;
* the model answers with **one of its 751 classes only** -- it is never remapped
  to the canonical 817 and the 66 absent classes are never invented;
* the documented caveat is kept explicit: the model always predicts one of its
  751 classes, *including on non-sign inputs*, and its maximum softmax
  probability is **not** a calibrated reject score (use it only as a relative
  confidence, not as a "is this a sign" threshold).

Loading is lazy: importing this module, constructing the adapter, or reading the
metadata never touches the network. The Hugging Face download of the DINOv2
architecture (``facebook/dinov2-small`` at the revision recorded in the checkpoint)
happens only inside :meth:`FineTunedDinoAdapter.load`, and only when no
``backbone`` is injected. See ``PHASE 2A`` / the model README for the runtime
requirement.

The adapter is independent of the detector: it receives crops (PIL images) and
returns classifications. It does not see boxes or pages.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from PIL import Image

from hieroglyph.classification.transformer.finetune import FineTunedDinoClassifier

# Recovered artifact (not in Git; delivered as models/track-d-demo-model.zip).
DEFAULT_CHECKPOINT = (
    Path("models/track-d-demo-model/track-d-demo-model/d_dinov2-small-ft_p1_seed0.pt")
)
DEFAULT_CLASS_MAPPING = (
    Path("models/track-d-demo-model/track-d-demo-model/class_mapping.json")
)
DEFAULT_LABELS = Path("data/splits/labels.json")

# The fine-tuned model emits one of these many classes; the canonical list is 817.
MODEL_CLASS_COUNT = 751
CANONICAL_CLASS_COUNT = 817

__all__ = ["FineTunedDinoAdapter", "DEFAULT_CHECKPOINT", "DEFAULT_CLASS_MAPPING"]


def _load_class_mapping(path: Path) -> list[str]:
    """Read ``class_mapping.json`` (index -> Gardiner code) as an ordered list."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: class mapping must be a non-empty JSON object")
    # Keys are string indices; keep the numeric order, not the file order.
    ordered = [raw[str(i)] for i in range(len(raw))]
    if ordered != [raw[str(i)] for i in sorted(int(k) for k in raw)]:
        raise ValueError(f"{path}: class mapping keys are not a contiguous 0..N-1 range")
    return ordered


def _load_canonical(path: Path) -> set[str]:
    """Read the canonical 817-label set (``labels.json``: code -> index)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: label map must be a non-empty JSON object")
    return set(str(k) for k in raw)


class FineTunedDinoAdapter:
    """Shared-interface adapter over the recovered fine-tuned DINOv2 checkpoint.

    Parameters
    ----------
    device:
        ``"cuda"`` when a GPU is available, else ``"cpu"`` (as in the base class).
    batch_size:
        Images per forward pass.
    backbone:
        Optional pre-built network, mainly for tests. When given, ``load`` does
        **not** download DINOv2. When ``None`` (default), ``load`` builds the
        architecture from Hugging Face -- the documented runtime dependency.
    checkpoint:
        Default checkpoint path (override per-call via :meth:`load`).
    class_mapping:
        Default authoritative 751-class mapping path (override per-call).
    labels:
        Default canonical 817-label path used for the membership check.

    Notes
    -----
    Constructing this object loads nothing. Nothing downloads until :meth:`load`
    is called without a ``backbone``.
    """

    def __init__(
        self,
        device: str | None = None,
        batch_size: int = 64,
        backbone=None,
        checkpoint: Path | str = DEFAULT_CHECKPOINT,
        class_mapping: Path | str = DEFAULT_CLASS_MAPPING,
        labels: Path | str = DEFAULT_LABELS,
    ) -> None:
        self.device = device
        self.batch_size = batch_size
        self._backbone = backbone
        self.checkpoint = Path(checkpoint)
        self.class_mapping_path = Path(class_mapping)
        self.labels_path = Path(labels)

        # Resolved by load(); not loaded at construction.
        self._classifier: FineTunedDinoClassifier | None = None
        self.classes: list[str] | None = None
        self.meta: dict | None = None

    # -- lazy metadata helpers ------------------------------------------------

    def _class_mapping(self) -> list[str]:
        return _load_class_mapping(self.class_mapping_path)

    def _canonical(self) -> set[str]:
        return _load_canonical(self.labels_path)

    def validate_mapping(self, classes: Sequence[str]) -> None:
        """Check ``classes`` equals the mapping exactly and stays inside 817.

        Raises ValueError on any mismatch. Pure metadata check: no model needed.
        """
        mapped = self._class_mapping()
        if list(classes) != mapped:
            raise ValueError(
                "checkpoint classes do not equal class_mapping.json in exact order "
                f"({len(classes)} vs {len(mapped)} entries)"
            )
        if len(classes) != MODEL_CLASS_COUNT:
            raise ValueError(
                f"expected {MODEL_CLASS_COUNT} model classes, got {len(classes)}"
            )
        outside = [c for c in classes if c not in self._canonical()]
        if outside:
            raise ValueError(
                f"{len(outside)} checkpoint classes are not in the canonical 817: "
                f"{outside[:5]}"
            )

    # -- shared-interface implementation --------------------------------------

    def load(self, checkpoint_path: Path | str | None = None) -> "FineTunedDinoAdapter":
        """Load the checkpoint (lazily downloads DINOv2 only if no backbone)."""
        path = Path(checkpoint_path) if checkpoint_path is not None else self.checkpoint
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")

        classifier = FineTunedDinoClassifier(
            device=self.device,
            batch_size=self.batch_size,
            backbone=self._backbone,
        )
        classifier.load(path)

        # The classifier reads classes/meta from the checkpoint; validate them
        # against the authoritative package mapping before exposing the adapter.
        classes = list(getattr(classifier, "classes", []))
        self.validate_mapping(classes)

        self._classifier = classifier
        self.classes = classes
        self.meta = getattr(classifier, "meta", None)
        return self

    def predict(
        self, images: Sequence[Image.Image]
    ) -> list[tuple[str, float]]:
        """Return one ``(Gardiner code, probability)`` pair per image, in order.

        The code is always one of the model's 751 classes (never remapped to 817,
        never an invented absent class). The probability is that class's softmax
        value; it is a relative confidence, **not** a calibrated reject score,
        and the model always answers (there is no built-in "not a sign" outcome).
        """
        if self._classifier is None:
            raise RuntimeError("call load(checkpoint_path) before predict(images)")
        return self._classifier.predict(images)

    # Convenience: the model always predicts; no reject/unknown path here.
    @property
    def always_predicts(self) -> bool:
        return True

    @property
    def score_is_calibrated_reject(self) -> bool:
        return False