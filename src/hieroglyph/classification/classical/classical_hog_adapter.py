"""Track A adapter: the trained classical HOG-SVM classifier (GUIDELINES s6).

This adapter exposes a trained Track A ``HogSvmClassifier`` checkpoint through the
shared classifier interface of GUIDELINES.md section 6::

    adapter = ClassicalHOGAdapter()
    adapter.load("models/classical/a_hog-svm_p1_seed0.joblib")
    pairs = adapter.predict(list_of_pil_images)   # [(Gardiner code, probability), ...]

It wraps :class:`hieroglyph.classification.classical.HogSvmClassifier` and adds the
integration concerns the wrapper is responsible for:

* the checkpoint's **authoritative class list** (``classes_``) is validated to be in
  Gardiner order, free of ``UNKNOWN``, and a subset of the canonical 817 labels;
  the model is **never** remapped to 817 and absent classes are never invented;
* preprocessing/feature extraction is the model's own (``HogFeatureConfig`` stored
  in the checkpoint and ``features.py``) -- never re-implemented here;
* the estimator and its ``StandardScaler``/temperature are the trained ones -- the
  adapter performs no fitting and no re-scaling.

The scores are the model's temperature-scaled softmax probabilities (calibrated
class probabilities in [0,1]); however the model **always** returns one of its own
classes (there is no reject/"not a sign" outcome), so a high score is not a
calibrated "is this a sign" rejection threshold.

Loading is lazy: importing this module, constructing the adapter, or reading the
checkpoint path never deserializes anything or touches the network (there is no
network dependency -- the model is local sklearn/skimage). Deserialization happens
only inside :meth:`ClassicalHOGAdapter.load`.

The adapter is independent of the detector: it receives crops (PIL images) and
returns classifications. It does not see boxes or pages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from hieroglyph.classification.classical.base import safe_label_sort_key
from hieroglyph.classification.classical.hog_svm import HogSvmClassifier
from hieroglyph.data.labels import UNKNOWN

# Default P1 seed-0 checkpoint (the Track A primary locked model). Selection of
# protocol/seed is explicit; this is only the convenience default for callers that
# do not pass a path. P1 and P3 and seeds 1/2 are distinct and must not be swapped
# silently.
DEFAULT_CHECKPOINT = Path("models/classical/a_hog-svm_p1_seed0.joblib")
DEFAULT_LABELS = Path("data/splits/labels.json")

CANONICAL_CLASS_COUNT = 817

__all__ = ["ClassicalHOGAdapter", "DEFAULT_CHECKPOINT", "DEFAULT_LABELS"]


def _load_canonical(path: Path) -> set[str]:
    """Read the canonical 817-label set (``labels.json``: code -> index)."""
    raw = __import__("json").loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: label map must be a non-empty JSON object")
    return set(str(k) for k in raw)


def _is_gardiner_sorted(classes: Sequence[str]) -> bool:
    """True iff ``classes`` is in Gardiner order (not alphabetical)."""
    keys = [safe_label_sort_key(c) for c in classes]
    return keys == sorted(keys)


class ClassicalHOGAdapter:
    """Shared-interface adapter over a trained Track A HOG-SVM checkpoint.

    Parameters
    ----------
    checkpoint:
        Default checkpoint path (override per-call via :meth:`load`). Must be a
        ``HogSvmClassifier`` joblib (the HOG-SVM models); baselines are rejected.
    labels:
        Canonical 817-label path used for the membership check.

    Notes
    -----
    Constructing this object loads nothing. No model is deserialized and nothing
    downloads until :meth:`load` is called.
    """

    def __init__(
        self,
        checkpoint: Path | str = DEFAULT_CHECKPOINT,
        labels: Path | str = DEFAULT_LABELS,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.labels_path = Path(labels)
        # Resolved by load(); not loaded at construction.
        self._classifier: HogSvmClassifier | None = None
        self.classes: list[str] | None = None
        self.meta: dict | None = None

    def _canonical(self) -> set[str]:
        return _load_canonical(self.labels_path)

    def validate_classes(self, classes: Sequence[str]) -> None:
        """Validate a checkpoint's ``classes_``: Gardiner order, no UNKNOWN, in 817.

        Raises ValueError on any mismatch. Pure metadata check: no model needed.
        """
        classes = list(classes)
        if len(classes) != len(set(classes)):
            raise ValueError("checkpoint classes contain duplicates")
        if UNKNOWN in classes:
            raise ValueError("checkpoint classes contain UNKNOWN; training must exclude it")
        if not _is_gardiner_sorted(classes):
            raise ValueError("checkpoint classes are not in Gardiner order")
        canonical = self._canonical()
        outside = [c for c in classes if c not in canonical]
        if outside:
            raise ValueError(
                f"{len(outside)} checkpoint classes are not in the canonical 817: "
                f"{outside[:5]}"
            )

    # -- shared-interface implementation --------------------------------------

    def load(self, checkpoint_path: Path | str | None = None) -> "ClassicalHOGAdapter":
        """Load and validate a HOG-SVM checkpoint (lazy; no download)."""
        path = Path(checkpoint_path) if checkpoint_path is not None else self.checkpoint
        if not path.exists():
            raise FileNotFoundError(f"checkpoint not found: {path}")

        # The Track A loader enforces the Concrete type and raises TypeError on
        # non-classical objects; we additionally require a HogSvmClassifier (not
        # the most-frequent/random baselines).
        loaded = HogSvmClassifier.load(path)
        if not isinstance(loaded, HogSvmClassifier):
            raise TypeError(
                f"checkpoint at {path} holds {type(loaded).__name__}, "
                "expected HogSvmClassifier (HOG-SVM); baselines are not supported"
            )

        classes = list(getattr(loaded, "classes_", []))
        if not classes:
            raise ValueError(f"checkpoint at {path} has no classes_")
        self.validate_classes(classes)

        self._classifier = loaded
        self.classes = classes
        self.meta = {
            "protocol": "p1" if len(classes) == 751 else ("p3" if len(classes) == 516 else None),
            "n_classes": len(classes),
            "temperature": getattr(loaded, "temperature_", None),
            "C": getattr(loaded, "C", None),
            "class_weight": getattr(loaded, "class_weight", None),
            "seed": getattr(loaded, "seed", None),
        }
        return self

    def predict(
        self, images: Sequence[object]
    ) -> list[tuple[str, float]]:
        """Return one ``(Gardiner code, calibrated probability)`` pair per image, in order.

        Delegates to the loaded classifier's own preprocessing/prediction; the
        score is a calibrated class probability in [0,1]. The model always
        answers (no reject/unknown path). Empty input returns ``[]``.
        """
        if self._classifier is None:
            raise RuntimeError("call load(checkpoint_path) before predict(images)")
        if len(images) == 0:
            return []
        return self._classifier.predict(images)

    # Convenience: the model always predicts; no reject/unknown path here.
    @property
    def always_predicts(self) -> bool:
        return True

    @property
    def score_is_calibrated(self) -> bool:
        # Temperature-scaled softmax -> calibrated class probabilities (unlike D's
        # raw softmax which we also do not treat as a reject score).
        return True

    @property
    def score_is_calibrated_reject(self) -> bool:
        # There is no rejection/threshold outcome at all.
        return False