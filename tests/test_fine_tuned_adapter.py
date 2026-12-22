"""Offline tests for the Track D fine-tuned DINOv2 adapter.

No test downloads anything: a small stand-in network (``FakeBackbone``) replaces
DINOv2 and a tiny fine-tuned checkpoint is written with the real 751-class
mapping, so every test runs on the CPU in a moment. These tests prove the
adapter's interface, label/probability propagation, mapping validation and lazy
loading -- they do NOT prove real inference on the real checkpoint.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from hieroglyph.classification.transformer import finetune
from hieroglyph.classification.transformer.fine_tuned_adapter import (
    CANONICAL_CLASS_COUNT,
    MODEL_CLASS_COUNT,
    FineTunedDinoAdapter,
)

PACKAGE = Path("models/track-d-demo-model/track-d-demo-model")
REAL_MAPPING = PACKAGE / "class_mapping.json"
REAL_LABELS = Path("data/splits/labels.json")

RED, BLUE = (220, 30, 30), (40, 50, 230)


class FakeBackbone(torch.nn.Module):
    """Stands in for DINOv2: summary token is a mix of the mean colour."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=3)
        self.mix = torch.nn.Linear(3, 3)

    def forward(self, pixel_values):
        summary = self.mix(pixel_values.mean(dim=(2, 3)))
        return SimpleNamespace(last_hidden_state=torch.stack([summary, summary], dim=1))


def solid(colour, size=(20, 12)) -> Image.Image:
    return Image.new("RGB", size, colour)


def _real_classes() -> list[str]:
    """The authoritative 751 codes from the package mapping (test metadata)."""
    raw = json.loads(REAL_MAPPING.read_text(encoding="utf-8"))
    return [raw[str(i)] for i in range(len(raw))]


def _fake_checkpoint(tmp_path: Path, classes: list[str], meta: dict | None = None) -> Path:
    """Write a fine-tuned-style checkpoint with ``classes`` and a FakeBackbone."""
    torch.manual_seed(0)
    model = finetune.FineTunedDino(FakeBackbone(), n_classes=len(classes))
    # Randomise the head so different classes can win, deterministically.
    with torch.no_grad():
        model.head.weight.normal_(0, 1)
        model.head.bias.normal_(0, 1)
    path = tmp_path / "fine_tuned.pt"
    full_meta = {
        "name": "fake-ft",
        "track": "d",
        "protocol": "p1",
        "image_size": 28,
        "resize_mode": "pad",
        "half_precision": False,
        **(meta or {}),
    }
    finetune.save_checkpoint(path, model, classes, full_meta)
    return path


def _adapter(tmp_path: Path, classes: list[str], **kwargs) -> FineTunedDinoAdapter:
    return FineTunedDinoAdapter(
        device="cpu",
        backbone=FakeBackbone(),
        checkpoint=_fake_checkpoint(tmp_path, classes),
        **kwargs,
    )


# --- lazy loading / no download on import or construction ----------------------


def test_importing_and_constructing_the_adapter_downloads_nothing(tmp_path):
    adapter = FineTunedDinoAdapter(device="cpu", checkpoint=tmp_path / "missing.pt")
    # Not loaded: no model, no download.
    assert adapter._classifier is None
    assert adapter.classes is None


def test_predict_before_load_raises():
    adapter = FineTunedDinoAdapter(device="cpu", backbone=FakeBackbone())
    with pytest.raises(RuntimeError, match="load"):
        adapter.predict([solid(RED)])


def test_load_missing_checkpoint_raises_file_not_found(tmp_path):
    adapter = FineTunedDinoAdapter(device="cpu", backbone=FakeBackbone())
    with pytest.raises(FileNotFoundError):
        adapter.load(tmp_path / "does_not_exist.pt")


# --- interface and propagation (mocked network) --------------------------------


def test_load_then_predict_returns_one_label_and_probability_per_image(tmp_path):
    classes = _real_classes()
    adapter = _adapter(tmp_path, classes).load()
    images = [solid(RED), solid(BLUE), solid(RED)]

    pairs = adapter.predict(images)

    assert len(pairs) == len(images)
    for label, score in pairs:
        assert isinstance(label, str)
        assert label in set(classes)          # only model classes, never 817-invented
        assert 0.0 <= score <= 1.0
    # order preserved and matches the underlying classifier output
    expected = adapter._classifier.predict(images)
    assert pairs == expected


def test_labels_and_probabilities_match_the_underlying_classifier(tmp_path):
    classes = _real_classes()
    adapter = _adapter(tmp_path, classes).load()
    images = [solid(BLUE), solid((200, 60, 50)), solid((50, 190, 60))]
    got = adapter.predict(images)
    expected = adapter._classifier.predict(images)
    assert [label for label, _ in got] == [label for label, _ in expected]
    assert [score for _, score in got] == pytest.approx(
        [score for _, score in expected], abs=1e-6
    )


def test_predict_empty_returns_empty_without_running_the_network(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path, _real_classes()).load()
    called = []
    original = adapter._classifier.predict

    def spy(images):
        called.append(list(images))
        return original(images)

    monkeypatch.setattr(adapter._classifier, "predict", spy)
    assert adapter.predict([]) == []
    assert called == [[]]  # the empty call still goes through once, with no images


# --- class mapping consistency (real package metadata, no model) ---------------


def test_real_mapping_is_751_and_within_canonical_817():
    classes = _real_classes()
    assert len(classes) == MODEL_CLASS_COUNT == 751
    canonical = json.loads(REAL_LABELS.read_text(encoding="utf-8"))
    assert len(canonical) == CANONICAL_CLASS_COUNT == 817
    assert set(classes) <= set(str(k) for k in canonical)
    # exactly 66 canonical labels are absent (never invented by the model)
    assert len(set(str(k) for k in canonical) - set(classes)) == 817 - 751


def _adapter_with_mapping(tmp_path: Path, classes: list[str], mapping: list[str]) -> FineTunedDinoAdapter:
    """Adapter whose checkpoint classes and mapping file both match, for guard tests."""
    mapping_path = tmp_path / "class_mapping.json"
    mapping_path.write_text(
        json.dumps({str(i): c for i, c in enumerate(mapping)}), encoding="utf-8"
    )
    ckpt = _fake_checkpoint(tmp_path, classes)
    return FineTunedDinoAdapter(
        device="cpu",
        backbone=FakeBackbone(),
        checkpoint=ckpt,
        class_mapping=mapping_path,
    )


def test_validate_mapping_accepts_the_real_mapping():
    adapter = FineTunedDinoAdapter(device="cpu")
    adapter.validate_mapping(_real_classes())  # must not raise


def test_validate_mapping_rejects_a_different_order(tmp_path):
    classes = _real_classes()
    adapter = _adapter_with_mapping(tmp_path, classes, list(classes))
    shuffled = list(classes)
    shuffled[0], shuffled[1] = shuffled[1], shuffled[0]
    with pytest.raises(ValueError, match="exact order"):
        adapter.validate_mapping(shuffled)


def test_validate_mapping_rejects_a_class_outside_the_canonical_817(tmp_path):
    classes = _real_classes()
    bad = list(classes)
    bad[0] = "NOT_A_REAL_LABEL"  # same length, same order otherwise -> order OK, membership fails
    adapter = _adapter_with_mapping(tmp_path, bad, bad)
    with pytest.raises(ValueError, match="not in the canonical 817"):
        adapter.validate_mapping(bad)


def test_validate_mapping_rejects_wrong_count(tmp_path):
    # A self-consistent 10-class checkpoint+mapping: order matches, but the
    # model must have 751 classes, so the count guard fires.
    tiny = [f"X{i}" for i in range(10)]
    adapter = _adapter_with_mapping(tmp_path, tiny, tiny)
    with pytest.raises(ValueError, match="expected 751"):
        adapter.validate_mapping(tiny)


# --- documented behaviour ---------------------------------------------------


def test_adapter_documents_always_predicts_and_non_calibrated_reject(tmp_path):
    adapter = _adapter(tmp_path, _real_classes()).load()
    assert adapter.always_predicts is True
    assert adapter.score_is_calibrated_reject is False


def test_load_with_injected_backbone_does_not_touch_the_network(tmp_path, monkeypatch):
    # If load tried to download, this would fire; it must not with a backbone injected.
    def boom(*args, **kwargs):
        raise AssertionError("download attempted during offline test")

    monkeypatch.setattr(
        finetune, "load_pretrained", boom, raising=False
    )
    adapter = _adapter(tmp_path, _real_classes()).load()
    assert adapter._classifier is not None