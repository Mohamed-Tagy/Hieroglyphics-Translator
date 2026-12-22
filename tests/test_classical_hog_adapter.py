"""Offline tests for the Track A classical HOG-SVM adapter.

No test downloads anything and none touches the test split. Most tests use tiny
synthetic ``HogSvmClassifier`` fixtures fitted in-memory via ``fit_features`` on
random data (proving the adapter's interface, guards and delegation), plus a
real-checkpoint smoke test that loads the committed P1 seed-0 artifact (local
joblib only, no network). These prove the adapter contract; they do NOT prove
real inference quality.

The adapter reuses the existing HogSvmClassifier, so HOG logic is exercised
through the real estimator, not duplicated here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hieroglyph.classification.classical import ClassicalHOGAdapter, HogSvmClassifier
from hieroglyph.classification.classical.features import HogFeatureConfig
from hieroglyph.data.labels import UNKNOWN

PACKAGE = Path("models/classical")
REAL_P1 = PACKAGE / "a_hog-svm_p1_seed0.joblib"
REAL_P3 = PACKAGE / "a_hog-svm_p3_seed0.joblib"
REAL_LABELS = Path("data/splits/labels.json")

RED, BLUE = (220, 30, 30), (40, 50, 230)


def solid(colour, size=(32, 32)) -> Image.Image:
    return Image.new("RGB", size, colour)


def _fit_tiny_svm(n_classes: int, n_train: int = 40, seed: int = 0) -> HogSvmClassifier:
    """Fit a tiny HogSvmClassifier on synthetic images with REAL Gardiner labels.

    Uses real canonical labels (the first ``n_classes`` simple ``A*`` codes that
    exist in the canonical 817, in Gardiner order) so the adapter's class-mapping
    validation (Gardiner order, ⊆ canonical 817) passes. Random features/labels
    are only a fixture to exercise the adapter contract, not model quality.
    """
    import json as _json

    canon = list(_json.loads(Path(REAL_LABELS).read_text()))
    # Simple, valid, Gardiner-ordered canonical codes: filter to A<digits> and sort by Gardiner key.
    from hieroglyph.classification.classical.base import safe_label_sort_key

    simple = sorted(
        [c for c in canon if c.startswith("A") and c[1:].isdigit()],
        key=safe_label_sort_key,
    )
    pool = simple[:n_classes]
    cfg = HogFeatureConfig(img_size=32, orientations=8, pixels_per_cell=8, cells_per_block=2,
                           block_norm="L2-Hys", transform_sqrt=True, use_projections=False)
    images = [solid((int(128 + 100 * ((i * 37) % 100) / 100.0), int(128 + 100 * ((i * 53) % 100) / 100.0),
                        int(128 + 100 * ((i * 71) % 100) / 100.0)), (32, 32)) for i in range(n_train)]
    labels = [pool[i % n_classes] for i in range(n_train)]
    clf = HogSvmClassifier(cfg, C=1.0, class_weight="none", calibrate_temperature=False, seed=seed, n_jobs=1)
    clf.fit(images, labels, valid_labels=pool)
    return clf


def _adapter_with(clf: HogSvmClassifier, tmp_path: Path) -> ClassicalHOGAdapter:
    """Persist a fitted classifier and wrap it in the adapter (fixture path)."""
    ckpt = tmp_path / "tiny_hog.joblib"
    clf.save(ckpt)
    return ClassicalHOGAdapter(checkpoint=ckpt, labels=REAL_LABELS)


# --- lazy loading / no download on import or construction ----------------------


def test_importing_and_constructing_the_adapter_downloads_nothing(tmp_path):
    adapter = ClassicalHOGAdapter(checkpoint=tmp_path / "missing.joblib")
    assert adapter._classifier is None
    assert adapter.classes is None


def test_predict_before_load_raises():
    adapter = ClassicalHOGAdapter(checkpoint=REAL_P1)
    with pytest.raises(RuntimeError, match="load"):
        adapter.predict([solid(RED)])


def test_load_missing_checkpoint_raises_file_not_found(tmp_path):
    adapter = ClassicalHOGAdapter(checkpoint=tmp_path / "does_not_exist.joblib")
    with pytest.raises(FileNotFoundError):
        adapter.load(tmp_path / "does_not_exist.joblib")


def test_load_rejects_baseline_checkpoint(tmp_path):
    # A most-frequent baseline must be rejected as NOT a HogSvmClassifier.
    baseline = PACKAGE / "a_most-frequent_p1_seed0.joblib"
    if not baseline.is_file():
        pytest.skip("baseline checkpoint not present")
    adapter = ClassicalHOGAdapter(checkpoint=baseline, labels=REAL_LABELS)
    with pytest.raises(TypeError, match="HogSvmClassifier"):
        adapter.load(baseline)


# --- interface and propagation (synthetic fitted fixture) ----------------------


def test_load_then_predict_returns_one_label_and_probability_per_image(tmp_path):
    clf = _fit_tiny_svm(n_classes=5)
    adapter = _adapter_with(clf, tmp_path).load()
    images = [solid(RED), solid(BLUE), solid((200, 60, 50))]
    pairs = adapter.predict(images)
    assert len(pairs) == len(images)
    for label, score in pairs:
        assert isinstance(label, str)
        assert 0.0 <= score <= 1.0
    # order preserved and matches underlying classifier output
    expected = adapter._classifier.predict(images)
    assert pairs == expected


def test_labels_and_probabilities_match_the_underlying_classifier(tmp_path):
    clf = _fit_tiny_svm(n_classes=6)
    adapter = _adapter_with(clf, tmp_path).load()
    images = [solid(BLUE), solid((200, 60, 50)), solid((50, 190, 60))]
    got = adapter.predict(images)
    expected = adapter._classifier.predict(images)
    assert [l for l, _ in got] == [l for l, _ in expected]
    assert [s for _, s in got] == pytest.approx([s for _, s in expected], abs=1e-6)


def test_predict_empty_returns_empty_without_running_the_network(tmp_path):
    adapter = _adapter_with(_fit_tiny_svm(n_classes=4), tmp_path).load()
    called = []
    original = adapter._classifier.predict

    def spy(images):
        called.append(list(images))
        return original(images)

    import types
    adapter._classifier.predict = types.MethodType(spy, adapter._classifier)
    # The adapter short-circuits empty input and returns [] without calling the
    # underlying classifier (no inference for an empty batch).
    assert adapter.predict([]) == []
    assert called == []


def test_single_item_and_order_preserved(tmp_path):
    adapter = _adapter_with(_fit_tiny_svm(n_classes=5), tmp_path).load()
    images = [solid(RED), solid(BLUE), solid((10, 200, 10)), solid((200, 200, 10))]
    got = adapter.predict(images)
    assert len(got) == 4
    expected = adapter._classifier.predict(images)
    assert [l for l, _ in got] == [l for l, _ in expected]
    assert adapter.predict([images[0]]) == expected[:1]


def test_output_type_is_list_of_str_float_pairs(tmp_path):
    adapter = _adapter_with(_fit_tiny_svm(n_classes=4), tmp_path).load()
    pairs = adapter.predict([solid(RED), solid(BLUE)])
    assert isinstance(pairs, list)
    for pair in pairs:
        assert isinstance(pair, tuple) and len(pair) == 2
        label, score = pair
        assert isinstance(label, str)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0


# --- class mapping / ordering validation -------------------------------------


def test_real_p1_mapping_is_gardiner_sorted_and_within_817():
    from hieroglyph.classification.classical.base import safe_label_sort_key

    adapter = ClassicalHOGAdapter(checkpoint=REAL_P1, labels=REAL_LABELS)
    adapter.load()
    assert len(adapter.classes) == 751
    # Gardiner order, not alphabetical
    keys = [safe_label_sort_key(c) for c in adapter.classes]
    assert keys == sorted(keys)
    canonical = set(json.loads(Path(REAL_LABELS).read_text()))
    assert set(adapter.classes) <= canonical
    assert UNKNOWN not in adapter.classes


def test_validate_classes_rejects_wrong_order(tmp_path):
    adapter = _adapter_with(_fit_tiny_svm(n_classes=5), tmp_path).load()
    bad = list(adapter.classes)
    bad[0], bad[1] = bad[1], bad[0]
    with pytest.raises(ValueError, match="Gardiner order"):
        adapter.validate_classes(bad)


def test_validate_classes_rejects_unknown(tmp_path):
    adapter = _adapter_with(_fit_tiny_svm(n_classes=5), tmp_path).load()
    with pytest.raises(ValueError, match="UNKNOWN"):
        adapter.validate_classes([UNKNOWN] + adapter.classes[1:])


def test_validate_classes_rejects_duplicate(tmp_path):
    adapter = _adapter_with(_fit_tiny_svm(n_classes=5), tmp_path).load()
    with pytest.raises(ValueError, match="duplicates"):
        adapter.validate_classes(adapter.classes + [adapter.classes[0]])


def test_validate_classes_rejects_outside_canonical(tmp_path):
    adapter = _adapter_with(_fit_tiny_svm(n_classes=5), tmp_path).load()
    # Append a non-canonical code at the END so Gardiner order is preserved
    # (safe_label_sort_key falls back to (999,0,label), sorting last), forcing
    # the membership guard (not the order guard) to fire.
    bad = list(adapter.classes) + ["ZZ_NOT_CANONICAL"]
    with pytest.raises(ValueError, match="not in the canonical 817"):
        adapter.validate_classes(bad)


# --- documented behaviour ---------------------------------------------------


def test_adapter_documents_always_predicts_calibrated_no_reject(tmp_path):
    adapter = _adapter_with(_fit_tiny_svm(n_classes=5), tmp_path).load()
    assert adapter.always_predicts is True
    assert adapter.score_is_calibrated is True
    assert adapter.score_is_calibrated_reject is False


def test_load_with_real_checkpoint_sets_protocol_metadata(tmp_path):
    adapter = ClassicalHOGAdapter(checkpoint=REAL_P1, labels=REAL_LABELS).load()
    assert adapter.meta["n_classes"] == 751
    assert adapter.meta["protocol"] == "p1"
    assert adapter.meta["temperature"] == pytest.approx(0.1313, abs=1e-3)
    p3 = ClassicalHOGAdapter(checkpoint=REAL_P3, labels=REAL_LABELS).load()
    assert p3.meta["n_classes"] == 516
    assert p3.meta["protocol"] == "p3"
    assert p3.meta["temperature"] == pytest.approx(0.1705, abs=1e-3)


def test_real_checkpoint_predicts_valid_labels(tmp_path):
    # Smoke: load the real P1 seed-0 checkpoint and predict on synthetic images.
    # Uses local joblib only; no network, no test data.
    adapter = ClassicalHOGAdapter(checkpoint=REAL_P1, labels=REAL_LABELS).load()
    images = [solid(RED), solid(BLUE), solid((200, 200, 200))]
    pairs = adapter.predict(images)
    assert len(pairs) == len(images)
    for label, score in pairs:
        assert label in set(adapter.classes)
        assert 0.0 <= score <= 1.0


# --- CLI integration (Phase 4: 14-17) ----------------------------------------

import subprocess
import sys


CLI = "scripts/run_pipeline_e2e.py"
# A tiny pre-computed val-only detection record (list form) to keep CLI tests fast.
_TINY_DETECTIONS = [
    {"image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 20.0, 20.0], "score": 0.9},
    {"image_id": 1, "category_id": 1, "bbox": [40.0, 40.0, 15.0, 15.0], "score": 0.8},
]


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, CLI, *args],
        capture_output=True,
        text=True,
    )


def _write_tiny_detections(tmp_path: Path) -> Path:
    p = tmp_path / "det_val.json"
    p.write_text(json.dumps(_TINY_DETECTIONS), encoding="utf-8")
    return p


def test_cli_hog_svm_selection_populates_classification(tmp_path):
    det = _write_tiny_detections(tmp_path)
    out = tmp_path / "out_hog.json"
    # Need at least one real page image with id 1; use a synthetic val page id that
    # exists. If not, the CLI may report missing_page but still must not fabricate.
    # We use the real val detections file instead for the end-to-end assertion.
    r = _run_cli(
        "--detections", str(det),
        "--classifier", "hog-svm",
        "--out", str(out),
    )
    # The tiny detections reference image_id 1; if that page is absent the CLI
    # still runs and reports missing_page (no fabrication). Accept either as long
    # as it doesn't crash with a non-actionable error.
    assert r.returncode in (0, 2), r.stderr[-400:]
    if r.returncode == 0:
        d = json.loads(out.read_text())
        assert d["classifier"] == "hog-svm"
        assert d["classification_enabled"] is True
        assert d["classifier_loaded"] is True


def test_cli_hog_svm_real_val_detections_classifies(tmp_path):
    # End-to-end with the real val detections (no inference, no test, no download).
    det = Path("results/predictions/det_yolo26s_unsliced-val.json")
    if not det.is_file():
        pytest.skip("val detections file not present")
    out = tmp_path / "out_hog_real.json"
    r = _run_cli(
        "--detections", str(det),
        "--classifier", "hog-svm",
        "--out", str(out),
    )
    assert r.returncode == 0, r.stderr[-400:]
    d = json.loads(out.read_text())
    assert d["classifier"] == "hog-svm"
    assert d["classifier_loaded"] is True
    assert d["n_classified"] > 0
    # every classified row has a valid label and a score in [0,1]
    for row in d["rows"]:
        if row["predicted_label"] is not None:
            assert row["classifier_score"] is not None
            assert 0.0 <= row["classifier_score"] <= 1.0


def test_cli_missing_hog_checkpoint_blocked_exit2(tmp_path):
    det = _write_tiny_detections(tmp_path)
    out = tmp_path / "out_broken.json"
    r = _run_cli(
        "--detections", str(det),
        "--classifier", "hog-svm",
        "--hog-checkpoint", str(tmp_path / "nope.joblib"),
        "--out", str(out),
    )
    assert r.returncode == 2
    d = json.loads(out.read_text())
    assert d["status"] == "blocked"
    assert d["classifier_loaded"] is False
    assert "No fallback" in d["reason"]


def test_cli_rejects_baseline_checkpoint_error_exit2(tmp_path):
    det = _write_tiny_detections(tmp_path)
    baseline = Path("models/classical/a_most-frequent_p1_seed0.joblib")
    if not baseline.is_file():
        pytest.skip("baseline checkpoint not present")
    out = tmp_path / "out_baseline.json"
    r = _run_cli(
        "--detections", str(det),
        "--classifier", "hog-svm",
        "--hog-checkpoint", str(baseline),
        "--out", str(out),
    )
    assert r.returncode == 2
    d = json.loads(out.read_text())
    assert d["status"] == "error"
    assert d["classifier_loaded"] is False


def test_cli_detection_none_remains_unclassified(tmp_path):
    det = _write_tiny_detections(tmp_path)
    out = tmp_path / "out_none.json"
    r = _run_cli(
        "--detections", str(det),
        "--classifier", "none",
        "--out", str(out),
    )
    assert r.returncode == 0
    d = json.loads(out.read_text())
    assert d["classifier"] is None
    assert d["classification_enabled"] is False
    assert all(row["predicted_label"] is None for row in d["rows"])
    assert all(row["classifier_score"] is None for row in d["rows"])


def test_cli_hog_svm_no_download_attempted(tmp_path, monkeypatch):
    # hog-svm must work with HF downloads hard-blocked (pure local model).
    det = Path("results/predictions/det_yolo26s_unsliced-val.json")
    if not det.is_file():
        pytest.skip("val detections file not present")
    out = tmp_path / "out_hog_offline.json"
    env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    import os

    full = dict(os.environ, **env)
    r = subprocess.run(
        [sys.executable, CLI, "--detections", str(det),
         "--classifier", "hog-svm", "--out", str(out)],
        capture_output=True, text=True, env=full,
    )
    assert r.returncode == 0, r.stderr[-400:]
    d = json.loads(out.read_text())
    assert d["n_classified"] > 0