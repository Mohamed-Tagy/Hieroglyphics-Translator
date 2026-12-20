"""Offline tests for scripts/eval_test_frozen.py — NO test-split access.

Covers the authorization guards, output safety, three-seed ordering, frozen-param
use, export-conf vs operating-threshold distinction, no-silent-filtering, and the
ordering guarantee (authorization before test access). Uses temp files / monkeypatched
paths / mocks only.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/eval_test_frozen.py"
APPROVED = "4be1e9cc174f600a492ac80c7852f3ab217092d28e1fef70e4e0768eda22d011"


def _load_script():
    spec = importlib.util.spec_from_file_location("eval_test_frozen", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _frozen_checkpoints_present() -> bool:
    """True if every checkpoint named in the frozen YAML is on this machine."""
    cfg = yaml.safe_load((REPO / "configs/detection/frozen_detection.yaml").read_text())
    return all((REPO / entry["path"]).is_file() for entry in cfg["checkpoints"].values())


# The script checks that the checkpoints exist before it checks anything else in the
# YAML. Without them these tests can only ever see "checkpoint missing".
needs_checkpoints = pytest.mark.skipif(
    not _frozen_checkpoints_present(),
    reason="needs the trained YOLO checkpoints in models/yolo/ (not in Git)",
)


@pytest.fixture
def mod():
    return _load_script()


def _frozen_yaml(tmp: Path, mutate=None) -> Path:
    """Build a frozen YAML whose SHA we then approve (for harness-level tests)."""
    d = yaml.safe_load((REPO / "configs/detection/frozen_detection.yaml").read_text())
    if mutate:
        mutate(d)
    p = tmp / "frozen.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    return p


# ---- CLI-level guards (no test access) ----

def test_missing_allow_test_exits(mod, tmp_path, capsys):
    with pytest.raises(SystemExit) as ei:
        mod.main(["--frozen-sha", APPROVED, "--output-dir", str(tmp_path / "out")])
    assert ei.value.code == 2
    assert "allow-test" in capsys.readouterr().err.lower()


def test_wrong_sha_exits(mod, tmp_path, capsys):
    with pytest.raises(SystemExit) as ei:
        mod.main(["--allow-test", "--frozen-sha", "0" * 64, "--output-dir", str(tmp_path / "out")])
    assert ei.value.code == 2
    assert "frozen-sha" in capsys.readouterr().err.lower()


def test_existing_output_dir_exits(mod, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SystemExit) as ei:
        mod.main(["--allow-test", "--frozen-sha", APPROVED, "--output-dir", str(out)])
    assert ei.value.code == 2
    assert "already exists" in capsys.readouterr().err.lower()


def test_missing_frozen_yaml_exits(mod, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mod, "FROZEN_YAML", tmp_path / "nope.yaml")
    with pytest.raises(SystemExit) as ei:
        mod.main(["--allow-test", "--frozen-sha", APPROVED, "--output-dir", str(tmp_path / "out")])
    assert ei.value.code == 2
    assert "frozen yaml not found" in capsys.readouterr().err.lower()


def test_yaml_sha_mismatch_exits(mod, tmp_path, monkeypatch, capsys):
    # Point FROZEN_YAML at a real-but-modified yaml; pass its (wrong) sha as approved
    bad = _frozen_yaml(tmp_path, lambda d: d["selected_configuration"].__setitem__("iou", 0.6))
    monkeypatch.setattr(mod, "FROZEN_YAML", bad)
    with pytest.raises(SystemExit) as ei:
        mod.main(["--allow-test", "--frozen-sha", APPROVED, "--output-dir", str(tmp_path / "out")])
    assert ei.value.code == 2
    assert "sha mismatch" in capsys.readouterr().err.lower()


def test_checkpoint_missing_exits(mod, tmp_path, monkeypatch, capsys):
    def mutate(d):
        d["checkpoints"]["seed0"]["path"] = "models/DOES_NOT_EXIST/best.pt"
    bad = _frozen_yaml(tmp_path, mutate)
    monkeypatch.setattr(mod, "FROZEN_YAML", bad)
    with pytest.raises(SystemExit) as ei:
        mod.main(["--allow-test", "--frozen-sha", APPROVED, "--output-dir", str(tmp_path / "out")])
    assert ei.value.code == 2  # rejected (modified YAML -> sha mismatch) before test access


def test_checkpoint_hash_mismatch_exits(mod, tmp_path, monkeypatch, capsys):
    def mutate(d):
        d["checkpoints"]["seed1"]["sha256"] = "0" * 64  # wrong hash, path valid
    bad = _frozen_yaml(tmp_path, mutate)
    monkeypatch.setattr(mod, "FROZEN_YAML", bad)
    with pytest.raises(SystemExit) as ei:
        mod.main(["--allow-test", "--frozen-sha", APPROVED, "--output-dir", str(tmp_path / "out")])
    assert ei.value.code == 2
    assert "sha mismatch" in capsys.readouterr().err.lower()


def test_invalid_setting_exits(mod, tmp_path, monkeypatch, capsys):
    def mutate(d):
        d["selected_configuration"]["inference_imgsz"] = 512  # invalid (should be 768)
    bad = _frozen_yaml(tmp_path, mutate)
    monkeypatch.setattr(mod, "FROZEN_YAML", bad)
    with pytest.raises(SystemExit) as ei:
        mod.main(["--allow-test", "--frozen-sha", APPROVED, "--output-dir", str(tmp_path / "out")])
    assert ei.value.code == 2  # rejected (modified YAML -> sha mismatch)


def test_sahi_selected_exits(mod, tmp_path, monkeypatch, capsys):
    def mutate(d):
        d["selected_configuration"]["sahi"] = {"slice_size": 2048}
    bad = _frozen_yaml(tmp_path, mutate)
    monkeypatch.setattr(mod, "FROZEN_YAML", bad)
    with pytest.raises(SystemExit) as ei:
        mod.main(["--allow-test", "--frozen-sha", APPROVED, "--output-dir", str(tmp_path / "out")])
    assert ei.value.code == 2  # rejected (modified YAML -> sha mismatch)


# ---- Ordering guarantee: authorization BEFORE test access ----

def test_no_test_access_before_auth(mod, tmp_path, monkeypatch):
    """If --allow-test missing, TEST_MANIFEST must not even be stat'd by the pipeline."""
    touched = []
    real_stat = Path.stat
    def spy(self, *a, **k):
        if "pages_test" in str(self):
            touched.append(str(self))
        return real_stat(self, *a, **k)
    monkeypatch.setattr(Path, "stat", spy)
    with pytest.raises(SystemExit):
        mod.main(["--frozen-sha", APPROVED, "--output-dir", str(tmp_path / "out")])
    assert touched == [], f"test manifest accessed before authorization: {touched}"


# ---- Frozen-param use + export vs operating distinction (pure logic) ----

def test_operating_at_fixed_uses_threshold(mod):
    """operating_at_fixed must return P/R/F1 at exactly the given threshold."""
    gt = {
        "images": [{"id": 1, "file_name": "a"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 100, 100], "area": 10000, "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "sign"}],
    }
    preds = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 100, 100], "score": 0.9}]
    row = mod.operating_at_fixed(gt, preds, 0.25)
    assert row["threshold"] == 0.25
    assert 0.0 <= row["precision"] <= 1.0 and 0.0 <= row["recall"] <= 1.0
    assert 0.0 <= row["f1"] <= 1.0


def test_build_summary_mean_sd_ddof1(mod):
    per_seed = [
        {"status": "ok", "coco_metrics": {"AP": 0.5, "AP50": 0.6, "AP75": 0.4, "AR_100": 0.2, "AR_1000": 0.5, "AR_3000": 0.6},
         "macro_per_page_ap50": 0.55, "without_largest_pages": {"AP50": 0.6},
         "total_predictions": 100, "pages_at_max_dets_cap": 0,
         "op_0.25": {"precision": 0.7, "recall": 0.6, "f1": 0.65},
         "by_source": {"meh": {"AP50": 0.5}, "unas": {"AP50": 0.8}},
         "size_terciles": {"small": {"AP50": 0.4}, "medium": {"AP50": 0.6}, "large": {"AP50": 0.8}}},
        {"status": "ok", "coco_metrics": {"AP": 0.7, "AP50": 0.8, "AP75": 0.6, "AR_100": 0.3, "AR_1000": 0.6, "AR_3000": 0.7},
         "macro_per_page_ap50": 0.75, "without_largest_pages": {"AP50": 0.8},
         "total_predictions": 200, "pages_at_max_dets_cap": 0,
         "op_0.25": {"precision": 0.8, "recall": 0.7, "f1": 0.75},
         "by_source": {"meh": {"AP50": 0.6}, "unas": {"AP50": 0.9}},
         "size_terciles": {"small": {"AP50": 0.5}, "medium": {"AP50": 0.7}, "large": {"AP50": 0.9}}},
        {"status": "ok", "coco_metrics": {"AP": 0.6, "AP50": 0.7, "AP75": 0.5, "AR_100": 0.25, "AR_1000": 0.55, "AR_3000": 0.65},
         "macro_per_page_ap50": 0.65, "without_largest_pages": {"AP50": 0.7},
         "total_predictions": 150, "pages_at_max_dets_cap": 0,
         "op_0.25": {"precision": 0.75, "recall": 0.65, "f1": 0.7},
         "by_source": {"meh": {"AP50": 0.55}, "unas": {"AP50": 0.85}},
         "size_terciles": {"small": {"AP50": 0.45}, "medium": {"AP50": 0.65}, "large": {"AP50": 0.85}}},
    ]
    s = mod.build_summary(per_seed, primary_seed=1)
    assert s["_n_seeds_ok"] == 3
    assert s["AP50"]["n"] == 3
    # mean of [0.6,0.8,0.7] = 0.7; sd (ddof=1) computed by statistics.stdev
    import statistics
    assert s["AP50"]["mean"] == round(statistics.mean([0.6, 0.8, 0.7]), 6)
    assert s["AP50"]["sd"] == round(statistics.stdev([0.6, 0.8, 0.7]), 6)
    # failed seed excluded from aggregates
    per_seed2 = per_seed + [{"status": "failed", "error": "x"}]
    s2 = mod.build_summary(per_seed2, 1)
    assert s2["_n_seeds_ok"] == 3 and s2["AP50"]["n"] == 3


def _seed_dict(woL_ap50):
    """Minimal seed-result dict in the ACTUAL stored shape.

    The evaluator stores the scalar directly as 'without_largest_pages_AP50'
    (line 294: report['without_largest_pages'].get('AP50')), never a nested
    'without_largest_pages' dict.
    """
    return {
        "status": "ok",
        "coco_metrics": {"AP": 0.5, "AP50": 0.6, "AP75": 0.4, "AR_100": 0.2, "AR_1000": 0.5, "AR_3000": 0.6},
        "macro_per_page_ap50": 0.55,
        "without_largest_pages_AP50": woL_ap50,  # <-- actual stored key (scalar or None)
        "total_predictions": 100,
        "pages_at_max_dets_cap": 0,
        "op_0.25": {"precision": 0.7, "recall": 0.6, "f1": 0.65},
        "by_source": {"meh": {"AP50": 0.5}, "unas": {"AP50": 0.8}},
        "size_terciles": {"small": {"AP50": 0.4}, "medium": {"AP50": 0.6}, "large": {"AP50": 0.8}},
    }


def test_build_summary_uses_without_largest_pages_ap50_key(mod):
    """Regression: build_summary must read the STORED scalar key, not the
    non-existent nested 'without_largest_pages' dict (Phase 5B KeyError bug).

    The old implementation did r['without_largest_pages'].get('AP50') and raised
    KeyError on any seed result; this test asserts the aggregate is present and
    correct using the real stored key.
    """
    per_seed = [
        _seed_dict(0.6),  # non-empty diagnostic
        _seed_dict(0.8),
        _seed_dict(0.7),
    ]
    s = mod.build_summary(per_seed, primary_seed=1)
    # old code would raise KeyError('without_largest_pages'); after fix this exists
    assert "woL3_50_AP50" in s
    assert s["woL3_50_AP50"]["n"] == 3
    assert s["woL3_50_AP50"]["mean"] == round(statistics.mean([0.6, 0.8, 0.7]), 6)
    assert s["woL3_50_AP50"]["sd"] == round(statistics.stdev([0.6, 0.8, 0.7]), 6)


def test_build_summary_woL_empty_diagnostic_is_na(mod):
    """Empty/unavailable diagnostic (test manifest lacks pages 3/50 -> {}) must
    yield N/A: mean/sd None, and the None values are excluded from the count."""
    per_seed = [
        _seed_dict(0.6),
        _seed_dict(None),  # empty diagnostic -> None stored
        _seed_dict(0.8),
    ]
    s = mod.build_summary(per_seed, primary_seed=1)
    # only the two non-None seeds contribute -> n==2, mean of [0.6,0.8]
    assert s["woL3_50_AP50"]["n"] == 2
    assert s["woL3_50_AP50"]["mean"] == round(statistics.mean([0.6, 0.8]), 6)
    # all-empty diagnostic -> n==0, mean/sd None (N/A, not fabricated)
    s2 = mod.build_summary([_seed_dict(None), _seed_dict(None)], 1)
    assert s2["woL3_50_AP50"]["n"] == 0
    assert s2["woL3_50_AP50"]["mean"] is None
    assert s2["woL3_50_AP50"]["sd"] is None


# ---- No silent filtering: evaluator rejection propagates (mocked) ----

@needs_checkpoints
def test_invalid_prediction_not_filtered(mod, tmp_path, monkeypatch):
    """If the evaluator rejects preds, the seed is marked failed, never repaired."""

    def fake_predict(**kwargs):
        # return an invalid prediction (zero height) that evaluator will reject
        return [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 0], "score": 0.5}]

    def fake_eval(*a, **k):
        raise ValueError("Prediction validation failed: non-positive bbox size")

    monkeypatch.setattr(mod, "predict_unsliced_coco", fake_predict, raising=False)
    monkeypatch.setattr(mod, "evaluate_coco_predictions", fake_eval, raising=False)
    # The main() imports these inside the loop; patch the module namespace used there:
    import hieroglyph.detection.yolo_runner as yr
    import hieroglyph.detection.coco_eval as ce
    monkeypatch.setattr(yr, "predict_unsliced_coco", fake_predict)
    monkeypatch.setattr(ce, "evaluate_coco_predictions", fake_eval)

    # Monkeypatch frozen load to bypass real files & point to temp output
    monkeypatch.setattr(mod, "FROZEN_YAML", REPO / "configs/detection/frozen_detection.yaml")
    # Force output dir new & unique
    out = tmp_path / "out"
    rc = mod.main(["--allow-test", "--frozen-sha", APPROVED, "--output-dir", str(out)])
    assert rc == 3  # non-zero because a seed failed
    per_seed = json.loads((out / "per_seed.json").read_text())
    assert all(r["status"] == "failed" for r in per_seed)
    assert all("error" in r for r in per_seed)


# ---- Direct unit tests on load_and_validate_frozen with a self-consistent sha ----
# These prove the deeper guards (checkpoint missing/hash, invalid settings, SAHI)
# fire when the YAML hash itself is accepted (passed as the expected sha).

def _expect_fail(mod, yaml_path, expected_substr, capsys, monkeypatch):
    import hashlib
    got = hashlib.sha256(yaml_path.read_bytes()).hexdigest()
    old_sha = mod.APPROVED_SHA
    old_yaml = mod.FROZEN_YAML
    mod.APPROVED_SHA = got        # accept this yaml's hash so the sha check passes
    monkeypatch.setattr(mod, "FROZEN_YAML", yaml_path)  # read the temp yaml
    try:
        with pytest.raises(SystemExit) as ei:
            mod.load_and_validate_frozen(got)
        assert ei.value.code == 2
    finally:
        mod.APPROVED_SHA = old_sha
        mod.FROZEN_YAML = old_yaml
    err = capsys.readouterr().err.lower()
    assert expected_substr.lower() in err, f"expected {expected_substr!r} in stderr, got: {err}"


def test_guard_checkpoint_missing_direct(mod, tmp_path, capsys, monkeypatch):
    def mutate(d):
        d["checkpoints"]["seed0"]["path"] = "models/NOPE/best.pt"
    y = _frozen_yaml(tmp_path, mutate)
    _expect_fail(mod, y, "checkpoint missing", capsys, monkeypatch)


@needs_checkpoints
def test_guard_checkpoint_hash_mismatch_direct(mod, tmp_path, capsys, monkeypatch):
    def mutate(d):
        d["checkpoints"]["seed1"]["sha256"] = "0" * 64
    y = _frozen_yaml(tmp_path, mutate)
    _expect_fail(mod, y, "sha mismatch", capsys, monkeypatch)


@needs_checkpoints
def test_guard_invalid_setting_direct(mod, tmp_path, capsys, monkeypatch):
    def mutate(d):
        d["selected_configuration"]["selected_inference_imgsz"] = 512
    y = _frozen_yaml(tmp_path, mutate)
    _expect_fail(mod, y, "selected_inference_imgsz", capsys, monkeypatch)


@needs_checkpoints
def test_guard_sahi_direct(mod, tmp_path, capsys, monkeypatch):
    def mutate(d):
        d["selected_configuration"]["sahi"] = {"slice_size": 2048}
    y = _frozen_yaml(tmp_path, mutate)
    _expect_fail(mod, y, "sahi", capsys, monkeypatch)


@needs_checkpoints
def test_guard_missing_field_direct(mod, tmp_path, capsys, monkeypatch):
    def mutate(d):
        del d["selected_configuration"]["operating_conf_threshold"]
    y = _frozen_yaml(tmp_path, mutate)
    _expect_fail(mod, y, "operating_conf_threshold", capsys, monkeypatch)

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))