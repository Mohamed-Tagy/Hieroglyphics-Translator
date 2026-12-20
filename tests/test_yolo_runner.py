"""Unit tests for Track E YOLO runner, config helpers, metadata, and CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

import scripts.predict_yolo as predict_cli
from hieroglyph.detection.yolo_runner import (
    build_coco_predictions,
    default_unsliced_output_path,
    get_inference_config,
    get_train_config,
    predict_unsliced_coco,
    select_inference_conf,
    train_yolo,
)


def test_config_helpers_support_nested_and_flat_formats() -> None:
    nested = {
        "run_name": "r1",
        "model": "yolo26s.pt",
        "train": {"imgsz": 512, "batch": 1, "epochs": 10, "max_det": 900, "deterministic": True, "seed": 2},
        "inference": {"imgsz": 512, "conf": 0.3, "map_conf": 0.002, "max_det": 950, "iou": 0.65},
    }
    t_cfg = get_train_config(nested)
    i_cfg = get_inference_config(nested)
    assert t_cfg["max_det"] == 900
    assert t_cfg["deterministic"] is True
    assert t_cfg["seed"] == 2
    assert i_cfg["map_conf"] == pytest.approx(0.002)
    assert i_cfg["iou"] == pytest.approx(0.65)
    assert select_inference_conf(i_cfg, "map") == pytest.approx(0.002)
    assert select_inference_conf(i_cfg, "demo") == pytest.approx(0.3)

    flat = {"imgsz": 640, "batch": 2, "epochs": 20, "seed": 1, "conf": 0.25}
    assert get_train_config(flat)["imgsz"] == 640
    assert get_train_config(flat)["deterministic"] is True
    assert get_inference_config(flat)["map_conf"] == pytest.approx(0.001)
    assert get_inference_config(flat)["iou"] == pytest.approx(0.7)


def test_build_coco_predictions_without_yolo() -> None:
    records = build_coco_predictions(
        xyxy_boxes=[[10.0, 20.0, 50.0, 80.0], [5.0, 5.0, 5.0, 10.0]],
        scores=[0.9, 0.5],
        image_id=3,
        category_id=7,
    )
    assert len(records) == 1
    assert records[0] == {
        "image_id": 3,
        "category_id": 7,
        "bbox": [10.0, 20.0, 40.0, 60.0],
        "score": 0.9,
    }


def test_output_naming_includes_split() -> None:
    assert default_unsliced_output_path("yolo26s", "val").name == "det_yolo26s_unsliced-val.json"
    assert default_unsliced_output_path("yolo26s", "test").name == "det_yolo26s_unsliced-test.json"


def test_predict_cli_test_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"model": "yolo26s.pt", "run_name": "r1"}),
        encoding="utf-8",
    )

    # --split test without --allow-test is rejected
    with pytest.raises(SystemExit) as exc_info:
        predict_cli.main([str(cfg_path), "--split", "test"])
    assert exc_info.value.code != 0

    # Existing test output is never overwritten even with --allow-test
    existing = tmp_path / "det_yolo26s_unsliced-test.json"
    existing.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info2:
        predict_cli.main(
            [str(cfg_path), "--split", "test", "--allow-test", "--output", str(existing)]
        )
    assert exc_info2.value.code != 0


def test_predict_unsliced_coco_category_selection_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    splits_path = tmp_path / "splits"
    pages_path = tmp_path / "processed" / "pages"
    splits_path.mkdir(parents=True)
    pages_path.mkdir(parents=True)

    Image.new("RGB", (100, 100), color=(255, 255, 255)).save(pages_path / "p1.jpg")
    # Put 'sign' SECOND in categories with id=7
    coco = {
        "images": [{"id": 11, "file_name": "p1.jpg", "width": 100, "height": 100}],
        "annotations": [],
        "categories": [{"id": 1, "name": "other"}, {"id": 7, "name": "sign"}],
    }
    (splits_path / "pages_val.json").write_text(json.dumps(coco), encoding="utf-8")
    (splits_path / "summary.json").write_text(
        json.dumps({"data_tag": "data-v1"}), encoding="utf-8"
    )

    weights_path = tmp_path / "best.pt"
    weights_path.write_bytes(b"weights")
    out_json = tmp_path / "preds" / "det_yolo26s_unsliced-val.json"

    captured_kwargs: dict[str, object] = {}

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeBoxes:
        def __init__(self) -> None:
            self.xyxy = _FakeTensor(np.array([[10.0, 20.0, 30.0, 50.0]]))
            self.conf = _FakeTensor(np.array([0.85]))

        def __len__(self) -> int:
            return 1

    class _FakeYOLO:
        def __init__(self, path: str) -> None:
            self.path = path

        def predict(self, **kwargs: object) -> list[object]:
            captured_kwargs.update(kwargs)
            return [SimpleNamespace(boxes=_FakeBoxes())]

    monkeypatch.setattr("hieroglyph.detection.yolo_runner.YOLO", _FakeYOLO)
    monkeypatch.setattr("hieroglyph.detection.yolo_runner.splits_dir", lambda: splits_path)
    monkeypatch.setattr(
        "hieroglyph.detection.yolo_runner.processed_dir", lambda: tmp_path / "processed"
    )

    preds = predict_unsliced_coco(
        weights_path=weights_path,
        split="val",
        conf=0.001,
        imgsz=512,
        max_det=1000,
        iou=0.7,
        mode="map",
        model_name="yolo26s.pt",
        seed=0,
        output_path=out_json,
    )
    assert len(preds) == 1
    assert preds[0]["category_id"] == 7
    assert captured_kwargs["iou"] == 0.7
    assert captured_kwargs["max_det"] == 1000
    assert captured_kwargs["conf"] == 0.001

    meta_path = out_json.with_suffix(".meta.json")
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in (
        "weights_path",
        "model",
        "split",
        "mode",
        "conf",
        "iou",
        "max_det",
        "imgsz",
        "seed",
        "num_predictions",
        "num_pages_hit_max_det",
        "data_version",
    ):
        assert key in meta
    assert meta["data_version"] == "data-v1"
    assert meta["num_predictions"] == 1
    assert meta["num_pages_hit_max_det"] == 0


def test_train_yolo_passes_deterministic_and_max_det_without_real_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "run_name": "mock_run",
                "model": "yolo26s.pt",
                "train": {
                    "imgsz": 512,
                    "batch": 1,
                    "epochs": 2,
                    "seed": 0,
                    "max_det": 1000,
                    "deterministic": True,
                },
            }
        ),
        encoding="utf-8",
    )

    project_dir = tmp_path / "models_yolo"
    captured_train_kwargs: dict[str, object] = {}

    class _MockYOLO:
        def __init__(self, weights: str) -> None:
            self.weights = weights

        def train(self, **kwargs: object) -> None:
            captured_train_kwargs.update(kwargs)
            w_path = Path(str(kwargs["project"])) / str(kwargs["name"]) / "weights" / "best.pt"
            w_path.parent.mkdir(parents=True, exist_ok=True)
            w_path.write_bytes(b"mock")

    monkeypatch.setattr(
        "hieroglyph.detection.yolo_runner.build_yolo_dataset",
        lambda **kwargs: (tmp_path / "dataset.yaml", {}),
    )
    monkeypatch.setattr("hieroglyph.detection.yolo_runner.YOLO", _MockYOLO)

    best_pt = train_yolo(cfg_path, project_dir=project_dir, run_name="mock_run")
    assert best_pt.is_file()
    assert captured_train_kwargs["deterministic"] is True
    assert captured_train_kwargs["max_det"] == 1000


def test_train_yolo_forwards_nbs_to_model_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """nbs is a configurable train key forwarded verbatim to model.train."""
    cfg_path = tmp_path / "train_nbs.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "run_name": "mock_run_nbs",
                "model": "yolo26s.pt",
                "train": {
                    "imgsz": 512,
                    "batch": 1,
                    "nbs": 4,
                    "epochs": 2,
                    "seed": 0,
                    "max_det": 1000,
                    "deterministic": True,
                },
            }
        ),
        encoding="utf-8",
    )

    project_dir = tmp_path / "models_yolo"
    captured_train_kwargs: dict[str, object] = {}

    class _MockYOLO:
        def __init__(self, weights: str) -> None:
            self.weights = weights

        def train(self, **kwargs: object) -> None:
            captured_train_kwargs.update(kwargs)
            w_path = Path(str(kwargs["project"])) / str(kwargs["name"]) / "weights" / "best.pt"
            w_path.parent.mkdir(parents=True, exist_ok=True)
            w_path.write_bytes(b"mock")

    monkeypatch.setattr(
        "hieroglyph.detection.yolo_runner.build_yolo_dataset",
        lambda **kwargs: (tmp_path / "dataset.yaml", {}),
    )
    monkeypatch.setattr("hieroglyph.detection.yolo_runner.YOLO", _MockYOLO)

    train_yolo(cfg_path, project_dir=project_dir, run_name="mock_run_nbs")
    assert captured_train_kwargs["nbs"] == 4


def test_train_yolo_nbs_defaults_to_64_when_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an nbs key, the train helper defaults to 64 (existing behavior preserved)."""
    cfg_path = tmp_path / "train_nonbs.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "run_name": "mock_run_nonbs",
                "model": "yolo26s.pt",
                "train": {"imgsz": 512, "batch": 1, "epochs": 2, "seed": 0, "max_det": 1000},
            }
        ),
        encoding="utf-8",
    )

    project_dir = tmp_path / "models_yolo2"
    captured_train_kwargs: dict[str, object] = {}

    class _MockYOLO:
        def __init__(self, weights: str) -> None:
            self.weights = weights

        def train(self, **kwargs: object) -> None:
            captured_train_kwargs.update(kwargs)
            w_path = Path(str(kwargs["project"])) / str(kwargs["name"]) / "weights" / "best.pt"
            w_path.parent.mkdir(parents=True, exist_ok=True)
            w_path.write_bytes(b"mock")

    monkeypatch.setattr(
        "hieroglyph.detection.yolo_runner.build_yolo_dataset",
        lambda **kwargs: (tmp_path / "dataset.yaml", {}),
    )
    monkeypatch.setattr("hieroglyph.detection.yolo_runner.YOLO", _MockYOLO)

    train_yolo(cfg_path, project_dir=project_dir, run_name="mock_run_nonbs")
    assert captured_train_kwargs["nbs"] == 64
