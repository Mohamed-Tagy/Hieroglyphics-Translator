"""Synthetic/mocked unit tests for Track E SAHI sliced inference."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import scripts.predict_sahi as sahi_cli
from hieroglyph.detection.sahi_infer import (
    default_sliced_output_path,
    predict_sliced_coco,
)


def test_default_sliced_output_path() -> None:
    p = default_sliced_output_path("yolo26s", 1024, 0.2, "val")
    assert p.name == "det_yolo26s_sahi-s1024-o0.2-val.json"
    p_test = default_sliced_output_path("yolo26s", 1024, 0.2, "test")
    assert p_test.name == "det_yolo26s_sahi-s1024-o0.2-test.json"


def test_predict_sahi_cli_test_guard(tmp_path: Path) -> None:
    w = tmp_path / "best.pt"
    w.write_bytes(b"w")
    with pytest.raises(SystemExit) as e1:
        sahi_cli.main([str(w), "--split", "test"])
    assert e1.value.code != 0

    existing = tmp_path / "det_yolo26s_sahi-s1024-o0.2-test.json"
    existing.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit) as e2:
        sahi_cli.main([str(w), "--split", "test", "--allow-test", "--output", str(existing)])
    assert e2.value.code != 0


def test_predict_sliced_coco_plumbing_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    Image.new("RGB", (200, 200), color=(255, 255, 255)).save(pages_dir / "p1.jpg")

    coco = {
        "images": [{"id": 5, "file_name": "p1.jpg", "width": 200, "height": 200}],
        "annotations": [],
        "categories": [{"id": 1, "name": "other"}, {"id": 9, "name": "sign"}],
    }
    gt_path = tmp_path / "pages_val.json"
    gt_path.write_text(json.dumps(coco), encoding="utf-8")

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake_weights")
    out_json = tmp_path / "preds" / "det_yolo26s_sahi-s128-o0.2-val.json"

    captured_slice_kwargs: dict[str, object] = {}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(**kwargs: object) -> object:
            return SimpleNamespace(**kwargs)

    def _fake_get_sliced(img_path: str, model: object, **kwargs: object) -> object:
        captured_slice_kwargs.update(kwargs)
        pred = SimpleNamespace(
            bbox=SimpleNamespace(to_xywh=lambda: [15.0, 25.0, 30.0, 40.0]),
            score=SimpleNamespace(value=0.91),
        )
        return SimpleNamespace(object_prediction_list=[pred])

    monkeypatch.setattr("hieroglyph.detection.sahi_infer.AutoDetectionModel", _FakeAutoModel)
    monkeypatch.setattr("hieroglyph.detection.sahi_infer.get_sliced_prediction", _fake_get_sliced)

    preds, meta = predict_sliced_coco(
        weights_path=weights,
        split="val",
        slice_size=128,
        overlap=0.2,
        slice_imgsz=512,
        postprocess_type="GREEDYNMM",
        match_metric="IOS",
        match_threshold=0.5,
        conf=0.001,
        max_det=3000,
        output_path=out_json,
        gt_path=gt_path,
        pages_root=pages_dir,
    )

    assert len(preds) == 1
    assert preds[0]["image_id"] == 5
    assert preds[0]["category_id"] == 9
    assert preds[0]["bbox"] == [15.0, 25.0, 30.0, 40.0]
    assert captured_slice_kwargs["slice_height"] == 128
    assert captured_slice_kwargs["overlap_height_ratio"] == 0.2
    assert captured_slice_kwargs["postprocess_type"] == "GREEDYNMM"
    assert captured_slice_kwargs["force_postprocess_type"] is True
    assert out_json.is_file()
    assert out_json.with_suffix(".meta.json").is_file()
    assert meta["slice_size"] == 128
    assert meta["iou"] == 0.7  # Phase 2f: per-slice NMS iou now explicit (was None/0.5 default)
    assert meta["per_call_iou"] == 0.7
    assert meta["force_postprocess_type"] is True
    assert meta["requested_postprocess_type"] == "GREEDYNMM"
    assert meta["effective_postprocess_type"] == "GREEDYNMM"
    assert meta["requested_match_metric"] == "IOS"
    assert meta["effective_match_metric"] == "IOS"
    assert meta["pages_hit_max_det"] == 0


def test_force_postprocess_effective_equals_requested_at_low_conf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At conf=0.001 SAHI would silently switch GREEDYNMM/IOS -> NMS/IOU unless forced.

    With force_postprocess_type=True the effective postprocess must equal the
    requested one, and the switch must be recorded in the metadata.
    """
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    Image.new("RGB", (300, 300), color=(255, 255, 255)).save(pages_dir / "p1.jpg")

    coco = {
        "images": [{"id": 7, "file_name": "p1.jpg", "width": 300, "height": 300}],
        "annotations": [],
        "categories": [{"id": 1, "name": "sign"}],
    }
    gt_path = tmp_path / "pages_val.json"
    gt_path.write_text(json.dumps(coco), encoding="utf-8")

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake_weights")
    out_json = tmp_path / "preds" / "forced-val.json"

    captured: dict[str, object] = {}

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(**kwargs: object) -> object:
            return SimpleNamespace(**kwargs)

    def _fake_get_sliced(img_path: str, model: object, **kwargs: object) -> object:
        captured.update(kwargs)
        pred = SimpleNamespace(
            bbox=SimpleNamespace(to_xywh=lambda: [10.0, 10.0, 50.0, 60.0]),
            score=SimpleNamespace(value=0.87),
        )
        return SimpleNamespace(object_prediction_list=[pred])

    monkeypatch.setattr("hieroglyph.detection.sahi_infer.AutoDetectionModel", _FakeAutoModel)
    monkeypatch.setattr("hieroglyph.detection.sahi_infer.get_sliced_prediction", _fake_get_sliced)

    preds, meta = predict_sliced_coco(
        weights_path=weights,
        split="val",
        slice_size=128,
        overlap=0.2,
        slice_imgsz=512,
        postprocess_type="GREEDYNMM",
        match_metric="IOS",
        match_threshold=0.5,
        conf=0.001,
        max_det=3000,
        output_path=out_json,
        gt_path=gt_path,
        pages_root=pages_dir,
    )
    assert preds

    # The requested config reaches SAHI unchanged, including the force flag.
    assert captured["postprocess_type"] == "GREEDYNMM"
    assert captured["postprocess_match_metric"] == "IOS"
    assert captured["force_postprocess_type"] is True

    # Effective == requested at conf=0.001 (the silent switch would otherwise fire).
    assert meta["requested_postprocess_type"] == "GREEDYNMM"
    assert meta["effective_postprocess_type"] == "GREEDYNMM"
    assert meta["requested_match_metric"] == "IOS"
    assert meta["effective_match_metric"] == "IOS"
    assert meta["force_postprocess_type"] is True
    assert meta["pages_hit_max_det"] == 0

    # The written metadata carries the same recorded values.
    written = json.loads(out_json.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert written["effective_postprocess_type"] == "GREEDYNMM"
    assert written["requested_postprocess_type"] == "GREEDYNMM"
    assert written["pages_hit_max_det"] == 0


def test_force_postprocess_can_be_disabled_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forcing off must let SAHI downgrade, and the effective value must be recorded."""
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    Image.new("RGB", (300, 300), color=(255, 255, 255)).save(pages_dir / "p1.jpg")

    coco = {
        "images": [{"id": 8, "file_name": "p1.jpg", "width": 300, "height": 300}],
        "annotations": [],
        "categories": [{"id": 1, "name": "sign"}],
    }
    gt_path = tmp_path / "pages_val.json"
    gt_path.write_text(json.dumps(coco), encoding="utf-8")

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake_weights")
    out_json = tmp_path / "preds" / "unforced-val.json"

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(**kwargs: object) -> object:
            return SimpleNamespace(**kwargs)

    def _fake_get_sliced(img_path: str, model: object, **kwargs: object) -> object:
        pred = SimpleNamespace(
            bbox=SimpleNamespace(to_xywh=lambda: [10.0, 10.0, 50.0, 60.0]),
            score=SimpleNamespace(value=0.87),
        )
        return SimpleNamespace(object_prediction_list=[pred])

    monkeypatch.setattr("hieroglyph.detection.sahi_infer.AutoDetectionModel", _FakeAutoModel)
    monkeypatch.setattr("hieroglyph.detection.sahi_infer.get_sliced_prediction", _fake_get_sliced)

    _, meta = predict_sliced_coco(
        weights_path=weights,
        split="val",
        slice_size=128,
        overlap=0.2,
        slice_imgsz=512,
        postprocess_type="GREEDYNMM",
        match_metric="IOS",
        match_threshold=0.5,
        conf=0.001,
        max_det=3000,
        output_path=out_json,
        gt_path=gt_path,
        pages_root=pages_dir,
        force_postprocess_type=False,
    )
    assert meta["requested_postprocess_type"] == "GREEDYNMM"
    assert meta["effective_postprocess_type"] == "NMS"
    assert meta["requested_match_metric"] == "IOS"
    assert meta["effective_match_metric"] == "IOU"


def test_per_call_max_det_recorded_in_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """per_call_max_det is recorded in meta and defaults to 3000 (limit a, separate from max_det limit b)."""
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    Image.new("RGB", (200, 200)).save(pages_dir / "p1.jpg")
    coco = {
        "images": [{"id": 1, "file_name": "p1.jpg", "width": 200, "height": 200}],
        "annotations": [],
        "categories": [{"id": 1, "name": "sign"}],
    }
    gt_path = tmp_path / "pages_val.json"
    gt_path.write_text(json.dumps(coco), encoding="utf-8")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"w")
    out_json = tmp_path / "preds" / "out.json"

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(**kwargs: object) -> object:
            return SimpleNamespace(**kwargs)

    def _fake_get_sliced(img_path, model, **kwargs):
        pred = SimpleNamespace(
            bbox=SimpleNamespace(to_xywh=lambda: [1.0, 2.0, 3.0, 4.0]),
            score=SimpleNamespace(value=0.9),
        )
        return SimpleNamespace(object_prediction_list=[pred])

    monkeypatch.setattr("hieroglyph.detection.sahi_infer.AutoDetectionModel", _FakeAutoModel)
    monkeypatch.setattr("hieroglyph.detection.sahi_infer.get_sliced_prediction", _fake_get_sliced)

    _, meta = predict_sliced_coco(
        weights_path=weights, split="val", slice_size=128, overlap=0.2, slice_imgsz=512,
        conf=0.001, max_det=3000, per_call_max_det=2500,
        output_path=out_json, gt_path=gt_path, pages_root=pages_dir,
    )
    assert meta["per_call_max_det"] == 2500
    assert meta["max_det"] == 3000  # post-merge trim limit (b) is separate
    assert meta["pages_hit_max_det_limit"] == "b"
    assert "per_call_max_det_note" in meta
    assert "evaluator_maxdets" in meta and meta["evaluator_maxdets"][-1] == 3000
    assert "slices_hit_per_call_cap" in meta


def test_per_call_max_det_default_is_3000(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default per_call_max_det must be 3000, and the fake YOLO must receive it."""
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    Image.new("RGB", (200, 200)).save(pages_dir / "p1.jpg")
    coco = {
        "images": [{"id": 1, "file_name": "p1.jpg", "width": 200, "height": 200}],
        "annotations": [],
        "categories": [{"id": 1, "name": "sign"}],
    }
    gt_path = tmp_path / "pages_val.json"
    gt_path.write_text(json.dumps(coco), encoding="utf-8")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"w")
    out_json = tmp_path / "preds" / "out.json"

    received: list[dict] = []

    class _FakeYolo:
        def __call__(self, *a, **kw):
            received.append(dict(kw))
            # emulate a list of Results with boxes
            box = SimpleNamespace(shape=(1, 4))
            res = SimpleNamespace(boxes=SimpleNamespace(shape=(1, 4)))
            return [res]

    class _FakeSAHIModel:
        def __init__(self, **kw):
            self.model = _FakeYolo()

        def perform_batch_inference(self, images):
            # mimic SAHI: self.model(batch, **kwargs) without max_det (the bug)
            self.model(images)

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(**kwargs: object) -> object:
            return _FakeSAHIModel()

    def _fake_get_sliced(img_path, model, **kwargs):
        # run the (patched) per-call inference once so the wrapper is exercised
        model.perform_batch_inference([np.zeros((8, 8, 3), dtype=np.uint8)])
        pred = SimpleNamespace(
            bbox=SimpleNamespace(to_xywh=lambda: [1.0, 2.0, 3.0, 4.0]),
            score=SimpleNamespace(value=0.9),
        )
        return SimpleNamespace(object_prediction_list=[pred])

    import numpy as np

    monkeypatch.setattr("hieroglyph.detection.sahi_infer.AutoDetectionModel", _FakeAutoModel)
    monkeypatch.setattr("hieroglyph.detection.sahi_infer.get_sliced_prediction", _fake_get_sliced)

    _, meta = predict_sliced_coco(
        weights_path=weights, split="val", slice_size=128, overlap=0.2, slice_imgsz=512,
        conf=0.001, max_det=3000,  # per_call_max_det omitted -> default 3000
        output_path=out_json, gt_path=gt_path, pages_root=pages_dir,
    )
    assert meta["per_call_max_det"] == 3000
    # the fake YOLO must have received max_det=3000 through the patched __call__
    assert any(r.get("max_det") == 3000 for r in received)


def test_per_call_iou_default_is_0_7_and_reaches_yolo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 2f: SAHI previously omitted iou -> Ultralytics defaulted 0.5.

    The patched YOLO.__call__ must inject iou=per_call_iou (default 0.7).
    """
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    Image.new("RGB", (200, 200)).save(pages_dir / "p1.jpg")
    coco = {
        "images": [{"id": 1, "file_name": "p1.jpg", "width": 200, "height": 200}],
        "annotations": [],
        "categories": [{"id": 1, "name": "sign"}],
    }
    gt_path = tmp_path / "pages_val.json"
    gt_path.write_text(json.dumps(coco), encoding="utf-8")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"w")
    out_json = tmp_path / "preds" / "out.json"

    received: list[dict] = []

    class _FakeYolo:
        def __call__(self, *a, **kw):
            received.append(dict(kw))
            res = SimpleNamespace(boxes=SimpleNamespace(shape=(1, 4)))
            return [res]

    class _FakeSAHIModel:
        def __init__(self, **kw):
            self.model = _FakeYolo()

        def perform_batch_inference(self, images):
            self.model(images)  # mimics SAHI omitting max_det/iou (the bug)

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(**kwargs: object) -> object:
            return _FakeSAHIModel()

    def _fake_get_sliced(img_path, model, **kwargs):
        model.perform_batch_inference([np.zeros((8, 8, 3), dtype=np.uint8)])
        pred = SimpleNamespace(
            bbox=SimpleNamespace(to_xywh=lambda: [1.0, 2.0, 3.0, 4.0]),
            score=SimpleNamespace(value=0.9),
        )
        return SimpleNamespace(object_prediction_list=[pred])

    import numpy as np

    monkeypatch.setattr("hieroglyph.detection.sahi_infer.AutoDetectionModel", _FakeAutoModel)
    monkeypatch.setattr("hieroglyph.detection.sahi_infer.get_sliced_prediction", _fake_get_sliced)

    _, meta = predict_sliced_coco(
        weights_path=weights, split="val", slice_size=128, overlap=0.2, slice_imgsz=512,
        conf=0.001, max_det=3000,  # per_call_iou omitted -> default 0.7
        output_path=out_json, gt_path=gt_path, pages_root=pages_dir,
    )
    assert meta["per_call_iou"] == 0.7
    assert meta["iou"] == 0.7  # the per-slice NMS iou actually injected (limit a)
    # the fake YOLO must have received iou=0.7 through the patched __call__
    assert any(r.get("iou") == 0.7 for r in received)


def test_per_call_iou_custom_is_propagated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """per_call_iou=0.5 is honored end-to-end (reproduces the old silent default)."""
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    Image.new("RGB", (200, 200)).save(pages_dir / "p1.jpg")
    coco = {
        "images": [{"id": 1, "file_name": "p1.jpg", "width": 200, "height": 200}],
        "annotations": [],
        "categories": [{"id": 1, "name": "sign"}],
    }
    gt_path = tmp_path / "pages_val.json"
    gt_path.write_text(json.dumps(coco), encoding="utf-8")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"w")
    out_json = tmp_path / "preds" / "out.json"

    received: list[dict] = []

    class _FakeYolo:
        def __call__(self, *a, **kw):
            received.append(dict(kw))
            return [SimpleNamespace(boxes=SimpleNamespace(shape=(1, 4)))]

    class _FakeSAHIModel:
        def __init__(self, **kw):
            self.model = _FakeYolo()

        def perform_batch_inference(self, images):
            self.model(images)

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(**kwargs: object) -> object:
            return _FakeSAHIModel()

    def _fake_get_sliced(img_path, model, **kwargs):
        model.perform_batch_inference([np.zeros((8, 8, 3), dtype=np.uint8)])
        pred = SimpleNamespace(
            bbox=SimpleNamespace(to_xywh=lambda: [1.0, 2.0, 3.0, 4.0]),
            score=SimpleNamespace(value=0.9),
        )
        return SimpleNamespace(object_prediction_list=[pred])

    import numpy as np

    monkeypatch.setattr("hieroglyph.detection.sahi_infer.AutoDetectionModel", _FakeAutoModel)
    monkeypatch.setattr("hieroglyph.detection.sahi_infer.get_sliced_prediction", _fake_get_sliced)

    _, meta = predict_sliced_coco(
        weights_path=weights, split="val", slice_size=128, overlap=0.2, slice_imgsz=512,
        conf=0.001, max_det=3000, per_call_iou=0.5,
        output_path=out_json, gt_path=gt_path, pages_root=pages_dir,
    )
    assert meta["per_call_iou"] == 0.5
    assert any(r.get("iou") == 0.5 for r in received)
