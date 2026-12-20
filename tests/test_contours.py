"""Unit and contract tests for Track A classical contour sign detector and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

import scripts.predict_contours as contour_cli
from hieroglyph.detection.contours import (
    ContourDetectorConfig,
    _nms_and_containment,
    _remove_ruled_lines,
    _strip_oversized_components,
    default_contour_output_path,
    detect_signs_on_image,
    evaluate_coco_predictions,
    load_contour_config,
    load_page_grayscale,
    predict_contours_coco,
)
from hieroglyph.utils.paths import REPO_ROOT, results_dir, splits_dir


def _make_synthetic_inscription_page(
    *,
    with_frame_and_divider: bool = True,
    invert_polarity: bool = False,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Create a 480x360 grayscale plate with optional outer frame, column divider, and 6 glyphs.

    Returns ``(gray_page, gt_boxes_xywh)``.
    """
    h, w = 480, 360
    bg_val = 28 if invert_polarity else 238
    ink_val = 232 if invert_polarity else 24
    page = np.full((h, w), bg_val, dtype=np.uint8)

    if with_frame_and_divider:
        # Outer border frame spanning ~96% of page width and height
        cv2.rectangle(page, (8, 8), (w - 9, h - 9), ink_val, thickness=4)
        # Full-height vertical column divider down x = w // 2
        cv2.line(page, (w // 2, 8), (w // 2, h - 9), ink_val, thickness=3)

    # Six well-separated interior glyphs (3 in left column, 3 in right column)
    gt_specs = [
        (52, 60, 28, 34),
        (60, 195, 32, 28),
        (50, 330, 30, 36),
        (242, 68, 30, 32),
        (238, 205, 34, 30),
        (246, 340, 28, 34),
    ]

    for idx, (gx, gy, gw, gh) in enumerate(gt_specs):
        # Draw multi-stroke glyph shapes with realistic ~0.35-0.60 stroke fill
        cv2.rectangle(page, (gx, gy), (gx + gw - 1, gy + gh - 1), ink_val, thickness=3)
        if idx % 2 == 0:
            cv2.line(
                page,
                (gx + 3, gy + gh // 2),
                (gx + gw - 4, gy + gh // 2),
                ink_val,
                thickness=3,
            )
            cv2.line(
                page,
                (gx + gw // 2, gy + 3),
                (gx + gw // 2, gy + gh - 4),
                ink_val,
                thickness=2,
            )
        else:
            cv2.line(page, (gx + 3, gy + 3), (gx + gw - 4, gy + gh - 4), ink_val, thickness=3)
            cv2.circle(page, (gx + gw // 2, gy + gh // 2), min(gw, gh) // 4, ink_val, thickness=2)

    return page, gt_specs


def _box_iou_xywh(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / max(union, 1e-6)


# ----------------------------------------- Config & Structural Line/Frame Tests


def test_contour_config_parsing_and_validation() -> None:
    nested = {
        "run_name": "r1",
        "detector": {"fg_mode": "morph_gradient", "close_ksize": 3, "remove_lines": False},
    }
    cfg = ContourDetectorConfig.from_dict(nested)
    assert cfg.fg_mode == "morph_gradient"
    assert cfg.close_ksize == 3
    assert cfg.remove_lines is False
    assert ContourDetectorConfig.from_dict(cfg.to_dict()) == cfg

    with pytest.raises(ValueError, match="fg_mode"):
        ContourDetectorConfig(fg_mode="watershed")
    with pytest.raises(ValueError, match="max_det"):
        ContourDetectorConfig(max_det=0)

    assert default_contour_output_path("baseline", "val").name == "det_contour_baseline-val.json"
    assert (
        default_contour_output_path("contour_baseline", "test").name
        == "det_contour_baseline-test.json"
    )


def test_synthetic_page_removes_outer_frame_and_column_divider_and_detects_glyphs() -> None:
    page, gt_boxes = _make_synthetic_inscription_page(with_frame_and_divider=True)
    h, w = page.shape

    # Direct unit verification of _remove_ruled_lines and _strip_oversized_components
    raw_bin = (page < 128).astype(np.uint8) * 255
    no_lines = _remove_ruled_lines(raw_bin, line_len_frac=0.12)
    # Column divider midpoint (x=180, y=140) is cleared, while glyph strokes remain
    assert int(no_lines[140, w // 2]) == 0

    # Oversized connected component filter removes an unbroken outer border frame
    frame_only = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(frame_only, (5, 5), (194, 194), 255, thickness=4)
    cv2.rectangle(frame_only, (60, 60), (84, 88), 255, thickness=-1)
    stripped = _strip_oversized_components(frame_only, max_side_frac=0.22)
    assert int(stripped[5, 100]) == 0
    assert int(stripped[70, 70]) == 255

    # Full detector on framed + divided inscription plate
    cfg = ContourDetectorConfig(
        fg_mode="adaptive_inv",
        remove_lines=True,
        strip_oversized_cc=True,
        close_ksize=3,
    )
    boxes, scores = detect_signs_on_image(page, cfg)
    assert boxes.shape[0] >= len(gt_boxes)
    assert boxes.shape[0] == scores.shape[0]

    # Zero detections may span the outer frame or full-height divider
    for bx, by, bw, bh in boxes.tolist():
        assert bw < 0.4 * w
        assert bh < 0.4 * h

    # Every ground-truth interior glyph must be detected at IoU >= 0.5
    for gt in gt_boxes:
        best_iou = max(_box_iou_xywh(gt, tuple(pred)) for pred in boxes.tolist())
        assert best_iou >= 0.65, f"Missed synthetic interior glyph {gt} (best IoU={best_iou:.3f})"


# ------------------------------------------------ All 4 Foreground Modes & BGR


@pytest.mark.parametrize(
    ("fg_mode", "canny_low"),
    [
        ("adaptive_inv", 0.0),
        ("otsu_inv", 0.0),
        ("morph_gradient", 0.0),
        ("canny_dilate", 0.0),
        ("canny_dilate", 50.0),
    ],
)
def test_all_four_foreground_modes_detect_synthetic_glyphs(
    fg_mode: str,
    canny_low: float,
) -> None:
    page, gt_boxes = _make_synthetic_inscription_page(with_frame_and_divider=True)
    cfg = ContourDetectorConfig(
        fg_mode=fg_mode,
        canny_low=canny_low,
        canny_high=150.0,
        close_ksize=5,
        remove_lines=True,
        strip_oversized_cc=True,
    )
    boxes, scores = detect_signs_on_image(page, cfg)
    assert boxes.shape[0] >= len(gt_boxes)

    matched = 0
    for gt in gt_boxes:
        if max(_box_iou_xywh(gt, tuple(pred)) for pred in boxes.tolist()) >= 0.5:
            matched += 1
    assert matched == len(gt_boxes), f"Mode {fg_mode} matched only {matched}/{len(gt_boxes)} glyphs"
    assert np.all((scores > 0.0) & (scores <= 1.0) & np.isfinite(scores))


def test_otsu_dark_stone_polarity_fallback_and_bgr_and_blank_inputs() -> None:
    # Bright carved glyphs on dark background are detected via Otsu polarity inversion & gradient modes
    dark_page, gt_boxes = _make_synthetic_inscription_page(
        with_frame_and_divider=False,
        invert_polarity=True,
    )
    for dark_mode in ("otsu_inv", "morph_gradient"):
        cfg_dark = ContourDetectorConfig(fg_mode=dark_mode, close_ksize=3)
        boxes_dark, _ = detect_signs_on_image(dark_page, cfg_dark)
        assert boxes_dark.shape[0] >= len(gt_boxes)
        for gt in gt_boxes:
            assert max(_box_iou_xywh(gt, tuple(pred)) for pred in boxes_dark.tolist()) >= 0.5

    # 3-channel BGR input works identically across foreground modes
    light_page, _ = _make_synthetic_inscription_page(with_frame_and_divider=True)
    bgr_page = cv2.cvtColor(light_page, cv2.COLOR_GRAY2BGR)
    cfg_adapt = ContourDetectorConfig(fg_mode="adaptive_inv", close_ksize=3)
    b_gray, s_gray = detect_signs_on_image(light_page, cfg_adapt)
    b_bgr, s_bgr = detect_signs_on_image(bgr_page, cfg_adapt)
    np.testing.assert_allclose(b_gray, b_bgr)
    np.testing.assert_allclose(s_gray, s_bgr)

    # Uniform blank page yields 0 detections cleanly
    blank = np.full((240, 240), 240, dtype=np.uint8)
    empty_boxes, empty_scores = detect_signs_on_image(blank, cfg_adapt)
    assert empty_boxes.shape == (0, 4)
    assert empty_scores.shape == (0,)


# ------------------------------------------- NMS, Containment & Box Bounds


def test_nms_and_containment_suppression_and_max_det() -> None:
    boxes = np.array(
        [
            [50.0, 50.0, 40.0, 40.0],  # Primary sign box (score 0.90)
            [52.0, 51.0, 39.0, 40.0],  # High-IoU duplicate (score 0.80) -> suppressed by IoU NMS
            [
                60.0,
                60.0,
                12.0,
                12.0,
            ],  # Small inner stroke fragment (IoU=0.09 < 0.35, contain=1.0 > 0.85)
            [150.0, 150.0, 30.0, 35.0],  # Distinct second sign (score 0.70)
            [240.0, 80.0, 28.0, 28.0],  # Distinct third sign (score 0.60)
        ],
        dtype=np.float32,
    )
    scores = np.array([0.90, 0.80, 0.50, 0.70, 0.60], dtype=np.float32)

    kept_boxes, kept_scores = _nms_and_containment(
        boxes,
        scores,
        nms_iou=0.35,
        contain_thresh=0.85,
        max_det=100,
    )
    assert kept_boxes.shape == (3, 4)
    np.testing.assert_allclose(kept_scores, [0.90, 0.70, 0.60])

    # Disabling containment (contain_thresh=1.0) preserves the small inner fragment
    kept_no_contain, _ = _nms_and_containment(
        boxes,
        scores,
        nms_iou=0.35,
        contain_thresh=1.0,
        max_det=100,
    )
    assert kept_no_contain.shape == (4, 4)

    # max_det strictly caps output count in descending score order
    kept_cap, scores_cap = _nms_and_containment(
        boxes,
        scores,
        nms_iou=0.35,
        contain_thresh=0.85,
        max_det=2,
    )
    assert kept_cap.shape == (2, 4)
    np.testing.assert_allclose(scores_cap, [0.90, 0.70])


def test_coco_box_bounds_and_score_invariants_on_noisy_edge_page() -> None:
    rng = np.random.default_rng(42)
    h, w = 420, 360
    # Smooth paper background shading + glyphs touching exact image borders (x=0, y=0 and w-1, h-1)
    textured = cv2.GaussianBlur(
        rng.integers(228, 245, size=(h, w), dtype=np.uint8),
        (9, 9),
        2.0,
    )
    edge_glyphs = [(0, 0, 28, 34), (w - 30, h - 34, 30, 34), (150, 180, 32, 36)]
    for gx, gy, gw, gh in edge_glyphs:
        cv2.rectangle(textured, (gx, gy), (gx + gw - 1, gy + gh - 1), 22, thickness=2)
        cv2.line(
            textured,
            (gx + 4, gy + gh // 2),
            (gx + gw - 5, gy + gh // 2),
            22,
            thickness=2,
        )

    saw_top_left_edge = False
    saw_bottom_right_edge = False
    for mode in ("adaptive_inv", "otsu_inv", "morph_gradient", "canny_dilate"):
        cfg = ContourDetectorConfig(fg_mode=mode, close_ksize=3)
        boxes, scores = detect_signs_on_image(textured, cfg)
        assert boxes.shape[0] >= 1
        for (x, y, bw, bh), sc in zip(boxes.tolist(), scores.tolist()):
            assert x >= 0.0 and y >= 0.0
            assert bw > 0.0 and bh > 0.0
            assert x + bw <= float(w)
            assert y + bh <= float(h)
            assert math.isfinite(sc) and 0.0 < sc <= 1.0
            if x == 0.0 and y == 0.0:
                saw_top_left_edge = True
            if x + bw == float(w) and y + bh == float(h):
                saw_bottom_right_edge = True
    assert saw_top_left_edge and saw_bottom_right_edge


# ------------------------- COCO Export, .meta.json, COCOeval & CLI Guards


def test_predict_contours_coco_meta_sidecar_and_evaluate_coco(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    splits_path = tmp_path / "splits"
    pages_path = tmp_path / "processed" / "pages"
    splits_path.mkdir(parents=True)
    pages_path.mkdir(parents=True)

    page, gt_boxes = _make_synthetic_inscription_page(with_frame_and_divider=True)
    h, w = page.shape
    cv2.imwrite(str(pages_path / "synth_val.png"), page)

    annotations = []
    for ann_id, (gx, gy, gw, gh) in enumerate(gt_boxes, start=1):
        annotations.append(
            {
                "id": ann_id,
                "image_id": 42,
                "category_id": 1,
                "bbox": [float(gx), float(gy), float(gw), float(gh)],
                "area": float(gw * gh),
                "iscrowd": 0,
            }
        )

    coco_gt = {
        "images": [{"id": 42, "file_name": "synth_val.png", "width": w, "height": h}],
        "annotations": annotations,
        "categories": [{"id": 1, "name": "sign"}],
    }
    gt_json_path = splits_path / "pages_val.json"
    gt_json_path.write_text(json.dumps(coco_gt), encoding="utf-8")
    (splits_path / "summary.json").write_text(json.dumps({"data_tag": "data-v1"}), encoding="utf-8")

    monkeypatch.setattr("hieroglyph.detection.contours.splits_dir", lambda: splits_path)
    monkeypatch.setattr(
        "hieroglyph.detection.contours.processed_dir", lambda: tmp_path / "processed"
    )

    out_json = tmp_path / "preds" / "det_contour_baseline-val.json"
    cfg = ContourDetectorConfig(fg_mode="adaptive_inv", close_ksize=3)
    preds = predict_contours_coco(
        cfg,
        split="val",
        output_path=out_json,
        config_name="contour_baseline",
    )

    assert out_json.is_file()
    assert len(preds) >= len(gt_boxes)
    for rec in preds:
        assert rec["image_id"] == 42
        assert rec["category_id"] == 1
        bx, by, bw, bh = rec["bbox"]
        assert bx >= 0 and by >= 0 and bw > 0 and bh > 0
        assert bx + bw <= w and by + bh <= h
        assert 0.0 < rec["score"] <= 1.0

    # Check .meta.json sidecar contract
    meta_path = out_json.with_suffix(".meta.json")
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in (
        "model",
        "method",
        "split",
        "detector",
        "num_predictions",
        "num_pages",
        "avg_predictions_per_page",
        "num_pages_hit_max_det",
        "data_version",
    ):
        assert key in meta
    assert meta["method"] == "classical_contours"
    assert meta["split"] == "val"
    assert meta["num_predictions"] == len(preds)
    assert meta["num_pages"] == 1
    assert meta["data_version"] == "data-v1"

    # Evaluate via pycocotools COCO + COCOeval
    metrics = evaluate_coco_predictions(gt_json_path, out_json)
    assert metrics["num_preds"] == float(len(preds))
    assert metrics["map50_d100"] >= 0.85
    assert metrics["map50_95_d100"] >= 0.50
    assert metrics["map50_d1000"] == pytest.approx(metrics["map50_d100"])

    # Empty predictions return zeros without crashing pycocotools
    zero_metrics = evaluate_coco_predictions(gt_json_path, [])
    assert zero_metrics["num_preds"] == 0.0
    assert zero_metrics["map50_d1000"] == 0.0


def test_predict_contours_cli_and_api_test_split_protection(tmp_path: Path) -> None:
    cfg_path = tmp_path / "contour_cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "run_name": "contour_baseline",
                "variant": "baseline",
                "data_tag": "data-v1",
                "track": "a",
                "detector": {"fg_mode": "adaptive_inv", "close_ksize": 3},
            }
        ),
        encoding="utf-8",
    )
    loaded_raw = load_contour_config(cfg_path)
    assert loaded_raw["data_tag"] == "data-v1"

    # Direct API guard: split="test" without allow_test=True raises ValueError
    with pytest.raises(ValueError, match="allow_test=True"):
        predict_contours_coco(ContourDetectorConfig(), split="test", allow_test=False)

    # Direct API guard: existing test output raises FileExistsError
    existing = tmp_path / "det_contour_baseline-test.json"
    existing.write_text("[]", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        predict_contours_coco(
            ContourDetectorConfig(),
            split="test",
            output_path=existing,
            allow_test=True,
        )

    # CLI guard 1: --split test without --allow-test is rejected
    with pytest.raises(SystemExit) as exc1:
        contour_cli.main([str(cfg_path), "--split", "test"])
    assert exc1.value.code != 0

    # CLI guard 2: --sweep with --split test is rejected
    with pytest.raises(SystemExit) as exc2:
        contour_cli.main(["--sweep", str(cfg_path), "--split", "test"])
    assert exc2.value.code != 0

    # CLI guard 3: existing test file is never overwritten even with --allow-test
    with pytest.raises(SystemExit) as exc3:
        contour_cli.main(
            [str(cfg_path), "--split", "test", "--allow-test", "--output", str(existing)]
        )
    assert exc3.value.code != 0


def test_load_page_grayscale_exif_orientation_alpha_and_dimension_assertion(
    tmp_path: Path,
) -> None:
    # Create an un-rotated 60x100 (W=60, H=100) image with EXIF Orientation=6 (rotate 90 CW -> W=100, H=60)
    raw_im = Image.new("RGB", (60, 100), color=(240, 240, 240))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation = 6 (90 CW)
    exif_path = tmp_path / "exif_rot.jpg"
    raw_im.save(exif_path, exif=exif.tobytes())

    gray = load_page_grayscale(exif_path, expected_width=100, expected_height=60)
    assert gray.shape == (60, 100)
    assert gray.dtype == np.uint8

    # Swapped (un-transposed) expected dimensions must trigger AssertionError
    with pytest.raises(AssertionError, match="Page dimension mismatch"):
        load_page_grayscale(exif_path, expected_width=60, expected_height=100)

    # Transparent RGBA page composites over white (255), not black (0)
    rgba_path = tmp_path / "alpha_page.png"
    Image.new("RGBA", (50, 40), (0, 0, 0, 0)).save(rgba_path)
    gray_alpha = load_page_grayscale(rgba_path, expected_width=50, expected_height=40)
    assert gray_alpha.shape == (40, 50)
    assert int(gray_alpha.min()) == 255

    with pytest.raises(FileNotFoundError):
        load_page_grayscale(tmp_path / "missing_page.png")


def test_real_contour_configs_and_generated_val_and_test_coco_contract() -> None:
    for cfg_name in ("contour_baseline.yaml", "contour_sweep.yaml"):
        cfg_file = REPO_ROOT / "configs" / "detection" / cfg_name
        assert cfg_file.is_file()
        raw = load_contour_config(cfg_file)
        assert raw.get("data_tag") == "data-v1"
        assert raw.get("track") == "a"

    summary_df = pd.read_csv(results_dir() / "metrics" / "a_contour_detection_summary.csv")
    assert set(summary_df["split"]) == {"val", "test"}

    eval_by_split: dict[str, dict[str, float]] = {}
    for split_name, expected_pages in (("val", 10), ("test", 15)):
        gt_path = splits_dir() / f"pages_{split_name}.json"
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        valid_img_dims = {
            int(im["id"]): (int(im["width"]), int(im["height"])) for im in gt["images"]
        }
        assert len(valid_img_dims) == expected_pages

        pred_path = results_dir() / "predictions" / f"det_contour_baseline-{split_name}.json"
        meta_path = pred_path.with_suffix(".meta.json")
        assert pred_path.is_file()
        assert meta_path.is_file()

        preds = json.loads(pred_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert len(preds) == meta["num_predictions"] > 0
        assert meta["split"] == split_name
        assert meta["data_version"] == "data-v1"
        assert meta["num_pages"] == expected_pages

        for rec in preds:
            iid = rec["image_id"]
            assert iid in valid_img_dims
            assert rec["category_id"] == 1
            x, y, bw, bh = rec["bbox"]
            W, H = valid_img_dims[iid]
            assert x >= 0.0 and y >= 0.0 and bw > 0.0 and bh > 0.0
            assert x + bw <= W + 1e-3 and y + bh <= H + 1e-3
            s = rec["score"]
            assert isinstance(s, (int, float)) and math.isfinite(s) and 0.0 < s <= 1.0

        eval_scores = evaluate_coco_predictions(gt_path, preds)
        eval_by_split[split_name] = eval_scores
        sum_row = summary_df[summary_df["split"] == split_name].iloc[0]
        assert int(eval_scores["num_preds"]) == int(sum_row["num_preds"])
        assert eval_scores["map50_d1000"] == pytest.approx(sum_row["map50_d1000"], abs=1e-6)
        assert eval_scores["map50_95_d1000"] == pytest.approx(sum_row["map50_95_d1000"], abs=1e-6)
        assert eval_scores["map50_d100"] == pytest.approx(sum_row["map50_d100"], abs=1e-6)
        assert eval_scores["map50_95_d100"] == pytest.approx(sum_row["map50_95_d100"], abs=1e-6)

    # Also verify val COCOeval matches locked row in a_contour_val_ablation.csv
    val_eval = eval_by_split["val"]
    ablation = pd.read_csv(results_dir() / "metrics" / "a_contour_val_ablation.csv")
    winner = ablation[ablation["name"] == "adaptive_bf020_c8_k3"].iloc[0]
    assert val_eval["map50_d1000"] == pytest.approx(winner["map50_d1000"], abs=1e-6)
    assert val_eval["map50_95_d1000"] == pytest.approx(winner["map50_95_d1000"], abs=1e-6)
    assert val_eval["map50_d100"] == pytest.approx(winner["map50_d100"], abs=1e-6)
    assert val_eval["map50_95_d100"] == pytest.approx(winner["map50_95_d100"], abs=1e-6)
