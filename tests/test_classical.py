"""Unit and contract tests for Track A classical classifiers, HOG features, and CLI guards."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image, ImageDraw

import scripts.run_classical as classical_cli
from hieroglyph.classification.classical import (
    ClassicalClassifier,
    HogFeatureConfig,
    HogSvmClassifier,
    MostFrequentClassifier,
    RandomClassifier,
    build_predictions_dataframe,
    compute_ovr_sample_weights,
    extract_features_batch,
    extract_features_cached,
    extract_single_feature,
    feature_dimension,
    filter_split_rows,
    filter_training_rows,
    fit_temperature_on_val,
    load_classical_classifier,
    prepare_grayscale_pil,
    preprocess_crop_canvas,
    score_split_predictions,
    set_classical_seed,
    write_predictions_csv,
)
from hieroglyph.evaluation.predictions import check_predictions, read_predictions
from hieroglyph.evaluation.scoring import load_crops, load_labels, score_folder
from hieroglyph.utils import paths

SYNTH_LABELS = ["A1", "D21", "G17", "M17", "N35", "Q3", "Z1", "Aa1"]


def _make_synthetic_crops() -> pd.DataFrame:
    """Build a synthetic crops DataFrame testing train-only filtering, UNKNOWN, and P1/P3 splits."""
    rows: list[dict[str, str]] = []

    def add(
        crop_id: str,
        label: str,
        split: str,
        split_p3: str = "unused",
        source: str = "meh",
        style: str = "meh",
    ) -> None:
        rows.append(
            {
                "crop_id": crop_id,
                "path": f"{crop_id}.png",
                "label": label,
                "source": source,
                "style": style,
                "group": f"grp_{split}_{style}",
                "split": split,
                "split_p3": split_p3,
                "page_id": "",
                "raw_label": label,
                "note": "",
            }
        )

    # P1 train: UNKNOWN has 10 rows (must be ignored!), A1 has 4, N35 has 2, G17 has 1.
    for i in range(10):
        add(f"tr_unk_{i}", "UNKNOWN", "train", "train", "mmm", "ABD")
    for i in range(4):
        add(f"tr_a1_{i}", "A1", "train", "unused", "unas", "unas")
    for i in range(2):
        add(f"tr_n35_{i}", "N35", "train", "train", "mmm", "ABD")
    add("tr_g17_0", "G17", "train", "train", "mmm", "BIO")
    # P3 train majority should be M17 (3 rows in P3 train, even though P1 train majority is A1)
    for i in range(3):
        add(f"tr_m17_{i}", "M17", "train", "train", "mmm", "DEN")

    # Put 20 rows of G17 in val and test: a leaky classifier would pick G17 instead of A1!
    for i in range(10):
        add(f"va_g17_{i}", "G17", "val", "val", "mmm", "ABD")
    add("va_a1_0", "A1", "val", "unused", "meh", "meh")
    add("va_unk_0", "UNKNOWN", "val", "val", "mmm", "ABD")

    for i in range(10):
        add(f"te_g17_{i}", "G17", "test", "test", "mmm", "STN")
    add("te_a1_0", "A1", "test", "unused", "unas", "unas")
    add("te_z1_0", "Z1", "test", "test", "mmm", "BAH")  # train_0 unseen in train
    add("te_unk_0", "UNKNOWN", "test", "test", "mmm", "STN")

    return pd.DataFrame(rows)


def _make_glyph_pil(
    shape_idx: int,
    variant: int = 0,
    size: tuple[int, int] = (48, 48),
    mode: str = "L",
) -> Image.Image:
    """Render deterministic distinct geometric strokes so HOG+SVM separates synthetic classes."""
    w, h = size
    img = Image.new("RGBA", (w, h), (245, 245, 245, 255))
    draw = ImageDraw.Draw(img)
    dx = (variant % 3) - 1
    dy = ((variant // 3) % 3) - 1
    ink = (25, 25, 25, 255)
    lw = max(2, min(w, h) // 10)

    kind = shape_idx % 6
    px = max(2, w // 5)
    py = max(2, h // 5)
    if kind == 0:  # Horizontal bars
        draw.line([(px, h // 3 + dy), (w - px, h // 3 + dy)], fill=ink, width=lw)
        draw.line([(px, 2 * h // 3 + dy), (w - px, 2 * h // 3 + dy)], fill=ink, width=lw)
    elif kind == 1:  # Vertical bars
        draw.line([(w // 3 + dx, py), (w // 3 + dx, h - py)], fill=ink, width=lw)
        draw.line([(2 * w // 3 + dx, py), (2 * w // 3 + dx, h - py)], fill=ink, width=lw)
    elif kind == 2:  # Main diagonal
        draw.line([(px, py), (w - px, h - py)], fill=ink, width=lw + 1)
    elif kind == 3:  # Anti-diagonal
        draw.line([(w - px, py), (px, h - py)], fill=ink, width=lw + 1)
    elif kind == 4:  # Circle / ring
        x0, x1 = min(px, w - 2), max(px + 1, w - px)
        y0, y1 = min(py, h - 2), max(py + 1, h - py)
        draw.ellipse([(x0, y0), (x1, y1)], outline=ink, width=lw)
    else:  # Triangle
        pts = [(w // 2, py), (px, h - py), (w - px, h - py)]
        draw.polygon(pts, outline=ink, width=lw)

    if mode == "RGBA":
        # Make background transparent while keeping dark glyph strokes opaque
        arr = np.asarray(img).copy()
        bg_mask = arr[:, :, 0] > 200
        arr[bg_mask] = [0, 0, 0, 0]
        return Image.fromarray(arr, mode="RGBA")
    if mode == "P":
        rgb = img.convert("RGB")
        return rgb.convert("P", palette=Image.Palette.ADAPTIVE, colors=16)
    return img.convert(mode)


# ------------------------------------------------------------------ Baselines


def test_most_frequent_fits_strictly_on_train_and_ignores_unknown_val_test() -> None:
    crops = _make_synthetic_crops()

    mf_p1 = MostFrequentClassifier().fit_from_crops(crops, "p1", valid_labels=SYNTH_LABELS)
    # P1 train non-UNKNOWN counts: A1=4, M17=3, N35=2, G17=1 (total=10).
    assert mf_p1.top1_label_ == "A1"
    assert mf_p1.total_train_ == 10
    assert mf_p1.top1_score_ == pytest.approx(0.4)
    assert mf_p1.top5_labels_ == ["A1", "M17", "N35", "G17"]

    mf_p3 = MostFrequentClassifier().fit_from_crops(crops, "p3", valid_labels=SYNTH_LABELS)
    # P3 train non-UNKNOWN counts: M17=3, N35=2, G17=1 (total=6).
    assert mf_p3.top1_label_ == "M17"
    assert mf_p3.total_train_ == 6
    assert mf_p3.top1_score_ == pytest.approx(0.5)
    assert mf_p3.top5_labels_ == ["M17", "N35", "G17"]


def test_most_frequent_gardiner_tie_breaking_and_validation_errors() -> None:
    # Equal frequency of 2 each -> Gardiner catalogue order: A1 < G17 < Z1 < Aa1
    mf = MostFrequentClassifier().fit(
        ["Aa1", "Z1", "G17", "A1", "UNKNOWN", "Aa1", "Z1", "G17", "A1"],
        valid_labels=SYNTH_LABELS,
    )
    assert mf.classes_ == ["A1", "G17", "Z1", "Aa1"]
    assert mf.top1_label_ == "A1"
    assert mf.top5_labels_ == ["A1", "G17", "Z1", "Aa1"]

    with pytest.raises(ValueError, match="zero valid training labels"):
        MostFrequentClassifier().fit(["UNKNOWN", "UNKNOWN"])

    with pytest.raises(ValueError, match="not in labels.json"):
        MostFrequentClassifier().fit(["A1", "BAD99"], valid_labels=SYNTH_LABELS)

    unfitted = MostFrequentClassifier()
    with pytest.raises(RuntimeError, match="fitted or loaded"):
        unfitted.predict([_make_glyph_pil(0)])


def test_random_classifier_seed_reproducibility_and_candidate_pools() -> None:
    crops = _make_synthetic_crops()

    rc0_a = RandomClassifier(seed=0, candidate_pool="seen_train").fit_from_crops(
        crops, "p1", all_labels=SYNTH_LABELS
    )
    rc0_b = RandomClassifier(seed=0, candidate_pool="seen_train").fit_from_crops(
        crops, "p1", all_labels=SYNTH_LABELS
    )
    rc1 = RandomClassifier(seed=1, candidate_pool="seen_train").fit_from_crops(
        crops, "p1", all_labels=SYNTH_LABELS
    )

    # Only the 4 P1 training classes (A1, G17, M17, N35) are in seen_train pool
    assert rc0_a.classes_ == ["A1", "G17", "M17", "N35"]
    assert rc0_a.uniform_score_ == pytest.approx(0.25)

    preds_0a = rc0_a.predict_n(25)
    preds_0b = rc0_b.predict_n(25)
    preds_1 = rc1.predict_n(25)
    assert preds_0a == preds_0b
    assert preds_0a != preds_1

    for pred_label, score, top5 in preds_0a:
        assert score == pytest.approx(0.25)
        assert len(top5) == 4  # min(5, 4 seen classes)
        assert len(set(top5)) == 4
        assert top5[0] == pred_label
        assert set(top5) <= {"A1", "G17", "M17", "N35"}

    # candidate_pool="all_labels" draws across all SYNTH_LABELS (including unseen Z1, D21, Q3, Aa1)
    rc_all = RandomClassifier(seed=0, candidate_pool="all_labels").fit_from_crops(
        crops, "p1", all_labels=SYNTH_LABELS
    )
    assert len(rc_all.classes_) == len(SYNTH_LABELS)
    assert rc_all.uniform_score_ == pytest.approx(1.0 / len(SYNTH_LABELS))
    preds_all = rc_all.predict_n(60)
    drawn_labels = {lbl for lbl, _, _ in preds_all}
    assert drawn_labels - {"A1", "G17", "M17", "N35"}  # hits unseen classes too
    assert all(len(t5) == 5 and len(set(t5)) == 5 for _, _, t5 in preds_all)

    with pytest.raises(ValueError, match="candidate_pool"):
        RandomClassifier(candidate_pool="bad_pool")
    with pytest.raises(ValueError, match="all_labels must be provided"):
        RandomClassifier(candidate_pool="all_labels").fit(["A1"])
    with pytest.raises(RuntimeError, match="fitted or loaded"):
        RandomClassifier().predict([_make_glyph_pil(0)])


# --------------------------------------------------------- Feature extraction


def _expected_hog_dim(cfg: HogFeatureConfig) -> int:
    n_cells = cfg.img_size // cfg.pixels_per_cell
    n_blocks = n_cells - cfg.cells_per_block + 1
    hog_dim = (n_blocks * n_blocks) * (cfg.cells_per_block * cfg.cells_per_block) * cfg.orientations
    return hog_dim + (83 if cfg.use_projections else 0)


@pytest.mark.parametrize(
    ("img_size", "ppc", "cpb", "orientations", "use_proj", "expected_dim"),
    [
        (64, 16, 2, 9, False, 324),
        (64, 12, 2, 9, True, 659),
        (64, 8, 2, 9, False, 1764),
        (64, 8, 2, 12, False, 2352),
        (64, 8, 2, 12, True, 2435),
        (32, 8, 2, 9, True, 407),
    ],
)
def test_hog_feature_config_exact_dimensions(
    img_size: int,
    ppc: int,
    cpb: int,
    orientations: int,
    use_proj: bool,
    expected_dim: int,
) -> None:
    cfg = HogFeatureConfig(
        img_size=img_size,
        pixels_per_cell=ppc,
        cells_per_block=cpb,
        orientations=orientations,
        use_projections=use_proj,
    )
    assert _expected_hog_dim(cfg) == expected_dim
    assert feature_dimension(cfg) == expected_dim
    assert HogFeatureConfig.from_dict(cfg.to_dict()) == cfg


def test_hog_feature_config_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="img_size"):
        HogFeatureConfig(img_size=8)
    with pytest.raises(ValueError, match="resize_mode"):
        HogFeatureConfig(resize_mode="crop")
    with pytest.raises(ValueError, match="orientations"):
        HogFeatureConfig(orientations=0)
    with pytest.raises(ValueError, match="pixels_per_cell"):
        HogFeatureConfig(pixels_per_cell=1)
    with pytest.raises(ValueError, match="cells_per_block"):
        HogFeatureConfig(cells_per_block=0)
    with pytest.raises(ValueError, match="fewer cells"):
        HogFeatureConfig(img_size=16, pixels_per_cell=16, cells_per_block=2)


@pytest.mark.parametrize("resize_mode", ["letterbox", "stretch"])
@pytest.mark.parametrize("use_projections", [False, True])
def test_feature_extraction_across_pil_modes_and_extreme_aspect_ratios(
    resize_mode: str,
    use_projections: bool,
) -> None:
    cfg = HogFeatureConfig(
        img_size=32,
        resize_mode=resize_mode,
        orientations=9,
        pixels_per_cell=8,
        cells_per_block=2,
        use_projections=use_projections,
    )
    exp_dim = _expected_hog_dim(cfg)

    # Palette with transparency index
    pal_trans = _make_glyph_pil(1, size=(36, 36), mode="P")
    pal_trans.info["transparency"] = 0

    # 16-bit grayscale image
    arr16 = np.linspace(0, 65535, 24 * 24, dtype=np.uint16).reshape(24, 24)
    img_i16 = Image.fromarray(arr16)  # uint16 gives mode I;16; Pillow 13 rejects mode= here
    assert img_i16.mode == "I;16"

    fixtures = [
        _make_glyph_pil(0, size=(48, 48), mode="RGB"),
        _make_glyph_pil(1, size=(48, 48), mode="RGBA"),
        _make_glyph_pil(2, size=(40, 40), mode="P"),
        pal_trans,
        _make_glyph_pil(3, size=(32, 32), mode="L"),
        img_i16,
        _make_glyph_pil(4, size=(10, 80), mode="RGB"),  # extreme tall
        _make_glyph_pil(5, size=(80, 10), mode="RGB"),  # extreme wide
        _make_glyph_pil(0, size=(3, 5), mode="L"),  # tiny crop
    ]

    for img in fixtures:
        vec = extract_single_feature(img, cfg)
        assert vec.dtype == np.float32
        assert vec.shape == (exp_dim,)
        assert np.all(np.isfinite(vec))

    # Verify transparent RGBA background composites over white (255), not black (0)
    rgba_transparent = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    gray_from_rgba = prepare_grayscale_pil(rgba_transparent)
    assert gray_from_rgba.mode == "L"
    assert int(np.asarray(gray_from_rgba).min()) == 255

    # Verify intrinsic log aspect-ratio geometry feature distinguishes tall (10x80) vs wide (80x10)
    if use_projections:
        tall_vec = extract_single_feature(_make_glyph_pil(0, size=(10, 80), mode="L"), cfg)
        wide_vec = extract_single_feature(_make_glyph_pil(0, size=(80, 10), mode="L"), cfg)
        assert tall_vec[-3] < 0.0 < wide_vec[-3]
        assert tall_vec[-3] == pytest.approx(-wide_vec[-3], abs=1e-5)


def test_preprocess_crop_canvas_letterbox_vs_stretch_and_batch_caching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tall = Image.new("L", (10, 40), color=240)
    canvas_lb, pad_val, w, h = preprocess_crop_canvas(tall, img_size=32, resize_mode="letterbox")
    assert canvas_lb.shape == (32, 32)
    assert canvas_lb.dtype == np.float32
    assert pad_val == 240
    assert (w, h) == (10, 40)

    cfg = HogFeatureConfig(img_size=32, pixels_per_cell=8, orientations=6, use_projections=True)
    assert extract_features_batch([], cfg).shape == (0, feature_dimension(cfg))

    # Compare multi-thread (>32 items) against single-thread
    imgs = [_make_glyph_pil(i % 6, variant=i, size=(32, 32)) for i in range(40)]
    X_single = extract_features_batch(imgs, cfg, n_jobs=1)
    X_multi = extract_features_batch(imgs, cfg, n_jobs=2, chunk_size=12)
    np.testing.assert_allclose(X_single, X_multi, rtol=1e-6, atol=1e-6)

    # Verify HIEROGLYPH_DATA cache directory portability & order-verified cache hits
    monkeypatch.setenv("HIEROGLYPH_DATA", str(tmp_path / "portable_data"))
    img_paths: list[Path] = []
    crop_ids: list[str] = []
    crops_dir = tmp_path / "crops"
    crops_dir.mkdir()
    for i in range(5):
        cid = f"crop_{i}"
        p = crops_dir / f"{cid}.png"
        imgs[i].save(p)
        crop_ids.append(cid)
        img_paths.append(p)

    X_cached_1 = extract_features_cached(crop_ids, img_paths, cfg, use_cache=True, n_jobs=1)
    cache_files = list((tmp_path / "portable_data" / "interim" / "classical").glob("*.npz"))
    assert len(cache_files) == 1
    X_cached_2 = extract_features_cached(crop_ids, img_paths, cfg, use_cache=True, n_jobs=1)
    np.testing.assert_array_equal(X_cached_1, X_cached_2)

    # Reversed crop order must NOT return stale un-reordered rows
    X_rev = extract_features_cached(
        list(reversed(crop_ids)),
        list(reversed(img_paths)),
        cfg,
        use_cache=True,
        n_jobs=1,
    )
    np.testing.assert_allclose(X_rev[0], X_cached_1[-1], rtol=1e-6, atol=1e-6)


# ----------------------------------------------------------- HogSvmClassifier


def test_hog_svm_k1_and_k2_and_zero_variance_features() -> None:
    cfg = HogFeatureConfig(img_size=32, pixels_per_cell=8, orientations=6, use_projections=False)

    # K = 1 single-class edge case
    imgs_k1 = [_make_glyph_pil(0, variant=i, size=(32, 32)) for i in range(3)]
    clf_k1 = HogSvmClassifier(cfg, seed=0, n_jobs=1).fit(imgs_k1, ["A1", "A1", "A1"])
    assert clf_k1.classes_ == ["A1"]
    assert clf_k1.predict([imgs_k1[0]]) == [("A1", 1.0)]
    assert clf_k1.predict_top5([imgs_k1[0]]) == [("A1", 1.0, ["A1"])]

    # K = 2 binary OvR edge case + zero-variance blank image safety
    imgs_k2 = [_make_glyph_pil(0, variant=i, size=(32, 32)) for i in range(4)] + [
        _make_glyph_pil(1, variant=i, size=(32, 32)) for i in range(4)
    ]
    y_k2 = ["A1"] * 4 + ["G17"] * 4
    clf_k2 = HogSvmClassifier(cfg, C=1.0, seed=0, n_jobs=1).fit(
        imgs_k2,
        y_k2,
        val_images=[_make_glyph_pil(0, size=(32, 32)), _make_glyph_pil(1, size=(32, 32))],
        y_val=["A1", "G17"],
    )
    preds_k2 = clf_k2.predict_top5(
        [_make_glyph_pil(0, size=(32, 32)), _make_glyph_pil(1, size=(32, 32))]
    )
    assert [p[0] for p in preds_k2] == ["A1", "G17"]
    for lbl, score, top5 in preds_k2:
        assert 0.0 <= score <= 1.0
        assert len(top5) == 2
        assert top5[0] == lbl

    # Constant / zero-variance training matrix must not produce NaN or division by zero
    X_const = np.ones((4, 32), dtype=np.float32)
    clf_const = HogSvmClassifier(cfg, n_jobs=1).fit_features(X_const, ["A1", "A1", "G17", "G17"])
    assert isinstance(clf_const.n_unconverged_, int) and clf_const.n_unconverged_ >= 0
    out_const = clf_const.predict_top5_features(np.ones((2, 32), dtype=np.float32))
    assert all(math.isfinite(s) and 0.0 <= s <= 1.0 for _, s, _ in out_const)

    # Exact margin ties across >10 classes (both all-tied and boundary 4th/5th-place ties)
    # must break deterministically in Gardiner order.
    many_labels = [f"A{i}" for i in range(1, 13)] + ["Z1", "Aa1"]
    X_tie = np.ones((len(many_labels), 16), dtype=np.float32)
    clf_tie = HogSvmClassifier(cfg, n_jobs=1).fit_features(X_tie, many_labels)
    clf_tie.W_ = np.zeros((len(many_labels), 16), dtype=np.float32)
    clf_tie.b_ = np.zeros((len(many_labels),), dtype=np.float32)
    tie_preds = clf_tie.predict_top5_features(np.ones((2, 16), dtype=np.float32))
    assert tie_preds[0][2] == ["A1", "A2", "A3", "A4", "A5"]
    assert tie_preds[0][0] == "A1"

    # Partial boundary tie at k=5 across >10 classes: top-3 distinct, next 6 tied at 0.5
    clf_tie.b_ = np.array(
        [0.5, 3.0, 0.5, 0.5, 2.0, 0.5, 1.0, 0.5, 0.1, 0.5, 0.1, 0.1, 0.5, 0.5],
        dtype=np.float32,
    )
    b_tie_preds = clf_tie.predict_top5_features(np.ones((1, 16), dtype=np.float32))
    # Top-3: A2 (3.0), A5 (2.0), A7 (1.0); tied at 0.5 in Gardiner order: A1, A3, A4, ... -> A1, A3
    assert b_tie_preds[0][2] == ["A2", "A5", "A7", "A1", "A3"]


def test_hog_svm_n_unconverged_and_seed_row_permutation_invariance() -> None:
    cfg = HogFeatureConfig(img_size=32, pixels_per_cell=8, orientations=6, use_projections=False)
    rng = np.random.default_rng(123)
    X_noisy = rng.normal(size=(18, 24)).astype(np.float32)
    X_orig_copy = X_noisy.copy()
    y_noisy = ["A1"] * 6 + ["G17"] * 6 + ["N35"] * 6

    # Deliberately tiny max_iter=1 + tight tol forces non-convergence tracking
    clf_unc = HogSvmClassifier(cfg, C=5.0, tol=1e-12, max_iter=1, seed=0, n_jobs=1).fit_features(
        X_noisy, y_noisy
    )
    assert clf_unc.n_unconverged_ >= 1
    # Caller's X_train array must never be mutated in-place by seed row permutation
    np.testing.assert_array_equal(X_noisy, X_orig_copy)

    # Full max_iter converges cleanly (n_unconverged_ == 0) and is identical for same seed
    clf_s0_a = HogSvmClassifier(cfg, C=1.0, tol=1e-3, max_iter=2000, seed=0, n_jobs=1).fit_features(
        X_noisy, y_noisy
    )
    clf_s0_b = HogSvmClassifier(cfg, C=1.0, tol=1e-3, max_iter=2000, seed=0, n_jobs=1).fit_features(
        X_noisy, y_noisy
    )
    assert clf_s0_a.n_unconverged_ == 0
    assert clf_s0_a.W_ is not None and clf_s0_b.W_ is not None
    np.testing.assert_array_equal(clf_s0_a.W_, clf_s0_b.W_)
    np.testing.assert_array_equal(clf_s0_a.b_, clf_s0_b.b_)


@pytest.mark.parametrize("cw_mode", ["none", "balanced_sqrt", "balanced"])
def test_hog_svm_multiclass_with_oneshot_and_val_missing_classes(cw_mode: str) -> None:
    cfg = HogFeatureConfig(img_size=32, pixels_per_cell=8, orientations=9, use_projections=True)

    # K = 6 training classes:
    # A1 (5), G17 (4), M17 (3), Q3 (2, absent from val), N35 (1-shot!), D21 (1-shot & absent from val!)
    class_specs = [
        ("A1", 0, 5),
        ("G17", 1, 4),
        ("M17", 2, 3),
        ("Q3", 3, 2),
        ("N35", 4, 1),
        ("D21", 5, 1),
    ]
    train_imgs: list[Image.Image] = []
    y_train: list[str] = []
    for label, shape_idx, count in class_specs:
        for v in range(count):
            train_imgs.append(_make_glyph_pil(shape_idx, variant=v, size=(36, 36)))
            y_train.append(label)

    # Sample weight helper check
    y_idx = np.array([0] * 5 + [1] * 4 + [2] * 3 + [3] * 2 + [4] * 1 + [5] * 1, dtype=np.int32)
    sw = compute_ovr_sample_weights(y_idx, n_classes=6, mode=cw_mode)
    if cw_mode == "none":
        assert sw is None
    else:
        assert sw is not None
        assert float(sw.mean()) == pytest.approx(1.0)
        assert sw[-1] > sw[0]  # 1-shot class receives larger weight than 5-shot class

    # Val set omits Q3 and D21, and includes unseen class Z1 + UNKNOWN
    val_imgs = [
        _make_glyph_pil(0, variant=2, size=(36, 36)),
        _make_glyph_pil(1, variant=2, size=(36, 36)),
        _make_glyph_pil(2, variant=1, size=(36, 36)),
        _make_glyph_pil(4, variant=0, size=(36, 36)),
        _make_glyph_pil(3, variant=0, size=(36, 36)),  # labelled Z1 (unseen)
        _make_glyph_pil(5, variant=0, size=(36, 36)),  # labelled UNKNOWN
    ]
    y_val = ["A1", "G17", "M17", "N35", "Z1", "UNKNOWN"]

    clf = HogSvmClassifier(
        cfg,
        C=2.0,
        class_weight=cw_mode,
        calibrate_temperature=True,
        seed=0,
        n_jobs=2,
    ).fit(train_imgs, y_train, val_images=val_imgs, y_val=y_val, valid_labels=SYNTH_LABELS)

    assert 0.02 <= clf.temperature_ <= 20.0
    assert clf.W_ is not None and clf.W_.shape == (6, feature_dimension(cfg))

    # Fallback T == 1.0 when val is not provided or has zero seen classes
    clf_noval = HogSvmClassifier(cfg, C=2.0, class_weight=cw_mode, seed=0, n_jobs=1).fit(
        train_imgs, y_train
    )
    assert clf_noval.temperature_ == 1.0

    clf_unseen_val = HogSvmClassifier(cfg, C=2.0, class_weight=cw_mode, seed=0, n_jobs=1).fit(
        train_imgs,
        y_train,
        val_images=[val_imgs[0]],
        y_val=["UNKNOWN"],
    )
    assert clf_unseen_val.temperature_ == 1.0
    assert fit_temperature_on_val(np.empty((0, 6)), np.empty((0,), dtype=np.int32)) == 1.0

    # Reject UNKNOWN in y_train
    with pytest.raises(ValueError, match="UNKNOWN"):
        HogSvmClassifier(cfg, n_jobs=1).fit([train_imgs[0]], ["UNKNOWN"])


# ------------------------------------ Dual-dispatch load() & predict() contract


def _build_fitted_classifiers() -> list[tuple[type[ClassicalClassifier], ClassicalClassifier]]:
    crops = _make_synthetic_crops()
    mf = MostFrequentClassifier().fit_from_crops(crops, "p1", valid_labels=SYNTH_LABELS)
    rc = RandomClassifier(seed=2, candidate_pool="seen_train").fit_from_crops(
        crops, "p1", all_labels=SYNTH_LABELS
    )
    cfg = HogFeatureConfig(img_size=32, pixels_per_cell=8, orientations=9, use_projections=True)
    imgs = [_make_glyph_pil(i % 5, variant=i, size=(32, 32)) for i in range(15)]
    labels = [["A1", "G17", "M17", "N35", "Q3"][i % 5] for i in range(15)]
    svm = HogSvmClassifier(cfg, C=1.5, seed=0, n_jobs=1).fit(
        imgs, labels, val_images=imgs[:5], y_val=labels[:5], valid_labels=SYNTH_LABELS
    )
    return [
        (MostFrequentClassifier, mf),
        (RandomClassifier, rc),
        (HogSvmClassifier, svm),
    ]


@pytest.mark.parametrize("cls_idx", [0, 1, 2])
def test_dual_dispatch_load_and_predict_interface(tmp_path: Path, cls_idx: int) -> None:
    cls_type, fitted = _build_fitted_classifiers()[cls_idx]
    ckpt_path = tmp_path / f"ckpt_{cls_idx}.joblib"
    fitted.save(ckpt_path)
    assert ckpt_path.is_file()

    # Diverse PIL inputs: RGB, L, RGBA transparent, P palette, tall rectangular, wide rectangular
    query_images = [
        _make_glyph_pil(0, size=(40, 40), mode="RGB"),
        _make_glyph_pil(1, size=(32, 32), mode="L"),
        _make_glyph_pil(2, size=(44, 44), mode="RGBA"),
        _make_glyph_pil(3, size=(36, 36), mode="P"),
        _make_glyph_pil(4, size=(12, 72), mode="RGB"),
        _make_glyph_pil(0, size=(72, 12), mode="L"),
    ]

    expected_preds = fitted.predict(query_images)
    assert fitted.predict([]) == []
    assert len(expected_preds) == len(query_images)
    for label, score in expected_preds:
        assert isinstance(label, str) and label in SYNTH_LABELS
        assert isinstance(score, float) and math.isfinite(score)
        assert 0.0 <= score <= 1.0

    # 1. Classmethod style: loaded = Cls.load(ckpt)
    via_cls = cls_type.load(ckpt_path)
    assert isinstance(via_cls, cls_type)
    assert via_cls.predict([]) == []
    assert via_cls.predict(query_images) == expected_preds

    # 2. Instance style: inst = Cls(); inst.load(ckpt)
    inst = cls_type()
    ret = inst.load(ckpt_path)
    assert ret is inst
    assert inst.predict([]) == []
    assert inst.predict(query_images) == expected_preds

    # 3. Module helper: load_classical_classifier(ckpt)
    via_helper = load_classical_classifier(ckpt_path)
    assert isinstance(via_helper, cls_type)
    assert via_helper.predict(query_images) == expected_preds

    # 4. Base class polymorphic load: ClassicalClassifier.load(ckpt)
    via_base = ClassicalClassifier.load(ckpt_path)
    assert isinstance(via_base, cls_type)
    assert via_base.predict(query_images) == expected_preds


def test_load_rejects_wrong_subclass_and_missing_checkpoint(tmp_path: Path) -> None:
    mf = MostFrequentClassifier().fit(["A1", "G17"], valid_labels=SYNTH_LABELS)
    ckpt = mf.save(tmp_path / "mf.joblib")

    with pytest.raises(TypeError, match="HogSvmClassifier"):
        HogSvmClassifier.load(ckpt)
    with pytest.raises(TypeError, match="HogSvmClassifier"):
        HogSvmClassifier().load(ckpt)
    with pytest.raises(FileNotFoundError):
        load_classical_classifier(tmp_path / "does_not_exist.joblib")


# ----------------------------- CSV Contract, Leakage Isolation & CLI Guards


def test_write_predictions_csv_and_val_scoring_zero_test_leakage(tmp_path: Path) -> None:
    crops = _make_synthetic_crops()
    set_classical_seed(0)
    mf = MostFrequentClassifier().fit_from_crops(crops, "p1", valid_labels=SYNTH_LABELS)

    test_df = filter_split_rows(crops, "p1", "test")
    assert "UNKNOWN" in set(test_df["label"])
    train_df = filter_training_rows(crops, "p1")
    assert "UNKNOWN" not in set(train_df["label"])

    pred_df = build_predictions_dataframe(
        list(test_df["crop_id"]),
        mf.predict_n(len(test_df)),
    )

    out_csv = tmp_path / "a_most-frequent_p1_seed0.csv"

    # Must refuse writing test split without allow_test=True
    with pytest.raises(ValueError, match="allow_test=True"):
        write_predictions_csv(
            pred_df, out_csv, set(test_df["crop_id"]), SYNTH_LABELS, split="test", allow_test=False
        )

    # Succeeds with allow_test=True and passes Track D's read_predictions + check_predictions + score_folder
    written = write_predictions_csv(
        pred_df, out_csv, set(test_df["crop_id"]), SYNTH_LABELS, split="test", allow_test=True
    )
    assert written.is_file()
    reloaded = read_predictions(written)
    check_predictions(reloaded, set(test_df["crop_id"]), SYNTH_LABELS)
    scored_runs = score_folder(tmp_path, crops, SYNTH_LABELS)
    assert set(scored_runs["run"]) == {"a_most-frequent_p1_seed0"}

    # Must refuse overwriting existing test prediction file
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_predictions_csv(
            pred_df, out_csv, set(test_df["crop_id"]), SYNTH_LABELS, split="test", allow_test=True
        )

    # Must refuse writing non-test ('val') CSV into shared results/predictions/
    val_df = filter_split_rows(crops, "p1", "val")
    val_pred_df = build_predictions_dataframe(list(val_df["crop_id"]), mf.predict_n(len(val_df)))
    shared_val_csv = paths.results_dir() / "predictions" / "a_most-frequent_p1_seed99.csv"
    with pytest.raises(ValueError, match="non-test split"):
        write_predictions_csv(
            val_pred_df,
            shared_val_csv,
            set(val_df["crop_id"]),
            SYNTH_LABELS,
            split="val",
        )
    assert not shared_val_csv.exists()

    # Prove score_split_predictions(..., split='val') completely masks out 'test' rows
    val_scores_clean = score_split_predictions(
        crops, val_pred_df, "p1", split="val", labels=SYNTH_LABELS
    )
    crops_corrupted_test = crops.copy()
    crops_corrupted_test.loc[crops_corrupted_test["split"] == "test", "label"] = "CORRUPTED_LABEL"
    val_scores_corrupted = score_split_predictions(
        crops_corrupted_test, val_pred_df, "p1", split="val", labels=SYNTH_LABELS
    )
    pd.testing.assert_frame_equal(val_scores_clean, val_scores_corrupted)


def test_run_classical_cli_test_split_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "mf_p1.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "data_tag": "data-v1",
                "track": "a",
                "model": "most-frequent",
                "protocol": "p1",
                "seeds": [0],
            }
        ),
        encoding="utf-8",
    )

    # 1. --split test without --allow-test is rejected by argparse
    with pytest.raises(SystemExit) as exc1:
        classical_cli.main([str(cfg_path), "--split", "test"])
    assert exc1.value.code != 0

    # 2. --sweep with --split test is rejected
    with pytest.raises(SystemExit) as exc2:
        classical_cli.main(["--sweep", str(cfg_path), "--split", "test"])
    assert exc2.value.code != 0

    # 3. Existing test output CSV is never overwritten even with --allow-test
    fake_results = tmp_path / "results"
    preds_dir = fake_results / "predictions"
    preds_dir.mkdir(parents=True)
    existing_csv = preds_dir / "a_most-frequent_p1_seed0.csv"
    existing_csv.write_text("crop_id,pred_label,score,top5\n", encoding="utf-8")

    crops = _make_synthetic_crops()
    fake_processed = tmp_path / "processed"
    (fake_processed / "crops").mkdir(parents=True)
    for rel in crops["path"]:
        _make_glyph_pil(0, size=(20, 20)).save(fake_processed / "crops" / rel)

    monkeypatch.setattr("scripts.run_classical.load_crops", lambda: crops)
    monkeypatch.setattr("scripts.run_classical.load_labels", lambda: SYNTH_LABELS)
    monkeypatch.setattr("hieroglyph.utils.paths.results_dir", lambda: fake_results)
    monkeypatch.setattr("hieroglyph.utils.paths.processed_dir", lambda: fake_processed)

    with pytest.raises(SystemExit) as exc3:
        classical_cli.main(
            [str(cfg_path), "--split", "test", "--allow-test", "--no-save-checkpoint"]
        )
    assert exc3.value.code == 1


def test_real_classical_configs_and_val_ablation_table_contract() -> None:
    cfg_dir = paths.REPO_ROOT / "configs" / "classical"
    yaml_files = sorted(cfg_dir.glob("*.yaml"))
    assert len(yaml_files) >= 7

    for yp in yaml_files:
        raw = yaml.safe_load(yp.read_text(encoding="utf-8"))
        assert raw.get("data_tag") == "data-v1", f"{yp.name} missing data_tag: data-v1"
        assert raw.get("track") == "a", f"{yp.name} missing track: a"
        if "features" in raw:
            fcfg = HogFeatureConfig.from_dict(raw["features"])
            assert feature_dimension(fcfg) > 0

    ablation_path = paths.results_dir() / "metrics" / "a_hog_svm_val_ablation.csv"
    assert ablation_path.is_file()
    ab = pd.read_csv(ablation_path)
    assert set(ab["protocol"]) == {"p1", "p3"}
    assert ((ab["top1"] >= 0.0) & (ab["top1"] <= 1.0)).all()
    assert ((ab["macro_f1"] >= 0.0) & (ab["macro_f1"] <= 1.0)).all()
    assert ((ab["balanced_accuracy"] >= 0.0) & (ab["balanced_accuracy"] <= 1.0)).all()

    # Verify locked hog_svm_p1.yaml and hog_svm_p3.yaml match global val Macro-F1 peaks
    p1_cfg = yaml.safe_load((cfg_dir / "hog_svm_p1.yaml").read_text(encoding="utf-8"))
    p3_cfg = yaml.safe_load((cfg_dir / "hog_svm_p3.yaml").read_text(encoding="utf-8"))
    best_p1_val = ab[ab["protocol"] == "p1"].sort_values("macro_f1", ascending=False).iloc[0]
    best_p3_val = ab[ab["protocol"] == "p3"].sort_values("macro_f1", ascending=False).iloc[0]
    assert float(p1_cfg["svm"]["C"]) == pytest.approx(float(best_p1_val["C"]))
    assert str(p1_cfg["svm"]["class_weight"]) == str(best_p1_val["class_weight"])
    assert float(p3_cfg["svm"]["C"]) == pytest.approx(float(best_p3_val["C"]))
    assert str(p3_cfg["svm"]["class_weight"]) == str(best_p3_val["class_weight"])

    # Verify floor baseline rows reproduce exactly against data/splits/crops.csv
    crops = load_crops()
    labels = load_labels()
    val_p1 = filter_split_rows(crops, "p1", "val")
    mf_p1 = MostFrequentClassifier().fit_from_crops(crops, "p1", valid_labels=labels)
    mf_df = build_predictions_dataframe(list(val_p1["crop_id"]), mf_p1.predict_n(len(val_p1)))
    mf_sc = score_split_predictions(crops, mf_df, "p1", split="val", labels=labels)
    mf_main = mf_sc[mf_sc["subset"] == "main"].iloc[0]
    ab_mf = ab[(ab["protocol"] == "p1") & (ab["name"] == "most_frequent_seed0")].iloc[0]
    assert mf_main["top1"] == pytest.approx(ab_mf["top1"], abs=1e-6)
    assert mf_main["macro_f1"] == pytest.approx(ab_mf["macro_f1"], abs=1e-6)


def test_official_track_a_test_predictions_and_scored_metrics_contract() -> None:
    preds_dir = paths.results_dir() / "predictions"
    expected_files = {
        "a_most-frequent_p1_seed0.csv": 7346,
        "a_most-frequent_p3_seed0.csv": 1214,
        "a_random_p1_seed0.csv": 7346,
        "a_random_p1_seed1.csv": 7346,
        "a_random_p1_seed2.csv": 7346,
        "a_random_p3_seed0.csv": 1214,
        "a_random_p3_seed1.csv": 1214,
        "a_random_p3_seed2.csv": 1214,
        "a_hog-svm_p1_seed0.csv": 7346,
        "a_hog-svm_p1_seed1.csv": 7346,
        "a_hog-svm_p1_seed2.csv": 7346,
        "a_hog-svm_p3_seed0.csv": 1214,
        "a_hog-svm_p3_seed1.csv": 1214,
        "a_hog-svm_p3_seed2.csv": 1214,
    }
    actual_a_csvs = {p.name for p in preds_dir.glob("a_*.csv")}
    assert actual_a_csvs == set(expected_files.keys())

    for fname, exp_rows in expected_files.items():
        tbl = read_predictions(preds_dir / fname)
        assert len(tbl) == exp_rows

    # Verify Track D's score_folder succeeds across results/predictions/ and matches committed CSVs
    crops = load_crops()
    labels = load_labels()
    runs_live = score_folder(preds_dir, crops, labels)
    runs_disk = pd.read_csv(paths.results_dir() / "metrics" / "classification_runs.csv")
    assert len(runs_live) == len(runs_disk)
    np.testing.assert_allclose(
        runs_live["macro_f1"].dropna().to_numpy(),
        runs_disk["macro_f1"].dropna().to_numpy(),
        atol=1e-6,
    )

    # Verify every table number in Track A README.md matches results/metrics/*.csv to the exact digit
    readme_path = (
        paths.REPO_ROOT / "src" / "hieroglyph" / "classification" / "classical" / "README.md"
    )
    readme_txt = readme_path.read_text(encoding="utf-8")
    cls_sum = pd.read_csv(paths.results_dir() / "metrics" / "classification_summary.csv")
    cls_sum = cls_sum[cls_sum["track"] == "a"]
    for _, r in cls_sum.iterrows():
        if int(r["n_seeds"]) == 1:
            tokens = (
                f"{r['top1_mean']:.6f}",
                f"{r['macro_f1_mean']:.6f}",
                f"{r['balanced_accuracy_mean']:.6f}",
            )
        else:
            tokens = (
                f"{r['top1_mean']:.6f} ± {r['top1_std']:.6f}",
                f"{r['macro_f1_mean']:.6f} ± {r['macro_f1_std']:.6f}",
                f"{r['balanced_accuracy_mean']:.6f} ± {r['balanced_accuracy_std']:.6f}",
            )
        for token in tokens:
            assert token in readme_txt, f"README missing exact summary cell: {token}"

    ab_cls = pd.read_csv(paths.results_dir() / "metrics" / "a_hog_svm_val_ablation.csv")
    in_sec3 = readme_txt.split("## 3. Validation Ablation Summary")[1].split(
        "## 4. Official Final Test Split Results"
    )[0]
    for ln in in_sec3.splitlines():
        if not ln.startswith("|") or ln.startswith("|---") or "Dim" in ln or "Decision" in ln:
            continue
        cells = [c.strip() for c in ln.replace("**", "").replace("`", "").strip("|").split("|")]
        if len(cells) == 8 and cells[0] in ("P1", "P3"):
            proto = cells[0].lower()
            c_val = float(cells[1])
            cw = cells[2]
            m = ab_cls[
                (ab_cls["feature_dim"] == 2435)
                & (ab_cls["protocol"] == proto)
                & (ab_cls["stage"] != "stage1_repr")
                & (np.isclose(ab_cls["C"], c_val))
                & (ab_cls["class_weight"] == cw)
            ].iloc[0]
            assert cells[3] == f"{float(m['temperature']):.4f}"
            assert cells[4] == f"{float(m['top1']):.6f}"
            assert cells[5] == f"{float(m['macro_f1']):.6f}"
            assert cells[6] == f"{float(m['balanced_accuracy']):.6f}"
