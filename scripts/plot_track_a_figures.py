"""Generate publication-ready (300 DPI) Track A figures and qualitative overlays.

Reads strictly from existing metric CSVs in ``results/metrics/`` and COCO JSONs in
``results/predictions/`` and ``data/splits/`` without retraining or re-scoring.

Usage:
    python scripts/plot_track_a_figures.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from hieroglyph.utils.paths import processed_dir, results_dir, splits_dir

DPI = 300

# Publication color palette (colorblind-safe Okabe-Ito inspired)
COLOR_HOG = "#1f5aa6"
COLOR_MF = "#e68a00"
COLOR_RAND = "#7f8c8d"
COLOR_TOP1 = "#1f5aa6"
COLOR_F1 = "#d95f02"
COLOR_GT = "#12a454"
COLOR_PRED = "#e02b35"


def _apply_pub_style() -> None:
    """Configure clean matplotlib defaults suitable for a two-column research paper."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.axisbelow": True,
        }
    )


def plot_classification_p1_p3(summary_csv: Path, out_path: Path) -> Path:
    """Plot grouped bar charts of Top-1 and Macro-F1 across P1 and P3 test subsets."""
    df = pd.read_csv(summary_csv)

    subsets = [
        ("p1", "main", "P1 Overall\n(main)"),
        ("p1", "source_unas", "P1 Unas\n(plates)"),
        ("p1", "source_mmm", "P1 MMM\n(mixed)"),
        ("p1", "source_meh", "P1 MEH\n(pages)"),
        ("p3", "main", "P3 Overall\n(stone)"),
        ("p3", "style_BAH", "P3 BAH\n(stone)"),
        ("p3", "style_STN", "P3 STN\n(stone)"),
    ]
    models = [
        ("hog-svm", "HOG + Linear SVM", COLOR_HOG),
        ("most-frequent", "Most-Frequent", COLOR_MF),
        ("random", "Random", COLOR_RAND),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1), constrained_layout=True)
    x = np.arange(len(subsets))
    width = 0.26

    for ax, (metric_col, std_col, title) in zip(
        axes,
        [
            ("top1_mean", "top1_std", "(a) Test Top-1 Accuracy Across P1 & P3"),
            ("macro_f1_mean", "macro_f1_std", "(b) Test Macro-F1 Across P3 & P1"),
        ],
    ):
        if "Macro-F1" in title:
            title = "(b) Test Macro-F1 Across P1 & P3"
        for idx, (m_key, m_label, color) in enumerate(models):
            vals: list[float] = []
            errs: list[float] = []
            for proto, sub, _ in subsets:
                row = df[
                    (df["track"] == "a")
                    & (df["model"] == m_key)
                    & (df["protocol"] == proto)
                    & (df["subset"] == sub)
                ]
                if row.empty:
                    raise ValueError(f"Missing row in {summary_csv}: {m_key} {proto} {sub}")
                v = float(row.iloc[0][metric_col])
                s = row.iloc[0][std_col]
                vals.append(v)
                errs.append(float(s) if pd.notna(s) else 0.0)

            offset = (idx - 1) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                yerr=errs,
                capsize=2.5,
                label=m_label,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
            )
            for b, v in zip(bars, vals):
                if m_key == "hog-svm" or v >= 0.05:
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + 0.014,
                        f"{v:.2f}" if v >= 0.01 else f"{v:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.4,
                        fontweight="bold" if m_key == "hog-svm" else "normal",
                        color="#1a1a1a",
                    )

        ax.axvline(3.5, color="#555555", linestyle=":", linewidth=1.1)
        ax.text(
            1.5,
            0.97,
            "Protocol P1 (Standard)",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#333333",
        )
        ax.text(
            5.0,
            0.97,
            "Protocol P3 (Style Shift)",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#333333",
        )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, _, lbl in subsets])
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Score")

    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.91),
        frameon=True,
        framealpha=0.94,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return out_path


def plot_fewshot_p2_curve(summary_csv: Path, out_path: Path) -> Path:
    """Plot bar + line trend of HOG + SVM Top-1 and Macro-F1 across P2 frequency bins."""
    df = pd.read_csv(summary_csv)
    bins = [
        ("train_>20", "> 20\nexamples"),
        ("train_6-20", "6 – 20\nexamples"),
        ("train_2-5", "2 – 5\nexamples"),
        ("train_1", "1 example\n(1-shot)"),
        ("train_0", "0 examples\n(0-shot)"),
    ]

    hog_rows = df[(df["track"] == "a") & (df["model"] == "hog-svm") & (df["protocol"] == "p1")]

    top1_vals: list[float] = []
    f1_vals: list[float] = []
    x_labels: list[str] = []

    for sub_key, short_lbl in bins:
        row = hog_rows[hog_rows["subset"] == sub_key]
        if row.empty:
            raise ValueError(f"Missing P2 subset '{sub_key}' in {summary_csv}")
        r = row.iloc[0]
        top1_vals.append(float(r["top1_mean"]))
        f1_vals.append(float(r["macro_f1_mean"]))
        x_labels.append(f"{short_lbl}\n(n={int(r['n_signs'])}, c={int(r['n_classes'])})")

    fig, ax = plt.subplots(figsize=(8.6, 4.8), constrained_layout=True)
    x = np.arange(len(bins))
    width = 0.34

    bars_top1 = ax.bar(
        x - width / 2,
        top1_vals,
        width=width,
        color=COLOR_TOP1,
        alpha=0.82,
        edgecolor="white",
        label="Top-1 Accuracy (bar)",
    )
    bars_f1 = ax.bar(
        x + width / 2,
        f1_vals,
        width=width,
        color=COLOR_F1,
        alpha=0.82,
        edgecolor="white",
        label="Macro-F1 (bar)",
    )

    ax.plot(
        x - width / 2,
        top1_vals,
        color="#0e3566",
        marker="o",
        linewidth=1.8,
        markersize=5.5,
        label="Top-1 Trend",
    )
    ax.plot(
        x + width / 2,
        f1_vals,
        color="#8f3b00",
        marker="s",
        linewidth=1.8,
        markersize=5.5,
        label="Macro-F1 Trend",
    )

    for b_list in (bars_top1, bars_f1):
        for b in b_list:
            v = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.015,
                f"{v:.3f}" if v < 0.1 else f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    ax.set_title("Protocol P2 — HOG + Linear SVM Performance Across Training Frequency Bins")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Test Score")
    ax.set_ylim(0.0, 0.90)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return out_path


def plot_hog_svm_ablation(ablation_csv: Path, out_path: Path) -> Path:
    """Plot two-panel validation ablation: (a) Stage-1 features, (b) Stage-2 C x weighting."""
    df = pd.read_csv(ablation_csv)

    s1_order = [
        ("stretch_o9_ppc16_noproj", "Stretch\no9 ppc16 (324D)"),
        ("letterbox_o9_ppc16_noproj", "Letterbox\no9 ppc16 (324D)"),
        ("letterbox_o9_ppc12_noproj", "Letterbox\no9 ppc12 (576D)"),
        ("stretch_o9_ppc8_noproj", "Stretch\no9 ppc8 (1764D)"),
        ("letterbox_o9_ppc12_proj", "Letterbox+Proj\no9 ppc12 (659D)"),
        ("letterbox_o9_ppc8_noproj", "Letterbox\no9 ppc8 (1764D)"),
        ("letterbox_o9_ppc8_proj", "Letterbox+Proj\no9 ppc8 (1847D)"),
        ("letterbox_o12_ppc8_noproj", "Letterbox\no12 ppc8 (2352D)"),
        ("letterbox_o12_ppc8_proj", "Letterbox+Proj\no12 ppc8 (2435D)"),
    ]

    s1_p1 = df[(df["stage"] == "stage1_repr") & (df["protocol"] == "p1")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.1), constrained_layout=True)

    # Panel (a): Horizontal progression bars for readability of 9 descriptor variants
    y = np.arange(len(s1_order))
    f1_s1: list[float] = []
    top1_s1: list[float] = []
    y_labels: list[str] = []
    bar_colors: list[str] = []

    for name, label in s1_order:
        row = s1_p1[s1_p1["name"] == name]
        if row.empty:
            raise ValueError(f"Missing Stage-1 representation '{name}' in {ablation_csv}")
        r = row.iloc[0]
        f1_s1.append(float(r["macro_f1"]))
        top1_s1.append(float(r["top1"]))
        y_labels.append(label.replace("\n", " — "))
        if "stretch" in name:
            bar_colors.append("#95a5a6")
        elif name.endswith("_proj"):
            bar_colors.append("#1f5aa6")
        else:
            bar_colors.append("#5dade2")

    bars = ax1.barh(y, f1_s1, height=0.64, color=bar_colors, edgecolor="white")
    ax1.scatter(top1_s1, y, color="#d95f02", zorder=4, s=34, label="Val Top-1 Accuracy")
    for b, f1_v in zip(bars, f1_s1):
        ax1.text(
            f1_v + 0.003,
            b.get_y() + b.get_height() / 2.0,
            f"{f1_v:.4f}",
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold" if f1_v == max(f1_s1) else "normal",
        )

    # Custom legend entries explaining bar colors
    legend_handles = [
        patches.Patch(color="#95a5a6", label="Stretch HOG (Macro-F1)"),
        patches.Patch(color="#5dade2", label="Letterbox HOG (Macro-F1)"),
        patches.Patch(color="#1f5aa6", label="Letterbox HOG + Projections (Macro-F1)"),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#d95f02",
            markersize=6,
            label="Val Top-1",
        ),
    ]
    ax1.set_yticks(y)
    ax1.set_yticklabels(y_labels, fontsize=8.0)
    ax1.set_xlim(0.55, 0.83)
    ax1.set_xlabel("P1 Validation Score")
    ax1.set_title("(a) Stage-1 Descriptor Progression (P1 Val, C=3.0)")
    ax1.legend(handles=legend_handles, loc="lower right", fontsize=7.8, frameon=True)

    # Panel (b): Stage-2 & Stage-2b Regularization C curve on P1 Val Macro-F1
    s2_p1 = df[
        (df["stage"].isin(["stage2_svm_grid", "stage2b_c_refinement"])) & (df["protocol"] == "p1")
    ].copy()

    cw_styles = [
        ("balanced_sqrt", "balanced_sqrt (α = 0.5)", "#1f5aa6", "o", "-"),
        ("none", "none (α = 0.0)", "#e68a00", "s", "--"),
        ("balanced", "balanced (α = 1.0)", "#c0392b", "^", "-."),
    ]

    for cw_key, cw_label, color, marker, ls in cw_styles:
        sub = s2_p1[s2_p1["class_weight"] == cw_key].sort_values("C")
        if sub.empty:
            continue
        c_arr = sub["C"].to_numpy(dtype=float)
        f1_arr = sub["macro_f1"].to_numpy(dtype=float)
        ax2.plot(
            c_arr,
            f1_arr,
            label=cw_label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=6.0,
        )
        for cx, fy in zip(c_arr, f1_arr):
            if cw_key == "balanced_sqrt":
                y_off = 7
            elif cw_key == "none":
                y_off = 7 if cx >= 7.0 else -13
            else:
                y_off = -13 if cx <= 1.1 else 7
            if cw_key == "balanced_sqrt" and cx >= 7.0:
                y_off = -13
            ax2.annotate(
                f"{fy:.4f}",
                (cx, fy),
                textcoords="offset points",
                xytext=(0, y_off),
                ha="center",
                fontsize=7.5,
                color=color,
            )

    best_row = s2_p1.loc[s2_p1["macro_f1"].idxmax()]
    ax2.scatter(
        [float(best_row["C"])],
        [float(best_row["macro_f1"])],
        s=150,
        facecolors="none",
        edgecolors="#111111",
        linewidths=1.8,
        zorder=6,
        label=f"Locked Peak (C={best_row['C']:g}, F1={best_row['macro_f1']:.4f})",
    )

    ax2.set_xscale("log")
    ax2.set_xticks([0.1, 0.25, 0.5, 1.0, 3.0, 8.0])
    ax2.set_xticklabels(["0.1", "0.25", "0.5", "1.0", "3.0", "8.0"])
    ax2.set_ylim(0.642, 0.710)
    ax2.set_xlabel("SVM Regularization Parameter C (log scale)")
    ax2.set_ylabel("P1 Validation Macro-F1")
    ax2.set_title("(b) Stage-2 Regularization C × Class Weighting (2,435-D)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return out_path


def plot_contour_ablation(contour_csv: Path, out_path: Path) -> Path:
    """Plot bar chart comparing the 5 key classical contour pipelines on pages_val.json."""
    df = pd.read_csv(contour_csv)
    selected = [
        ("otsu_naive_floor", "Naive Otsu\n(no line/frame strip)"),
        ("canny_auto_d3_c5", "Auto-Canny + Close\n(canny_auto_d3_c5)"),
        ("morph_grad_g3_c3", "Morph Gradient\n(morph_grad_g3_c3)"),
        ("otsu_cleaned_c3", "Cleaned Otsu\n(+CLAHE, +line/frame)"),
        ("adaptive_bf020_c8_k3", "Adaptive Gaussian\n(Locked Baseline)"),
    ]

    map50_vals: list[float] = []
    map95_vals: list[float] = []
    labels: list[str] = []

    for key, label in selected:
        row = df[df["name"] == key]
        if row.empty:
            raise ValueError(f"Missing contour ablation candidate '{key}' in {contour_csv}")
        r = row.iloc[0]
        map50_vals.append(float(r["map50_d1000"]))
        map95_vals.append(float(r["map50_95_d1000"]))
        labels.append(label)

    fig, ax = plt.subplots(figsize=(9.4, 4.8), constrained_layout=True)
    x = np.arange(len(selected))
    width = 0.35

    b1 = ax.bar(
        x - width / 2,
        map50_vals,
        width=width,
        color="#1f5aa6",
        edgecolor="white",
        label="mAP@0.5 (maxDets=1000)",
    )
    b2 = ax.bar(
        x + width / 2,
        map95_vals,
        width=width,
        color="#2ca25f",
        edgecolor="white",
        label="mAP@0.5:0.95 (maxDets=1000)",
    )

    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.005,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    ax.set_title(
        "Classical Contour Sign Detector Ablation on pages_val.json (10 Pages, 2,457 Signs)"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Validation COCO mAP")
    ax.set_ylim(0.0, 0.365)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return out_path


def _match_greedy_iou50(
    gt_boxes: list[list[float]],
    pred_boxes: list[list[float]],
) -> tuple[int, float, float]:
    """Compute greedy 1-to-1 TP count, precision, and recall at IoU >= 0.50."""
    matched: set[int] = set()
    tp = 0
    for px, py, pw, ph in pred_boxes:
        best_iou = 0.0
        best_j = -1
        for j, (gx, gy, gw, gh) in enumerate(gt_boxes):
            if j in matched:
                continue
            ix1, iy1 = max(px, gx), max(py, gy)
            ix2, iy2 = min(px + pw, gx + gw), min(py + ph, gy + gh)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0.0:
                continue
            iou = inter / max(pw * ph + gw * gh - inter, 1e-6)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= 0.5 and best_j >= 0:
            tp += 1
            matched.add(best_j)
    prec = tp / max(len(pred_boxes), 1)
    rec = tp / max(len(gt_boxes), 1)
    return tp, prec, rec


def plot_contour_qualitative_pages(
    coco_test_path: Path,
    pred_test_path: Path,
    pages_root: Path,
    qual_dir: Path,
) -> list[Path]:
    """Render 3 diverse test pages comparing Ground Truth (green) vs Top-K Contours (red)."""
    coco = json.loads(coco_test_path.read_text(encoding="utf-8"))
    preds = json.loads(pred_test_path.read_text(encoding="utf-8"))

    images_by_file: dict[str, dict[str, Any]] = {im["file_name"]: im for im in coco["images"]}
    gt_by_id: dict[int, list[list[float]]] = {}
    for ann in coco["annotations"]:
        gt_by_id.setdefault(int(ann["image_id"]), []).append([float(v) for v in ann["bbox"]])

    preds_by_id: dict[int, list[tuple[float, list[float]]]] = {}
    for pr in preds:
        preds_by_id.setdefault(int(pr["image_id"]), []).append(
            (float(pr["score"]), [float(v) for v in pr["bbox"]])
        )

    selections = [
        (
            "meh/meh_15.png",
            "a_contour_qualitative_1.png",
            "Qualitative 1 (High-Precision Ink Edition) — MEH meh_15.png (Golyadkin et al., 2025, CC BY-SA 4.0)",
        ),
        (
            "unas/unas_05.jpg",
            "a_contour_qualitative_2.png",
            "Qualitative 2 (Carved Tomb Plate) — Pyramid of Unas unas_05.jpg (Franken & van Gemert, 2013)",
        ),
        (
            "meh/meh_338.png",
            "a_contour_qualitative_3.png",
            "Qualitative 3 (3D Statue Photo Failure Mode) — MEH meh_338.png (Golyadkin et al., 2025, CC BY-SA 4.0)",
        ),
    ]

    qual_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for rel_file, out_name, suptitle in selections:
        if rel_file not in images_by_file:
            raise ValueError(f"Test page '{rel_file}' not found in {coco_test_path}")
        im_info = images_by_file[rel_file]
        image_id = int(im_info["id"])
        img_path = pages_root / rel_file
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing processed test page image: {img_path}")

        with Image.open(img_path) as raw_im:
            transposed = ImageOps.exif_transpose(raw_im)
            pil_rgb = (transposed if transposed is not None else raw_im).convert("RGB")
            img_arr = np.asarray(pil_rgb)

        gt_boxes = gt_by_id.get(image_id, [])
        ranked_preds = sorted(preds_by_id.get(image_id, []), key=lambda t: -t[0])

        # Select top-scoring predictions (top K = max(N_gt, min(150, len(ranked_preds))) so failure
        # modes on sparse 3D photos remain clearly visible alongside dense plate predictions)
        k_vis = min(len(ranked_preds), max(len(gt_boxes), 120))
        top_preds = [b for _, b in ranked_preds[:k_vis]]
        min_shown_score = ranked_preds[k_vis - 1][0] if k_vis > 0 else 0.0
        tp, prec, rec = _match_greedy_iou50(gt_boxes, top_preds)

        h_px, w_px = img_arr.shape[:2]
        aspect = w_px / max(h_px, 1)
        fig_w = 10.0 if aspect >= 0.9 else 8.6
        fig_h = max(4.8, min(6.6, (fig_w / 2.0) / max(aspect, 0.45) + 0.85))

        fig, (ax_gt, ax_ov) = plt.subplots(1, 2, figsize=(fig_w, fig_h), constrained_layout=True)

        # Left panel: Ground Truth only (Green)
        ax_gt.imshow(img_arr)
        for gx, gy, gw, gh in gt_boxes:
            ax_gt.add_patch(
                patches.Rectangle(
                    (gx, gy),
                    gw,
                    gh,
                    linewidth=0.85,
                    edgecolor=COLOR_GT,
                    facecolor="none",
                )
            )
        ax_gt.set_title(f"(a) Ground Truth ({len(gt_boxes)} signs, green)", fontsize=9.5)
        ax_gt.axis("off")

        # Right panel: Ground Truth (Green) + Top-K Contour Predictions (Red)
        ax_ov.imshow(img_arr)
        for gx, gy, gw, gh in gt_boxes:
            ax_ov.add_patch(
                patches.Rectangle(
                    (gx, gy),
                    gw,
                    gh,
                    linewidth=0.8,
                    edgecolor=COLOR_GT,
                    facecolor="none",
                    alpha=0.85,
                )
            )
        for px, py, pw, ph in top_preds:
            ax_ov.add_patch(
                patches.Rectangle(
                    (px, py),
                    pw,
                    ph,
                    linewidth=0.8,
                    edgecolor=COLOR_PRED,
                    facecolor="none",
                    alpha=0.88,
                )
            )
        ax_ov.set_title(
            f"(b) GT (green) vs. Top-{k_vis} Contours (red, score≥{min_shown_score:.2f})\n"
            f"IoU≥0.50: TP={tp} | Recall={rec:.1%} | Precision={prec:.1%}",
            fontsize=9.0,
        )
        ax_ov.axis("off")

        fig.suptitle(suptitle, fontsize=9.8, fontweight="bold")
        out_file = qual_dir / out_name
        fig.savefig(out_file, dpi=DPI)
        plt.close(fig)

        # Lossless/palette PNG size optimization preserving exact 300-DPI pixel dimensions
        with Image.open(out_file) as saved_png:
            quantized = saved_png.convert("RGB").quantize(
                colors=256, method=Image.Quantize.MEDIANCUT
            )
            quantized.save(out_file, format="PNG", optimize=True, dpi=(DPI, DPI))
        written.append(out_file)

    return written


def generate_all_track_a_figures(
    *,
    metrics_dir: Path | None = None,
    predictions_dir: Path | None = None,
    figures_dir: Path | None = None,
    qualitative_dir: Path | None = None,
    splits_root: Path | None = None,
    pages_root: Path | None = None,
) -> list[Path]:
    """Generate all 4 quantitative Track A figures and 3 qualitative test overlays."""
    _apply_pub_style()
    m_dir = metrics_dir or (results_dir() / "metrics")
    p_dir = predictions_dir or (results_dir() / "predictions")
    f_dir = figures_dir or (results_dir() / "figures")
    q_dir = qualitative_dir or (results_dir() / "qualitative")
    s_dir = splits_root or splits_dir()
    pg_dir = pages_root or (processed_dir() / "pages")

    created: list[Path] = []
    created.append(
        plot_classification_p1_p3(
            m_dir / "classification_summary.csv",
            f_dir / "a_classification_p1_p3.png",
        )
    )
    created.append(
        plot_fewshot_p2_curve(
            m_dir / "classification_summary.csv",
            f_dir / "a_fewshot_p2_curve.png",
        )
    )
    created.append(
        plot_hog_svm_ablation(
            m_dir / "a_hog_svm_val_ablation.csv",
            f_dir / "a_hog_svm_ablation.png",
        )
    )
    created.append(
        plot_contour_ablation(
            m_dir / "a_contour_val_ablation.csv",
            f_dir / "a_contour_ablation.png",
        )
    )
    created.extend(
        plot_contour_qualitative_pages(
            s_dir / "pages_test.json",
            p_dir / "det_contour_baseline-test.json",
            pg_dir,
            q_dir,
        )
    )
    return created


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for generating Track A publication plots."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)

    written = generate_all_track_a_figures()
    print(f"Generated {len(written)} Track A PNG figure(s) at {DPI} DPI:")
    for path in written:
        size_kb = path.stat().st_size / 1024.0
        print(f"  - {path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
