"""Figures of the team report. Run from the repository root:

    python docs/report/make_figures.py docs/report/figures

It needs the built dataset (data/processed/) and the training histories of the ResNet-50
trials (models/cnn/, not in Git). It writes every figure as PDF and PNG, in a wide and a
column-width version; report.tex uses the files named in docs/report/README.md.

Every value drawn is read from results/metrics/ or results/predictions/. Nothing is typed in.
"""

import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

from hieroglyph.evaluation import pipeline as pl

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
repo = Path.cwd()
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})

summary = pd.read_csv(repo / "results/metrics/classification_summary.csv")
val = pd.read_csv(repo / "results/metrics/validation/classification_summary.csv")
NAMES = {
    "dinov2-small-ft": "DINOv2, fine-tuned (D)",
    "resnet50": "ResNet-50, fine-tuned (B)",
    "hog-svm": "HOG + SVM (A)",
    "dinov2-small-linear": "Frozen DINOv2 + linear layer (D)",
    "siamese-mnv2-style": "Siamese, prototype per style (C)",
    "siamese-mnv2": "Siamese, prototype per class (C)",
    "dinov2-small-knn": "Frozen DINOv2 + nearest neighbour (D)",
    "dinov2-small-proto-style": "Frozen DINOv2, prototype per style (D)",
    "dinov2-small-proto": "Frozen DINOv2, prototype per class (D)",
    "most-frequent": "Most frequent class (A)",
    "random": "Random guess (A)",
}


def value(model, protocol, subset, column, table=summary):
    row = table[(table.model == model) & (table.protocol == protocol) & (table.subset == subset)]
    assert len(row) == 1, (model, protocol, subset, len(row))
    return float(row.iloc[0][column])


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out / f"{name}.png", dpi=110, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# 1. Every model on P1 and on P3 ------------------------------------------------------------
order = sorted(NAMES, key=lambda m: value(m, "p1", "main", "top1_mean"))
fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.3), sharey=True)
for ax, (column, title) in zip(
    axes, [("top1_mean", "Top-1 accuracy"), ("macro_f1_mean", "Macro-F1")]
):
    for y, model in enumerate(order):
        p1, p3 = value(model, "p1", "main", column), value(model, "p3", "main", column)
        ax.plot([p3, p1], [y, y], color="#bdbdbd", linewidth=2, zorder=1)
        ax.scatter([p1], [y], s=34, color=BLUE, zorder=3, edgecolor="white", linewidth=0.8)
        ax.scatter(
            [p3], [y], s=34, color=ORANGE, zorder=3, edgecolor="white", linewidth=0.8, marker="s"
        )
        right, left = max(p1, p3), min(p1, p3)
        ax.text(right + 0.025, y, f"{p1:.2f}", va="center", ha="left", fontsize=7, color=INK)
        if abs(p1 - p3) > 0.06:
            ax.text(left - 0.025, y, f"{p3:.2f}", va="center", ha="right", fontsize=7, color=INK)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    ax.set_xlim(-0.09, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    clean(ax)
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels([NAMES[m] for m in order], color=INK)
handles = [
    Line2D(
        [],
        [],
        marker="o",
        color="none",
        markerfacecolor=BLUE,
        markeredgecolor="white",
        markersize=7,
        label="P1: standard split",
    ),
    Line2D(
        [],
        [],
        marker="s",
        color="none",
        markerfacecolor=ORANGE,
        markeredgecolor="white",
        markersize=7,
        label="P3: trained on drawn signs, tested on carved stone",
    ),
]
fig.legend(
    handles=handles,
    loc="lower center",
    ncol=2,
    frameon=False,
    fontsize=7.5,
    bbox_to_anchor=(0.55, -0.06),
)
fig.subplots_adjust(wspace=0.08)
save(fig, "fig_headline")

# 2. Rare signs (P2) ------------------------------------------------------------------------
bins = ["train_1", "train_2-5", "train_6-20", "train_>20"]
ticks = ["1", "2 to 5", "6 to 20", "more than 20"]
series = [
    ("dinov2-small-ft", "DINOv2, fine-tuned (D)", INK, "P", "-"),
    ("resnet50", "ResNet-50, fine-tuned (B)", BLUE, "o", "-"),
    ("hog-svm", "HOG + SVM (A)", MUTED, "s", "--"),
    ("dinov2-small-linear", "Frozen DINOv2 + linear layer (D)", AQUA, "D", "-"),
    ("siamese-mnv2", "Siamese, prototype per class (C)", ORANGE, "^", "-"),
]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7), sharey=True)
for ax, (column, title) in zip(
    axes, [("top1_mean", "Top-1 accuracy"), ("macro_f1_mean", "Macro-F1")]
):
    for model, name, colour, marker, style in series:
        ys = [value(model, "p1", b, column) for b in bins]
        ax.plot(
            range(4),
            ys,
            color=colour,
            marker=marker,
            linestyle=style,
            linewidth=2,
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=name,
        )
    sizes = [int(value("hog-svm", "p1", b, "n_signs")) for b in bins]
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{t}\nn = {n:,}" for t, n in zip(ticks, sizes)], fontsize=7)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.25, 3.25)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    clean(ax)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=7,
    handlelength=2.6,
    bbox_to_anchor=(0.5, 0.97),
)
fig.supxlabel(
    "Training examples of the sign's class (n: test signs of such classes)",
    fontsize=8,
    color=INK,
    y=-0.08,
)
fig.subplots_adjust(wspace=0.06)
save(fig, "fig_rare")

# 2b. Small version of the headline for the first page ------------------------------------------
few = [
    "most-frequent",
    "siamese-mnv2-style",
    "dinov2-small-linear",
    "hog-svm",
    "resnet50",
    "dinov2-small-ft",
]
short = {
    "most-frequent": "Always the most\nfrequent sign",
    "siamese-mnv2-style": "Siamese network",
    "dinov2-small-linear": "Frozen DINOv2\n+ linear layer",
    "hog-svm": "HOG + SVM",
    "resnet50": "Fine-tuned\nResNet-50",
    "dinov2-small-ft": "Fine-tuned\nDINOv2",
}
fig, ax = plt.subplots(figsize=(3.3, 2.75))
for y, model in enumerate(few):
    p1, p3 = value(model, "p1", "main", "top1_mean"), value(model, "p3", "main", "top1_mean")
    ax.plot([p3, p1], [y, y], color="#bdbdbd", linewidth=2, zorder=1)
    ax.scatter([p1], [y], s=38, color=BLUE, zorder=3, edgecolor="white", linewidth=0.8)
    ax.scatter(
        [p3], [y], s=38, color=ORANGE, zorder=3, edgecolor="white", linewidth=0.8, marker="s"
    )
    ax.text(max(p1, p3) + 0.03, y, f"{p1:.2f}", va="center", ha="left", fontsize=7.5, color=INK)
    if abs(p1 - p3) > 0.06:
        ax.text(
            min(p1, p3) - 0.03, y, f"{p3:.2f}", va="center", ha="right", fontsize=7.5, color=INK
        )
ax.set_yticks(range(len(few)))
ax.set_yticklabels([short[m] for m in few], color=INK, fontsize=7.5)
ax.set_xlim(-0.02, 1.0)
ax.set_ylim(-0.6, len(few) - 0.4)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("Share of test signs named correctly", color=INK)
ax.grid(axis="x", color=GRID, linewidth=0.8)
clean(ax)
ax.legend(
    handles=[
        Line2D(
            [],
            [],
            marker="o",
            color="none",
            markerfacecolor=BLUE,
            markeredgecolor="white",
            markersize=7,
            label="Test signs in styles seen in training",
        ),
        Line2D(
            [],
            [],
            marker="s",
            color="none",
            markerfacecolor=ORANGE,
            markeredgecolor="white",
            markersize=7,
            label="Trained on drawings, tested on carved stone",
        ),
    ],
    loc="lower center",
    bbox_to_anchor=(0.32, 1.0),
    frameon=False,
    fontsize=7,
    handletextpad=0.2,
)
save(fig, "fig_teaser")

# 3. Style shift: the same P3 models on validation (training styles) and on test (carved stone)
ablation = pd.read_csv(repo / "results/metrics/a_hog_svm_val_ablation.csv")
hog_val = ablation[
    (ablation.protocol == "p3")
    & (ablation.stage == "stage2_svm_grid")
    & (ablation.C == 3.0)
    & (ablation.class_weight == "none")
]
assert len(hog_val) == 1
shift = [
    (
        "DINOv2, fine-tuned (D)",
        value("dinov2-small-ft", "p3", "main", "top1_mean", val),
        value("dinov2-small-ft", "p3", "main", "top1_mean"),
    ),
    (
        "ResNet-50, fine-tuned (B)",
        value("resnet50", "p3", "main", "top1_mean", val),
        value("resnet50", "p3", "main", "top1_mean"),
    ),
    ("HOG + SVM (A)", float(hog_val.iloc[0]["top1"]), value("hog-svm", "p3", "main", "top1_mean")),
    (
        "Frozen DINOv2 + linear layer (D)",
        value("dinov2-small-linear", "p3", "main", "top1_mean", val),
        value("dinov2-small-linear", "p3", "main", "top1_mean"),
    ),
    (
        "Frozen DINOv2, prototype per class (D)",
        value("dinov2-small-proto", "p3", "main", "top1_mean", val),
        value("dinov2-small-proto", "p3", "main", "top1_mean"),
    ),
    (
        "Siamese, prototype per style (C)",
        value("siamese-mnv2-style", "p3", "main", "top1_mean", val),
        value("siamese-mnv2-style", "p3", "main", "top1_mean"),
    ),
]
fig, ax = plt.subplots(figsize=(6.9, 2.35))
for y, (name, on_val, on_test) in enumerate(reversed(shift)):
    ax.barh(y + 0.19, on_val, height=0.34, color=BLUE)
    ax.barh(y - 0.19, on_test, height=0.34, color=ORANGE)
    ax.text(on_val + 0.012, y + 0.19, f"{on_val:.2f}", va="center", fontsize=7, color=INK)
    ax.text(on_test + 0.012, y - 0.19, f"{on_test:.2f}", va="center", fontsize=7, color=INK)
ax.set_yticks(range(len(shift)))
ax.set_yticklabels([s[0] for s in reversed(shift)], color=INK)
ax.set_xlim(0, 1.0)
ax.set_xlabel("Top-1 accuracy of the P3 model", color=INK)
ax.grid(axis="x", color=GRID, linewidth=0.8)
clean(ax)
ax.legend(
    handles=[
        Rectangle(
            (0, 0),
            1,
            1,
            color=BLUE,
            label="Validation signs, in the drawn styles it was trained on",
        ),
        Rectangle((0, 0), 1, 1, color=ORANGE, label="Test signs, photographed carved stone"),
    ],
    loc="lower center",
    bbox_to_anchor=(0.4, 1.0),
    ncol=2,
    frameon=False,
    fontsize=7.5,
)
save(fig, "fig_shift")
print("shift", [(n, round(a, 3), round(b, 3)) for n, a, b in shift])

# 4. What the pipeline shows on a test page ----------------------------------------------------
spec = importlib.util.spec_from_file_location("mra", repo / "scripts/make_results_assets.py")
mra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mra)
crops = mra.load_crops()
trained = set(mra.training_counts(crops, "p1"))
pages = pl.load_pages("test")
truth = pl.true_boxes(pages)
predictions = json.loads(
    (repo / "results/predictions/pipe_contour-baseline_dinov2-small-linear.json").read_text()
)
page_files = {int(i["id"]): i["file_name"] for i in pages["images"]}


def page_figure(image_id, region, name, width):
    """Draw the boxes the pipeline shows inside ``region`` (left, top, right, bottom) of one page."""
    scorable = [
        t for t in truth if t.image_id == image_id and t.label != pl.UNKNOWN and t.label in trained
    ]
    preds = [p for p in predictions if p["image_id"] == image_id]
    detections = [
        pl.Detection(
            image_id=image_id,
            detection_id=f"p{k}",
            bbox_xywh=tuple(float(v) for v in p["bbox"]),
            confidence=float(p["score"]),
        )
        for k, p in enumerate(preds)
    ]
    result = pl.match_predictions_to_gt(detections, scorable, iou_threshold=0.5)
    partner = {m.detection_id: m.gt_annotation_id for m in result.matches}
    label_of = {t.annotation_id: t.label for t in scorable}
    left, top, right, bottom = region
    candidates = [
        repo / "data/processed/pages" / page_files[image_id],
        repo / "data/processed" / page_files[image_id],
    ]
    page_path = next(p for p in candidates if p.is_file())
    page = ImageOps.exif_transpose(Image.open(page_path)).convert("RGB").crop(region)
    fig, ax = plt.subplots(figsize=(width, width * (bottom - top) / (right - left)))
    ax.imshow(page)
    counts = {"right": 0, "wrong": 0, "missed": 0}

    def inside(b):
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        return left <= cx <= right and top <= cy <= bottom

    for t in scorable:
        if inside(t.bbox_xywh) and t.annotation_id not in partner.values():
            x, y, w, h = t.bbox_xywh
            ax.add_patch(
                Rectangle(
                    (x - left, y - top),
                    w,
                    h,
                    fill=False,
                    edgecolor="#191919",
                    linewidth=0.9,
                    linestyle=(0, (2, 2)),
                )
            )
            counts["missed"] += 1
    for k, p in enumerate(preds):
        if not inside(p["bbox"]):
            continue
        x, y, w, h = p["bbox"]
        ok = f"p{k}" in partner and label_of[partner[f"p{k}"]] == p["label"]
        colour = BLUE if ok else ORANGE
        counts["right" if ok else "wrong"] += 1
        ax.add_patch(
            Rectangle((x - left, y - top), w, h, fill=False, edgecolor=colour, linewidth=1.3)
        )
        ax.text(
            x - left + 1,
            max(y - top - 1.5, 9),
            p["label"],
            fontsize=5.2,
            color="white",
            va="bottom",
            ha="left",
            clip_on=True,
            bbox=dict(facecolor=colour, edgecolor="none", pad=0.6, clip_on=True),
        )
    ax.set_xlim(0, right - left)
    ax.set_ylim(bottom - top, 0)
    ax.axis("off")
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(name, page_files[image_id], region, counts)


page_figure(2, (20, 150, 620, 640), "fig_page_unas", 4.6)
page_figure(35, (150, 150, 900, 760), "fig_page_meh", 4.6)

# 5. Right and wrong answers of the ResNet-50 (the code of scripts/make_results_assets.py) ------
mra.EXAMPLE_MODEL = "b_resnet50"
with tempfile.TemporaryDirectory() as folder:
    mra.write_examples(repo / "results/predictions", Path(folder))
    shutil.copy(Path(folder) / "d_examples_linear.png", out / "fig_examples_cnn.png")
print("done")

# 6. Column-width versions for the two-column (IEEE) layout ------------------------------------
COL = 3.45
plt.rcParams.update({"font.size": 7})

fig, ax = plt.subplots(figsize=(COL, 2.55))
short_shift = [
    "DINOv2, fine-tuned (D)",
    "ResNet-50 (B)",
    "HOG + SVM (A)",
    "Frozen DINOv2 + linear (D)",
    "Frozen DINOv2, prototype (D)",
    "Siamese, per style (C)",
]
for y, (name, on_val, on_test) in enumerate(reversed(shift)):
    ax.barh(y + 0.19, on_val, height=0.34, color=BLUE)
    ax.barh(y - 0.19, on_test, height=0.34, color=ORANGE)
    ax.text(on_val + 0.015, y + 0.19, f"{on_val:.2f}", va="center", fontsize=6.5, color=INK)
    ax.text(on_test + 0.015, y - 0.19, f"{on_test:.2f}", va="center", fontsize=6.5, color=INK)
ax.set_yticks(range(len(shift)))
ax.set_yticklabels(list(reversed(short_shift)), color=INK)
ax.set_xlim(0, 1.05)
ax.set_xlabel("Top-1 accuracy of the P3 model", color=INK)
ax.grid(axis="x", color=GRID, linewidth=0.8)
clean(ax)
ax.legend(
    handles=[
        Rectangle(
            (0, 0), 1, 1, color=BLUE, label="Validation signs, in the drawn styles of training"
        ),
        Rectangle((0, 0), 1, 1, color=ORANGE, label="Test signs, photographed carved stone"),
    ],
    loc="lower left",
    bbox_to_anchor=(-0.45, 1.0),
    ncol=1,
    frameon=False,
    fontsize=6.8,
)
save(fig, "fig_shift_col")

trial_runs = [
    ("resnet50-invw_p1_seed0", "weights 1/count (first version)", ORANGE, "-", 1.6),
    ("resnet50-sqrtw_p1_seed0", "weights 1/root of count", AQUA, "-", 1.6),
    ("resnet50-now_p1_seed0", "no weights", BLUE, "-", 1.6),
    ("resnet50-now-noflip_p1_seed0", "no weights, no flip", MUTED, ":", 1.6),
    ("resnet50-now-pad_p1_seed0", "no weights, padded (kept)", BLUE, "--", 2.1),
]
fig, ax = plt.subplots(figsize=(COL, 2.2))
for folder, name, colour, style, width in trial_runs:
    history = json.loads((repo / "models/cnn" / folder / "history.json").read_text())["epochs"]
    ax.plot(
        [e["epoch"] for e in history],
        [e["val_acc"] for e in history],
        color=colour,
        linestyle=style,
        linewidth=width,
        marker="o",
        markersize=2.8,
        label=name,
    )
ax.set_xlabel("Epoch", color=INK)
ax.set_ylabel("Validation accuracy", color=INK)
ax.set_xticks(range(1, 9))
ax.set_ylim(0, 1)
ax.set_xlim(0.8, 8.2)
ax.grid(axis="y", color=GRID, linewidth=0.8)
clean(ax)
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.45, -0.24),
    ncol=2,
    frameon=False,
    fontsize=6.3,
    handlelength=3.0,
    columnspacing=1.0,
)
save(fig, "fig_trials_col")

counts = json.loads((repo / "data/splits/summary.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(2, 1, figsize=(COL, 3.25), gridspec_kw={"height_ratios": [2, 9]})
groups = [
    (
        "Sources with full pages",
        [("Unas", counts["crops_by_source"]["unas"]), ("MEH", counts["crops_by_source"]["meh"])],
    ),
    (
        "MMM styles (single signs only)",
        [
            (s, counts["crops_by_style"][s])
            for s in ["UNC", "STN", "STH", "SPL", "MED", "DEN", "BIO", "BAH", "ABD"]
        ],
    ),
]
for ax, (title, rows) in zip(axes, groups):
    for y, (name, c) in enumerate(rows):
        left = 0
        for part, colour in (("train", BLUE), ("val", ORANGE), ("test", AQUA)):
            ax.barh(
                y, c[part], left=left, height=0.62, color=colour, edgecolor="white", linewidth=0.8
            )
            left += c[part]
        ax.text(
            left * 1.0 + ax.get_xlim()[1] * 0.0,
            y,
            f"  {left:,}",
            va="center",
            fontsize=6.3,
            color=INK,
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.set_title(title, loc="left", fontsize=7.5, color=INK)
    ax.set_xlim(0, max(sum(r[1].values()) for r in rows) * 1.2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    clean(ax)
axes[1].set_xlabel("Signs", color=INK)
fig.legend(
    handles=[
        Rectangle((0, 0), 1, 1, color=c, label=l)
        for c, l in ((BLUE, "Train"), (ORANGE, "Validation"), (AQUA, "Test"))
    ],
    loc="lower center",
    frameon=False,
    fontsize=6.5,
    ncol=3,
    bbox_to_anchor=(0.55, -0.08),
    columnspacing=1.2,
    handlelength=1.2,
)
fig.subplots_adjust(hspace=0.5)
save(fig, "fig_splits_col")

tail_bins = ["0", "1", "2-5", "6-20", ">20"]
tail_ticks = ["0", "1", "2\u20135", "6\u201320", ">20"]
fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75))
for ax, (title, table) in zip(
    axes,
    [
        ("Number of classes", counts["classes_by_training_examples"]),
        ("Number of test signs", counts["test_crops_by_training_examples"]),
    ],
):
    values = [table[b] for b in tail_bins]
    ax.bar(range(5), values, width=0.62, color=BLUE)
    for x, v in enumerate(values):
        ax.text(
            x, v + max(values) * 0.02, f"{v:,}", ha="center", va="bottom", fontsize=6, color=INK
        )
    ax.set_xticks(range(5))
    ax.set_xticklabels(tail_ticks, fontsize=6.3)
    ax.set_title(title, loc="left", fontsize=7.5, color=INK)
    ax.set_ylim(0, max(values) * 1.15)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    clean(ax)
fig.supxlabel("Training examples of the class", fontsize=7, color=INK, y=-0.12)
fig.subplots_adjust(wspace=0.42)
save(fig, "fig_longtail_col")
print("column figures done")
