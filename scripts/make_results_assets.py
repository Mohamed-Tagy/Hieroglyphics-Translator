"""Results table of all tracks, example answers of Track D, and confusion tables.

Run from the repository root, after ``python scripts/score_predictions.py``:

    python scripts/make_results_assets.py

Writes to ``results/figures/``:

- ``all_tracks_table.md`` and ``all_tracks_table.tex``: every model of every track on P1
  and P3, read from ``results/metrics/classification_summary.csv``.
- ``d_examples_linear.png``: test signs that the DINOv2 linear layer (seed 0) labels
  right and wrong. This part needs the built dataset in ``data/processed/crops``; it is
  skipped with a message if the crops are not there.
- ``confusion_categories.png``: which Gardiner category the fine-tuned DINOv2 (seed 0)
  takes for which, on the P1 and the P3 test signs. Row = true category, column = answer.
- ``confusion_signs.png``: the same for the 20 most frequent test signs of P1.
- ``confusion_categories_p1.csv``, ``confusion_categories_p3.csv``: the counts behind the
  first figure. ``confusion_pairs.md``: the most frequent mistakes, sign by sign.

Nothing is trained or scored here. The examples are drawn at random with a fixed seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from hieroglyph.classification.transformer.images import pad_to_square
from hieroglyph.evaluation.confusion import (
    category_confusion,
    category_of,
    confusion_table,
    main_pairs,
    most_confused,
    row_shares,
)
from hieroglyph.evaluation.results_table import main_rows, to_latex, to_markdown
from hieroglyph.evaluation.scoring import load_crops, training_counts
from hieroglyph.utils import paths

NAMES = {
    "random": "Random guess",
    "most-frequent": "Most frequent class",
    "hog-svm": "HOG + SVM",
    "resnet50": "ResNet-50, fine-tuned",
    "siamese-mnv2": "Siamese MobileNetV2, per class",
    "siamese-mnv2-style": "Siamese MobileNetV2, per class and style",
    "dinov2-small-proto": "DINOv2, prototype per class",
    "dinov2-small-proto-style": "DINOv2, prototype per class and style",
    "dinov2-small-knn": "DINOv2, nearest neighbour",
    "dinov2-small-linear": "DINOv2, trained linear layer",
    "dinov2-small-ft": "DINOv2, fine-tuned",
}
EXAMPLE_MODEL = "d_dinov2-small-linear"
CONFUSION_MODEL = "d_dinov2-small-ft"  # seed 0 of this model is shown in the confusion tables
INK, ORANGE, FRAME = "#1a1a1a", "#f47230", "#d9d9d9"
COLUMNS = 8
FREQUENT_SIGNS = 20
LISTED_MISTAKES = 15
PROTOCOL_TITLES = {"p1": "P1, standard split", "p3": "P3, carved stone"}


def write_tables(metrics: Path, out: Path) -> None:
    summary = pd.read_csv(metrics / "classification_summary.csv")
    rows = main_rows(summary, NAMES)
    (out / "all_tracks_table.md").write_text(to_markdown(rows), encoding="utf-8")
    (out / "all_tracks_table.tex").write_text(to_latex(rows), encoding="utf-8")
    print(f"table: {len(rows)} models of tracks {sorted({r['track'] for r in rows})}")


def pick_examples(crops: pd.DataFrame, predictions: Path, protocol: str, rng: np.random.Generator):
    """Draw test signs of one protocol: (right ones, wrong ones, share right)."""
    column = "split" if protocol == "p1" else "split_p3"
    pred = pd.read_csv(predictions / f"{EXAMPLE_MODEL}_{protocol}_seed0.csv", dtype=str).set_index(
        "crop_id"
    )
    pred["score"] = pred["score"].astype(float)
    trained = set(training_counts(crops, protocol))
    rows = crops[
        (crops[column] == "test") & (crops["label"] != "UNKNOWN") & crops["label"].isin(trained)
    ]
    rows = rows.set_index("crop_id").join(pred[["pred_label", "score"]])
    correct = rows["label"] == rows["pred_label"]
    how_many = COLUMNS if protocol == "p1" else COLUMNS // 2

    def draw(subset: pd.DataFrame) -> pd.DataFrame:
        return subset.loc[rng.choice(subset.index.to_numpy(), size=how_many, replace=False)]

    return draw(rows[correct]), draw(rows[~correct]), float(correct.mean())


def write_examples(predictions: Path, out: Path) -> None:
    crop_dir = paths.processed_dir() / "crops"
    if not crop_dir.is_dir():
        print(f"examples figure skipped: {crop_dir} is not built on this machine")
        return
    crops = load_crops()
    rng = np.random.default_rng(0)
    p1_right, p1_wrong, p1_share = pick_examples(crops, predictions, "p1", rng)
    p3_right, p3_wrong, p3_share = pick_examples(crops, predictions, "p3", rng)
    groups = [
        ("Standard split (P1): right", p1_right),
        ("Standard split (P1): wrong", p1_wrong),
        (
            "Style shift to carved stone (P3): four right, four wrong",
            pd.concat([p3_right, p3_wrong]),
        ),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
    fig, axes = plt.subplots(3, COLUMNS, figsize=(6.9, 4.5))
    for row_axes, (title, rows) in zip(axes, groups):
        row_axes[0].set_title(title, loc="left", fontsize=8.5, color=INK, pad=5)
        for ax, (_, r) in zip(row_axes, rows.iterrows()):
            ax.imshow(pad_to_square(Image.open(crop_dir / r["path"])), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(FRAME)
            ok = r["label"] == r["pred_label"]
            said = "correct" if ok else f"said {r['pred_label']}"
            ax.set_xlabel(
                f"{r['label']}\n{said}\n{r['score']:.2f}",
                fontsize=7,
                color=INK if ok else ORANGE,
                labelpad=3,
                linespacing=1.15,
            )
    fig.subplots_adjust(hspace=0.75, wspace=0.12)
    fig.savefig(out / "d_examples_linear.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(
        f"examples figure: share right for seed 0 is {p1_share:.3f} on P1 and {p3_share:.3f} on P3"
    )


def draw_shares(ax, shares: pd.DataFrame, numbers: bool):
    """Draw a table of row shares as a picture: the darker a cell, the larger the share."""
    picture = ax.imshow(shares.to_numpy(), cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(shares.shape[1]))
    ax.set_xticklabels(shares.columns, rotation=90 if numbers else 0)
    ax.set_yticks(range(shares.shape[0]))
    ax.set_yticklabels(shares.index)
    ax.tick_params(length=0, colors=INK)
    ax.set_xlabel("answer of the model", color=INK)
    ax.set_ylabel("true sign" if numbers else "true category", color=INK)
    for spine in ax.spines.values():
        spine.set_color(FRAME)
    if numbers:  # per cent of the row, for every cell of at least one per cent
        for (row, column), share in np.ndenumerate(shares.to_numpy()):
            if share >= 0.01:
                ax.text(
                    column,
                    row,
                    f"{100 * share:.0f}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white" if share > 0.5 else INK,
                )
    return picture


def write_confusion(predictions: Path, out: Path) -> None:
    """Confusion tables of one model (seed 0): by Gardiner category and for frequent signs."""
    crops = load_crops()
    pairs = {}
    for protocol in PROTOCOL_TITLES:
        file = predictions / f"{CONFUSION_MODEL}_{protocol}_seed0.csv"
        if not file.exists():
            print(f"confusion tables skipped: {file.name} is not there")
            return
        pairs[protocol] = main_pairs(crops, pd.read_csv(file, dtype=str), protocol)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.75))
    notes = [
        "# Most frequent mistakes",
        "",
        f"Model: `{CONFUSION_MODEL}`, seed 0, test split, group `main`.",
        "",
    ]
    for ax, (protocol, title) in zip(axes, PROTOCOL_TITLES.items()):
        rows = pairs[protocol]
        counts = category_confusion(rows)
        counts.to_csv(out / f"confusion_categories_{protocol}.csv", index_label="true \\ answer")
        picture = draw_shares(ax, row_shares(counts), numbers=False)
        ax.set_title(f"{title}: {len(rows):,} test signs", loc="left", fontsize=7.5, color=INK)

        wrong = rows[rows["label"] != rows["pred_label"]]
        same = sum(
            category_of(t) == category_of(p) for t, p in zip(wrong["label"], wrong["pred_label"])
        )
        per_sign = rows["label"].value_counts()
        notes += [
            f"## {title}",
            "",
            f"{len(rows)} test signs, {len(wrong)} wrong answers; "
            f"{same} of the wrong answers are a sign of the right Gardiner category.",
            "",
            "| True sign | Answer | Times | Test signs of the true sign |",
            "|---|---|---:|---:|",
        ]
        notes += [
            f"| {t} | {p} | {n} | {per_sign[t]} |"
            for t, p, n in most_confused(rows["label"], rows["pred_label"], LISTED_MISTAKES)
        ]
        notes.append("")
    bar = fig.colorbar(picture, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label("share of the true category's test signs", color=INK)
    bar.outline.set_edgecolor(FRAME)
    fig.savefig(out / "confusion_categories.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    (out / "confusion_pairs.md").write_text("\n".join(notes), encoding="utf-8")

    rows = pairs["p1"]
    frequent = rows["label"].value_counts().index[:FREQUENT_SIGNS].tolist()
    counts = confusion_table(rows["label"], rows["pred_label"], frequent)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    picture = draw_shares(ax, row_shares(counts), numbers=True)
    ax.set_yticklabels([f"{name}  (n = {int(counts.loc[name].sum())})" for name in counts.index])
    ax.set_title(
        f"P1: the {FREQUENT_SIGNS} most frequent test signs; numbers are per cent of the row",
        loc="left",
        fontsize=7.5,
        color=INK,
    )
    bar = fig.colorbar(picture, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("share of the true sign's test signs", color=INK)
    bar.outline.set_edgecolor(FRAME)
    fig.savefig(out / "confusion_signs.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    shown = int(counts.to_numpy().sum())
    print(f"confusion tables: {CONFUSION_MODEL}, {shown} of {len(rows)} P1 signs in the sign table")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metrics", type=Path, default=paths.results_dir() / "metrics")
    parser.add_argument("--predictions", type=Path, default=paths.results_dir() / "predictions")
    parser.add_argument("--out", type=Path, default=paths.results_dir() / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_tables(args.metrics, args.out)
    write_examples(args.predictions, args.out)
    write_confusion(args.predictions, args.out)


if __name__ == "__main__":
    main()
