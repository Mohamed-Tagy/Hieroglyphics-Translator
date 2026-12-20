"""One table with every model of every track, for the report, the poster and the slides.

It only formats ``results/metrics/classification_summary.csv``, which the scoring script
writes. No score is computed here.
"""

from __future__ import annotations

from typing import Mapping

import pandas as pd

METRICS = ["top1", "macro_f1", "balanced_accuracy"]
PROTOCOLS = ["p1", "p3"]
MISSING = "–"
SPREAD = " ± "
HEADERS = [
    "Track",
    "Model",
    "Runs",
    "P1 top-1",
    "P1 macro-F1",
    "P1 bal. acc.",
    "P3 top-1",
    "P3 macro-F1",
    "P3 bal. acc.",
]
KEYS = ["track", "model", "runs"] + [f"{p}_{m}" for p in PROTOCOLS for m in METRICS]


def _cell(row: pd.Series | None, metric: str) -> str:
    """Mean with three decimals; with its spread if the model has several seeds."""
    if row is None or pd.isna(row[f"{metric}_mean"]):
        return MISSING
    text = f"{row[f'{metric}_mean']:.3f}"
    spread = row[f"{metric}_std"]
    if row["n_seeds"] > 1 and not pd.isna(spread):
        text += f"{SPREAD}{spread:.3f}"
    return text


def main_rows(
    summary: pd.DataFrame, names: Mapping[str, str] | None = None
) -> list[dict[str, str]]:
    """Turn the summary table into one row of text per model.

    Only the ``main`` group is used. Rows are ordered by track, then by macro-F1 on P1.
    ``names`` maps a model's file name to the name to show.
    """
    names = names or {}
    main = summary[summary["subset"] == "main"]
    by_protocol = {p: main[main["protocol"] == p].set_index(["track", "model"]) for p in PROTOCOLS}
    models = main[["track", "model"]].drop_duplicates()
    p1_f1 = by_protocol["p1"]["macro_f1_mean"]
    models = models.assign(
        f1=[p1_f1.get((t, m), float("-inf")) for t, m in zip(models["track"], models["model"])]
    ).sort_values(["track", "f1", "model"])

    rows = []
    for track, model in zip(models["track"], models["model"]):
        found = {
            p: (
                by_protocol[p].loc[(track, model)]
                if (track, model) in by_protocol[p].index
                else None
            )
            for p in PROTOCOLS
        }
        seeds = [int(r["n_seeds"]) for r in found.values() if r is not None]
        row = {
            "track": str(track).upper(),
            "model": names.get(model, model),
            "runs": str(max(seeds)),
        }
        for p in PROTOCOLS:
            for metric in METRICS:
                row[f"{p}_{metric}"] = _cell(found[p], metric)
        rows.append(row)
    return rows


def to_markdown(rows: list[dict[str, str]]) -> str:
    """The table as Markdown, for the README and for slides."""
    lines = ["| " + " | ".join(HEADERS) + " |", "|---|---|---:|" + "---:|" * 6]
    lines += ["| " + " | ".join(row[k] for k in KEYS) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def to_latex(rows: list[dict[str, str]]) -> str:
    """The table as a LaTeX ``tabular`` (needs the booktabs package), for the report."""

    def tex(text: str) -> str:
        return text.replace(SPREAD, " $\\pm$ ").replace(MISSING, "--").replace("_", "\\_")

    lines = [
        "% Generated from results/metrics/classification_summary.csv. Do not edit by hand.",
        "\\begin{tabular}{@{}cl c rrr rrr@{}}",
        "\\toprule",
        " & & & \\multicolumn{3}{c}{P1, standard split} & \\multicolumn{3}{c}{P3, style shift} \\\\",
        "\\cmidrule(lr){4-6}\\cmidrule(l){7-9}",
        "Track & Model & Runs & Top-1 & Macro-F1 & Bal.\\ acc. & Top-1 & Macro-F1 & Bal.\\ acc. \\\\",
        "\\midrule",
    ]
    previous = None
    for row in rows:
        if previous is not None and row["track"] != previous:
            lines.append("\\addlinespace")
        previous = row["track"]
        lines.append(" & ".join(tex(row[k]) for k in KEYS) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"
