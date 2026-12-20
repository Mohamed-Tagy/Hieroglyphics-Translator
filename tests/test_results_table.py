"""Tests for the table that shows every model of every track side by side."""

from __future__ import annotations

import math

import pandas as pd

from hieroglyph.evaluation.results_table import main_rows, to_latex, to_markdown


def _summary(rows: list[dict]) -> pd.DataFrame:
    """A small classification_summary.csv. Unnamed scores default to 0.5."""
    filled = []
    for row in rows:
        base = {
            "subset": "main",
            "n_seeds": 1,
            "n_signs": 100,
            "n_classes": 10,
            "top1_mean": 0.5,
            "top1_std": math.nan,
            "macro_f1_mean": 0.5,
            "macro_f1_std": math.nan,
            "balanced_accuracy_mean": 0.5,
            "balanced_accuracy_std": math.nan,
        }
        base.update(row)
        filled.append(base)
    return pd.DataFrame(filled)


def test_one_row_per_model_with_both_protocols():
    summary = _summary(
        [
            {"track": "d", "model": "knn", "protocol": "p1", "top1_mean": 0.631921},
            {"track": "d", "model": "knn", "protocol": "p3", "top1_mean": 0.247117},
        ]
    )
    rows = main_rows(summary)
    assert len(rows) == 1
    assert rows[0]["track"] == "D"
    assert rows[0]["model"] == "knn"
    assert rows[0]["p1_top1"] == "0.632"
    assert rows[0]["p3_top1"] == "0.247"


def test_only_the_main_group_is_used():
    summary = _summary(
        [
            {"track": "d", "model": "knn", "protocol": "p1", "top1_mean": 0.6},
            {
                "track": "d",
                "model": "knn",
                "protocol": "p1",
                "subset": "source_meh",
                "top1_mean": 0.1,
            },
        ]
    )
    rows = main_rows(summary)
    assert len(rows) == 1
    assert rows[0]["p1_top1"] == "0.600"


def test_spread_is_shown_only_for_several_seeds():
    summary = _summary(
        [
            {
                "track": "d",
                "model": "linear",
                "protocol": "p1",
                "n_seeds": 3,
                "top1_mean": 0.743448,
                "top1_std": 0.001344,
            },
            {"track": "d", "model": "knn", "protocol": "p1", "n_seeds": 1, "top1_mean": 0.631921},
        ]
    )
    by_model = {row["model"]: row for row in main_rows(summary)}
    assert by_model["linear"]["p1_top1"] == "0.743 ± 0.001"
    assert by_model["linear"]["runs"] == "3"
    assert by_model["knn"]["p1_top1"] == "0.632"
    assert by_model["knn"]["runs"] == "1"


def test_a_model_without_a_p3_run_gets_a_dash():
    summary = _summary([{"track": "b", "model": "resnet50", "protocol": "p1"}])
    row = main_rows(summary)[0]
    assert row["p3_top1"] == "–"
    assert row["p3_macro_f1"] == "–"
    assert row["p3_balanced_accuracy"] == "–"


def test_rows_are_ordered_by_track_then_by_p1_macro_f1():
    summary = _summary(
        [
            {"track": "d", "model": "strong", "protocol": "p1", "macro_f1_mean": 0.6},
            {"track": "a", "model": "hog", "protocol": "p1", "macro_f1_mean": 0.9},
            {"track": "d", "model": "weak", "protocol": "p1", "macro_f1_mean": 0.3},
        ]
    )
    assert [row["model"] for row in main_rows(summary)] == ["hog", "weak", "strong"]


def test_display_names_replace_file_names_when_given():
    summary = _summary([{"track": "a", "model": "hog-svm", "protocol": "p1"}])
    row = main_rows(summary, names={"hog-svm": "HOG + SVM"})[0]
    assert row["model"] == "HOG + SVM"


def test_markdown_has_a_header_and_one_line_per_model():
    summary = _summary(
        [
            {"track": "a", "model": "hog", "protocol": "p1", "top1_mean": 0.746816},
            {"track": "d", "model": "knn", "protocol": "p1", "top1_mean": 0.631921},
        ]
    )
    lines = to_markdown(main_rows(summary)).strip().splitlines()
    assert lines[0].startswith("| Track | Model | Runs |")
    assert set(lines[1].replace("|", "").replace(":", "")) == {"-"}
    assert lines[1].count("|") == lines[0].count("|")
    assert len(lines) == 4
    assert "| A | hog | 1 | 0.747 |" in lines[2]


def test_latex_escapes_the_spread_sign_and_ends_every_row():
    summary = _summary(
        [
            {
                "track": "d",
                "model": "linear",
                "protocol": "p1",
                "n_seeds": 3,
                "top1_mean": 0.7,
                "top1_std": 0.01,
            }
        ]
    )
    text = to_latex(main_rows(summary))
    assert "0.700 $\\pm$ 0.010" in text
    assert "±" not in text
    assert "–" not in text
    assert text.count("\\\\") >= 3
    assert "\\begin{tabular}" in text and "\\end{tabular}" in text
