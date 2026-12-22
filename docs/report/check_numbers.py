"""Every decimal number in the team report must be found in a committed file of the repository.

    python docs/report/check_numbers.py . docs/report

Allowed: numbers of the score tables (rounded to 1-4 digits, also as percentages), numbers of the
JSON summaries, decimals written in the detector's phase reports, the classical README, the
decisions log and the reading list, and numbers of the config files. Differences quoted in the
text are listed below with the two numbers they come from, and are recomputed here.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

repo, here = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
allowed: dict[str, str] = {}


def add(x, where):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return
    for value in (x, 100 * x):
        for digits in (1, 2, 3, 4):
            allowed.setdefault(f"{value:.{digits}f}", where)


def walk(o, where):
    if isinstance(o, dict):
        [walk(v, where) for v in o.values()]
    elif isinstance(o, list):
        [walk(v, where) for v in o]
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        add(o, where)


tables = list((repo / "results/metrics").glob("*.csv")) + list(
    (repo / "results/metrics/validation").glob("*.csv")
)
for f in tables:
    df = pd.read_csv(f)
    for c in df.select_dtypes("number").columns:
        for v in df[c].dropna().unique():
            add(v, f.name)
for f in [repo / "results/phase5/recovery/summary.json", repo / "data/splits/summary.json"]:
    walk(json.loads(f.read_text(encoding="utf-8")), f.name)
# Detector scores written next to the validation tables (Track E's evaluator).
for f in sorted((repo / "results/metrics/validation").glob("*.json")):
    walk(json.loads(f.read_text(encoding="utf-8")), f.name)
for f in list((repo / "configs").rglob("*.yaml")):
    walk(yaml.safe_load(f.read_text(encoding="utf-8")), f.name)
texts = [
    "results/phase3a/PHASE3A_REPORT.md",
    "results/phase4/PHASE4_FREEZE_REPORT.md",
    "src/hieroglyph/classification/classical/README.md",
    "docs/decisions.md",
    "docs/references/README.md",
    "README.md",
    "GUIDELINES.md",
]
for name in texts:
    for n in re.findall(r"(?<![\w.])\d+\.\d+(?![\w])", (repo / name).read_text(encoding="utf-8")):
        add(n, name)
        allowed.setdefault(n, name)

# Differences and shares quoted in the text: recomputed from the score tables.
s = pd.read_csv(repo / "results/metrics/classification_summary.csv")
v = pd.read_csv(repo / "results/metrics/validation/classification_runs.csv")
a = pd.read_csv(repo / "results/metrics/a_hog_svm_val_ablation.csv")


def test(model, protocol, column, subset="main"):
    r = s[(s.model == model) & (s.protocol == protocol) & (s.subset == subset)]
    return round(float(r.iloc[0][column]), 3)


def val_run(name):
    r = v[v.run.str.contains(name + "_p1_seed0") & (v.subset == "main")]
    assert len(r) == 1, (name, len(r))
    return round(float(r.iloc[0]["macro_f1"]), 3)


def svm(cw):
    r = a[
        (a.stage == "stage2_svm_grid")
        & (a.protocol == "p1")
        & (a.C == 1.0)
        & (a.class_weight == cw)
    ]
    return float(r.iloc[0]["macro_f1"])


derived = {
    "0.010": test("siamese-mnv2-style", "p1", "macro_f1_mean")
    - test("siamese-mnv2", "p1", "macro_f1_mean"),
    "0.106": test("dinov2-small-proto-style", "p1", "macro_f1_mean")
    - test("dinov2-small-proto", "p1", "macro_f1_mean"),
    "0.021": svm("balanced_sqrt") - svm("none"),
    "0.189": val_run("b_resnet50-now") - val_run("b_resnet50-invw"),
    "0.017": val_run("b_resnet50-now-pad") - val_run("b_resnet50-now"),
    "0.020": val_run("b_resnet50-now") - val_run("b_resnet50-now-noflip"),
}
for shown, value in derived.items():
    assert f"{value:.3f}" == shown, (shown, value)
    allowed[shown] = "difference recomputed from the score tables"
summary = json.loads((repo / "data/splits/summary.json").read_text())
share = summary["test_crops_by_training_examples"][">20"] / sum(
    summary["test_crops_by_training_examples"].values()
)
assert round(100 * share) == 87 and round(100 * 6306 / 7224) == 87
# Shares of the confusion tables: recomputed from the counts next to the figures.
confusion_right = []
for protocol, shown in (("p1", "90.6"), ("p3", "69.7")):
    table = pd.read_csv(repo / f"results/figures/confusion_categories_{protocol}.csv", index_col=0)
    right = sum(int(table.loc[n, n]) for n in table.index if n in table.columns)
    assert f"{100 * right / int(table.to_numpy().sum()):.1f}" == shown, (protocol, right)
    allowed[shown] = "share recomputed from the confusion counts"
    confusion_right.append(right)
# Not results: the font size in the preamble, and 1/751 as a percentage.
for n in ("10.5", "0.1"):
    allowed[n] = "not a result"

body = (here / "report.tex").read_text(encoding="utf-8").split("\\begin{document}")[1]
body += (repo / "results/figures/all_tracks_table.tex").read_text(encoding="utf-8")
body = re.sub(r"\\(includegraphics|vspace|hspace|setlength|node|draw)[^\n]*", " ", body)
body = re.sub(
    r"(width|height|xshift|yshift|length|sep|cm)\s*=?\s*[\d.]+\s*(cm|pt|mm|em)?", " ", body
)
body = re.sub(r"\{0\.\d+\\linewidth\}|\[\d+(\.\d+)?pt\]|=\d+\.\d+(cm|pt)", " ", body)
body = re.sub(r"\{0\.\d+\\(textwidth|linewidth)\}", " ", body)
found = sorted(set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w])", body)))
missing = [n for n in found if n not in allowed]
print(len(found), "decimals in the report;", len(missing), "not traced:", missing)
# Integers with a thousands separator are checked against the dataset summary and the score tables.
ints = sorted(set(int(m.replace("{,}", "")) for m in re.findall(r"\d{1,3}(?:\{,\}\d{3})+", body)))
known = set(confusion_right)


def walk_int(o):
    if isinstance(o, dict):
        [walk_int(x) for x in o.values()]
    elif isinstance(o, list):
        [walk_int(x) for x in o]
    elif isinstance(o, (int, float)) and not isinstance(o, bool) and float(o).is_integer():
        known.add(int(o))


walk_int(summary)
for f in tables:
    df = pd.read_csv(f)
    for c in df.select_dtypes("number").columns:
        known.update(int(x) for x in df[c].dropna().unique() if float(x).is_integer())
c = summary["crops_by_source"]
for split in ("train", "val", "test"):
    known.add(sum(c[src][split] for src in c))
for src in c:
    known.add(sum(c[src].values()))
known.update(
    {1000, 3000, 2048, 1024, 24000, 2352, 2435, 1892}
)  # caps, tile and image sizes, pairs per epoch, feature sizes, weight ratio (configs, README, decisions log)
pages = pd.read_csv(repo / "data/splits/pages.csv")
known.update(int(x) for x in pages["boxes"])
# Counts of the chain on YOLO boxes and of the demonstration: the reports of those runs.
for name in (
    "results/final/VALIDATION_COMPARISON.md",
    "results/track_a/PHASE6_FINAL_REPORT.md",
    "results/track_d/PHASE4_FINAL_REPORT.md",
    "backend/VERIFICATION.md",
):
    text = (repo / name).read_text(encoding="utf-8")
    known.update(int(m.replace(",", "")) for m in re.findall(r"\d{1,3}(?:,\d{3})+", text))
print(len(ints), "large whole numbers;", "not traced:", [n for n in ints if n not in known])
