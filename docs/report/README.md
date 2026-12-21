# Team report

`report.pdf` is the report of the project (15 pages, IEEE conference layout). `report.tex` is its source.

**Status: draft for the team to check.** It was assembled by the Track D member on 21 December 2026, because the Track B member, who owns the report, is ill. Before it counts as final:

- Tracks A, B, C and E read the paragraphs about their own model and correct them. They were written from the code, the configs and the decisions log, not by the members themselves.
- Everyone checks the spelling of their name on the first page, and the team checks the affiliation line.
- The references to standard methods and libraries ([9] to [20]: HOG, scikit-learn, calibration, ResNet, ImageNet, AdamW, MobileNetV2, contrastive loss, Ultralytics, SAHI, COCO, PyTorch) and reference [1] (Gardiner's grammar) were written from memory. They are **unverified** until someone checks each against the publication. References [2] to [8], the papers the project is built on, follow the reading list in `docs/references/README.md`.

## How to build it

From this folder, with a LaTeX installation that has the `IEEEtran` class:

```
latexmk -pdf report.tex
```

The source reads the table of all tracks and three figures straight from `results/figures/`, so it has to be built inside the repository.

## Where the numbers and figures come from

Every decimal number in the text is checked against the committed result files:

```
python docs/report/check_numbers.py . docs/report
```

It prints the decimals and the large whole numbers it could not find in a result file; both lists are empty for the committed report.

| Figure file | Made by | From |
|---|---|---|
| `fig_teaser.pdf`, `fig_headline.pdf`, `fig_rare.pdf`, `fig_shift_col.pdf` | `make_figures.py` | `results/metrics/` (test and validation score tables) |
| `fig_splits_col.pdf`, `fig_longtail_col.pdf` | `make_figures.py` | `data/splits/summary.json` |
| `fig_trials_col.pdf` | `make_figures.py` | training histories of the ResNet-50 trials in `models/cnn/` (not in Git) |
| `fig_page_unas.png`, `fig_page_meh.png` | `make_figures.py` | the committed pipeline file and the test pages (needs the built dataset) |
| `fig_examples_cnn.png` | `make_figures.py`, with the code of `scripts/make_results_assets.py` | ResNet-50 prediction files, seed 0 (needs the built dataset) |
| `a_contour_qualitative_2.jpg` | a JPEG copy of `results/qualitative/a_contour_qualitative_2.png` | Track A |
| `fig_samples.png` | made once from the crops; the script is not in the repository | `data/processed/crops` |
| `a_hog_svm_ablation.png`, `confusion_categories.png`, `confusion_signs.png` | read from `results/figures/` | Track A; `scripts/make_results_assets.py` |

`python docs/report/make_figures.py docs/report/figures` redraws the figures of the first five rows. It also writes PNG copies and wide versions that the report does not use; only the files named above are committed.

The table of all tracks is `results/figures/all_tracks_table.tex`, written by `scripts/make_results_assets.py`.
