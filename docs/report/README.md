# Team report

`report.pdf` is the report of the project (16 pages, IEEE conference layout). `report.tex` is its source.

**Status on 22 December 2026.** The report was assembled by the Track D member, because the Track B member, who owns the report, was ill. It covers every part the course asks for, and since 22 December also the chain as one function, the demo server, the phone app and the sign descriptions (Section III-F).

Still open:

- Tracks A, B, C and E read the paragraphs about their own model and the demo and correct them. They were written from the code, the configs, the decisions log and the verification notes in `backend/`, not by the members themselves.
- Everyone checks the spelling of their name on the first page, and the team checks the affiliation line.

References: [2] to [8], the papers the project is built on, follow the reading list in `docs/references/README.md`. References [1] and [9] to [21] (Gardiner's grammar, HOG, scikit-learn, calibration, ResNet, ImageNet, AdamW, MobileNetV2, contrastive loss, Ultralytics, SAHI, COCO, PyTorch, the Unicode file) were compared on 22 December 2026 with the record of the publisher, the proceedings or a library catalogue: authors, title, venue and year. One entry was corrected (the 1957 edition of Gardiner's grammar was published in London by Oxford University Press for the Griffith Institute). The papers themselves were not read again for this check.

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

Fig. 6 (the demo) is drawn in `report.tex` itself. The counts of Section III-F and of the chain on YOLO boxes come from `backend/VERIFICATION.md`, `backend/handoff/sample_responses/` and `results/final/VALIDATION_COMPARISON.md` (Track E's validation run of the chain); `check_numbers.py` reads these reports and those in `results/track_a/` and `results/track_d/`.

The end-to-end scores of the chains (Table IX) come from `pipeline_runs.csv` in `results/metrics/` (test pages) and in `results/metrics/validation/` (validation pages). The AP50 of the committed file of YOLO boxes comes from `results/metrics/validation/det_yolo26s_unsliced-val.metrics.json`, written by `scripts/eval_detection.py`.
