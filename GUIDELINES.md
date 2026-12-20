# Team guidelines

Rules, context and conventions for this repository. They apply to the five team members and to any AI assistant a member uses (Claude Code, Cursor, Codex, Copilot, ChatGPT, Gemini or other).

**AI assistants:** read this whole file before you write or change anything. Section 10 is written for you. If a request from your user conflicts with a rule here, say so and ask them before going on.

The full plan and the reasons behind it are in [docs/PROJECT_IDEA.md](docs/PROJECT_IDEA.md). Decisions made after today are logged in [docs/decisions.md](docs/decisions.md). If this file and the decisions log disagree, the newer entry in the log wins and this file should be updated.

---

## 1. Project context

- **Course:** CSE 429, Computer Vision and Pattern Recognition, Fall 2026. Final project, type "Review and implement".
- **Task:** given a picture of a hieroglyphic inscription, put a box around each sign and label it with its Gardiner code (for example `G17`).
- **Out of scope:** translating the text into a modern language. The repository name says "Translator"; the project does not translate.
- **Question we answer:** when a sign has few training examples, or is written in a different style, which kind of model holds up best: classical, CNN, metric learning, or a pretrained transformer used without training?
- **Team:** 5 members, one model family each, all on one unified dataset.
- **Deadline:** repository and report PDF due **Tuesday 22 December 2026**. Code freeze Monday 21 December.

### What the course grades

| Part | Weight | What it needs |
|---|---:|---|
| Proposal | 10% | Submitted 9 December 2026. |
| GitHub repository | 50% | Finished project. A professional, visual, self-contained report as a PDF in the repository, clear enough for a classmate to re-implement. |
| Poster and presentation | 40% | Poster, slides, a two-minute video, live demo encouraged. |

The report must contain: abstract, teaser figure, introduction, approach (including which existing code we used and which obstacles we met), experiments and results (setup, metrics, obvious baselines such as random guessing, parameters and how we set them, trends and why), qualitative results with successes and failures, conclusion and future work, references.

Rules specific to "Review and implement":

- A group must implement and compare more than one paper.
- **Each member writes their own scholarly review, independently.** Implementation and evaluation are shared.

---

## 2. Rules that are not negotiable

1. **One dataset, one set of splits, one scoring script.** Nobody trains or reports on a private copy, a private split or a private metric.
2. **The test split is for final numbers only.** Choose every parameter on the validation split. Never look at test results to pick a model, a threshold or a setting.
3. **Every number in the report traces to a file.** A prediction file in `results/predictions/`, produced by committed code and a committed config with a stated seed. No number is typed by hand, estimated or remembered.
4. **Understand before you merge.** If you cannot explain a piece of code or a method to a teammate without notes, it is not ready to merge. This applies doubly to AI-written code. Any of us may be asked about any part at the poster.
5. **No invented facts.** No made-up results, citations, dataset sizes or paper claims. Check every citation against the paper itself. If something is not verified, write "unverified".
6. **No datasets, model weights or secrets in Git.** See section 7.
7. **Reviews are individual.** Do not share your review text with teammates before submission, and do not have an AI write it.
8. **`main` always works.** All changes arrive through a pull request with one approval.

---

## 3. Tracks and ownership

| Track | Model family | Models | Compute | Paper to review | Shared duty |
|---|---|---|---|---|---|
| A | Classical | Random and most-frequent baselines; HOG + SVM; contour sign finder | CPU | Franken and van Gemert, 2013 | Unified dataset and splits |
| B | CNN | Fine-tuned ResNet-50; Glyphnet | GPU | Barucci et al., 2021 | Report PDF |
| C | Metric learning | Siamese MobileNetV2 with nearest prototype | GPU | Fuentes-Jimenez et al., 2025 | Poster, slides, video |
| D | Transformer | Frozen DINOv2 with prototypes, k-NN, linear layer | Colab or Kaggle | Oquab et al., 2024 (DINOv2) | Shared scoring code |
| E | Detector and pipeline | One-class YOLO detector with sliced inference | GPU | Golyadkin et al., ICCV 2025 (MEH) | Demo app and glossary |

Member names for each track are recorded in [docs/decisions.md](docs/decisions.md).

- You own your track's folder. Others change it only through a pull request that you approve.
- Shared duties have one owner, but everyone contributes content. For example, B assembles the report; each track writes its own method and results paragraphs.
- If you are stuck for more than half a day, say so in the group chat. Do not disappear with a problem.

---

## 4. Folder structure

```
Hieroglyphics-Translator/
├── README.md              project overview and how to run
├── GUIDELINES.md          this file
├── AGENTS.md, CLAUDE.md   pointers that make AI tools load this file
├── requirements.txt       Python packages
├── pyproject.toml         makes `import hieroglyph` work after `pip install -e .`
├── configs/               one YAML file per experiment, grouped by track
│   ├── data/  classical/  cnn/  metric/  transformer/  detection/
├── data/
│   ├── raw/               downloads, untouched            (not in Git)
│   ├── interim/           temporary files                 (not in Git)
│   ├── processed/         unified crops and pages         (not in Git)
│   ├── splits/            crops.csv, pages.csv, labels.json (in Git)
│   └── glossary.csv       sign descriptions for the demo  (in Git) (E)
├── src/hieroglyph/        all reusable code
│   ├── data/              build the unified dataset, loaders      (A)
│   ├── evaluation/        metrics and tables                      (D)
│   ├── classification/
│   │   ├── classical/     baselines, HOG + SVM                    (A)
│   │   ├── cnn/           ResNet-50, Glyphnet                     (B)
│   │   ├── metric/        Siamese network, prototypes             (C)
│   │   └── transformer/   DINOv2 features, prototypes, k-NN       (D)
│   ├── detection/         YOLO training, slicing; contours by A   (E)
│   ├── pipeline/          picture in, labelled boxes out          (E)
│   └── utils/             small shared helpers (seeds, paths)
├── scripts/               command-line entry points that call src/
├── notebooks/             exploration and Colab runners only
├── tests/                 small tests for shared code
├── models/                trained weights                 (not in Git)
├── results/
│   ├── predictions/       one file per run                (in Git)
│   ├── metrics/           scores computed from predictions (in Git)
│   ├── figures/           plots for the report
│   └── qualitative/       success and failure pictures
├── app/                   demo                                    (E)
└── docs/
    ├── PROJECT_IDEA.md    critique and plan
    ├── decisions.md       decision log, names, dates
    ├── reviews/           one paper review per member
    ├── references/        reading list
    ├── report/            final report PDF and its sources        (B)
    ├── poster/  slides/  video/                                   (C)
    └── assets/            images used by README and docs
```

Where things go:

- Reusable code goes in `src/hieroglyph/`. Scripts and notebooks import it; they do not copy it.
- A notebook is for looking at data or for running repository code on Colab. No final result may exist only in a notebook.
- New top-level folders need a line in the decisions log.

---

## 5. Data contract

Track A builds the unified dataset from Pyramid of Unas, MMM and MEH. Download steps are in [data/README.md](data/README.md).

### Files everyone reads

**`data/splits/crops.csv`**, one row per single-sign image:

| Column | Meaning |
|---|---|
| `crop_id` | Unique ID, for example `unas_030000`, `mmm_STN1_0`, `meh_55_0012` |
| `path` | File path relative to `data/processed/crops/` |
| `label` | Cleaned Gardiner code, or `UNKNOWN` |
| `source` | `unas`, `mmm` or `meh` |
| `style` | `unas`, the MMM style code (`ABD`, `BAH`, ...), or `meh` |
| `group` | The unit that was kept in one split: a Unas picture, an MMM document or part of one, a MEH document |
| `split` | `train`, `val` or `test` for protocols P1 and P2 |
| `split_p3` | `train`, `val`, `test` or `unused` for the style-shift protocol P3 |
| `page_id` | The page the sign is on (Unas and MEH); empty for MMM |
| `raw_label` | The label exactly as the source dataset gives it |
| `note` | Empty, or a remark from the source: `damaged`, `var`, `hierat`, `uncertain` |

**`data/splits/pages.csv`** lists every full page with `page_id`, `image_id`, `path`, `source`, `group`, `split`, `width`, `height`, `boxes`. Boxes are exported in COCO format, one class named `sign`, as `data/splits/pages_train.json`, `pages_val.json` and `pages_test.json`. Each box also carries its `crop_id` and Gardiner `label`.

**`data/splits/labels.json`** maps each Gardiner code to a class number. All tracks use this mapping and no other.

**`data/splits/summary.json`** holds the counts of the current build. **`data/splits/unmapped_labels.txt`** lists every raw label that became `UNKNOWN`.

### Rules

- **Split by group, never by single sign.** A style with three or more documents is split by whole document (Unas pictures, MEH documents, MMM styles BAH, BIO, DEN, SPL, UNC). A style that comes from one document (MMM styles ABD, MED, STH, STN) is cut by reading order: the first 70% of its signs are train, the next 10% validation, the last 20% test. Crops and pages use the same groups, so no classifier has seen a sign from a test page.
- **MMM style GLH is left out.** It is a copy of the Pyramid of Unas crops. Keeping it would put the same signs in train and test.
- **MEH boxes labelled `Non-egypt` are left out** of both crops and pages. They are not hieroglyphs.
- **Label clean-up.** Trim spaces. Write the category letters as Gardiner does (`A` to `Z` without `J`, and `Aa`). Remove leading zeros from the number (`G017` becomes `G17`). A variant letter is upper case (`N35A`). Anything that does not fit is set to `UNKNOWN` and listed in `data/splits/unmapped_labels.txt`. Nothing is dropped silently.
- **Remarks in MEH labels** (`S29*damaged*`). A sign marked uncertain (`?`) becomes `UNKNOWN`. A sign marked damaged, variant or hieratic keeps its code, and the remark goes in `note`.
- **`UNKNOWN` rows** are never used for training or for the main scores.
- **Test rows whose label has no training example** are reported in their own group, not in the main scores.
- **Do not resize or change crops on disk** beyond what Track A's build script does. Each track resizes and augments in its own loader and records the input size in its config.
- **Freeze.** The dataset is frozen on 13 December and tagged `data-v1`. After that, any change to the split files is a new tag (`data-v2`), is announced to everyone, and means all affected runs are repeated.

### Protocols

| Protocol | Train on | Test on |
|---|---|---|
| P1, standard | `split == train` | `split == test`, reported overall and per source |
| P2, rare signs | Same models as P1 | P1 test results grouped by training examples per sign: 0, 1, 2 to 5, 6 to 20, more than 20 |
| P3, style shift | `split_p3 == train`: MMM styles ABD, BIO, DEN, MED, SPL, STH, UNC (drawn, printed and font signs) | `split_p3 == test`: MMM styles BAH and STN (photographed carved stone) |

P3 uses MMM only; Unas and MEH rows are `unused`. Its validation rows are the P1 validation rows of the seven training styles.

### Glossary

Track E builds `data/glossary.csv`, the sign descriptions the demo shows next to each detected sign. It is for the demo only and is never used for training or scoring.

| Column | Meaning |
|---|---|
| `label` | Gardiner code, exactly as in `labels.json` |
| `codepoint` | Unicode code point of the sign, for example `U+13153` |
| `description` | The `kEH_Desc` text, copied unchanged, for example `An owl.` |
| `function` | The `kEH_Func` text, copied unchanged, for example `Phonemogram` |
| `sound` | The `kEH_FVal` text, copied unchanged, for example `m`; empty if the source has none |
| `source` | `Unikemet 16.0.0`, or a full citation for a row added by hand |

- **Source:** `Unikemet.txt` from the Unicode Character Database, version 16.0.0, downloaded to `data/raw/unicode/`. Link in [data/README.md](data/README.md).
- **Built by a script, not by hand.** The script matches each label to the file's `kEH_JSesh` code and copies the fields. One row per label in `labels.json`.
- **No written or generated text.** Nobody writes a description from memory, and no AI tool writes or rewrites one. A row added by hand needs a citation to a published source in `source`, and the reviewer checks it.
- **Missing entries stay visible.** A label with no match keeps its row with empty fields, and the demo shows "No description available". The pull request states how many labels have a description.
- **Wording in the demo:** the text is shown as a sign description with its source, and the demo says it is not a translation.

---

## 6. Predictions and scoring contract

Tracks do not compute their own final metrics. Each run writes a prediction file. Track D's scoring code turns prediction files into every number and table.

### Classifier predictions

File: `results/predictions/<track>_<model>_<protocol>_seed<n>.csv`, for example `c_siamese-mnv2_p1_seed0.csv`.

| Column | Meaning |
|---|---|
| `crop_id` | From `crops.csv` |
| `pred_label` | Predicted Gardiner code |
| `score` | Confidence or similarity of the top prediction, between 0 and 1 |
| `top5` | Up to five predicted codes, best first, separated by spaces |

One row for every test crop of that protocol. No rows skipped.

- For P1 that is every row of `crops.csv` with `split == test`, the `UNKNOWN` rows included (the scoring ignores them). For P3 it is every row with `split_p3 == test`.
- `<track>` is a letter from `a` to `e`. `<model>` uses lower-case letters, digits, dots and hyphens, and no underscore. `<protocol>` is `p1` or `p3`. P2 has no files of its own: its numbers are read from the P1 files.
- `pred_label` and every code in `top5` must be in `labels.json`. `top5` starts with `pred_label`.
- A file that breaks one of these rules is not scored at all. The scoring script stops and names the file and the problem.

### Validation predictions (optional)

To choose a setting, a track may write a file with the same name and columns for the **validation** crops (`split == val`, or `split_p3 == val` for P3) into `results/predictions/validation/`. `python scripts/score_predictions.py --split val` scores those files by the same rules and writes the tables to `results/metrics/validation/`. These numbers are for choosing settings. They are not results of the report, and they never replace the test files.

### Detector and pipeline predictions

- Detector: `results/predictions/det_<model>_<variant>.json` in COCO results format (`image_id`, `category_id` = 1, `bbox` as x, y, width, height, `score`).
- Pipeline: `results/predictions/pipe_<detector>_<classifier>.json`, the same format with an added `label` field holding the Gardiner code.
  - `<detector>` and `<classifier>` use lower-case letters, digits, dots and hyphens, and no underscore, for example `pipe_contour-baseline_dinov2-small-linear.json`.
  - The file holds only the boxes the pipeline would show: the score threshold is applied before writing, and it is chosen on the validation pages. A file for the validation pages has the same name and goes in `results/predictions/validation/`.
  - A file next to it named `<name>.meta.json` is a note and is not scored.

### Classifier interface

So the pipeline and demo can use any track's model, each classifier provides one class with:

- `load(checkpoint_path)`: build the model and load weights or prototypes.
- `predict(images)`: take a list of PIL images, return a list of `(label, score)` pairs.

### Metrics

- Classification: top-1 accuracy, macro-F1, balanced accuracy.
- Detection: mAP at IoU 0.5, and mAP averaged over IoU 0.5 to 0.95.
- Pipeline: end-to-end F1, where a predicted box counts only if it overlaps a true box at IoU 0.5 or more and has the correct label.

### How classifier scores are computed

Run `python scripts/score_predictions.py`. It reads every file in `results/predictions/` and writes two tables to `results/metrics/`: `classification_runs.csv` (one row per run and group of test signs) and `classification_summary.csv` (mean and standard deviation over the seeds of a model). The code is in `src/hieroglyph/evaluation/`.

| Group (`subset`) | Protocol | Test signs in it |
|---|---|---|
| `main` | P1, P3 | Every test sign whose class has at least one training example. This is the headline row. |
| `source_unas`, `source_mmm`, `source_meh` | P1 | The `main` signs of one source |
| `train_0` | P1 (this is P2) | Signs of a class with no training example |
| `train_1`, `train_2-5`, `train_6-20`, `train_>20` | P1 (this is P2) | The `main` signs, grouped by training examples of their class |
| `style_BAH`, `style_STN` | P3 | The `main` signs of one test style |

- `UNKNOWN` signs are never scored.
- Macro-F1 and balanced accuracy average over the classes that have test signs in the group. A class that is only ever predicted has no term of its own, so every model is averaged over the same classes.
- In the four P2 groups with training examples, each class keeps the recall and F1 it has in `main`. A wrong prediction on a common sign still lowers the F1 of the rare class it was mistaken for.
- The standard deviation is the sample standard deviation over seeds. A model with one run has none.

### How the pipeline score is computed

`python scripts/score_predictions.py` also scores every `pipe_*.json` file and writes `pipeline_runs.csv` next to the classifier tables. The code is in `src/hieroglyph/evaluation/pipeline.py`.

1. True boxes whose label is `UNKNOWN`, or whose class has no training example in P1, are **ignored**, as in the `main` group of the classifier scores. The other true boxes are scored.
2. Predicted boxes are paired with the scored true boxes of the same page, one to one, by overlap only (IoU 0.5 or more). The Gardiner code plays no part in the pairing. The pairing is Track E's `match_predictions_to_gt`: as many pairs as possible, then the largest total overlap.
3. A pair with the right code is a true positive. A well-placed box with the wrong code is a false positive and leaves its true box as a false negative.
4. A predicted box left without a partner that sits on an ignored true box (same pairing rule) is dropped: it is not a false positive.
5. Precision is true positives over predicted boxes, recall is true positives over scored true boxes, and F1 combines the two. The numbers are sums over all boxes of all pages, not averages over classes or pages.

The table has a row for all pages (`main`) and one per source (`source_unas`, `source_meh`). It also gives the detector on its own (`det_precision`, `det_recall`, `det_f1`: a pair counts whatever its code) and `label_accuracy` (the share of pairs with the right code), so recall = `det_recall` x `label_accuracy`.

Detection mAP is computed by Track E's evaluator in `src/hieroglyph/detection/coco_eval.py`, not by the shared scoring script.

### Runs

- Seeds: `0`, `1`, `2` for anything that is trained. Tables show mean and standard deviation.
- Every run has a YAML config in `configs/<track>/`. The config holds every setting needed to repeat the run, including the data tag (`data-v1`) and the seed.
- Methods with no training (prototypes on frozen features, contours, naive baselines) run once and say so in the table.

---

## 7. Data, weights and licences

- `data/raw/`, `data/interim/`, `data/processed/` and `models/` are ignored by Git. Do not force-add them.
- Share trained weights through the team's shared drive folder. Its link is in the decisions log, not in code.
- Licences to respect and to cite in the report:
  - Pyramid of Unas: research use; the authors ask that users have access to the source book. Read its README.
  - MMM and MEH: CC BY-SA 4.0. Credit the authors.
  - DINOv2: Apache 2.0. DINOv3 has a custom licence and gated download; use it only if the member accepts those terms.
  - Ultralytics YOLO: AGPL-3.0.
  - Unicode `Unikemet.txt` (glossary source): Unicode terms of use, https://www.unicode.org/terms_of_use.html. Cite the Unicode Character Database and its version.
- Own photos or web images used for qualitative tests: record source, licence and date in a small table next to the images. Test only, never training.
- No API keys, tokens or passwords in the repository, in notebooks or in prompts pasted into AI tools.

---

## 8. Code conventions

- Python 3.10 or newer. PyTorch for all deep models. Install with `pip install -r requirements.txt` then `pip install -e .`.
- When a setup works, the member who got it working pins the exact versions in `requirements.txt` through a pull request.
- Prefer well-known libraries: scikit-learn, scikit-image, OpenCV, torchvision, timm, Hugging Face transformers, Ultralytics, SAHI. Ask the team before adding any other dependency.
- Keep it simple enough to explain. No custom CUDA code, no distributed training, no framework nobody else knows.
- Plain functions and small classes. Type hints on public functions. A short docstring that says what goes in and what comes out.
- Paths come from one helper in `src/hieroglyph/utils/`, never hard-coded to someone's laptop (`C:\Users\...` or `/content/...`).
- Set the seed through one shared helper at the start of every run.
- Code must run on both Windows with a local GPU and Linux on Colab or Kaggle. Use `pathlib`, not string paths.
- Format with `black` and keep lines readable. No reformatting of files you are not otherwise changing.

### Compute

- GPU owners (B, C, E) run scripts locally.
- Colab and Kaggle members (A, D) use a runner notebook that clones the repository, installs it and calls the same scripts. Mount a drive for data and weights.
- Keep models small: ViT-S, ResNet-50, MobileNetV2, YOLO small. If a run needs more than about one hour on a single consumer GPU, rethink it.

---

## 9. Git workflow

- **Branches:** `a/short-name`, `b/short-name`, ... for track work (for example `c/siamese-training`), and `shared/short-name` for anything outside a single track.
- **Pull requests** go to `main`. One approval from a member of a different track is required. The reviewer's job is to understand the change well enough to explain it, not only to spot bugs.
- **Changes to shared contracts** (this file, `data/splits/`, `src/hieroglyph/evaluation/`, the prediction formats) need approval from the owner of that shared duty and a message in the group chat.
- **Pull request description:** what changed, how to run it, the result if there is one, and two or three sentences on how the method works in your own words.
- **Commits:** small, with a track prefix, for example `[C] add contrastive loss`. Commits are authored by the student. Do not add AI co-author trailers or "generated with" lines.
- **Never:** push directly to `main`, force-push a shared branch, commit data or weights, or commit a notebook with large outputs. Clear notebook outputs first.
- Keep pull requests under a few hundred lines where possible. Merge at least once a day so work does not drift apart.

### Daily check-in

One short message each in the group chat: what I finished, what I do next, what blocks me. Checkpoints on 16 and 18 December are short calls with the results table open.

---

## 10. Rules for AI assistants

You are helping one team member with their part of a graded university project. The students must understand and be able to defend everything in this repository.

1. **Read first.** Read this file and `docs/PROJECT_IDEA.md` before proposing code. Find out which track your user owns and stay inside it.
2. **Stay in your lane.** Change files only in your user's track folder, its configs and its scripts. For shared files (section 9), propose the change and let your user take it to the owner.
3. **Follow the contracts exactly.** Use `data/splits/` as given. Write predictions in the formats of section 6. Do not create your own split, label mapping or metric.
4. **Never invent.** No fabricated results, numbers, citations, dataset facts or paper claims. If you have not run it, say you have not run it. If you are not sure a paper says something, say so and tell the user where to check.
5. **Never touch the test split to make decisions.** Tune on validation only. Do not suggest picking the seed, checkpoint or threshold that looks best on test.
6. **Explain what you write.** With any non-trivial code, give a short plain-language explanation your user could repeat to an examiner: what it does, why this approach, what the main parameters mean.
7. **Keep it at undergraduate level.** Choose the simple, standard way. If you use a technique the course may not have covered, name it and explain it in three sentences. Do not add clever tricks to gain a point of accuracy.
8. **Do not write the individual review.** You may explain a paper, answer questions about it and comment on a draft the student wrote. The review text must be the student's own.
9. **Ask before adding.** New dependencies, new folders, new datasets and changes of scope need the team's agreement. Tell your user to raise it.
10. **No data, weights or secrets in Git.** Do not write code that downloads data into tracked folders or prints keys.
11. **No AI attribution in commits.** Do not add co-author trailers or "generated with" lines. How the team discloses AI use is decided with the instructor and written in the report.
12. **Report honestly.** If something failed, was skipped or is untested, say that plainly in your answer and in the pull request text.
13. **When rules conflict or are unclear, stop and ask your user.** Do not guess and do not quietly work around a rule.

### Block to paste into browser chat tools

ChatGPT, Gemini and similar tools do not read this file on their own. Paste this at the start of a chat, then attach or paste the sections you need:

```
You are helping me with my part of a graded university computer vision project
(hieroglyph detection and classification, team of 5, shared GitHub repository).
Rules you must follow:
- I own Track <A/B/C/D/E>: <model family>. Only write code for my track.
- Use the team's shared dataset files (crops.csv, pages.csv, labels.json) and
  the shared prediction format exactly as I give them. Do not invent your own
  split, labels or metrics.
- Never make up results, numbers or citations. If unsure, say so.
- Tune on the validation split only. The test split is for final numbers.
- Keep solutions simple and standard (PyTorch, scikit-learn, torchvision, timm,
  transformers, Ultralytics). Explain any code so I can explain it myself.
- Do not write my paper review for me. You may explain the paper and comment
  on my own draft.
- Do not add AI attribution or co-author lines to commit messages.
- If a request of mine conflicts with these rules, tell me before continuing.
```

---

## 11. Definition of done

**A model is done when:**

- [ ] Its config is in `configs/<track>/`.
- [ ] It trains or builds from a script, not only from a notebook.
- [ ] Prediction files for P1 (and P3 where it applies) are in `results/predictions/`, three seeds if trained.
- [ ] The scoring script runs on them without errors.
- [ ] Its owner has written the method paragraph and the "how to run" lines.
- [ ] One teammate from another track has reviewed the pull request and can explain the method.

**The project is done when:**

- [ ] The report PDF is in `docs/report/` and covers every section listed in section 1.
- [ ] Every number in the report matches a file in `results/metrics/`.
- [ ] Five individual reviews are in `docs/reviews/`.
- [ ] A fresh clone plus the README steps reproduces the demo.
- [ ] The README lists what existing code and pretrained models we used.
- [ ] Poster, slides and video are in `docs/`.

---

## 12. Short glossary

| Term | Meaning |
|---|---|
| Gardiner code | Catalogue number of a hieroglyph, a category letter plus a number, such as `G17` |
| Crop | A small image containing one sign |
| Page | A full picture containing many signs |
| Split | The division of data into train, validation and test parts |
| Group | The picture or document a crop came from; used so related crops stay in one split |
| Prototype | The average embedding of all training examples of one class |
| Embedding | The list of numbers a network produces to describe an image |
| Macro-F1 | F1 score computed per class and then averaged, so rare classes count as much as common ones |
| Balanced accuracy | Recall computed per class and then averaged |
| mAP | Mean average precision, the standard detection score |
| IoU | Intersection over union: how much two boxes overlap, from 0 to 1 |
| Frozen | A pretrained network whose weights we do not change |
