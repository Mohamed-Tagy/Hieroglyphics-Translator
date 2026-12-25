# Decision log

Newest entries at the bottom. One entry per decision: date, what was decided, why, who agreed. If an entry changes a rule in [GUIDELINES.md](../GUIDELINES.md), update that file in the same pull request.

## Team

| Track | Member | GitHub username | Compute |
|---|---|---|---|
| A, classical + unified dataset | Seifeldin Elsaadi Elsayed | seifeldin2003 | Colab or Kaggle |
| B, CNN + report | Haitham Mohamed | haithammoh22 (name in his commits) | Local GPU |
| C, metric learning + poster, slides, video | Khairy Islam Shaheen | khairyKY | Local GPU (RTX 3050, 4 GB) |
| D, transformer + scoring code | Mohamed Tagy | Mohamed-Tagy | Local GPU (12 GB laptop) |
| E, detector, pipeline + demo and glossary | Youssef Sanafawy | yousseffsanafawy | Local GPU |

## Dates

| What | Date |
|---|---|
| Data freeze (`data-v1`) | Sun 13 Dec 2026 |
| Checkpoint 1: first P1 and P2 table | Wed 16 Dec 2026 |
| Checkpoint 2: all numbers in | Fri 18 Dec 2026 |
| Code freeze, report PDF in repository | Mon 21 Dec 2026 |
| Repository and report due | Tue 22 Dec 2026 |
| Poster and presentation | to fill in |
| Two-minute video | to fill in |

## Links

| What | Link |
|---|---|
| Shared drive for data and weights | to fill in |
| Group chat | to fill in |

## Open questions

- What does each MMM style code stand for? The dataset does not say and the paper is not open access.
- What is the instructor's policy on disclosing AI assistance? Ask, then record the answer here.
- Is the repository to be renamed, given that translation is out of scope?

## Log

### 2026-12-11: Scope and organisation

- Keep the core of the submitted proposal (task, Unas data, the three classifiers, demo) and add to it. Details in [PROJECT_IDEA.md](PROJECT_IDEA.md).
- Build one unified dataset from Pyramid of Unas, MMM and MEH. Everyone uses the same splits and the same scoring code.
- Five tracks, one model family per member: classical, CNN, metric learning, transformer, detector and pipeline.
- Git workflow: short branches, pull request to `main`, one approval from another track.
- Compute: three members have NVIDIA GPUs (tracks B, C, E); two use free Colab or Kaggle (tracks A, D).
- The data from proposal reference [3] is not used, because its public availability could not be confirmed.

### 2026-12-15: Tour Guide Mode becomes a glossary

- The proposal's stretch goal (Tour Guide Mode) is kept only as a glossary: the demo shows a short description for each detected sign. No stories, no generated history, no cartouche recognition.
- Owner: Track E. File: `data/glossary.csv`. Source: `Unikemet.txt`, Unicode Character Database 16.0.0. Text is copied unchanged by a script. Rules are in [GUIDELINES.md](../GUIDELINES.md), section 5.
- Why: a generated story can contain invented history that nobody on the team can check, and cartouche photos would need their own labelled dataset.
- Not yet known: how many of our labels have a description. Check once `labels.json` exists.

### 2026-12-16: Unified dataset built (`data-v1`)

Built by the Track D member, because nothing had been pushed for the dataset by 16 December. Numbers are in `data/splits/summary.json`.

- **Unas source.** The author's original archive is used. It has the ten page pictures and the box files, so the detector can use Unas pages as planned.
- **MMM style GLH is left out.** It is a copy of the Unas crops: the same 171 classes and the same images, padded to a square. Keeping it would put the same signs in train and test.
- **MEH `Non-egypt` boxes are left out** (362 boxes). They are not hieroglyphs.
- **Size.** 36,245 signs (4,210 Unas, 11,985 MMM, 20,050 MEH), 817 classes, 66 pages (10 Unas, 56 MEH). 414 signs are `UNKNOWN`.
- **Split rule.** Never by single sign. A style with three or more documents is split by whole document. A style from one document (ABD, MED, STH, STN) is cut by reading order: 70% train, 10% validation, 20% test.
- **P3.** Train on MMM styles ABD, BIO, DEN, MED, SPL, STH, UNC (drawn, printed and font signs). Test on BAH and STN (photographed carved stone). Unas and MEH are not used in P3.
- **Remarks in MEH labels.** Uncertain signs become `UNKNOWN`. Damaged, variant and hieratic signs keep their code; the remark is in the `note` column.
- **New columns in `crops.csv`:** `page_id`, `raw_label`, `note`. GUIDELINES.md section 5 is updated.
- **Changed from the plan of 11 December:** MMM contributes 11,985 signs, not 16,015. P2 gets a group for classes with no training example (66 classes, 57 test signs).
- **Tag.** The merge commit of the dataset pull request is tagged `data-v1` (done on 16 December). Every member runs the two build commands in `data/README.md`.

### 2026-12-16: Scoring code for classifiers

Written by the Track D member. Rules are in [GUIDELINES.md](../GUIDELINES.md), section 6.

- **One command.** `python scripts/score_predictions.py` reads every prediction file and writes `results/metrics/classification_runs.csv` and `classification_summary.csv`.
- **Headline row.** `main`: test signs whose class has at least one training example. `UNKNOWN` signs are never scored.
- **Macro-F1 and balanced accuracy** average over the classes that have test signs. A class that is only predicted has no term of its own.
- **P2 groups** use the recall and F1 each class has in `main`, so the groups average back to the `main` macro-F1.
- **A wrong file gives no numbers.** A missing crop, an extra crop, a label outside `labels.json` or a bad file name stops the script.
- **Prediction file rules made exact:** P1 files hold every `split == test` row, `UNKNOWN` rows included. Model names have no underscore. `top5` starts with `pred_label`.
- **Not covered yet:** detection scores (mAP) and the end-to-end pipeline F1. The contract has no top-5 accuracy; the `top5` column is checked but not scored.

### 2026-12-17: Frozen DINOv2 features (Track D)

Written by the Track D member. Nothing is trained in this step.

- **One command.** `python scripts/extract_features.py --config configs/transformer/dinov2-small.yaml` runs every crop through the network once and saves the result in `data/processed/features/dinov2-small/` (not in Git, about 110 MB). It takes two to four minutes on a laptop GPU.
- **Network.** `facebook/dinov2-small` from Hugging Face at a fixed revision (Apache 2.0). 22.1 million weights, all frozen.
- **Preparing a crop.** Pad it to a square with its own border colour, resize to 224 x 224, scale the colours as the network expects. The preparation that ships with the model cuts out the centre of the picture, which removes the ends of long signs, so it is not used.
- **What is saved.** Two tables with one row per crop and 384 numbers per row: the summary token (`cls`) and the mean of the patch tokens (`patch_mean`). Which one the classifiers use is chosen on the validation split later.
- **All 36,245 crops are processed**, `UNKNOWN` and P3 `unused` rows included, so every protocol reads the same files.
- **TF32 is switched off.** With this GPU shortcut on, the same crop gave slightly different features in a batch of 32 than in a batch of 256 (up to 0.06 on values around 2). With it off the batch size no longer matters, and two full runs gave identical files.
- **First look, validation split only, not a result.** Give each validation sign the label of its most similar training sign. DINOv2 features: 69.8% correct. Raw pixels (32 x 32, grey): 71.7%. So for plain nearest-neighbour matching the network shows no clear advantage over pixels yet. Prototypes and the linear layer are the real test.
- **Other ways to prepare a crop were worse** in the same check: stretch 65.9%, the model's own centre cut 60.8%, 112 x 112 input 62.0%. A 448 x 448 input gave 70.6% but took about six times as long.
- **Requirements are not pinned in this step.** The versions that worked are written into `meta.json` next to the features (Python 3.14.7, torch 2.14.1, transformers 5.27.1). Pinning them for everyone could break Colab, which runs another Python version; this needs a team decision.

### 2026-12-19: Nearest-prototype classifier (Track D) and validation scoring

Written by the Track D member. Nothing is trained in this step.

- **Two models, one command each.** `python scripts/run_prototypes.py --config configs/transformer/dinov2-small-proto_p1.yaml` (one prototype per class) and the same with `dinov2-small-proto-style_p1.yaml` (one prototype per class and writing style, from the `style` column of the training rows). The test sign's own style is never used.
- **How a sign is classified.** Scale every feature to length 1, average the training features of a class (or of a class in one style), and give a new sign the class of the most similar prototype (cosine similarity). The `score` column is `(1 + cosine) / 2`.
- **Settings were chosen on validation**, before any test file was written: the `cls` table (better than `patch_mean` and than both joined), and no subtraction of the training mean (no clear gain).
- **First P1 results (test, `main`, 7,224 signs).** One prototype per class: top-1 0.363, macro-F1 0.359, balanced accuracy 0.415. One per class and style: 0.532, 0.465, 0.497. Files: `results/metrics/classification_runs.csv`.
- **Why one prototype per class is weak here.** 472 of the 751 training classes are written in two or more styles, and the average of several styles is close to none of them. On validation, 88% of its wrong answers went to a class with fewer training examples than the true class. The nearest single training sign gets 0.698 on validation where the class prototype gets 0.418.
- **MEH is the hard source** for both models (test top-1 0.292 and 0.348).
- **The score does not separate right from wrong well** (median 0.90 when right, 0.89 when wrong, one prototype per class), so it is a poor confidence threshold for the pipeline as it is.
- **Validation predictions get their own folder.** `results/predictions/validation/` holds files in the same format for the validation crops, and `python scripts/score_predictions.py --split val` scores them by the same rules into `results/metrics/validation/`. Any track may use it. The default behaviour of the scoring script is unchanged.
- **Prototypes are saved** to `models/transformer/<run>.npz` (not in Git), for the `load` / `predict` interface that comes later.

### 2026-12-19: k-nearest neighbours and a trained linear layer (Track D)

Written by the Track D member. The linear layer is the first thing in Track D that is trained. The DINOv2 network itself stays frozen.

- **Commands.** `python scripts/run_knn.py --config configs/transformer/dinov2-small-knn_p1.yaml` and `python scripts/run_linear.py --config configs/transformer/dinov2-small-linear_p1.yaml`, each also with a `_p3` config.
- **k-NN.** A sign gets the class that wins the vote of its `k` most similar training signs (cosine similarity). `k = 1` was chosen: on P1 validation it has the best macro-F1 (0.672). Larger `k` lowers macro-F1 steadily (0.59 at `k = 5`, 0.18 at `k = 50` with one vote each), because rare classes are outvoted. With `k = 1` the `score` column is always 1.
- **Linear layer.** One layer from the 384 feature numbers to one output per class, trained with cross-entropy and AdamW for 60 epochs, learning rate 0.01, batches of 256, no weight decay, on a CPU. Three seeds. The `score` column is the probability of the predicted class.
- **How the settings were chosen.** On P1 validation, by macro-F1: three learning rates, with and without standardising the features, three weight decays, two kinds of class weights. Class weights did not help. The same settings are used for P3.
- **A shared seed helper**, `hieroglyph.utils.seed.set_seed`, as section 8 of the guidelines asks. Any track may use it.
- **P1 results (test, `main`, 7,224 signs).** k-NN: top-1 0.632, macro-F1 0.516, balanced accuracy 0.504. Linear layer, mean of three seeds: 0.743, 0.572, 0.552 (standard deviation of top-1: 0.001).
- **P3 results (test, 1,214 carved-stone signs, trained on drawn and printed styles).** k-NN: 0.247, 0.086, 0.100. Linear layer: 0.303, 0.112, 0.124. On P3 validation, which holds the training styles, the same models get top-1 0.859 and 0.888. So a frozen DINOv2 does not carry over from drawn signs to carved stone.
- **The linear layer is weaker than k-NN on the rarest classes.** Classes with one training example: 0 of 32 test signs right, against 2 of 32 for k-NN.
- **The probability of the linear layer is a usable confidence** on P1: answers above 0.9 are 53% of the test signs and 96% of them are right.
- **Shared code of Track D** moved to `classification/transformer/common.py` (reading a config, picking rows of a split, writing prediction files). The prototype results are unchanged by this.

### 2026-12-20: Siamese MobileNetV2 with nearest prototype (Track C)

Written by the Track C member. Scores are from `python scripts/score_predictions.py`; files in `results/metrics/`.

- **One command per run.** `python scripts/train_siamese.py --config configs/metric/siamese-mnv2_<p1|p3>_seed<0|1|2>.yaml`. About 15 to 20 minutes per run on a 4 GB laptop GPU. Weights go to `models/metric/` (not in Git).
- **Method.** MobileNetV2 with ImageNet weights, its classifier removed, one fully connected layer to a 256-number embedding, scaled to length 1. Trained on pairs of crops (half same sign, half different) with a contrastive loss on cosine similarity: a same-sign pair is pulled towards similarity 1, a different-sign pair is pushed below the margin 0.5. Then the training embeddings of each class are averaged into a prototype and a sign gets the class of the nearest one, with Track D's prototype code, so C and D differ only in where the embedding comes from.
- **Two models from each run.** `siamese-mnv2`: one prototype per class. `siamese-mnv2-style`: one per class and writing style, as Track D's `-style` model. No extra training.
- **Crops** are padded to a square with their border colour (Track D's padding) and resized to 128 x 128, once, into `data/interim/metric_crops_128.npy`. Training crops get a small random change on the GPU: rotation up to 8 degrees, zoom 0.9 to 1.1, shift up to 5%, brightness and contrast 0.7 to 1.3, grey for one crop in five.
- **Settings chosen on validation only** (P1, seed 0, 6 epochs, configs in `configs/metric/study/`). Validation macro-F1: embedding 64 / 128 / 256 at margin 0.5: 0.484 / 0.476 / 0.489; margin 0.3 / 0.5 / 0.7 at embedding 128: 0.485 / 0.476 / 0.477. All within about one point, so neither setting matters much here. The best, embedding 256 and margin 0.5, was used. Fixed without tuning: Adam, learning rate 0.0001, 64 pairs per step, 24,000 pairs per epoch, 20 epochs. The epoch with the best validation macro-F1 is kept (16 to 20 in the six runs).
- **P1 results (test, `main`, 7,224 signs, mean ± std over 3 seeds).** One prototype per class: top-1 0.659 ± 0.003, macro-F1 0.405 ± 0.006, balanced accuracy 0.471 ± 0.001. One per class and style: 0.686 ± 0.006, 0.415 ± 0.006, 0.489 ± 0.004.
- **Against Track D.** Much higher top-1 (0.686 against 0.532 for D's best), and much better on MEH (top-1 0.619 against 0.348). But lower macro-F1 (0.415 against 0.465): D is better on classes with 2 to 5 training signs (macro-F1 0.526 against 0.349 for C-style). Likely reason, unverified: pairs are drawn uniformly over crops, so frequent classes dominate training. Class-balanced pair sampling is the obvious next step.
- **Training removes most of the style problem of single prototypes.** For D, one prototype per class loses 0.106 macro-F1 against one per style; for C it loses only 0.010. The contrastive loss pulls the styles of a class together.
- **P3 results (test, `main`, 1,214 signs, 3 seeds).** One prototype per class: top-1 0.207 ± 0.032, macro-F1 0.108 ± 0.012. Per style: 0.220 ± 0.039, 0.115 ± 0.027. BAH is the harder test style (top-1 0.069) and STN the easier (0.265). On validation, which shares the training styles, macro-F1 is about 0.81, so the drop from drawn and printed signs to photographed carved stone is large.
- **Classifier interface.** `SiameseClassifier().load(models/metric/<run>.pt).predict(images)` in `src/hieroglyph/classification/metric/siamese.py`. On 200 test crops it agrees with the prediction file on 199 (the CPU computes in full precision, the GPU run in half precision, which can flip near-ties).
- **Not done:** k-NN or a linear layer on the Siamese embedding, class-balanced pair sampling, a different backbone. `results/predictions/` and `results/metrics/` are in `.gitignore` since the Track E merge, although GUIDELINES.md section 6 keeps them in Git; these files were added with `git add -f`. The team should remove those two lines.

### 2026-12-20: P3 for the prototype models, and the classifier interface (Track D)

Written by the Track D member. Nothing is trained in this step.

- **P3 files for the two prototype models**, with the settings of P1: `configs/transformer/dinov2-small-proto_p3.yaml` and `dinov2-small-proto-style_p3.yaml`. Every Track D model now has P1 and P3 files.
- **P3 results (test, `main`, 1,214 carved-stone signs).** One prototype per class: top-1 0.301, macro-F1 0.118, balanced accuracy 0.129. One per class and style: 0.213, 0.086, 0.102.
- **The order of the two prototype models turns around on P3.** On P1 the style prototypes are far better (top-1 0.532 against 0.363). On P3 the single prototype is better (0.301 against 0.213), and it has the highest P3 macro-F1 of all Track D models. An average over several drawn styles is less tied to any one of them, which helps when the test style is new.
- **Classifier interface** (section 6 of the guidelines): `DinoClassifier().load(checkpoint).predict(images)` in `src/hieroglyph/classification/transformer/classifier.py`. It accepts the trained linear layer (`.pt`) or prototypes (`.npz`). The checkpoint carries the settings of its features, so an image is prepared exactly as the training crops were.
- **Suggested default for the pipeline and the demo:** `models/transformer/d_dinov2-small-linear_p1_seed0.pt`. It is the most accurate Track D model on P1 and its score is a usable confidence.
- **Checked against the prediction files.** On 1,000 random P1 test crops the class gives the same label as the committed prediction file for all 1,000, for the linear layer and for both prototype models (largest score difference 0.0000005).
- **Speed** on the laptop: about 300 crops per second on the GPU in batches, 7.5 ms for a single crop, 23 ms per crop on the CPU.
- **k-NN is not offered through the interface.** It has no checkpoint; it needs the features of every training sign.
- **Checkpoints are not in Git.** They are written by the run scripts, or shared through the team's drive.

### 2026-12-20: End-to-end pipeline score (shared scoring code, Track D)

Written by the Track D member. The four choices below were made by the Track D member on 20 December and still need the team's agreement, because they add to the prediction contract.

- **What was added.** `src/hieroglyph/evaluation/pipeline.py` scores pipeline files (`pipe_<detector>_<classifier>.json`), and `scripts/score_predictions.py` writes the result to `results/metrics/pipeline_runs.csv` (validation: `results/metrics/validation/`). Section 6 of the guidelines has the rules.
- **Pairing: overlap first, then the code.** Boxes are paired one to one at IoU 0.5 or more with Track E's `match_predictions_to_gt`, without looking at codes. A pair counts as correct only if the code is right. The repository has one pairing rule, and the table can split the error into detector misses and classifier mistakes.
- **True boxes that cannot be labelled are ignored.** `UNKNOWN` boxes and boxes of a class with no P1 training example (122 of the 4,820 true boxes on the 15 test pages) are neither misses nor, when a predicted box lands on one, false alarms. This matches the `main` group of the classifier scores.
- **The file is scored as written.** The pipeline applies its score threshold before writing, and chooses it on the validation pages.
- **Detection mAP stays with Track E's evaluator** (`src/hieroglyph/detection/coco_eval.py`). The shared scoring script does not repeat it.
- **File names.** `<detector>` and `<classifier>` have no underscore, so the two names can be told apart.
- **A first pipeline file**, to have a real number and to prove the scorer on real boxes: Track A's contour boxes (`det_contour_baseline-*.json`) labelled by Track D's linear layer of seed 0, made by `scripts/run_pipeline.py` with `configs/transformer/pipe_contour-baseline_dinov2-small-linear.yaml`. The score threshold 0.70 was chosen on the validation pages from 0.30 to 0.80 in steps of 0.05 (validation F1 0.336).
- **Result (15 test pages, 4,698 scored true boxes).** 2,934 predicted boxes, 995 correct: precision 0.339, recall 0.212, **end-to-end F1 0.261**. The detector alone has F1 0.349, and 74.6% of the paired boxes get the right code. Per source: Unas (2 pages) F1 0.491, MEH (13 pages) F1 0.216.
- **Most of the loss is in finding the signs, not in naming them.** The contour finder pairs only 28% of the true boxes. This is a baseline detector; the YOLO pipeline file is Track E's to write, with the same script or their own.
- **Checks.** A file made of the true boxes with the true codes scores exactly 1.0. An independent recount of the real file (numpy and scipy, no project code) gives the same counts, and so does pairing greedily by score. Boxes cut from MEH pages are pixel-identical to the dataset crops (4,005 of 4,005); Unas crops are the source's own files and differ slightly from a cut of the page (369 of 815 identical), which changes 38 of 4,820 labels.

### 2026-12-21: Results table, example figure, and tests that depend on the machine

Written by the Track D member, to get `main` ready for the demo, the poster and the report.

- **Results table.** `src/hieroglyph/evaluation/results_table.py` formats `results/metrics/classification_summary.csv` into one table of every model of every track (group `main`, P1 and P3, mean and spread over seeds). It computes no score. `scripts/make_results_assets.py` writes it as Markdown and LaTeX to `results/figures/`, together with a figure of right and wrong answers of the DINOv2 linear layer (seed 0, examples drawn at random with a fixed seed). Run the script again whenever new prediction files are scored.
- **Three test changes in other tracks' test files**, none in their code. (1) `tests/test_classical.py` built a 16-bit test image with `Image.fromarray(..., mode="I;16")`, which Pillow 13 refuses; without the argument the image has the same mode on every Pillow version. (2) Five tests in `tests/test_eval_test_frozen.py` can only pass on a machine that holds the trained YOLO checkpoints, because the script checks for them first; they are now skipped where the checkpoints are missing. (3) One test in `tests/test_gt_mapping.py` reads the built dataset and is skipped where it is missing. On a machine with data and checkpoints all of them still run.
- **README.** New sections: how to make the table and figures, the chain from a picture to labelled signs with code on `main` (contour sign finder, then the DINOv2 linear layer), and the list of existing code and pretrained models. The code block in the README was run as written.
- **Checks.** A fresh clone without data or weights: every test passes or is skipped, and the scoring script rebuilds the committed score tables unchanged.

### 2026-12-21: Track B, fine-tuned ResNet-50 (completed by the Track D member)

The Track B member wrote the model, the data code, the training and prediction scripts and ran seed 0 (branch `b-cnn`, 18 to 20 December). He is ill. The Track D member finished the work on 21 December on branch `b/resnet50-complete`, which keeps his commits. He should read this entry and the code before the poster session, because he will be asked about it.

- **Method.** ResNet-50 with ImageNet weights from torchvision (`IMAGENET1K_V2`). The last layer is replaced by one output per class, and all 25 million weights are trained on our crops (fine-tuning). Input: the crop is padded to a square with its border colour (Track D's function) and resized to 224 x 224. Training crops are flipped left to right half of the time and turned by up to 15 degrees. Loss: plain cross-entropy. AdamW, learning rate 0.0003, weight decay 0.01, batch size 64, 8 epochs. The weights of the epoch with the best validation accuracy are kept. Seeds 0, 1, 2.
- **P3 class list: changed, and why.** The first version gave the network one output for each code that occurs in P3 train and in P3 test (192). That uses the test rows to decide what the network can answer, which rule 2 forbids and which no other track does. The class list is now every code of the P3 training rows (516), and no training row is ignored. A test in `tests/test_cnn.py` fails on the old behaviour. The old P3 file (top-1 0.396) is replaced.
- **Settings chosen on validation.** One seed (0), P1, validation rows only, scored with the shared script (`--split val`, group `main`, 4,182 signs). The rule, fixed before the trials: keep the setting with the highest macro-F1.

  | Trial (config in `configs/cnn/trials/`) | Class weights | Resize | Flip | Top-1 | Macro-F1 | Bal. acc. |
  |---|---|---|---|---:|---:|---:|
  | `resnet50-invw` (the first version) | one over the count | stretch | yes | 0.605 | 0.579 | 0.669 |
  | `resnet50-sqrtw` | one over the root of the count | stretch | yes | 0.816 | 0.737 | 0.773 |
  | `resnet50-now` | none | stretch | yes | 0.845 | 0.768 | 0.800 |
  | `resnet50-now-noflip` | none | stretch | no | 0.836 | 0.748 | 0.773 |
  | `resnet50-now-pad` (kept) | none | pad | yes | 0.865 | 0.785 | 0.809 |

  The class weights are the large effect. With one over the count, the weight of a one-example class was 1,892 times the weight of the largest class, and the cap of 50 in the config never applied (the largest weight after scaling was 2.54), so 3.7% of the training rows carried 49% of the loss. Without weights the network is better on every group, the rare ones included. The differences for padding (+0.017 macro-F1) and for the flip (-0.020 without it) come from one seed and are about as large as the spread between seeds of the final model on validation (macro-F1 0.785, 0.780, 0.750), so they are weak evidence. The P3 model uses the settings chosen on P1; nothing was tuned on P3.
- **Results on the test split**, mean and standard deviation of three seeds, group `main`:

  | Protocol | Signs | Classes | Top-1 | Macro-F1 | Bal. acc. |
  |---|---:|---:|---:|---:|---:|
  | P1 | 7,224 | 512 | 0.815 ± 0.005 | 0.669 ± 0.016 | 0.673 ± 0.010 |
  | P3 | 1,214 | 192 | 0.368 ± 0.005 | 0.191 ± 0.008 | 0.203 ± 0.003 |

  P1 per source (top-1): Unas 0.944, MMM 0.859, MEH 0.761. P1 by training examples per class (top-1): one 0.083, 2 to 5: 0.517, 6 to 20: 0.621, more than 20: 0.849. P3 per test style (top-1): BAH 0.163, STN 0.454. On both protocols this is the highest top-1 and macro-F1 of the four tracks with classifiers; it is not the best everywhere: on classes with 2 to 5 training examples HOG + SVM is slightly higher on P1 (top-1 0.535 against 0.517), and on classes with one training example the Siamese models are higher (0.115 and 0.167 against 0.083, on 32 signs).
- **Reproduction of the first version.** Before any change of settings, the first recipe was run again with seed 0. The member's own test file has top-1 0.510 on the known test rows; the rerun on another machine has 0.573, and the two agree on 54% of the rows. That recipe varies strongly from run to run. This was a check of the code, not a choice: no setting was chosen from a test number.
- **New pieces.** `ResNetClassifier` with `load` and `predict` (`src/hieroglyph/classification/cnn/classifier.py`). `--seed` on both scripts. `predict_cnn.py --split val`. A `.meta.json` beside each prediction file with the settings, the epoch kept and the validation accuracy of every epoch. 27 tests.
- **Checks.** All 17 Track B files (6 test, 11 validation) pass the format rules. Training twice with the same seed and settings gives a byte-identical prediction file. The `load` / `predict` class gives the same label as the prediction file on 600 of 600 test crops. On P3, 12% to 16% of the answers are classes that do not occur in the test set, as for the other tracks; before the change it was 0%.
- **Not done.** Glyphnet, the second model listed for Track B, is not implemented. The team has to decide whether to drop it; with the deadline on 22 December this entry proposes to drop it and to say so in the report. No pipeline file uses the CNN yet. The flip turns a sign into its mirror image, and at least one pair of codes (D54 and D55) differs only by direction; the flip was kept because it scored higher on validation, with the weak evidence noted above. Eight epochs were not tuned; validation accuracy was still rising at the last epoch in some runs.

### 2026-12-21: Track D, fine-tuned DINOv2, and confusion tables

Written by the Track D member on the day of the code freeze. **This widens Track D.** GUIDELINES.md describes it as a frozen DINOv2, and section 10 asks that a change of scope is agreed by the team. The frozen models are unchanged and keep their rows; the fine-tuned model is one more row. If the team agrees, the Track D line of the table in GUIDELINES.md section 3 should gain "fine-tuned DINOv2"; this pull request does not edit that file.

- **Why.** With the first results the fine-tuned CNN was ahead of the frozen transformer, and nobody could say whether that came from the network or from the fact that only the CNN was trained on signs. The report draft listed "fine-tune DINOv2" as future work. This model answers the question.
- **Method.** The same network (DINOv2 ViT-S/14, `facebook/dinov2-small` at the same revision) with the same head as the frozen linear model: the summary token scaled to length 1, then one linear layer. Now all weights are trained. Training starts from the linear layer of `scripts/run_linear.py` for the same protocol and seed, so that the first steps do not send large errors into the pretrained weights; with 32-bit numbers the model before training has exactly the validation scores of the frozen linear model (top-1 0.7956, macro-F1 0.7271). AdamW, learning rate 0.00005 for the network and 0.001 for the layer, weight decay 0.05, batch size 64, 16 epochs, one epoch of warm-up and then a cosine fall of the learning rate, label smoothing 0.1, gradients cut at length 1, 16-bit numbers inside the network on the GPU. Training crops are turned by up to 10 degrees, shifted by up to 6%, zoomed between 0.88 and 1.12 and changed in brightness and contrast by up to 25%. There is no mirror flip, because some codes differ only by direction. After every epoch the validation signs are scored with the shared scoring code, and the epoch with the highest validation macro-F1 is kept (P1: epochs 15, 15, 12 for seeds 0, 1, 2; P3: 14, 12, 16). Seeds 0, 1, 2. About 16 minutes per seed for P1 and 6 for P3 on a 12 GB laptop GPU, validation after every epoch included; writing the prediction files adds about a minute.
- **Settings chosen on validation.** One trial, seed 0, P1 validation rows only (group `main`, 4,182 signs), rule: keep the higher macro-F1.

  | Config | Epochs | Network learning rate | Label smoothing | Top-1 | Macro-F1 |
  |---|---:|---:|---:|---:|---:|
  | `configs/transformer/trials/dinov2-small-ft-short_p1.yaml` | 10 | 0.00002 | 0 | 0.896 | 0.820 |
  | `configs/transformer/dinov2-small-ft_p1.yaml` (kept) | 16 | 0.00005 | 0.1 | 0.905 | 0.832 |

  The difference is about 0.01 macro-F1. It rests on one seed of the trial, but it is larger than the differences between the three seeds of the kept setting on validation (macro-F1 0.832, 0.836 and 0.832), and the kept setting is also ahead on top-1. The learning rates, the augmentation and the other settings were not searched one by one. P3 uses the P1 settings; nothing was tuned on P3 rows.
- **Results on the test split**, mean and standard deviation of three seeds, group `main`:

  | Protocol | Signs | Classes | Top-1 | Macro-F1 | Bal. acc. |
  |---|---:|---:|---:|---:|---:|
  | P1 | 7,224 | 512 | 0.863 ± 0.001 | 0.738 ± 0.003 | 0.738 ± 0.001 |
  | P3 | 1,214 | 192 | 0.588 ± 0.003 | 0.363 ± 0.011 | 0.380 ± 0.011 |

  For comparison (top-1 on P1 and P3): frozen DINOv2 with the linear layer 0.743 and 0.303; fine-tuned ResNet-50 0.815 and 0.368. P1 per source (top-1): Unas 0.969, MMM 0.897, MEH 0.820. P1 by training examples per class (top-1): one: 0.083, 2 to 5: 0.578, 6 to 20: 0.694, more than 20: 0.895. P3 per test style (top-1): BAH 0.397, STN 0.669.
- **What it says.** Trained on the signs, the transformer is the best classifier of the project on both protocols and in every group of the scoring script except the one-example classes, where the Siamese models are higher (0.115 and 0.167 against 0.083, on 32 signs). So the weak result of the frozen DINOv2 came from not adapting it. Two things do not change: a class with one training example is still almost never recognised, and the unseen style is still far below the standard split. The comparison with the ResNet-50 is not a controlled one: the two recipes differ in epochs, schedule, augmentation and label smoothing.
- **What was looked at before these runs.** Earlier on the same day the Track D member tried fine-tuning in private runs outside the repository (seed 0: the short setting, the kept setting, and the kept setting on the larger ViT-B network). In those runs the epoch was chosen on validation and then the test split was scored once per model. No setting was chosen from a test number, but the decision to add the model was made after seeing that it did well on test, and rule 2 asks that this is said. Every number in this repository comes from new runs of the committed code.
- **Confusion tables.** New shared code, `src/hieroglyph/evaluation/confusion.py`: the confusion table of a prediction file by Gardiner category (the letter of the code) and for a list of signs, and the most frequent mistakes. `scripts/make_results_assets.py` draws them for seed 0 of the fine-tuned model and writes the counts next to the figures in `results/figures/`. P1: 7,224 test signs, 6,543 get a sign of the right category, and 298 of the 979 wrong answers stay inside the right category. P3: 846 of 1,214 in the right category, 129 of 497 wrong answers inside it. The most frequent mistakes are in `results/figures/confusion_pairs.md`.
- **New pieces.** `FineTunedDinoClassifier` with `load` and `predict` (section 6 interface). `scripts/finetune_dinov2.py` with `--seed` and `--validation-only`. 18 tests for the fine-tuning code and 9 for the confusion tables; a small stand-in network replaces DINOv2 in the tests.
- **Checks.** All 13 prediction files of the new model (test and validation) hold exactly the expected crops. The `load` / `predict` class gives the label of the prediction file on 600 of 600 test crops for P1 and 599 of 600 for P3; the one difference is a near-tie between two classes (likely cause, not tested: the batch size differs, and with 16-bit numbers that changes the last digits). The score tables only gained rows: no existing row changed. With 16-bit numbers the model before training scores top-1 0.7948 on validation instead of 0.7956, so half precision moves scores in the third decimal.
- **Not done.** A byte-identical repeat of a run was not tested; with 16-bit numbers on a GPU it is not expected. No pipeline file uses the fine-tuned model. The larger ViT-B network was tried privately and is not added, because the guidelines ask for small models.

### 2026-12-21: Team report draft in docs/report

Assembled by the Track D member, because the Track B member, who owns the report, is ill. It is a draft for the team to check, not the final version.

- **What is there.** `docs/report/report.pdf` (15 pages, IEEE conference layout), its source `report.tex`, the figures that are not already in `results/`, a script that draws them (`make_figures.py`) and a script that checks every decimal number of the text against the committed result files (`check_numbers.py`; it reports none untraced). `docs/report/README.md` says where each figure comes from and how to build the PDF.
- **Written for the other tracks.** The paragraphs about the models of Tracks A, B, C and E were written from the code, the configs and this log, not by the members. Each member has to read and correct their part.
- **Unverified.** The references to standard methods and libraries and to Gardiner's grammar were written from memory and are not yet checked against the publications. The affiliation line and the spelling of the names (taken from Git) are not confirmed.
- **What it says that is not done.** Glyphnet is not implemented. The demo application and the glossary are not in the repository. Only one pipeline is scored end to end, with the contour sign finder and the frozen linear layer. The YOLO test numbers come from Track E's own evaluation files in `results/phase5/recovery/`.
- **Depends on** the pull request with the fine-tuned DINOv2 and the confusion tables: the report reads its table and three figures from `results/figures/`.

### 2026-12-22: One model file in Git, as an exception

Decided by the Track D member, who owns the repository. **This is an exception to rule 6 of GUIDELINES.md (no model weights in Git)**, made so that the member who builds the demo can get the classifier without training it. This log has no link to a shared drive for weights.

- **What.** `models/track-d-demo-model.zip` (79 MB), force-added past `.gitignore`. It holds the fine-tuned DINOv2 checkpoint of P1, seed 0 (`d_dinov2-small-ft_p1_seed0.pt`, the file written by `scripts/finetune_dinov2.py`), `class_mapping.json` (output number to Gardiner code, 751 classes), `preprocessing.json`, the project's `labels.json`, a README and `check.json` with the size and SHA-256 of the checkpoint.
- **Checked.** Loaded with `FineTunedDinoClassifier`, the packaged checkpoint gives the label of `results/predictions/d_dinov2-small-ft_p1_seed0.csv` on 199 of 200 test crops drawn at random.
- **Cost.** The repository grows from about 24 MB to about 100 MB, and the file stays in the history even if it is deleted later. No other weights are added, and the rule stands for everything else.

### 2026-12-22: State of the repository on the due date

Written by the Track D member after reading what was merged on 22 December (pull requests 20 to 27, 30 and 31). It records what is new, where the repository now differs from GUIDELINES.md, and what is not done. Where this entry and GUIDELINES.md disagree, this entry holds.

**New on `main`.**

- **The chain as one function (Track E).** `src/hieroglyph/pipeline/e2e.py` and `scripts/run_pipeline_e2e.py`: every box of a sign finder is cut out and named, one row per box. Two classifiers are connected through small adapters, both from seed 0 of P1: HOG + SVM (`classical_hog_adapter.py`) and the fine-tuned DINOv2 (`fine_tuned_adapter.py`). On the committed YOLO boxes of the validation pages it named 12,681 of 12,682 boxes with either classifier (`results/track_a/PHASE6_FINAL_REPORT.md`, `results/track_d/PHASE4_FINAL_REPORT.md`). Pull request 31 added a validation comparison of the two classifiers on these boxes (`results/final/VALIDATION_COMPARISON.md`): of 2,457 true signs, 1,565 have a box, and the chain names 856 of them correctly with HOG + SVM and 1,289 with the fine-tuned DINOv2.
- **Demo server (Track A).** `backend/`, a FastAPI service around that function. **This is a new top-level folder**; section 4 of GUIDELINES.md does not list it.
- **Phone app (Track A, screen design by Track C).** `app/`, a Flutter app named Kemet.
- **Sign descriptions.** `backend/build_glossary.py` copies them from `Unikemet.txt` of Unicode 16.0.0: 817 rows, 757 codes found in the file, 730 with a description (`backend/VERIFICATION.md`). **Different from section 5 of GUIDELINES.md:** `data/glossary.csv` is not in Git and the raw file is not in `data/raw/unicode/`; each user builds the table on their own machine with the command in `backend/README.md`. The rules on the text itself are kept: copied unchanged, nothing written or generated, missing entries stay visible, shown as a description and not as a translation.

**Model files in Git.** Rule 6 of GUIDELINES.md (no weights in Git) now has these exceptions, all made so that the demo runs from a clone:

- `models/classical/`: the six HOG + SVM models and the eight naive baselines of Track A (14 files, 7 MB each or less).
- `models/track-d-demo-model.zip` (entry above) and, unpacked next to it, its notes and class mapping without the checkpoint.
- `models/yolo/`: training curves, settings and example pictures of five YOLO runs. **The YOLO weights are not in Git** (`*.pt` is still ignored), and this log still has no link to a shared drive.
- Commit `d00bf9c` removed the line `models/*` from `.gitignore` to add these files. From then on a plain `git add .` would also have picked up every other file in `models/` on a member's machine. The line is back, with exceptions for the three paths above.

**Report.** `docs/report/report.pdf` (16 pages) now has Section III-F on the chain, the server, the app and the sign descriptions, with a figure; the passages that said the demo and the glossary were missing are corrected; the README, the existing-code tables and the commands are updated. References [1] and [9] to [21] were compared with publisher, proceedings or catalogue records on 22 December; the entry for Gardiner's grammar was corrected. `docs/report/check_numbers.py` finds every number of the report in a committed file.

**Not done on this date.**

- **Reviews:** one of five is in `docs/reviews/` (Track D).
- **Poster and video:** `docs/poster/` and `docs/video/` are empty. **Slides:** in pull request 29, not merged.
- **Chain with YOLO boxes:** it has validation counts only, from Track E's own script and without a threshold on the boxes. There is no pipeline file in the scored format for it and no test number. The note next to the committed YOLO box file says it was made with the first training recipe (`yolo26s_baseline_seed0`, size 512), while the comparison calls the boxes those of the frozen detector; this is not resolved here. The weights of the final detector are not in the repository. The only end-to-end score is still the contour finder with the DINOv2 linear layer (F1 0.261).
- **Demo with YOLO:** the server offers YOLO only when the seed-1 checkpoint is on the machine; no such request is recorded. No run of the app on a phone is recorded either.
- **Glyphnet** was planned for Track B and not built.
- **Report paragraphs** about Tracks A, B, C and E and about the demo were written from the code and the notes in the repository; the members have not confirmed them.
- **GUIDELINES.md** is unchanged: its Track D line still says "frozen", and its folder tree has no `backend/`.

### 2026-12-22: More chains scored end to end

Done by the Track D member, who owns the scoring code and `scripts/run_pipeline.py`.

- **Why.** Until now one chain had a score: contour boxes named by the DINOv2 linear layer. The report said that the detector, not the classifier, limits the system, but no number showed what a better classifier does on the same boxes, and the chain with YOLO boxes had only Track E's counts without a threshold.
- **Code.** A pipeline config can now name its classifier with `classifier_kind`: `linear` (the default, so the old config is unchanged), `finetuned` or `hog-svm`. All three have `load` and `predict`. A config must have a detector file for the validation pages; one without a file for the test pages is run on the validation pages only. Six new tests in `tests/test_transformer_pipeline_file.py`.
- **Configs.** `configs/transformer/pipe_contour-baseline_dinov2-small-ft.yaml` and `pipe_contour-baseline_hog-svm.yaml` (validation and test pages), and `pipe_yolo26s-baseline_dinov2-small-ft.yaml`, `pipe_yolo26s-baseline_hog-svm.yaml`, `pipe_yolo26s-baseline_dinov2-small-linear.yaml` (validation pages only). Every classifier is the model of seed 0 of P1.
- **Thresholds.** Contour boxes: 0.70, the value chosen on the validation pages for the chain with the linear layer. It was not chosen again for the other classifiers. YOLO boxes: 0.25, the working confidence of Track E's detector and the value of the demo server. It was not chosen on these pages.
- **Test pages.** Two new files were written and scored for the test pages (contour boxes with the fine-tuned DINOv2 and with HOG + SVM). No setting was chosen from them.
- **Result, test pages (15 pages, 4,698 scored true boxes), contour boxes.** End-to-end F1 0.242 with HOG + SVM, 0.261 with the linear layer, 0.303 with the fine-tuned DINOv2 (precision 0.395, recall 0.246). The boxes are the same for the three, so the detector finds 28.4% of the true boxes in each case, and with a classifier that never erred the F1 would be 0.349. The share of paired boxes with the right code is 0.692, 0.746 and 0.869.
- **Result, validation pages (10 pages, 2,384 scored true boxes).** Contour boxes: F1 0.322, 0.336, 0.388 in the same order. YOLO boxes at 0.25: 0.274, 0.332, 0.393. The YOLO boxes reach 47.5% of the true boxes against 40.6%, but 41.5% of them sit on a true box against 46.0%.
- **The committed file of YOLO boxes is from an early run.** `results/predictions/det_yolo26s_unsliced-val.json` was written with the weights `yolo26s_baseline_seed0` at size 512 (its note). `python scripts/eval_detection.py results/predictions/det_yolo26s_unsliced-val.json --split val` gives it AP50 0.380 on the validation pages; the final recipe has 0.706. The output is kept in `results/metrics/validation/det_yolo26s_unsliced-val.metrics.json`; it holds two local folder paths, left as the evaluator wrote them. So the YOLO rows above, and Track E's counts in `results/final/`, do not show what the final detector can do.
- **Report.** `docs/report/report.pdf` (still 16 pages): the section on the whole pipeline is rewritten around a table of the nine scored rows; the conclusion, the limits, the future work, the commands and the list of sources follow. The paragraph on the phone app now says what the app does when something goes wrong, and that its tests in `app/test/` were not run for the report.
- **`.gitignore`** lists `results/predictions/` and `results/metrics/`, so a new result file is only added with `git add -f`. This was left as it is.
- **Still not done.** No chain with YOLO has a test score: there are no YOLO boxes for the test pages and no YOLO weights in the repository. No chain uses the boxes of the final detector. The video is missing. The slides and the poster are in pull request 29, not merged. One of five reviews is in `docs/reviews/`.

### 2026-12-25: Two chains taken off the test pages

Decided by the Track D member, who owns the scoring code and `scripts/run_pipeline.py`. This replaces two points of the entry of 2026-12-22 above ("Test pages" and "Result, test pages"); the rest of that entry stands.

- **What.** The chains of contour boxes with the fine-tuned DINOv2 and with HOG + SVM are now run and reported on the validation pages only. Their files for the test pages (`results/predictions/pipe_contour-baseline_dinov2-small-ft.json`, `pipe_contour-baseline_hog-svm.json` and the two notes) are removed. Their configs no longer name a detector file for the test pages, so `scripts/run_pipeline.py` writes only the validation file. `results/metrics/pipeline_runs.csv` was written again by `scripts/score_predictions.py` and holds one chain: contour boxes with the DINOv2 linear layer (F1 0.261).
- **Why.** The test pages are for final numbers (rule 2 of GUIDELINES.md). The chain with the linear layer was scored on them first, with its threshold chosen on the validation pages; the two others were added on the due date. Both had been run once on the test pages and nothing was chosen from the result. Their test scores stay readable in the entry above and in the history of Git; the report and the README no longer use them.
- **Report.** `docs/report/report.pdf`: the table of chains has one test row and six validation rows. The three classifiers are compared on the same contour boxes of the validation pages (F1 0.322, 0.336, 0.388). The report does not mention the two runs on the test pages; this entry is their record.
- **Left as written.** The notes of the two chains in `results/predictions/validation/` (`.meta.json`) still list a detector file for the test pages, as their configs did when they were run. The validation files were not written again.
