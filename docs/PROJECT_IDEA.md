# Project idea: critique and enhanced plan

CSE 429 (Computer Vision and Pattern Recognition), Fall 2026. Project type: **Review and implement**. Team of 5. Repository and report due **22 December 2026**.

Part 1 attacks the idea in the submitted proposal and lists its weak points. Part 2 is the enhanced plan that fixes them. The team agreed the main shape of Part 2 on 11 December 2026: keep the core of the proposal and add to it, build one unified dataset for everyone, and give each member one model family.

Facts about papers and datasets were checked on 2026-12-11. Items we could not confirm are marked **unverified**.

---

## The idea in one paragraph

Given a picture of a hieroglyphic inscription, draw a box around every sign and label it with its Gardiner code (the standard catalogue number, such as `G17` for the owl). Five model families are trained and tested on the same data with the same splits and the same scoring code. We ask one question: **when a sign has very few training examples, or is written in a different style, which kind of model holds up best: a classical one, a trained CNN, a metric-learning network, or a pretrained transformer used without training?**

---

## Part 1: What is weak in the submitted proposal

Ordered by how much each problem would hurt the grade.

### 1. The main question has already been answered by reference [1]

The proposal compares HOG + SVM, a fine-tuned CNN and metric learning, and asks which copes best with rare signs. Reference [1] (the OCR-PT-CT paper) runs exactly this three-way comparison and reports the answer: metric learning wins, and the gap grows when classes are rare.

| Setting in [1] (balanced accuracy) | Metric learning | Fine-tuned CNN | HOG + SVM |
|---|---:|---:|---:|
| 140 classes, random 15% test split | 97.70% | 96.20% | 93.50% |
| 140 classes, 10 held-out pages | 93.5% | 84.20% | 88.43% |
| 222 classes, random 15% test split | 95.90% | 74.55% | 89.64% |
| 222 classes, 10 held-out pages | 88.9% | 58.75% | 78.81% |

If we only repeat this, the result is predictable and an examiner can say "the paper already told you that".

Two smaller points from the same paper:

- The proposal quotes "97.70% against 93.87% for MobileNet". The 93.87% figure is in the abstract; the results table gives 96.20% for the CNN on the same split. Quote the table, and always say which test set a number comes from.
- The paper's images are hand-copied book editions (ink drawings), not photos of stone. Its numbers do not transfer to carved walls.

**Fix:** keep the three methods as a reproduction of [1], then add what [1] did not test: a pretrained transformer used without training, and a controlled test across writing styles.

### 2. The stated input does not match the data

The proposal says the input is "a photo of an inscribed wall or stela". The Pyramid of Unas dataset is ten black-and-white book plates (Piankoff, 1955) from a single tomb. A model trained on it has never seen colour, paint, shadows or a tilted phone camera. The upload demo will probably fail on a tourist's photo, and the examiners may try exactly that.

**Fix:** the report and the demo say plainly what the system was trained on. A handful of real photos are run through the demo and shown as success and failure cases.

### 3. Ten pictures are too few for detection

Splitting ten pictures "by picture" leaves about two for testing. A detection score from two pictures changes a lot depending on which two were picked.

**Fix:** add the MEH dataset (56 full pages with a box and Gardiner code for every sign) to the detector's data.

### 4. The second-style dataset may not be obtainable

The proposal relies on the data from reference [3] to test a second writing style. We could not confirm that this dataset is public (**unverified**), and its "13,729 signs, 310 classes" figure comes from a secondary source.

**Fix:** use MMM: 16,015 single-sign crops in 10 writing styles with Gardiner labels, public download, CC BY-SA 4.0. It was built for exactly this test.

### 5. "At least 90% accuracy" hides the hard part

The data is long-tailed. Of about 172 labels in the Unas set, 37 appear only once, and 179 crops are labelled UNKNOWN. A model can pass 90% top-1 accuracy by being good at the most common signs and useless on the rest.

**Fix:** macro-F1 and balanced accuracy are the main metrics, and every result is also reported grouped by how many training examples a sign has.

### 6. A random split leaks information

If crops from the same picture are in both training and test sets, the test is too easy. Reference [1] shows the size of this effect: its CNN drops from 96.20% to 84.20% when tested on held-out pages.

**Fix:** split by picture or source document, once, for everyone.

### 7. The plan does not yet fit the "Review and implement" rules

The course rules say a group must implement and compare more than one paper, and each member writes their own review. In the proposal only metric learning is tied to a paper.

**Fix:** each of the five tracks is tied to a paper, and each member reviews the paper behind their track.

### 8. The methods are older than the instructor likes

HOG is from 2005 and ResNet-50 from 2015. They are good baselines, but only metric learning is recent.

**Fix:** add methods that are current and still easy to explain: a frozen self-supervised vision transformer (DINOv2) with nearest-prototype classification, a current detector, and sliced inference for small signs.

### 9. The detector's job is not defined

The proposal does not say whether the detector predicts 171 classes directly or only finds "a sign". With rare classes, a 171-class detector will be very poor.

**Fix:** the detector has one class, "sign". A classifier names it. Every classifier then gets the same boxes, so the comparison is fair.

### 10. Nothing measures the whole pipeline

Detection and classification are scored separately. A wrong box gives a wrong crop, so the real system is worse than either score suggests.

**Fix:** an end-to-end score: a sign counts as correct only if the box is right and the code is right.

### 11. Five people with five private setups cannot be compared

This was not in the proposal, but it is the most common way group projects fail. If each member downloads, cleans and splits the data their own way, the final table compares five different problems.

**Fix:** one unified dataset, one label list, one set of splits, one scoring script. Tracks only produce prediction files.

### 12. The system cannot say "I don't know"

A normal classifier always answers, even for a damaged sign or one it never saw. For a museum visitor a confident wrong answer is worse than no answer.

**Fix (stretch):** prototype-based methods give a similarity score. Below a threshold the demo shows "unsure".

### 13. Tour Guide Mode is risky as written

Asking a language model to "tell the story behind the inscription" invites invented history. Published translation results in this field are also shaky: a 2026 reproducibility study [9] re-ran a system reported at 61.5 BLEU and obtained 37.0, and traced part of the gap to test sentences that were also in the training data. Collecting and labelling cartouche photos is a project of its own.

**Fix:** Tour Guide Mode becomes a lookup table from Gardiner code to a short description copied from the Unicode hieroglyph data file [10]. No generated history. Cartouches are out of scope for 22 December. The details are under "The glossary" in Part 2.

### 14. The repository name promises translation

The repository is called "Hieroglyphics-Translator" while the proposal says translation is out of scope.

**Fix:** the README states the scope in its first lines. Renaming is optional.

---

## Part 2: The enhanced plan

### What stays and what changes

| Item | Proposal | Enhanced plan |
|---|---|---|
| Task | Detect signs, label with Gardiner code | Same |
| Translation | Out of scope | Same |
| Data | Pyramid of Unas; data from [3] for a second style | One unified dataset built from Unas + MMM + MEH |
| Classifiers | HOG + SVM, ResNet-50, metric learning | Same three, plus Glyphnet and frozen DINOv2 with prototypes |
| Detector | "An existing object detector" on tiles | One-class detector with sliced inference, compared with a classical contour baseline |
| Main metric | Top-1 accuracy | Macro-F1 and balanced accuracy, grouped by number of examples |
| Question | Which classifier copes with rare signs and new styles | Same, widened to four model families |
| Tour Guide | Explains and tells stories | Sourced glossary lookup only |
| Team organisation | Not stated | Five tracks, one per member, on shared data and shared scoring |

The targets in the submitted proposal (detection mAP at least 0.60, top-1 at least 90% on the Unas test pictures) are kept. The new metrics are reported next to them.

### System overview

```
picture
   |
   v
[1] cut into overlapping tiles
   |
   v
[2] sign detector (one class: "sign")  -->  boxes          Track E
   |
   v
[3] merge boxes from all tiles
   |
   v
[4] crop each box --> classifier --> Gardiner code + score  Tracks A, B, C, D
   |
   v
[5] look up the code in the glossary                        Track E
   |
   v
picture with labelled boxes (demo)
```

### The glossary

This is what is left of the proposal's Tour Guide Mode. For each detected sign the demo shows a short description, for example `G17`: "An owl."

- **Owner:** Track E, because the demo shows it.
- **File:** `data/glossary.csv`, stored in Git, one row per code in `labels.json`.
- **Source:** `Unikemet.txt` from the Unicode Character Database, version 16.0.0 [10]. For each hieroglyph it gives a description, a function and, where there is one, a sound value. It also gives the code used by the JSesh editor, which is the Gardiner code for standard signs (`G17`, `N35A`, `Aa1`).
- **How it is built:** a script matches each label to the file's JSesh code and copies the text unchanged. Nobody types or rewrites a description, and no language model writes one.
- **What the demo says:** the text is shown as a sign description with its source. The demo states that it is not a translation.

Checked on 2026-12-15: the file covers 5,067 hieroglyphs; 3,740 have a code in Gardiner form, and 3,187 of those have a description. How many of our own labels are covered is unknown until `labels.json` exists. A label with no description is shown as "No description available".

The function field uses three terms the demo can explain in one line each. A phonemogram stands for a sound. A logogram stands for a whole word. A classifier is not read aloud; it marks the kind of word that comes before it.

Not included: stories, history written by us or by a model, and cartouche recognition.

### The unified dataset

Built once, by Track A, and used by everyone. Nobody trains on a private copy.

**Sources**

| Dataset | What it is | Size | Goes into | Licence |
|---|---|---|---|---|
| Pyramid of Unas [5] | Black-and-white book plates, every sign boxed and labelled | 10 pictures, 4,210 crops (179 UNKNOWN), 171 classes | Crops and pages | Research use; the authors ask that you have access to the source book. Read the dataset README. |
| MMM [6] | Single-sign crops grouped by writing style | 16,015 crops, 10 styles; 11,985 used (style GLH is a copy of Unas and is left out) | Crops | CC BY-SA 4.0 |
| MEH [2] | Full pages with a box and Gardiner code per sign | 56 pages | Pages; signs cut out as extra crops | CC BY-SA 4.0 |

MMM crops per style: ABD 2,934; BAH 360; BIO 929; DEN 1,129; GLH 4,030; MED 1,387; SPL 1,010; STH 627; STN 854; UNC 2,755.

**Two parts, one label list**

- **Crops** (for classifiers): every single-sign image, listed in `data/splits/crops.csv`.
- **Pages** (for the detector): every full picture with its boxes, listed in `data/splits/pages.csv` and exported in COCO format with one class, "sign".
- **Labels**: `data/splits/labels.json` maps each Gardiner code to a class number. The same file is used by all tracks.

The exact columns and rules are in [GUIDELINES.md](../GUIDELINES.md), section 5.

**Splits**

Splits are made by group, where a group is one Unas picture, one MMM source document, or one MEH page. A group is never in two splits. Because crops and pages share the same groups, a classifier has never seen any sign from a test page, so the whole-pipeline test is clean.

Three protocols use these splits:

| Protocol | Train on | Test on | Answers |
|---|---|---|---|
| P1, standard | Train split, all sources | Test split, all sources; also reported per source | How good is each model overall? |
| P2, rare signs | Same models as P1 | P1 test results grouped by training examples per sign: 0, 1, 2 to 5, 6 to 20, more than 20 | Which model copes with rare signs? |
| P3, style shift | MMM styles ABD, BIO, DEN, MED, SPL, STH, UNC (drawn, printed and font signs) | MMM styles BAH and STN (photographed carved stone) | Which model loses least when the style changes? |

P2 needs no extra training. P3 needs one extra training run per trained model. The held-out styles are chosen during the data audit and written in [decisions.md](decisions.md).

**Data audit (first two days, before the data is frozen)**

Confirm and write down:

- The Unas page pictures and box files are obtainable. The Hugging Face mirror lists only the crops and language-model files; the pictures and box files are in the original archive linked from https://github.com/morrisfranken/glyphreader. If they cannot be obtained, the detector uses MEH pages only.
- How many classes Unas, MMM and MEH share after label clean-up.
- How many classes have 1, 2 to 5, 6 to 20 and more than 20 training examples.
- What each MMM style code means (read the MMM paper) and which styles to hold out for P3.
- Whether MEH pages are photos or drawings.

**Fallback.** If the unified dataset is not frozen by the evening of 13 December, everyone starts on Unas crops alone and MMM and MEH are merged in when ready.

**Outcome of the audit (16 December).** The dataset is built: 36,245 signs, 817 classes, 66 pages. The Unas pictures and box files were obtained. MMM style GLH turned out to be a copy of the Unas crops and is left out. Styles that come from a single document are cut by reading order instead of by document. The full list of findings and decisions is in [decisions.md](decisions.md), and the counts are in `data/splits/summary.json`.

### The five tracks

Each member owns one model family, reviews the paper behind it, and has one shared duty.

| Track | Model family | Models | Compute | Paper to review | Shared duty |
|---|---|---|---|---|---|
| A | Classical | Random and most-frequent baselines; HOG + SVM; contour sign finder | CPU | [5] Franken and van Gemert, 2013 | Unified dataset and splits |
| B | CNN | Fine-tuned ResNet-50; Glyphnet | GPU | [8] Barucci et al., 2021 | Report PDF |
| C | Metric learning | Siamese MobileNetV2 with nearest prototype | GPU | [1] Fuentes-Jimenez et al., 2025 | Poster, slides, video |
| D | Transformer | Frozen DINOv2 with prototypes, k-nearest neighbours, linear layer | Colab or Kaggle | [7] Oquab et al., 2024 | Shared scoring code |
| E | Detector and pipeline | One-class YOLO detector with sliced inference | GPU | [2] Golyadkin et al., ICCV 2025 | Demo app and glossary |

Three members have NVIDIA GPUs and take B, C and E. The two members on free Colab or Kaggle take A and D, which need little or no training. Names are filled in [decisions.md](decisions.md).

#### Each model explained simply

Every member must be able to explain every model at the poster, not only their own.

**Track A, classical**

- *Random and most-frequent baselines.* The floor. Guess a class at random, or always answer the most common sign. Any real method must beat these.
- *HOG + SVM.* Describe a crop by the directions of its edges (Histogram of Oriented Gradients), then let a Support Vector Machine draw boundaries between classes. Trains in seconds on a CPU. This is the "traditional" baseline in [1].
- *Contour sign finder.* Turn the page black and white, find connected blobs, put a box around each blob. No learning. This is the naive baseline for Track E's detector.

**Track B, CNN**

- *Fine-tuned ResNet-50.* Take a network pretrained on everyday photos and retrain it to output one of our classes. Use a class-weighted loss so rare signs count as much as common ones. This is what the proposal promised.
- *Glyphnet.* A small CNN designed for hieroglyphs and trained from scratch [8]. Comparing it with ResNet-50 shows whether pretraining on everyday photos helps.
- If time allows, also fine-tune MobileNetV2. Track C uses MobileNetV2, so this row shows what the training method changes when the network is the same.

**Track C, metric learning**

- *Siamese MobileNetV2, following [1].* Train a network so two pictures of the same sign land close together and different signs land far apart. To classify, compare a crop with the average of each class (its "prototype") and pick the nearest.
- Details from the paper: MobileNetV2 pretrained on ImageNet, top layers removed, one fully connected layer down to 128 numbers, L2 normalisation. Two copies of the network share weights and are trained with a contrastive loss on cosine similarity, using pairs of same-sign and different-sign crops.

**Track D, transformer**

- *Frozen DINOv2 with prototypes.* DINOv2 is a vision transformer trained on 142 million general images without labels. We use it as a fixed "fingerprint maker" and never train it. Average the fingerprints of each class, then pick the nearest average.
- Variants, one table row each: a k-nearest-neighbour vote, and one trained linear layer on top of the frozen features.
- Start with DINOv2 ViT-S/14 (`facebook/dinov2-small` on Hugging Face, Apache 2.0). DINOv3 is newer, but its weights sit behind a custom licence and an access form, so it is optional.

Tracks C and D both end in "find the nearest prototype". The difference is where the fingerprint comes from: a small network trained on our signs, or a large network that has never been shown a hieroglyph. That makes the comparison clean.

**Track E, detector and pipeline**

- *One-class YOLO detector.* Fine-tune a small pretrained detector to find "sign". Start with the current small Ultralytics model (YOLO26-s at the time of writing).
- *Sliced inference.* Signs are small and pages are large, so cut each page into overlapping tiles, detect on each tile and merge the boxes. The SAHI library does this. Compare detection with and without slicing.
- *Pipeline.* Detector boxes are cropped and passed to any classifier through the shared interface, so the pipeline can be scored with each track's best model.
- Licence note for the report: Ultralytics YOLO is AGPL-3.0, which is fine for a public course repository.

### Experiments

| ID | Experiment | Tracks | What we measure |
|---|---|---|---|
| E1 | Classification, protocol P1 | A, B, C, D | Top-1, macro-F1, balanced accuracy; overall and per source |
| E2 | Rare signs, protocol P2 | A, B, C, D | Macro-F1 for each group of training-set size |
| E3 | Style shift, protocol P3 | A, B, C, D | Accuracy and macro-F1 on held-out styles, and the drop from P1 |
| E4 | Detection | A (contours), E | mAP at IoU 0.5 and at 0.5 to 0.95; with and without slicing |
| E5 | Whole pipeline | E, with each track's best classifier | End-to-end F1: box overlaps a true box at IoU 0.5 and the code is correct |
| E6 | Qualitative | All | Success and failure pictures; a few real photos through the demo |

What we expect, and what is uncertain:

- Top-1 on Unas should pass 90% for the trained models. Macro-F1 will be much lower; how much lower is a result.
- [1] predicts that metric learning beats the CNN on rare signs. We check whether that holds on carved-wall plates and mixed styles.
- The open question is DINOv2. It has seen no hieroglyphs, yet may match or beat the trained models on rare signs and new styles. Either outcome is worth reporting.
- Detection on real photos will be poor. E6 shows it honestly.

Rules for all experiments: the shared splits, three random seeds for anything trained, mean and standard deviation in every table, and the test split is used only for final numbers.

The course asks us to discuss parameters. Each track studies one or two on the validation split: HOG cell size and SVM C (A); learning rate and class weighting (B); embedding size and loss margin (C); number of neighbours k and prototype versus linear layer (D); tile size, overlap and confidence threshold (E).

### Schedule

| Date | Milestone |
|---|---|
| Fri 11 Dec | Kickoff. Tracks and names fixed. Everyone sets up the environment and starts reading their paper. |
| Fri 11 to Sun 13 Dec | A builds the unified dataset. D writes the scoring script and tests it with the random baseline. B, C, E get a first model running on raw Unas crops or pages so no time is lost. |
| Sun 13 Dec, evening | **Data freeze.** Splits committed and tagged `data-v1`. |
| Mon 14 to Wed 16 Dec | Each track gets its main model working on P1 and submits prediction files. |
| Wed 16 Dec | **Checkpoint 1.** First full results table for P1 and P2. |
| Thu 17 to Fri 18 Dec | P3 runs. Sliced detection. Pipeline joined to the classifiers. Demo skeleton. Second models (Glyphnet, k-NN, linear layer). |
| Fri 18 Dec | **Checkpoint 2.** All numbers in. No new experiments after this except stretch items. |
| Sat 19 to Sun 20 Dec | Report writing, figures, success and failure pictures, demo polish. Individual reviews finished. |
| Mon 21 Dec | **Code freeze.** Report PDF in the repository. One member clones the repository fresh and follows the README from start to finish. |
| Tue 22 Dec | Submit. Kept free as a buffer. |

Poster, slides and the two-minute video are also graded. Put their dates in [decisions.md](decisions.md) when they are announced.

### Stretch items, only after Checkpoint 2

| Item | Owner | What it adds |
|---|---|---|
| "Unsure" threshold | C or D | Accuracy against coverage as the similarity threshold changes; behaviour on UNKNOWN crops |
| Font prototypes | D | Draw each sign from a hieroglyph font and use it as the class prototype, so a sign with zero real examples can still be named. Python's `unicodedata.name()` gives names like `EGYPTIAN HIEROGLYPH G017`, which maps to `G17`. Expect low accuracy; the gap is the finding. |
| Transformer detector | E | RF-DETR small (DINOv2 backbone, Apache 2.0) against YOLO |
| Real-photo test set | Anyone | 10 to 20 own or openly licensed photos, boxed and labelled, scored with E5 |
| Vision-language model baseline | Anyone | Ask a general chat model to name cropped signs, as a zero-training reference |

### Risks

| Risk | What we do |
|---|---|
| Unified dataset is late | Fallback above: start on Unas crops, merge the rest later. |
| Unas page pictures or box files cannot be obtained | Detector trains and tests on MEH only. |
| Labels differ between datasets | Label clean-up rules in GUIDELINES.md; unmapped labels are listed, not silently dropped. |
| A track falls behind | Raise it at the next check-in. A second member pairs on it. Second models are cut before first models. |
| DINOv2 beats everything with no training | A strong result. Explain why in the report. |
| Detector fails on real photos | Expected. The demo says what it was trained on. |

### How this maps to the grade

| Course requirement | Where it comes from |
|---|---|
| More than one paper implemented and compared | Five tracks, each tied to a paper |
| Individual scholarly reviews | `docs/reviews/`, one file per member |
| Obvious baselines, including random | Track A |
| Parameters and how they were set | One or two per track, on the validation split |
| Success and failure examples | E6 and `results/qualitative/` |
| Teaser figure | One picture: input, boxes, codes, glossary |
| Report PDF in the repository | `docs/report/` |
| Poster, slides, two-minute video, live demo | `docs/poster/`, `docs/slides/`, `docs/video/`, `app/` |

---

## References

1. D. Fuentes-Jimenez et al. The OCR-PT-CT Project: Semi-Automatic Recognition of Ancient Egyptian Hieroglyphs Based on Metric Learning. arXiv:2512.24197, 2025. https://arxiv.org/abs/2512.24197
2. M. Golyadkin et al. MEH: A Multi-Style Dataset and Toolkit for Advancing Egyptian Hieroglyph Recognition. ICCV 2025. https://openaccess.thecvf.com/content/ICCV2025/html/Golyadkin_MEH_A_Multi-Style_Dataset_and_Toolkit_for_Advancing_Egyptian_Hieroglyph_ICCV_2025_paper.html
3. R. Fuentes-Ferrer, J. Duque-Domingo, P. J. Herrera. Recognition of Egyptian hieroglyphic texts through focused generic segmentation and cross-validation voting. Applied Soft Computing 171, 112793, 2025. Dataset availability unverified; not used.
4. A. Nasser et al. HieroGlyphTranslator: Automatic Recognition and Translation of Egyptian Hieroglyphs to English. arXiv:2512.03817, 2025. https://arxiv.org/abs/2512.03817
5. M. Franken and J. C. van Gemert. Automatic Egyptian hieroglyph recognition by retrieving images as texts. ACM Multimedia, 2013. https://jvgemert.github.io/pub/FrankenACMMM13egyptian.pdf Crops mirror: https://huggingface.co/datasets/HamdiJr/Egyptian_hieroglyphs
6. M. Golyadkin et al. Evaluation of Egyptian Hieroglyph Classification Across Diverse Writing Styles. ACM Multimedia 2025. https://doi.org/10.1145/3746027.3754797 Data for [2] and [6]: https://github.com/imak-ai-lab/egyptian-hieroglyph-datasets
7. M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR, 2024. https://arxiv.org/abs/2304.07193
8. A. Barucci et al. A Deep Learning Approach to Ancient Egyptian Hieroglyphs Classification. IEEE Access 9, 2021. Authors' code: https://github.com/GAIA-IFAC-CNR/Glyphnet PyTorch version: https://github.com/alexeyev/glyphnet-pytorch
9. A. Toutou et al. Data Contamination in Neural Hieroglyphic Translation: A Reproducibility Study. arXiv:2605.07453, 2026. https://arxiv.org/abs/2605.07453
10. The Unicode Consortium. Unikemet.txt, Unicode Character Database, version 16.0.0, 2024. https://www.unicode.org/Public/16.0.0/ucd/Unikemet.txt Terms of use: https://www.unicode.org/terms_of_use.html
