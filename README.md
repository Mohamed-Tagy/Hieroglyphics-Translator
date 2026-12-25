# Hieroglyphics-Translator

Egyptian hieroglyph detection and recognition. Final project for CSE 429, Computer Vision and Pattern Recognition, Fall 2026.

**What it does:** takes a picture of a hieroglyphic inscription, draws a box around each sign and labels it with its Gardiner code (the standard sign catalogue, for example `G17`).

**What it does not do:** it does not translate the text into a modern language. Despite the repository name, translation is out of scope.

**Status (22 December 2026):** the models of all five tracks are trained and scored, the team report is in [docs/report/report.pdf](docs/report/report.pdf), and a demo (a small server and a phone app) is in `backend/` and `app/`.

## The question

When a sign has very few training examples, or is written in a different style, which kind of model holds up best?

Five model families are trained and tested on one unified dataset with the same splits and the same scoring code:

| Track | Model family | Models |
|---|---|---|
| A | Classical | Random and most-frequent baselines, HOG + SVM, contour sign finder |
| B | CNN | Fine-tuned ResNet-50 (Glyphnet was planned and not built) |
| C | Metric learning | Siamese MobileNetV2 with nearest prototype |
| D | Transformer | DINOv2, frozen (prototypes, k-NN, linear layer) and fine-tuned |
| E | Detector and pipeline | One-class YOLO detector, plain and sliced inference; the chain from picture to labelled signs |

## Results in short

Share of test signs named correctly (top-1), mean over three seeds where a model is trained. P1 is the standard split; P3 trains on drawn and printed signs and tests on photographs of carved stone.

| Model | P1 top-1 | P1 macro-F1 | P3 top-1 |
|---|---:|---:|---:|
| Most frequent class | 0.085 | 0.000 | 0.102 |
| HOG + SVM (A) | 0.747 | 0.603 | 0.290 |
| ResNet-50, fine-tuned (B) | 0.815 | 0.669 | 0.368 |
| Siamese MobileNetV2, per class and style (C) | 0.686 | 0.415 | 0.220 |
| DINOv2, frozen, trained linear layer (D) | 0.743 | 0.572 | 0.303 |
| DINOv2, fine-tuned (D) | 0.863 | 0.738 | 0.588 |

The full table with every model and the spread over seeds is [results/figures/all_tracks_table.md](results/figures/all_tracks_table.md). On the 15 test pages the YOLO sign finder reaches AP50 0.561 and the contour sign finder 0.215; the one chain scored end to end on the test pages (contour boxes named by the DINOv2 linear layer) has F1 0.261. On the validation pages the same boxes give 0.388 with the fine-tuned DINOv2, 0.336 with the linear layer and 0.322 with HOG and the SVM. A chain with YOLO boxes is scored on the validation pages only, because the repository has no YOLO boxes for the test pages. What these numbers mean, and where the models fail, is in the report.

## Where to start

| If you want to | Read |
|---|---|
| Understand the plan and why it looks this way | [docs/PROJECT_IDEA.md](docs/PROJECT_IDEA.md) |
| Know the rules for working in this repository (people and AI tools) | [GUIDELINES.md](GUIDELINES.md) |
| Get the data | [data/README.md](data/README.md) |
| See who owns what and what was decided | [docs/decisions.md](docs/decisions.md) |
| Write your paper review | [docs/reviews/README.md](docs/reviews/README.md) |
| Read the team report | [docs/report/report.pdf](docs/report/report.pdf), notes in [docs/report/README.md](docs/report/README.md) |
| Run the demo server | [backend/README.md](backend/README.md) |
| Run the phone app | [app/README.md](app/README.md) |
| Read a paper review | [docs/reviews/](docs/reviews/) |

## Setup

```
git clone https://github.com/Mohamed-Tagy/Hieroglyphics-Translator
cd Hieroglyphics-Translator
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

On Linux, Colab or Kaggle the activate line is `source .venv/bin/activate`. If you have a GPU, install the PyTorch build that matches it before `requirements.txt`; see pytorch.org.

Then follow [data/README.md](data/README.md) to download the datasets.

To score the prediction files in `results/predictions/`, run `python scripts/score_predictions.py`. The tables go to `results/metrics/`. With `--split val` it scores the validation files in `results/predictions/validation/` instead and writes to `results/metrics/validation/`; those numbers are for choosing settings only.

The same command scores pipeline files (`results/predictions/pipe_<detector>_<classifier>.json`: detector boxes with a Gardiner code each) and writes the end-to-end precision, recall and F1 to `results/metrics/pipeline_runs.csv`. A first pipeline file, Track A's contour boxes labelled by Track D's linear layer, is made by `python scripts/run_pipeline.py --config configs/transformer/pipe_contour-baseline_dinov2-small-linear.yaml`. The same script labels the boxes of any detector file named in its config, with the classifier the config names (`classifier_kind`: `linear`, `finetuned` or `hog-svm`). Every scored chain has a config of this form in `configs/transformer/` (`pipe_<detector>_<classifier>.yaml`). A config without a detector file for the test pages is run on the validation pages only; its scores are in `results/metrics/validation/pipeline_runs.csv`. Every chain but the first has such a config.

Track D: to compute the frozen DINOv2 features of every crop, run `python scripts/extract_features.py --config configs/transformer/dinov2-small.yaml`. They go to `data/processed/features/` (not in Git). The first run downloads the network (about 88 MB) from Hugging Face.

Track C: to train the Siamese MobileNetV2 and write its prediction files, run `python scripts/train_siamese.py --config configs/metric/siamese-mnv2_p1_seed0.yaml` (and the same for seeds 1 and 2 and for `_p3_`). A run takes about 15 to 20 minutes on a 4 GB laptop GPU. The first run also pads and resizes every crop once into `data/interim/metric_crops_128.npy` (about 1.8 GB, not in Git). Each run writes `c_siamese-mnv2` (one prototype per class) and `c_siamese-mnv2-style` (one per class and writing style) for validation and test, and saves the weights to `models/metric/`. The settings were chosen with the configs in `configs/metric/study/` (add `--validation-only`).

Track D: to classify with the nearest prototype, run `python scripts/run_prototypes.py --config configs/transformer/dinov2-small-proto_p1.yaml` (one prototype per class) or the same with `dinov2-small-proto-style_p1.yaml` (one per class and writing style). Each run writes a validation and a test prediction file. Add `--validation-only` to leave the test signs untouched.

Track D: the nearest-neighbour classifier is `python scripts/run_knn.py --config configs/transformer/dinov2-small-knn_p1.yaml`. The trained linear layer is `python scripts/run_linear.py --config configs/transformer/dinov2-small-linear_p1.yaml`; it trains once per seed in the config, on a CPU, in under a minute per seed. Both have a `_p3` config for the style-shift protocol and accept `--validation-only`.

Track D in the pipeline or the demo: `DinoClassifier().load("models/transformer/d_dinov2-small-linear_p1_seed0.pt").predict(images)` takes a list of PIL images and returns `(label, score)` pairs. The class is in `src/hieroglyph/classification/transformer/classifier.py`. The checkpoint is written by `scripts/run_linear.py` (it is not in Git); a prototype checkpoint (`.npz`, from `scripts/run_prototypes.py`) works the same way. The first `load` downloads DINOv2 (about 88 MB).

Track D, fine-tuned: `python scripts/finetune_dinov2.py --config configs/transformer/dinov2-small-ft_p1.yaml` trains the DINOv2 network itself, once per seed in the config (`--seed 0` for one seed; `dinov2-small-ft_p3.yaml` for the style-shift protocol). It needs a GPU and the linear layer of the same protocol and seed from `scripts/run_linear.py`, because training starts from that layer. On a 12 GB laptop GPU a seed takes about 17 minutes for P1 and about 7 for P3. After every epoch the validation signs are scored, and the epoch with the best validation macro-F1 is kept in `models/transformer/d_dinov2-small-ft_<protocol>_seed<n>.pt` (not in Git). Add `--validation-only` to leave the test signs untouched. The setting that was tried and not kept is in `configs/transformer/trials/`. In the pipeline or the demo: `FineTunedDinoClassifier().load("models/transformer/d_dinov2-small-ft_p1_seed0.pt").predict(images)`, from `src/hieroglyph/classification/transformer/finetune.py`. For the demo, the trained checkpoint of seed 0 does not have to be trained again: it is in `models/track-d-demo-model.zip` (79 MB), together with its class mapping, its preprocessing settings and a note on how to load it. Unpack it and move the `.pt` file to `models/transformer/`.

Track B: to fine-tune ResNet-50, run `python scripts/train_cnn.py --config configs/cnn/resnet50_p1.yaml --seed 0` and then `python scripts/predict_cnn.py --config configs/cnn/resnet50_p1.yaml --seed 0` (the same for seeds 1 and 2 and for `resnet50_p3.yaml`). Training takes about 12 minutes per seed for P1 and about 5 for P3 on a 12 GB laptop GPU; the first run downloads the ImageNet weights of ResNet-50 (about 98 MB) through torchvision. The best epoch on the validation rows is kept in `models/cnn/<model>_<protocol>_seed<n>/best_checkpoint.pth` (not in Git). `predict_cnn.py --split val` writes the validation file instead. Settings that were tried and not kept are in `configs/cnn/trials/`.

Track B in the pipeline or the demo: `ResNetClassifier().load("models/cnn/resnet50_p1_seed0/best_checkpoint.pth").predict(images)` takes a list of PIL images and returns `(label, score)` pairs. The class is in `src/hieroglyph/classification/cnn/classifier.py`.

## Results table and figures

`python scripts/make_results_assets.py` writes to `results/figures/`:

- `all_tracks_table.md` and `all_tracks_table.tex`: every model of every track on P1 and P3, read from `results/metrics/classification_summary.csv`. Run it again after new prediction files are scored.
- `d_examples_linear.png`: test signs that the DINOv2 linear layer labels right and wrong. This figure needs the built dataset.
- `confusion_categories.png` and `confusion_signs.png`: confusion tables of the fine-tuned DINOv2 (seed 0). The first shows which Gardiner category is taken for which on the P1 and the P3 test signs, the second the 20 most frequent test signs of P1. The counts are in `confusion_categories_p1.csv` and `confusion_categories_p3.csv`, and `confusion_pairs.md` lists the most frequent mistakes sign by sign. The code is in `src/hieroglyph/evaluation/confusion.py`.

Track A's figures come from `python scripts/plot_track_a_figures.py`.

## From a picture to labelled signs

The demo needs one chain: find the signs on a picture, cut each one out, name it. With the code on `main` this works without any YOLO weights, using Track A's contour sign finder and Track D's classifier:

```python
from pathlib import Path

from PIL import Image, ImageOps

from hieroglyph.classification.transformer.classifier import DinoClassifier
from hieroglyph.classification.transformer.pipeline_file import cut_box
from hieroglyph.detection import contours

picture = Path("data/processed/pages/unas/unas_05.jpg")

settings = contours.load_contour_config("configs/detection/contour_baseline.yaml")["detector"]
boxes, box_scores = contours.detect_signs_on_image(
    contours.load_page_grayscale(picture), contours.ContourDetectorConfig.from_dict(settings)
)

classifier = DinoClassifier().load(Path("models/transformer/d_dinov2-small-linear_p1_seed0.pt"))
page = ImageOps.exif_transpose(Image.open(picture)).convert("RGB")
confident = [box for box, box_score in zip(boxes, box_scores) if box_score >= 0.70]
crops = [cut_box(page, [float(v) for v in box]) for box in confident]
kept = [(box, crop) for box, crop in zip(confident, crops) if crop is not None]
answers = classifier.predict([crop for _, crop in kept])
signs = [(box.tolist(), label, score) for (box, _), (label, score) in zip(kept, answers)]
```

- `signs` is a list of `([x, y, width, height], Gardiner code, score)`; the score is the classifier's.
- 0.70 is the threshold on the score of the sign finder (not of the classifier). It was chosen on the validation pages for the committed pipeline file (`configs/transformer/pipe_contour-baseline_dinov2-small-linear.yaml`).
- `ImageOps.exif_transpose` matters for phone photos: the sign finder turns the picture the way the camera recorded it, so the picture that is cut must be turned the same way.
- On the page above (1150 x 1600 pixels, 455 true signs) this gives 974 boxes, of which 275 pass the threshold. Finding the boxes takes about 0.1 s and naming them about 1 s on a laptop GPU; loading the classifier the first time takes about 15 s.
- The checkpoint is not in Git. Build it with `scripts/extract_features.py` and then `scripts/run_linear.py`, as described under Setup.
- The measured quality of this chain on the 15 test pages is in `results/metrics/pipeline_runs.csv` (end-to-end F1 0.261). It is a baseline, not a finished reader.

Any other classifier with `load` and `predict` (Track A, Track B, Track C) can take the place of `DinoClassifier`. A YOLO detector can take the place of the contour finder once its weights are on the machine.

### The same chain as a script

Track E's `run_pipeline` (`src/hieroglyph/pipeline/e2e.py`) does this for a whole file of boxes and writes one row per box: the box, the confidence of the sign finder, the Gardiner code and the score of the classifier. A box that cannot be cut out keeps its row with the reason. Two classifiers are connected to it, both from seed 0 of P1: HOG + SVM (`models/classical/a_hog-svm_p1_seed0.joblib`, in Git) and the fine-tuned DINOv2 (the `.pt` file from `models/track-d-demo-model.zip`).

```
python scripts/run_pipeline_e2e.py --detections results/predictions/det_yolo26s_unsliced-val.json --classifier hog-svm --out out.json
```

Use `--classifier dino-ft` for the fine-tuned DINOv2 and `--classifier none` for the boxes alone. The script works on the validation pages. Track E's run of it on the committed YOLO boxes is in [results/final/VALIDATION_COMPARISON.md](results/final/VALIDATION_COMPARISON.md): of 2,457 true signs on the 10 validation pages, the chain finds and names 856 with HOG + SVM and 1,289 with the fine-tuned DINOv2. Those counts come from Track E's own script and use every box without a threshold. The script does not write a file in the scored pipeline format, so this chain has no score from `scripts/score_predictions.py` and no test number yet.

## Demo

The demo has two parts. The phone only takes the picture and shows the answer; all models run on the server.

| Part | Folder | What it is | How to run |
|---|---|---|---|
| Server | `backend/` | A FastAPI service around `run_pipeline`. It takes a picture of an inscription or of one sign and returns boxes, Gardiner codes, both scores and the description of each sign. | [backend/README.md](backend/README.md) |
| Phone app | `app/` | Kemet, a Flutter app for Android and iOS. Take or choose a photo, pick the sign finder and the classifier that the server offers, see the boxes and the signs. | [app/README.md](app/README.md) |

- From a clone the server runs with the contour sign finder and both classifiers. The YOLO weights (`models/yolo/yolo26s_a2_i640_nbs4_seed1/weights/best.pt`) are not in Git; once that file is in place the server offers YOLO as well. It checks the file against the checksum in `configs/detection/frozen_detection.yaml`.
- The sign descriptions come from `Unikemet.txt` of the Unicode Character Database 16.0.0, copied unchanged by `backend/build_glossary.py`. `data/glossary.csv` is not in Git: the script builds it on your machine after you download that one file (the command is in the backend README). 730 of the 817 codes have a description. The text describes the sign; it is not a translation.
- What was checked, with the recorded answers of the server: [backend/VERIFICATION.md](backend/VERIFICATION.md).

## Existing code and pretrained models

What we did not write ourselves, as used by the code on `main`:

| What | Used by | For |
|---|---|---|
| DINOv2 ViT-S/14, weights `facebook/dinov2-small` from Hugging Face at a fixed revision (Apache 2.0) | Track D | Frozen network that turns a crop into 384 numbers; no weight is changed. It is also the starting point of the fine-tuned model, whose weights are then trained on our signs. |
| MobileNetV2 with ImageNet weights from torchvision (`IMAGENET1K_V1`) | Track C | Starting point of the Siamese network, which is then trained on our signs. |
| ResNet-50 with ImageNet weights from torchvision (`IMAGENET1K_V2`) | Track B | Starting point of the CNN; all of its weights are then trained on our signs. |
| YOLO26s, weights `yolo26s.pt` from Ultralytics (AGPL-3.0) | Track E | Starting point of the sign detector, which is then trained on our pages. |
| scikit-image (`hog`) and scikit-learn (`LinearSVC`, `StandardScaler`) | Track A | HOG features and the SVM. |
| OpenCV | Track A | Image operations of the contour sign finder. |
| PyTorch and torchvision | Tracks B, C, D, E | Running and training the networks. |
| Hugging Face `transformers` | Track D | Loading DINOv2. |
| Ultralytics, SAHI, pycocotools | Track E | Training and running YOLO, sliced inference, detection mAP. |
| SciPy (`linear_sum_assignment`) | Tracks D, E | Pairing predicted boxes with true boxes. |
| NumPy, pandas, Pillow, matplotlib, PyYAML, tqdm | All | Arrays, tables, pictures, plots, config files, progress bars. |
| FastAPI, Uvicorn, Pydantic, python-multipart | Demo server | The web service in `backend/`. |
| Flutter with the packages `dio`, `camera`, `image_picker`, `image`, `shared_preferences`, `flutter_svg` | Phone app | The app in `app/`. |
| Fonts Inter and Manrope (SIL Open Font License) | Phone app | Typefaces; the licence texts are in `app/assets/fonts/`. |
| `Unikemet.txt`, Unicode Character Database 16.0.0 ([Unicode terms of use](https://www.unicode.org/terms_of_use.html)) | Demo | The description of each sign, copied unchanged. |

Written by us: the unified dataset and its splits, the scoring code for classifiers and for the pipeline, the contour sign finder, the prototype, nearest-neighbour and linear classifiers on DINOv2 features, the DINOv2 fine-tuning, the CNN training and prediction scripts, the Siamese training, the scripts and tests around the detector, the chain that joins sign finder and classifier, the demo server and the phone app.

## Repository layout

```
configs/      one YAML file per experiment, grouped by track
data/         datasets (not in Git) and the shared split files (in Git)
src/hieroglyph/   reusable code: data, evaluation, classification, detection, pipeline
scripts/      command-line entry points
notebooks/    exploration and Colab runners
tests/        tests for shared code
models/       trained models; only the files the demo needs are in Git (see below)
results/      prediction files, metrics, figures, example pictures
backend/      demo server
app/          demo phone app
docs/         plan, decisions, reviews, report, poster, slides, video
```

The full tree with owners is in [GUIDELINES.md](GUIDELINES.md), section 4. `backend/` was added after that tree was written; the decisions log records it.

Model files in Git, so the demo runs from a clone: the HOG + SVM models and the naive baselines of Track A (`models/classical/`, 14 files, 7 MB each or less) and the fine-tuned DINOv2 of seed 0 (`models/track-d-demo-model.zip`, 79 MB). `models/yolo/` holds the training curves, settings and example pictures of the YOLO runs, without the weights. All other weights (ResNet-50, Siamese, the other DINOv2 models, YOLO) are built by the commands above or shared outside Git.

## Data and licences

- Pyramid of Unas dataset: Franken and van Gemert, 2013. Research use.
- MMM and MEH datasets: Golyadkin et al., 2025. CC BY-SA 4.0.
- Sign descriptions of the demo: `Unikemet.txt`, Unicode Character Database 16.0.0, under the Unicode terms of use.

The datasets are not stored in this repository. Full references are in [docs/PROJECT_IDEA.md](docs/PROJECT_IDEA.md) and in the report.
