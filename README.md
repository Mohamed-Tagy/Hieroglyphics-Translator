# Hieroglyphics-Translator

Egyptian hieroglyph detection and recognition. Final project for CSE 429, Computer Vision and Pattern Recognition, Fall 2026.

**What it does:** takes a picture of a hieroglyphic inscription, draws a box around each sign and labels it with its Gardiner code (the standard sign catalogue, for example `G17`).

**What it does not do:** it does not translate the text into a modern language. Despite the repository name, translation is out of scope.

**Status:** planning finished, implementation in progress. No results yet.

## The question

When a sign has very few training examples, or is written in a different style, which kind of model holds up best?

Five model families are trained and tested on one unified dataset with the same splits and the same scoring code:

| Track | Model family | Models |
|---|---|---|
| A | Classical | Random and most-frequent baselines, HOG + SVM, contour sign finder |
| B | CNN | Fine-tuned ResNet-50, Glyphnet |
| C | Metric learning | Siamese MobileNetV2 with nearest prototype |
| D | Transformer | Frozen DINOv2 with prototypes, k-NN, linear layer |
| E | Detector and pipeline | One-class YOLO detector with sliced inference |

## Where to start

| If you want to | Read |
|---|---|
| Understand the plan and why it looks this way | [docs/PROJECT_IDEA.md](docs/PROJECT_IDEA.md) |
| Know the rules for working in this repository (people and AI tools) | [GUIDELINES.md](GUIDELINES.md) |
| Get the data | [data/README.md](data/README.md) |
| See who owns what and what was decided | [docs/decisions.md](docs/decisions.md) |
| Write your paper review | [docs/reviews/README.md](docs/reviews/README.md) |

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

The same command scores pipeline files (`results/predictions/pipe_<detector>_<classifier>.json`: detector boxes with a Gardiner code each) and writes the end-to-end precision, recall and F1 to `results/metrics/pipeline_runs.csv`. A first pipeline file, Track A's contour boxes labelled by Track D's linear layer, is made by `python scripts/run_pipeline.py --config configs/transformer/pipe_contour-baseline_dinov2-small-linear.yaml`. The same script labels the boxes of any detector file named in its config.

Track D: to compute the frozen DINOv2 features of every crop, run `python scripts/extract_features.py --config configs/transformer/dinov2-small.yaml`. They go to `data/processed/features/` (not in Git). The first run downloads the network (about 88 MB) from Hugging Face.

Track C: to train the Siamese MobileNetV2 and write its prediction files, run `python scripts/train_siamese.py --config configs/metric/siamese-mnv2_p1_seed0.yaml` (and the same for seeds 1 and 2 and for `_p3_`). A run takes about 15 to 20 minutes on a 4 GB laptop GPU. The first run also pads and resizes every crop once into `data/interim/metric_crops_128.npy` (about 1.8 GB, not in Git). Each run writes `c_siamese-mnv2` (one prototype per class) and `c_siamese-mnv2-style` (one per class and writing style) for validation and test, and saves the weights to `models/metric/`. The settings were chosen with the configs in `configs/metric/study/` (add `--validation-only`).

Track D: to classify with the nearest prototype, run `python scripts/run_prototypes.py --config configs/transformer/dinov2-small-proto_p1.yaml` (one prototype per class) or the same with `dinov2-small-proto-style_p1.yaml` (one per class and writing style). Each run writes a validation and a test prediction file. Add `--validation-only` to leave the test signs untouched.

Track D: the nearest-neighbour classifier is `python scripts/run_knn.py --config configs/transformer/dinov2-small-knn_p1.yaml`. The trained linear layer is `python scripts/run_linear.py --config configs/transformer/dinov2-small-linear_p1.yaml`; it trains once per seed in the config, on a CPU, in under a minute per seed. Both have a `_p3` config for the style-shift protocol and accept `--validation-only`.

Track D in the pipeline or the demo: `DinoClassifier().load("models/transformer/d_dinov2-small-linear_p1_seed0.pt").predict(images)` takes a list of PIL images and returns `(label, score)` pairs. The class is in `src/hieroglyph/classification/transformer/classifier.py`. The checkpoint is written by `scripts/run_linear.py` (it is not in Git); a prototype checkpoint (`.npz`, from `scripts/run_prototypes.py`) works the same way. The first `load` downloads DINOv2 (about 88 MB).

## Repository layout

```
configs/      one YAML file per experiment, grouped by track
data/         datasets (not in Git) and the shared split files (in Git)
src/hieroglyph/   reusable code: data, evaluation, classification, detection, pipeline
scripts/      command-line entry points
notebooks/    exploration and Colab runners
tests/        tests for shared code
models/       trained weights (not in Git)
results/      prediction files, metrics, figures, example pictures
app/          demo
docs/         plan, decisions, reviews, report, poster, slides, video
```

The full tree with owners is in [GUIDELINES.md](GUIDELINES.md), section 4.

## Data and licences

- Pyramid of Unas dataset: Franken and van Gemert, 2013. Research use.
- MMM and MEH datasets: Golyadkin et al., 2025. CC BY-SA 4.0.

Datasets and model weights are not stored in this repository. Full references are in [docs/PROJECT_IDEA.md](docs/PROJECT_IDEA.md).
