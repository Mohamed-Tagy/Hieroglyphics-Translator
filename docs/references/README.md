# Reading list

Do not commit PDFs of published papers here; link to them. Facts below were checked on 2026-12-11.

## Papers behind the tracks

| Ref | Paper | Used for | Link |
|---|---|---|---|
| [1] | Fuentes-Jimenez et al., 2025. OCR-PT-CT: metric learning for hieroglyphs | Track C; also defines the HOG + SVM and CNN baselines | https://arxiv.org/abs/2512.24197 |
| [2] | Golyadkin et al., ICCV 2025. MEH dataset and toolkit | Track E data | https://openaccess.thecvf.com/content/ICCV2025/html/Golyadkin_MEH_A_Multi-Style_Dataset_and_Toolkit_for_Advancing_Egyptian_Hieroglyph_ICCV_2025_paper.html |
| [5] | Franken and van Gemert, ACM MM 2013. Pyramid of Unas dataset | Track A; main dataset | https://jvgemert.github.io/pub/FrankenACMMM13egyptian.pdf |
| [6] | Golyadkin et al., ACM MM 2025. MMM: classification across writing styles | Style-shift protocol P3 | https://doi.org/10.1145/3746027.3754797 |
| [7] | Oquab et al., TMLR 2024. DINOv2 | Track D | https://arxiv.org/abs/2304.07193 |
| [8] | Barucci et al., IEEE Access 2021. Glyphnet | Track B | https://ieeexplore.ieee.org/document/9528382 |

## Background

| Ref | Paper | Why read it | Link |
|---|---|---|---|
| [3] | Fuentes-Ferrer et al., Applied Soft Computing 2025 | ConvNeXt ensemble with cross-validation voting. Dataset availability unverified, so not used. | https://doi.org/10.1016/j.asoc.2025.112793 |
| [4] | Nasser et al., 2025. HieroGlyphTranslator | Contour and Detectron2 segmentation on the Unas data | https://arxiv.org/abs/2512.03817 |
| [9] | Toutou et al., 2026. Data contamination in hieroglyphic translation | Why we do not claim translation, and why split hygiene matters | https://arxiv.org/abs/2605.07453 |

## Code and data

| What | Link |
|---|---|
| MMM, MEH, MuMMy datasets | https://github.com/imak-ai-lab/egyptian-hieroglyph-datasets |
| Unas crops mirror | https://huggingface.co/datasets/HamdiJr/Egyptian_hieroglyphs |
| Original Unas dataset repository | https://github.com/morrisfranken/glyphreader |
| Glyphnet, authors' code | https://github.com/GAIA-IFAC-CNR/Glyphnet |
| Glyphnet, PyTorch version | https://github.com/alexeyev/glyphnet-pytorch |

## Numbers worth knowing from [1]

Balanced accuracy, from the paper's results section:

| Setting | Metric learning | Fine-tuned CNN | HOG + SVM |
|---|---:|---:|---:|
| 140 classes, random 15% test split | 97.70% | 96.20% | 93.50% |
| 140 classes, 10 held-out pages | 93.5% | 84.20% | 88.43% |
| 222 classes, random 15% test split | 95.90% | 74.55% | 89.64% |
| 222 classes, 10 held-out pages | 88.9% | 58.75% | 78.81% |

The abstract of [1] gives 93.87% for the CNN; the results section gives 96.20% for the same 140-class random split. Quote the results section.
