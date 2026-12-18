# Data

Nothing in `raw/`, `interim/` or `processed/` is stored in Git. Only `splits/` is. Owner: Track A.

The contract for the split files (columns, label rules, protocols) is in [GUIDELINES.md](../GUIDELINES.md), section 5.

## Layout

```
data/
├── raw/          downloads, exactly as they arrive
│   ├── unas/
│   ├── mmm/
│   ├── meh/
│   └── unicode/  Unikemet.txt, the glossary source
├── interim/      temporary files made while building
├── processed/    the unified dataset
│   ├── crops/    one image per sign
│   ├── pages/    full pictures for the detector
│   └── features/ numbers computed from the crops by a frozen network (Track D)
├── splits/       crops.csv, pages.csv, pages_*.json, labels.json, summary.json   (in Git)
└── glossary.csv  sign descriptions for the demo, built by Track E  (in Git)
```

## Sources

| Dataset | Where | Put it in | Licence |
|---|---|---|---|
| Pyramid of Unas (Franken and van Gemert, 2013) | The author's archive, with crops, page pictures and box files: http://iamai.nl/downloads/GlyphDataset.zip (linked from https://github.com/morrisfranken/glyphreader) | `raw/unas/` | Research use. The authors ask that users have access to the source book (Piankoff, *The Pyramid of Unas*, 1955). |
| MMM | Link in https://github.com/imak-ai-lab/egyptian-hieroglyph-datasets (Google Drive zip) | `raw/mmm/` | CC BY-SA 4.0 |
| MEH | Same repository (Google Drive zip) | `raw/meh/` | CC BY-SA 4.0 |
| Unicode `Unikemet.txt`, version 16.0.0 (glossary source, Track E) | https://www.unicode.org/Public/16.0.0/ucd/Unikemet.txt | `raw/unicode/` | Unicode terms of use: https://www.unicode.org/terms_of_use.html |

## What is known about the raw formats

Checked against the downloaded files on 2026-12-16.

- **Unas crops:** 4,210 images, 179 of them labelled `UNKNOWN`, 171 other classes. The label is in the file name, for example `030000_S29.png` is picture 3, index 0, sign `S29`. The dataset's author notes that some labels may be wrong. We use the `Manual/Raw` crops (cut straight from the pictures), not the `Preprocessed` ones (resized to 50 by 75 with a filled background) and not the `Automated` ones.
- **Unas boxes:** one text file per picture; each line is `file name, left, top, right, bottom`, for example `030000_S29.png,71,27,105,104,`. Pictures used: 3, 5, 7, 9, 20, 21, 22, 23, 39, 41.
- **MMM:** 16,015 crops in ten style folders (`ABD`, `BAH`, `BIO`, `DEN`, `GLH`, `MED`, `SPL`, `STH`, `STN`, `UNC`), from 27 documents. File names look like `STN1_0_G5.png`: style and document, index, Gardiner code. The index follows reading order. All crops are square. `GLH` (4,030 crops) is a copy of the Unas crops and is left out. `UNC` is drawn from six computer fonts.
- **Unikemet.txt** (checked on 2026-12-15 from the file itself): tab-separated lines of code point, field name, value. It covers 5,067 hieroglyphs. The fields used for the glossary are `kEH_JSesh` (the code, for example `G17`), `kEH_Desc` (description), `kEH_Func` (function) and `kEH_FVal` (sound value). 3,740 signs have a code in Gardiner form, and 3,187 of those have a description. The glossary columns are in [GUIDELINES.md](../GUIDELINES.md), section 5.
- **MEH:** 56 page images and one `annotations.json` (the folder also holds one unused file, `58.JPG`). Each page has lines; each line has a reading direction and a list of signs with `label` (`Hieroglyph` or `Non-egypt`), `text` (Gardiner code) and corner coordinates `x1, y1, x2, y2` in pixels. 20,050 hieroglyph boxes and 362 `Non-egypt` boxes. Some codes carry a remark such as `S29*damaged*`.

## Audit (done on 2026-12-16)

- [x] Unas page pictures and box files obtained from the author's archive. All 4,210 boxes lie inside their picture and each crop matches its box.
- [x] Classes after label clean-up: Unas 171, MMM 516, MEH 668; 817 in total; 158 in all three.
- [x] Classes by number of training examples: 66 with none, 157 with one, 212 with 2 to 5, 231 with 6 to 20, 151 with more than 20.
- [x] MMM style GLH is a copy of the Unas crops (same 171 classes, same images) and is left out.
- [x] P3 holds out the MMM styles BAH and STN (photographed carved stone).
- [x] MEH pages are a mix: photographs of stone monuments, line drawings and printed book pages.
- [x] Labels that could not be mapped are listed in `splits/unmapped_labels.txt`.
- [x] Findings written in [docs/decisions.md](../docs/decisions.md).
- [x] No crop image is in more than one split (pixel content compared on 2026-12-17). 14 pairs of identical crops exist, each pair inside one document: 13 in MEH, 1 in MMM style UNC.
- [ ] One of those pairs has two different labels in the source: `mmm_UNC4_103` (`D52`) and `mmm_UNC4_200` (`D53`) are the same image. Kept as the source gives it.
- [ ] Meaning of each MMM style code. Not documented in the dataset; the paper is not open access. The descriptions used so far come from looking at the images.

## Building

From the repository root, with the environment installed:

```
python scripts/download_data.py
python scripts/build_dataset.py configs/data/data-v1.yaml
python -m pytest
```

1. `download_data.py` fetches the three archives (about 135 MB) into `raw/`, checks each against a SHA-256 hash and unpacks it.
2. `build_dataset.py` writes the crop and page images into `processed/` (about 255 MB) and the split files into `splits/`. It takes one to two minutes.
3. The tests check the split files: unique IDs, no group in two splits, clean labels, matching COCO files.

The build depends only on the raw files and the config, so everyone gets the same result. Your `splits/` folder must show no change in `git status` afterwards. If it does, tell the team before training anything.

The split files in Git are the reference. The images are not in Git; every member builds them locally with the two commands above.
