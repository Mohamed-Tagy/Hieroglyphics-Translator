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
│   └── pages/    full pictures for the detector
├── splits/       crops.csv, pages.csv, pages_*.json, labels.json   (in Git)
└── glossary.csv  sign descriptions for the demo, built by Track E  (in Git)
```

## Sources

| Dataset | Where | Put it in | Licence |
|---|---|---|---|
| Pyramid of Unas (Franken and van Gemert, 2013) | Crops: https://huggingface.co/datasets/HamdiJr/Egyptian_hieroglyphs. Page pictures and box files: the original archive linked from https://github.com/morrisfranken/glyphreader | `raw/unas/` | Research use. The authors ask that users have access to the source book (Piankoff, *The Pyramid of Unas*, 1955). |
| MMM | Link in https://github.com/imak-ai-lab/egyptian-hieroglyph-datasets (Google Drive zip) | `raw/mmm/` | CC BY-SA 4.0 |
| MEH | Same repository (Google Drive zip) | `raw/meh/` | CC BY-SA 4.0 |
| Unicode `Unikemet.txt`, version 16.0.0 (glossary source, Track E) | https://www.unicode.org/Public/16.0.0/ucd/Unikemet.txt | `raw/unicode/` | Unicode terms of use: https://www.unicode.org/terms_of_use.html |

## What is known about the raw formats

Checked on 2026-12-11 from the datasets' own READMEs. Confirm against the files during the audit.

- **Unas crops:** 4,210 images, 179 of them labelled `UNKNOWN`, 171 other classes. The label is in the file name, for example `030000_S29.png` is picture 3, index 0, sign `S29`. The dataset's author notes that some labels may be wrong.
- **Unas boxes:** one text file per picture; each line is `file name, left, top, right, bottom`, for example `030000_S29.png,71,27,105,104,`. Pictures used: 3, 5, 7, 9, 20, 21, 22, 23, 39, 41.
- **MMM:** 16,015 crops in ten style folders (`ABD`, `BAH`, `BIO`, `DEN`, `GLH`, `MED`, `SPL`, `STH`, `STN`, `UNC`). File names look like `STN1_0_G5.png`: style and document, index, Gardiner code.
- **Unikemet.txt** (checked on 2026-12-15 from the file itself): tab-separated lines of code point, field name, value. It covers 5,067 hieroglyphs. The fields used for the glossary are `kEH_JSesh` (the code, for example `G17`), `kEH_Desc` (description), `kEH_Func` (function) and `kEH_FVal` (sound value). 3,740 signs have a code in Gardiner form, and 3,187 of those have a description. The glossary columns are in [GUIDELINES.md](../GUIDELINES.md), section 5.
- **MEH:** 56 page images and one `annotations.json`. Each page has lines; each line has a reading direction and a list of signs with `text` (Gardiner code) and corner coordinates `x1, y1, x2, y2` in pixels.

## Audit checklist (before the freeze on 13 December)

- [ ] Unas page pictures and box files obtained, and boxes line up with the pictures
- [ ] Number of classes shared by Unas, MMM and MEH after label clean-up
- [ ] Number of classes with 1, 2 to 5, 6 to 20, more than 20 training examples
- [ ] Meaning of each MMM style code, and which styles are held out for P3
- [ ] Whether MEH pages are photos or drawings
- [ ] List of labels that could not be mapped, saved as `splits/unmapped_labels.txt`
- [ ] Findings written in [docs/decisions.md](../docs/decisions.md)

## Building

The build script and its command will be documented here by Track A once written. Until then this section is empty on purpose.
