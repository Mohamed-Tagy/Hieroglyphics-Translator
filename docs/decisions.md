# Decision log

Newest entries at the bottom. One entry per decision: date, what was decided, why, who agreed. If an entry changes a rule in [GUIDELINES.md](../GUIDELINES.md), update that file in the same pull request.

## Team

| Track | Member | GitHub username | Compute |
|---|---|---|---|
| A, classical + unified dataset | to fill in | | Colab or Kaggle |
| B, CNN + report | to fill in | | Local GPU |
| C, metric learning + poster, slides, video | to fill in | | Local GPU |
| D, transformer + scoring code | to fill in | | Colab or Kaggle |
| E, detector, pipeline + demo and glossary | to fill in | | Local GPU |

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

- Which MMM styles are held out for protocol P3? Decide in the data audit.
- Are the Unas page pictures and box files obtainable? If not, the detector uses MEH only.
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
