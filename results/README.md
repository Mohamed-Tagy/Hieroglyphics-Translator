# Results

Formats and naming are defined in [GUIDELINES.md](../GUIDELINES.md), section 6.

| Folder | Contents | In Git |
|---|---|---|
| `predictions/` | One file per run, written by the track that ran it | Yes |
| `metrics/` | Scores computed from prediction files by the shared scoring code (Track D) | Yes |
| `figures/` | Plots for the report, made by scripts | Yes |
| `qualitative/` | Success and failure pictures, with a note on where each input image came from | Yes, keep files small |

File names:

- Classifier: `<track>_<model>_<protocol>_seed<n>.csv`, for example `c_siamese-mnv2_p1_seed0.csv`
- Detector: `det_<model>_<variant>.json`, for example `det_yolo-s_sliced.json`
- Pipeline: `pipe_<detector>_<classifier>.json`

Score tables, written by `python scripts/score_predictions.py`:

- `metrics/classification_runs.csv`: one row per run and group of test signs
- `metrics/classification_summary.csv`: mean and standard deviation over the seeds of each model

The groups and the way the scores are computed are described in [GUIDELINES.md](../GUIDELINES.md), section 6.

Do not edit files in `metrics/` by hand. Do not put a number in the report that is not in `metrics/`.
