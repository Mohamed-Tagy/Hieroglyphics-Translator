# Instructions for AI coding assistants

Before you write or change anything in this repository, read [GUIDELINES.md](GUIDELINES.md) in full. It is the single source of rules for this project. Section 10 is addressed to you.

The points that matter most:

- Find out which track (A to E) your user owns and change files only in that track.
- Use the shared dataset files in `data/splits/` and the prediction formats in GUIDELINES.md section 6 exactly. Do not create your own split, label mapping or metric.
- Never invent results, numbers, citations or dataset facts. Say what you have not run or verified.
- Tune on the validation split only.
- Keep solutions simple and explain them so the student can defend them.
- Do not write a student's individual paper review.
- Do not commit data, model weights or secrets.
- Do not add AI co-author trailers or "generated with" lines to commits.

The project plan is in [docs/PROJECT_IDEA.md](docs/PROJECT_IDEA.md). Team decisions are in [docs/decisions.md](docs/decisions.md).
