"""Sequentially evaluate all 12 Phase 3A prediction files (with breakdowns),
appending one JSON row per file to results/phase3a/eval_all_rows.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phase3a_eval import evaluate_one  # reuse logic

PRED = Path(__file__).resolve().parent.parent / "results" / "phase3a" / "predictions"
OUT = Path(__file__).resolve().parent.parent / "results" / "phase3a" / "eval_all_rows.json"

TAGS = ["baseline", "a1_i512", "a2_i640"]
IMGS = [512, 640, 768, 1024]

rows = []
if OUT.is_file():
    rows = json.loads(OUT.read_text())

done_files = {r["file"] for r in rows}
for tag in TAGS:
    for im in IMGS:
        pf = PRED / f"{tag}_val_i{im}_conf0.001_iou0.5_maxdet3000.json"
        if not pf.is_file():
            print(f"MISSING {pf}", flush=True)
            continue
        if pf.name in done_files:
            print(f"SKIP (done) {pf.name}", flush=True)
            continue
        print(f"EVAL {pf.name} ...", flush=True)
        r = evaluate_one(pf)
        rows.append(r)
        OUT.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
        print(f"  -> AP50={r['AP50']} AP={r['AP']} preds={r['num_predictions']} (rows={len(rows)})", flush=True)

print("ALL_EVALS_COMPLETE", flush=True)