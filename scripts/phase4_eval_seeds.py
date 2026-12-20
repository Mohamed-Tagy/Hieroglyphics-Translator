"""Phase 4 Step 3 — evaluate all 3 seeds at plain full-page imgsz {640,768}.

Same settings: conf=0.001, iou=0.5, max_det=3000, same evaluator, same 10 val pages.
Inference via phase3a_infer.py (writes <tag>_val_i<img>_...json + meta);
evaluation via phase3a_eval.py (flat row with breakdowns/F1). Idempotent.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results/phase4"
PRED = RESULTS / "predictions"
PRED.mkdir(parents=True, exist_ok=True)

SEEDS = {
    0: "models/yolo/yolo26s_a2_i640_nbs4_seed0/weights/best.pt",
    1: "models/yolo/yolo26s_a2_i640_nbs4_seed1/weights/best.pt",
    2: "models/yolo/yolo26s_a2_i640_nbs4_seed2/weights/best.pt",
}


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=str(REPO_ROOT))


def main() -> None:
    rows = []
    for seed, weights in SEEDS.items():
        w = REPO_ROOT / weights
        if not w.is_file():
            print(f"MISSING weights for seed {seed}: {w}", file=sys.stderr)
            sys.exit(1)
        for img in (640, 768):
            out = PRED / f"seed{seed}_val_i{img}_conf0.001_iou0.5_maxdet3000.json"
            if out.is_file():
                print(f"skip infer (exists): {out.name}", flush=True)
            else:
                run(
                    [
                        sys.executable,
                        "scripts/phase3a_infer.py",
                        "--weights",
                        w,
                        "--model-tag",
                        f"seed{seed}",
                        "--imgsz",
                        img,
                    ]
                )
                # phase3a_infer writes to results/phase3a/predictions/; move it here
                produced = (
                    REPO_ROOT
                    / "results/phase3a/predictions"
                    / f"seed{seed}_val_i{img}_conf0.001_iou0.5_maxdet3000.json"
                )
                if produced.is_file():
                    produced.replace(out)
                    produced.with_suffix(".meta.json").replace(
                        out.with_suffix(".meta.json")
                    )
                else:
                    print(f"WARNING: expected {produced} not found", flush=True)
            ev = RESULTS / f"eval_seed{seed}_i{img}.json"
            if ev.is_file():
                print(f"skip eval (exists): {ev.name}", flush=True)
                rows.append(json.loads(ev.read_text())[0])
                continue
            run(
                [
                    sys.executable,
                    "scripts/phase3a_eval.py",
                    "--files",
                    out,
                    "--out",
                    ev,
                ]
            )
            rows.append(json.loads(ev.read_text())[0])
    (RESULTS / "eval_all_seeds.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {RESULTS/'eval_all_seeds.json'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()