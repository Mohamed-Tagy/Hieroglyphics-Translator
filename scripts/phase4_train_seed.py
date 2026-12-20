"""Phase 4 Step 2 — train Seeds 1 and 2 with the exact A2 recipe (only seed changes).

Mirrors scripts/phase3a_run.py exactly (flat override, YOLO(cfg['model']).train(**cfg))
so the training path is identical to Seed 0. Writes override.yaml BEFORE launching,
logs stdout+stderr to train.log, writes run_meta.json. Initializes from models/yolo26s.pt
only (never a trained checkpoint).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

A2_CONFIG = REPO_ROOT / "configs/detection/yolo26s_a2.yaml"
PRETRAINED = REPO_ROOT / "models/yolo26s.pt"
MODELS_YOLO = REPO_ROOT / "models/yolo"


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: phase4_train_seed.py <seed> <run_name>", file=sys.stderr)
        sys.exit(2)
    seed = int(sys.argv[1])
    run_name = sys.argv[2]

    cfg = yaml.safe_load(A2_CONFIG.read_text())
    train = cfg["train"]

    # Verify base config matches the frozen A2 recipe (imgsz/nbs/batch/patience/mosaic/epochs)
    assert int(train["imgsz"]) == 640, train["imgsz"]
    assert int(train["nbs"]) == 4, train["nbs"]
    assert int(train["batch"]) == 1, train["batch"]
    assert int(train["patience"]) == 50, train["patience"]
    assert float(train["mosaic"]) == 0.0, train["mosaic"]
    assert int(train["epochs"]) == 50, train["epochs"]

    run_dir = MODELS_YOLO / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    weights_path = str(PRETRAINED)  # never a trained checkpoint
    sha = hashlib.sha256(PRETRAINED.read_bytes()).hexdigest()
    print(f"WEIGHTS PATH USED: {weights_path}", flush=True)
    print(f"PRETRAINED SHA-256: {sha}", flush=True)

    # Flat override, identical structure to phase3a_run.py (train settings at top level)
    override = {
        "model": weights_path,
        "data": str(REPO_ROOT / "data/interim/yolo/dataset.yaml"),
        "task": "detect",
        "mode": "train",
        "imgsz": int(train["imgsz"]),
        "batch": int(train["batch"]),
        "nbs": int(train["nbs"]),
        "epochs": int(train["epochs"]),
        "patience": int(train["patience"]),
        "optimizer": train["optimizer"],
        "lr0": float(train["lr0"]),
        "lrf": float(train["lrf"]),
        "momentum": float(train["momentum"]),
        "weight_decay": float(train["weight_decay"]),
        "warmup_epochs": float(train["warmup_epochs"]),
        "mosaic": float(train["mosaic"]),
        "workers": int(train["workers"]),
        "seed": seed,  # ONLY change vs A2 seed0
        "deterministic": bool(train["deterministic"]),
        "max_det": int(train["max_det"]),
        "name": run_name,
        "exist_ok": True,
        "pretrained": True,
        "project": str(MODELS_YOLO),
    }
    (run_dir / "override.yaml").write_text(yaml.safe_dump(override), encoding="utf-8")

    log_path = run_dir / "train.log"
    env = {"PYTHONUNBUFFERED": "1", **__import__("os").environ}
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    with log_path.open("w") as logf:
        logf.write(f"# run_name={run_name} seed={seed} weights_path={weights_path}\n")
        logf.write(f"# pretrained_sha256={sha}\n")
        logf.write(f"# start_utc={started_utc}\n\n")
        logf.flush()
        proc = subprocess.run(
            [
                sys.executable,
                "-u",
                "-c",
                "from ultralytics import YOLO; import yaml;"
                f"cfg=yaml.safe_load(open({str(run_dir / 'override.yaml')!r}));"
                "YOLO(cfg['model']).train(**cfg)",
            ],
            stdout=logf,
            stderr=subprocess.STDOUT,
            cwd=str(REPO_ROOT),
            env=env,
        )
        rc = proc.returncode
    elapsed = time.perf_counter() - t0
    with log_path.open("a") as logf:
        logf.write(f"\n# DRIVER EXIT: {rc}  elapsed={elapsed:.1f}s\n")

    results_csv = run_dir / "results.csv"
    meta = {
        "run_name": run_name,
        "seed": seed,
        "weights_path": weights_path,
        "pretrained_sha256": sha,
        "config": str(A2_CONFIG),
        "imgsz": int(train["imgsz"]),
        "epochs_requested": int(train["epochs"]),
        "nbs": int(train["nbs"]),
        "batch": int(train["batch"]),
        "patience": int(train["patience"]),
        "driver_exit": rc,
        "wall_sec": round(elapsed, 1),
        "started_utc": started_utc,
        "results_csv_rows": len(list(__import__("csv").DictReader(results_csv.open())))
        if results_csv.is_file()
        else None,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"DRIVER EXIT: {rc}  elapsed={elapsed/60:.1f} min  -> {run_dir}", flush=True)
    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()