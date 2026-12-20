"""Phase 3A driver: 1-epoch probe then full run, with full logging + run metadata.

Usage:
    python scripts/phase3a_run.py <config.yaml> <run_name> [--probe]
Writes models/yolo/<run_name>/train.log (stdout+stderr), args.yaml (auto),
results.csv (auto), and run_meta.json (weights path, versions, git, timings,
memory, runtime optimizer/lr read back from results.csv).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_YOLO = REPO_ROOT / "models" / "yolo"


def git_info() -> dict:
    def g(*args: str) -> str:
        try:
            return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()
        except Exception:
            return "NOT RECORDED"

    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
    )
    return {
        "commit": g("rev-parse", "HEAD"),
        "dirty": bool(status.strip()),
        "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
    }


def versions() -> dict:
    import ultralytics

    return {
        "ultralytics": ultralytics.__version__,
        "python": platform.python_version(),
        "torch": getattr(__import__("torch"), "__version__", "NOT RECORDED"),
        "cuda": getattr(__import__("torch"), "version_cuda", "NOT RECORDED"),
    }


def read_runtime_opt(results_csv: Path) -> dict:
    """Read runtime optimizer/lr from results.csv lr columns (lr0 is the weight-group lr)."""
    if not results_csv.is_file():
        return {"runtime_lr_pg0": "NOT RECORDED"}
    import csv as _csv

    with results_csv.open(newline="") as f:
        rows = list(_csv.DictReader(f))
    if not rows:
        return {"runtime_lr_pg0": "NOT RECORDED"}
    lrs = [float(r["lr/pg0"]) for r in rows if r.get("lr/pg0")]
    return {
        "runtime_lr_pg0_first": lrs[0],
        "runtime_lr_pg0_peak": max(lrs),
        "runtime_lr_pg0_last": lrs[-1],
        "epochs_logged": len(rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("run_name")
    ap.add_argument("--probe", action="store_true", help="1-epoch probe only")
    ap.add_argument("--epochs", type=int, default=None, help="override epochs (probe)")
    ap.add_argument("--project", type=Path, default=None, help="override project dir")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    train_cfg = cfg.get("train", {})
    imgsz = int(train_cfg.get("imgsz", 512))
    weights_model = str(cfg["model"])
    # resolve weights: local repo copy if present, else ultralytics name
    local_weights = REPO_ROOT / "models" / weights_model
    weights_path = str(local_weights) if local_weights.is_file() else weights_model

    run_dir = (args.project or MODELS_YOLO) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"

    epochs = args.epochs if args.epochs is not None else int(train_cfg.get("epochs", 50))

    # Build an override YAML with the given epochs and explicit pretrained weights path
    import tempfile

    override = {
        "model": weights_path,
        "data": str(
            REPO_ROOT
            / "data"
            / "interim"
            / "yolo"
            / "dataset.yaml"
        ),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": int(train_cfg.get("batch", 1)),
        "nbs": int(train_cfg.get("nbs", 64)),
        "patience": int(train_cfg.get("patience", 50)),
        "optimizer": train_cfg.get("optimizer", "auto"),
        "lr0": float(train_cfg.get("lr0", 0.01)),
        "lrf": float(train_cfg.get("lrf", 0.01)),
        "momentum": float(train_cfg.get("momentum", 0.937)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.0005)),
        "warmup_epochs": float(train_cfg.get("warmup_epochs", 3.0)),
        "mosaic": float(train_cfg.get("mosaic", 0.0)),
        "workers": int(train_cfg.get("workers", 0)),
        "seed": int(train_cfg.get("seed", 0)),
        "deterministic": bool(train_cfg.get("deterministic", True)),
        "max_det": int(train_cfg.get("max_det", 1000)),
        "project": str(args.project or MODELS_YOLO),
        "name": args.run_name,
        "exist_ok": True,
        "pretrained": True,
        "verbose": True,
        "plots": True,
        "save": True,
        "val": True,
        "device": "cpu" if False else "",
    }

    print(f"WEIGHTS PATH USED: {weights_path}")
    print(f"RUN NAME: {args.run_name}  imgsz={imgsz}  epochs={epochs}  nbs={override['nbs']}")
    print(f"MODE: {'PROBE (1 epoch)' if args.probe else 'FULL'}")
    print(f"start (UTC): {datetime.now(timezone.utc).isoformat()}")

    # Write the override config BEFORE launching (the subprocess reads it)
    (run_dir / "override.yaml").write_text(yaml.safe_dump(override), encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    # Log full console output (stdout+stderr) to train.log
    with log_path.open("w") as logf:
        logf.write(f"# run_name={args.run_name} probe={args.probe} epochs={epochs}\n")
        logf.write(f"# weights_path={weights_path}\n")
        logf.write(f"# start_utc={datetime.now(timezone.utc).isoformat()}\n\n")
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
            env=env,
        )
        rc = proc.returncode

    print(f"training exit code: {rc}")
    print(f"train.log: {log_path}")

    # Write run metadata

    results_csv = run_dir / "results.csv"
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    meta = {
        "run_name": args.run_name,
        "probe": bool(args.probe),
        "weights_path": weights_path,
        "config": str(args.config),
        "imgsz": imgsz,
        "epochs_requested": epochs,
        "nbs": override["nbs"],
        "batch": override["batch"],
        "patience": override["patience"],
        "optimizer_cfg": override["optimizer"],
        "lr0_cfg": override["lr0"],
        "lrf_cfg": override["lrf"],
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "exit_code": rc,
        "results_csv_rows": None,
        "runtime": read_runtime_opt(results_csv),
        "best_pt_exists": best_pt.is_file(),
        "last_pt_exists": last_pt.is_file(),
        "versions": versions(),
        "git": git_info(),
    }
    if results_csv.is_file():
        import csv as _csv

        with results_csv.open(newline="") as f:
            meta["results_csv_rows"] = len(list(_csv.DictReader(f)))
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, default=str), encoding="utf-8"
    )
    print(f"run_meta.json written; results.csv rows={meta['results_csv_rows']}")
    print(f"finished (UTC): {datetime.now(timezone.utc).isoformat()}")


if __name__ == "__main__":
    main()