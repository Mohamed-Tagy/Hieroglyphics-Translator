"""Phase 4 Step 5 — generate configs/detection/frozen_detection.yaml.

Collects the three checkpoints + SHA-256, the selected configuration (plain
inference, i768, primary seed 1, operating threshold 0.25, map export conf 0.001),
reproducibility metadata, then prints the completed YAML's SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "configs/detection/frozen_detection.yaml"

CHECKPOINTS = {
    0: "models/yolo/yolo26s_a2_i640_nbs4_seed0/weights/best.pt",
    1: "models/yolo/yolo26s_a2_i640_nbs4_seed1/weights/best.pt",
    2: "models/yolo/yolo26s_a2_i640_nbs4_seed2/weights/best.pt",
}
PRETRAINED = "models/yolo26s.pt"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git() -> dict:
    commit = subprocess.run(
        ["git", "log", "--oneline", "-1"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()
    return {"commit": commit.split()[0] if commit else "NOT RECORDED", "dirty": bool(dirty)}


def versions() -> dict:
    import ultralytics, torch, sys, sahi

    class Q(str):
        """Force-quoted string so '+cu132' etc. stay literal in YAML."""

    yaml.SafeDumper.add_representer(
        Q, lambda d, data: d.represent_str(str(data))
    )
    return {
        "ultralytics": Q(ultralytics.__version__),
        "torch": Q(torch.__version__),
        "python": Q(sys.version.split()[0]),
        "sahi": Q(sahi.__version__),
    }


def main() -> None:
    ckpts = {}
    for seed, rel in CHECKPOINTS.items():
        p = REPO_ROOT / rel
        ckpts[f"seed{seed}"] = {"path": rel, "sha256": sha256(p)}

    data = {
        "freeze": "Phase 4 — Detection Freeze (validation only, no test access)",
        "checkpoints": ckpts,
        "pretrained_initialization": {
            "path": PRETRAINED,
            "sha256": sha256(REPO_ROOT / PRETRAINED),
        },
        "selected_configuration": {
            "primary_seed": 1,
            "training_imgsz": 640,
            "selected_inference_imgsz": 768,
            "iou": 0.5,
            "max_det": 3000,
            "map_export_conf": 0.001,
            "operating_conf_threshold": 0.25,
            "inference_method": "plain",
            "sahi": None,
        },
        "inference_method": {
            "type": "plain",
            "note": "Rule S: SAHI did not exceed plain by >=0.02 AP50 with macro not lower "
            "(Seed0: -0.0282; Seed1: -0.0016 tie), so plain inference is selected.",
        },
        "reproducibility": {
            "evaluator": {
                "maxDets": [100, 1000, 3000],
                "conf_map_export": 0.001,
                "iou": 0.5,
                "pages": "pages_val.json (10 pages, validation only)",
            },
            "versions": versions(),
            "git": git(),
        },
    }
    OUT.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"SHA-256(frozen_detection.yaml) = {sha256(OUT)}")


if __name__ == "__main__":
    main()