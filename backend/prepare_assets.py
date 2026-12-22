"""Prepare the trusted DINO package and optional pinned HF backbone cache."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "backend/.runtime/dino"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-backbone", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ROOT / "models/track-d-demo-model.zip") as archive:
        for name in (
            "check.json",
            "class_mapping.json",
            "d_dinov2-small-ft_p1_seed0.pt",
            "labels.json",
            "preprocessing.json",
            "README.md",
        ):
            target = DEST / name
            if not target.exists():
                target.write_bytes(archive.read("track-d-demo-model/" + name))
    check = json.loads((DEST / "check.json").read_text())
    path = DEST / check["file"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.stat().st_size != check["bytes"] or digest != check["sha256"]:
        raise RuntimeError("DINO checkpoint verification failed")
    print(path.stat().st_size, digest)
    if args.download_backbone:
        os.environ["HF_HOME"] = str(DEST.parent / "hf")
        os.environ["HF_HUB_OFFLINE"] = "0"
        from huggingface_hub import snapshot_download

        snapshot = DEST.parent / "hf/hub/models--facebook--dinov2-small/snapshots" / REVISION
        # local_dir avoids requiring Windows developer-mode symlink privileges.
        print(
            snapshot_download(
                "facebook/dinov2-small",
                revision=REVISION,
                allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"],
                local_dir=snapshot,
                max_workers=1,
            )
        )


if __name__ == "__main__":
    main()
