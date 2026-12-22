from dataclasses import dataclass
import os
from pathlib import Path

from hieroglyph.utils.paths import REPO_ROOT, splits_dir

RUNTIME = REPO_ROOT / "backend/.runtime"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
THRESHOLDS = {"contour": 0.70, "yolo": 0.25}


def path(key: str, default: Path) -> Path:
    value = Path(os.environ.get(key, str(default)))
    return value if value.is_absolute() else REPO_ROOT / value


@dataclass
class Settings:
    device: str = os.getenv("DEVICE", "cpu")
    hog: Path = path("HOG_CHECKPOINT", REPO_ROOT / "models/classical/a_hog-svm_p1_seed0.joblib")
    dino: Path = path("DINO_CHECKPOINT", RUNTIME / "dino/d_dinov2-small-ft_p1_seed0.pt")
    mapping: Path = path("DINO_MAPPING", RUNTIME / "dino/class_mapping.json")
    yolo: Path = path(
        "YOLO_CHECKPOINT", REPO_ROOT / "models/yolo/yolo26s_a2_i640_nbs4_seed1/weights/best.pt"
    )
    glossary: Path = path(
        "GLOSSARY_CSV",
        (
            REPO_ROOT / "data/glossary.csv"
            if (REPO_ROOT / "data/glossary.csv").is_file()
            else RUNTIME / "glossary.csv"
        ),
    )
    labels: Path = splits_dir() / "labels.json"
    hf_home: Path = path("HF_HOME", RUNTIME / "hf")
    cors_origins: str = os.getenv("CORS_ORIGINS", "")
