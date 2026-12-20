"""Write the prediction file of a trained ResNet-50 (Track B).

    python scripts/predict_cnn.py --config configs/cnn/resnet50_p1.yaml --seed 0
    python scripts/predict_cnn.py --config configs/cnn/resnet50_p1.yaml --seed 0 --split val

The test file goes to ``results/predictions/`` and the validation file to
``results/predictions/validation/``. A small ``.meta.json`` next to each file records
the settings and the validation accuracy of the checkpoint that was used.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from hieroglyph.classification.cnn.dataset import (
    HieroglyphCropDataset,
    active_class_map,
    check_p3_contract,
    protocol_from_config,
    split_column_for,
)
from hieroglyph.classification.cnn.model import get_resnet50_model
from hieroglyph.classification.cnn.runs import checkpoint_dir, model_tag, prediction_name
from hieroglyph.classification.cnn.transforms import build_transform


def main():
    parser = argparse.ArgumentParser(description="Predict with a fine-tuned ResNet-50")
    parser.add_argument("--config", type=str, default="configs/cnn/resnet50_p1.yaml")
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed of the run (default: the config's)"
    )
    parser.add_argument("--split", choices=["test", "val"], default="test")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"] if args.seed is None else args.seed
    protocol = protocol_from_config(config)
    data = config["data"]
    if protocol == "p3":
        check_p3_contract(data["csv_path"])

    class_map = active_class_map(data["csv_path"], data["labels_map_path"], protocol)
    if len(class_map) != data["num_classes"]:
        raise ValueError(
            f"{protocol} class list has {len(class_map)} codes, "
            f"but the config says num_classes={data['num_classes']}."
        )
    resize = data.get("resize", "stretch")
    # Every row of the split, UNKNOWN included: the prediction file must cover them all.
    dataset = HieroglyphCropDataset(
        csv_path=data["csv_path"],
        labels_map_path=data["labels_map_path"],
        split=args.split,
        transform=build_transform(data["img_size"], resize=resize),
        protocol=protocol,
        class_map=class_map,
        keep_unknown=True,
    )
    workers = int(config["training"].get("num_workers", 2))
    loader = DataLoader(
        dataset, batch_size=config["training"]["batch_size"], shuffle=False, num_workers=workers
    )
    idx_to_label = {idx: label for label, idx in class_map.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_path = Path(checkpoint_dir(config, seed)) / "best_checkpoint.pth"
    if not best_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found at: {best_path}")
    checkpoint = torch.load(best_path, map_location=device)
    if checkpoint.get("class_to_idx") != class_map:
        raise ValueError(
            "The class list in the checkpoint is not the one built from crops.csv. "
            "Refuse to predict with mismatched indices."
        )
    model = get_resnet50_model(num_classes=len(class_map), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    rows = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"predict {args.split}", leave=False):
            probabilities = F.softmax(model(batch["image"].to(device)), dim=1)
            top_probs, top_indices = torch.topk(
                probabilities, k=min(5, probabilities.size(1)), dim=1
            )
            for crop_id, probs, indices in zip(
                batch["crop_id"], top_probs.cpu(), top_indices.cpu()
            ):
                codes = [idx_to_label[int(i)] for i in indices]
                rows.append(
                    {
                        "crop_id": crop_id,
                        "pred_label": codes[0],
                        "score": float(probs[0]),
                        "top5": " ".join(codes),
                    }
                )
    predictions = pd.DataFrame(rows)

    # Same rows and the same order as crops.csv, and no row without a prediction.
    crops = pd.read_csv(data["csv_path"], dtype=str, keep_default_na=False)
    wanted = crops.loc[crops[split_column_for(protocol)] == args.split, ["crop_id"]]
    merged = wanted.merge(predictions, on="crop_id", how="left")
    if merged["pred_label"].isna().any() or len(merged) != len(predictions):
        raise RuntimeError("Some rows of the split have no prediction. Nothing was written.")

    out_dir = Path(config["saving"]["prediction_dir"])
    if args.split == "val":
        out_dir = out_dir / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / prediction_name(config, seed)
    merged.to_csv(out_path, index=False)

    history_path = best_path.parent / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else {}
    meta = {
        "track": "b",
        "model": model_tag(config),
        "protocol": protocol,
        "seed": seed,
        "split": args.split,
        "data_tag": config.get("data_tag"),
        "config": args.config.replace("\\", "/"),
        "rows": int(len(merged)),
        "classes": len(class_map),
        "settings": {
            "img_size": data["img_size"],
            "resize": resize,
            "augment": config.get("augment", {}),
            "training": config["training"],
        },
        "checkpoint_epoch": int(checkpoint["epoch"]) + 1,
        "checkpoint_val_acc": float(checkpoint["val_acc"]),
        "history": history.get("epochs", []),
        "torch": torch.__version__,
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{len(merged)} predictions written to {out_path}")


if __name__ == "__main__":
    main()
