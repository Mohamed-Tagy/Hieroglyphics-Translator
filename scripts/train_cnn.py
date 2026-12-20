"""Fine-tune ResNet-50 on the sign crops (Track B).

    python scripts/train_cnn.py --config configs/cnn/resnet50_p1.yaml --seed 0

Trains for the number of epochs in the config, measures the validation rows after every
epoch and keeps the weights of the best epoch in
``models/cnn/<model>_<protocol>_seed<n>/best_checkpoint.pth``. The test rows are counted
but never read. ``history.json`` in the same folder records every epoch.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from hieroglyph.classification.cnn.dataset import (
    HieroglyphCropDataset,
    active_class_map,
    check_p3_contract,
    protocol_from_config,
)
from hieroglyph.classification.cnn.loss import get_weighted_cross_entropy_loss
from hieroglyph.classification.cnn.model import get_resnet50_model
from hieroglyph.classification.cnn.runs import checkpoint_dir, model_tag
from hieroglyph.classification.cnn.transforms import build_transform
from hieroglyph.utils.seed import set_seed


def run_epoch(
    model, loader, criterion, device, optimizer=None, amp=False, max_batches=None, desc=""
):
    """One pass over ``loader``. Trains if ``optimizer`` is given. Returns (loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    scaler = run_epoch.scaler if training else None
    with torch.set_grad_enabled(training):
        for batch_number, batch in enumerate(tqdm(loader, desc=desc, leave=False), start=1):
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["label_idx"].to(device, non_blocking=True)
            # A target of -1 is a label outside the class list. The loss and this
            # accuracy both leave such rows out.
            valid = targets >= 0
            n_valid = int(valid.sum().item())
            if n_valid:
                with torch.autocast(device_type=device.type, enabled=amp):
                    outputs = model(images)
                    loss = criterion(outputs.float(), targets)
                if training:
                    optimizer.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                total_loss += loss.item() * n_valid
                correct += (outputs.argmax(dim=1)[valid] == targets[valid]).sum().item()
                total += n_valid
            if max_batches and batch_number >= max_batches:
                break
    if total == 0:
        raise RuntimeError(f"No rows of the class list were seen ({desc}).")
    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune ResNet-50 for hieroglyph classification"
    )
    parser.add_argument("--config", type=str, default="configs/cnn/resnet50_p1.yaml")
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed of this run (default: the config's)"
    )
    parser.add_argument("--resume", action="store_true", help="Continue from the latest checkpoint")
    parser.add_argument("--smoke-test", action="store_true", help="Two batches, nothing saved")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    seed = config["seed"] if args.seed is None else args.seed
    set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    protocol = protocol_from_config(config)

    data, training = config["data"], config["training"]
    augment = config.get("augment", {})
    resize = data.get("resize", "stretch")
    weight_mode = training.get("class_weights", "inverse")
    amp = bool(training.get("amp", False))
    train_transform = build_transform(
        data["img_size"],
        resize=resize,
        train=True,
        hflip=augment.get("hflip", True),
        rotation=augment.get("rotation", 15),
    )
    val_transform = build_transform(data["img_size"], resize=resize)

    # P1: every code of labels.json. P3: the codes of the P3 training rows.
    class_map = active_class_map(data["csv_path"], data["labels_map_path"], protocol)
    if len(class_map) != data["num_classes"]:
        raise ValueError(
            f"{protocol} class list has {len(class_map)} codes, "
            f"but the config says num_classes={data['num_classes']}."
        )
    if protocol == "p3":
        check_p3_contract(data["csv_path"])

    dataset_kwargs = {
        "csv_path": data["csv_path"],
        "labels_map_path": data["labels_map_path"],
        "protocol": protocol,
        "class_map": class_map,
    }
    train_dataset = HieroglyphCropDataset(
        split="train", transform=train_transform, **dataset_kwargs
    )
    val_dataset = HieroglyphCropDataset(split="val", transform=val_transform, **dataset_kwargs)
    # Count the test rows here. This does not predict or score them.
    test_dataset = HieroglyphCropDataset(split="test", transform=None, **dataset_kwargs)
    val_outside = int((~val_dataset.df["label"].isin(class_map)).sum())
    print(
        f"{model_tag(config)} {protocol} seed {seed}: train {len(train_dataset)}, "
        f"validation {len(val_dataset)} ({val_outside} outside the class list, ignored), "
        f"test {len(test_dataset)}, classes {len(class_map)}"
    )

    # The smoke test stays in this process: extra workers on Windows keep running
    # after the two-batch break.
    workers = 0 if args.smoke_test else int(training.get("num_workers", 2))
    loader_kwargs = {
        "batch_size": training["batch_size"],
        "num_workers": workers,
        "pin_memory": True,
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_resnet50_model(num_classes=len(class_map), pretrained=True).to(device)
    criterion = get_weighted_cross_entropy_loss(
        csv_path=data["csv_path"],
        labels_map_path=data["labels_map_path"],
        max_weight=training["max_weight"],
        protocol=protocol,
        mode=weight_mode,
    ).to(device)
    optimizer = optim.AdamW(
        model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    run_epoch.scaler = torch.amp.GradScaler(device.type, enabled=amp)

    folder = Path(checkpoint_dir(config, seed))
    latest_path, best_path = folder / "latest_checkpoint.pth", folder / "best_checkpoint.pth"
    history_path = folder / "history.json"
    start_epoch, best_val_acc, history = 0, -1.0, []
    if args.resume and latest_path.exists():
        checkpoint = torch.load(latest_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_acc = checkpoint.get("best_val_acc", -1.0)
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))["epochs"][:start_epoch]
        print(f"Resumed after epoch {start_epoch}, best validation accuracy {best_val_acc:.4f}")

    epochs = 1 if args.smoke_test else training["epochs"]
    limit = 2 if args.smoke_test else None
    for epoch in range(start_epoch, epochs):
        started = time.time()
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            amp,
            limit,
            f"train {epoch + 1}/{epochs}",
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device, None, amp, limit, f"validate {epoch + 1}/{epochs}"
        )
        is_best = val_acc > best_val_acc
        best_val_acc = max(best_val_acc, val_acc)
        print(
            f"epoch {epoch + 1}/{epochs}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f}{' (best so far)' if is_best else ''} | "
            f"{time.time() - started:.0f}s",
            flush=True,
        )
        # A two-batch smoke test is not a trained model. Leave models/ alone.
        if args.smoke_test:
            print("Smoke test: nothing was saved.")
            continue

        folder.mkdir(parents=True, exist_ok=True)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "seconds": round(time.time() - started, 1),
            }
        )
        best_epoch = max(history, key=lambda row: row["val_acc"])["epoch"]
        history_path.write_text(
            json.dumps({"best_epoch": best_epoch, "epochs": history}, indent=2), encoding="utf-8"
        )
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "best_val_acc": best_val_acc,
            "val_acc": val_acc,
            "val_loss": val_loss,
            "class_to_idx": class_map,
            "img_size": data["img_size"],
            "resize": resize,
            "protocol": protocol,
            "seed": seed,
            "model": model_tag(config),
        }
        if is_best:
            torch.save(state, best_path)
        # The latest checkpoint also holds the optimiser, so training can be resumed.
        torch.save({**state, "optimizer_state_dict": optimizer.state_dict()}, latest_path)


if __name__ == "__main__":
    main()
