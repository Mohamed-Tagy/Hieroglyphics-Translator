import os
import argparse
import random
import json
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# Import modules from src package
from hieroglyph.classification.cnn.dataset import (
    HieroglyphCropDataset,
    active_class_map,
    check_p3_contract,
    protocol_from_config,
)
from hieroglyph.classification.cnn.model import get_resnet50_model
from hieroglyph.classification.cnn.loss import get_weighted_cross_entropy_loss

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    parser = argparse.ArgumentParser(description="Train CNN (ResNet-50) for Hieroglyph Classification")
    parser.add_argument("--config", type=str, default="configs/cnn/resnet50_p1.yaml", help="Path to YAML config")
    parser.add_argument("--resume", action="store_true", help="Resume training from latest checkpoint")
    parser.add_argument("--smoke-test", action="store_true", help="Run a fast smoke test with 2 batches")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Set seed
    set_seed(config["seed"])
    protocol = protocol_from_config(config)

    # Define transforms
    train_transform = transforms.Compose([
        transforms.Resize((config["data"]["img_size"], config["data"]["img_size"])),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((config["data"]["img_size"], config["data"]["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # P1: labels.json indices, rows from the split column.
    # P3: shared train/test codes renumbered from 0, rows from split_p3.
    class_map = active_class_map(
        config["data"]["csv_path"],
        config["data"]["labels_map_path"],
        protocol,
    )
    if len(class_map) != config["data"]["num_classes"]:
        raise ValueError(
            f"{protocol} class map has {len(class_map)} codes, "
            f"but the config says num_classes={config['data']['num_classes']}."
        )

    dataset_kwargs = {
        "csv_path": config["data"]["csv_path"],
        "labels_map_path": config["data"]["labels_map_path"],
        "protocol": protocol,
        "class_map": class_map,
    }
    train_dataset = HieroglyphCropDataset(split="train", transform=train_transform, **dataset_kwargs)
    val_dataset = HieroglyphCropDataset(split="val", transform=val_transform, **dataset_kwargs)
    # Count the test rows here. This does not predict or score them.
    test_dataset = HieroglyphCropDataset(split="test", transform=None, **dataset_kwargs)

    print(f"{protocol.upper()} train count: {len(train_dataset)}")
    print(f"{protocol.upper()} validation count: {len(val_dataset)}")
    print(f"{protocol.upper()} test count: {len(test_dataset)}")
    print(f"Active {protocol.upper()} class count: {len(class_map)}")
    if protocol == "p3":
        check_p3_contract(config["data"]["csv_path"])
        outside_train = int((~train_dataset.df["label"].isin(class_map)).sum())
        outside_val = int((~val_dataset.df["label"].isin(class_map)).sum())
        print(f"P3 train rows outside the active class space: {outside_train}")
        print(f"P3 validation rows outside the active class space: {outside_val}")
        print(
            "P3 loss ignores those rows (target -1). "
            "The head only has the Gardiner codes shared by P3 train and P3 test."
        )

    # Load DataLoaders. The smoke test stays in this process: extra workers
    # on Windows keep running after the two-batch break.
    batch_size = config["training"]["batch_size"]
    num_workers = 0 if args.smoke_test else 2
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    # Initialize Model, Loss and Optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_resnet50_model(num_classes=len(class_map), pretrained=True).to(device)

    criterion = get_weighted_cross_entropy_loss(
        csv_path=config["data"]["csv_path"],
        labels_map_path=config["data"]["labels_map_path"],
        max_weight=config["training"]["max_weight"],
        protocol=protocol,
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )

    checkpoint_dir = config["saving"]["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)
    latest_ckpt_path = os.path.join(checkpoint_dir, "latest_checkpoint.pth")
    best_ckpt_path = os.path.join(checkpoint_dir, "best_checkpoint.pth")

    start_epoch = 0
    best_val_acc = -1.0

    # Support Resuming
    if args.resume and os.path.exists(latest_ckpt_path):
        print(f"Resuming training from checkpoint: {latest_ckpt_path}")
        checkpoint = torch.load(latest_ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_acc = checkpoint.get("best_val_acc", -1.0)
        print(f"Resumed from epoch {start_epoch} with best validation accuracy: {best_val_acc:.4f}")

    epochs = config["training"]["epochs"]
    if args.smoke_test:
        print("Smoke test active: setting total training epochs to 1.")
        epochs = 1

    for epoch in range(start_epoch, epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")
        
        # Training loop
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        batch_count = 0
        for batch in tqdm(train_loader, desc="Training"):
            images = batch["image"].to(device)
            targets = batch["label_idx"].to(device)
            # P1 train targets are all valid class indices. P3 uses -1 for a
            # crop whose code is outside the shared class space; that loss
            # ignores those rows, and so does this accuracy.
            valid = targets >= 0
            n_valid = int(valid.sum().item())
            batch_count += 1
            if n_valid == 0:
                if args.smoke_test and batch_count >= 2:
                    print("Smoke test: stopping training after 2 batches.")
                    break
                continue

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * n_valid
            _, preds = torch.max(outputs, 1)
            correct += (preds[valid] == targets[valid]).sum().item()
            total += n_valid

            if args.smoke_test and batch_count >= 2:
                print("Smoke test: stopping training after 2 batches.")
                break

        if total == 0:
            raise RuntimeError("No training rows in the active class space were seen.")
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        print(f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f}")

        # Validation loop (Never evaluate test predictions during tuning!)
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        val_batch_count = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                images = batch["image"].to(device)
                targets = batch["label_idx"].to(device)
                valid = targets >= 0
                n_valid = int(valid.sum().item())
                val_batch_count += 1
                if n_valid == 0:
                    if args.smoke_test and val_batch_count >= 2:
                        print("Smoke test: stopping validation after 2 batches.")
                        break
                    continue

                outputs = model(images)
                loss = criterion(outputs, targets)

                val_loss += loss.item() * n_valid
                _, preds = torch.max(outputs, 1)
                val_correct += (preds[valid] == targets[valid]).sum().item()
                val_total += n_valid

                if args.smoke_test and val_batch_count >= 2:
                    print("Smoke test: stopping validation after 2 batches.")
                    break

        if val_total == 0:
            raise RuntimeError("No validation rows in the active class space were seen.")
        val_epoch_loss = val_loss / val_total
        val_epoch_acc = val_correct / val_total
        print(f"Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.4f}")

        # A two-batch smoke test is not a trained model. Leave models/ alone.
        if args.smoke_test:
            print("Smoke test: checkpoints were not saved.")
            continue

        # Save latest checkpoint
        checkpoint_state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_acc": best_val_acc,
            "val_acc": val_epoch_acc,
            "val_loss": val_epoch_loss,
        }
        if protocol == "p3":
            checkpoint_state["protocol"] = protocol
            checkpoint_state["class_to_idx"] = class_map
        torch.save(checkpoint_state, latest_ckpt_path)

        # Save best checkpoint
        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            checkpoint_state["best_val_acc"] = best_val_acc
            torch.save(checkpoint_state, best_ckpt_path)
            print(f"=> New best model saved with Val Acc: {best_val_acc:.4f}")

if __name__ == "__main__":
    main()
