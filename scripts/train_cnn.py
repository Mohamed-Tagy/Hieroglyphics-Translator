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
from hieroglyph.classification.cnn.dataset import HieroglyphCropDataset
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

    # Load Datasets (Train on split='train', Tune on split='val')
    train_dataset = HieroglyphCropDataset(
        csv_path=config["data"]["csv_path"],
        labels_map_path=config["data"]["labels_map_path"],
        split="train",
        transform=train_transform
    )

    val_dataset = HieroglyphCropDataset(
        csv_path=config["data"]["csv_path"],
        labels_map_path=config["data"]["labels_map_path"],
        split="val",
        transform=val_transform
    )

    # Load DataLoaders
    batch_size = config["training"]["batch_size"]
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Initialize Model, Loss and Optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_resnet50_model(num_classes=config["data"]["num_classes"], pretrained=True).to(device)

    criterion = get_weighted_cross_entropy_loss(
        csv_path=config["data"]["csv_path"],
        labels_map_path=config["data"]["labels_map_path"],
        max_weight=config["training"]["max_weight"]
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

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

            batch_count += 1
            if args.smoke_test and batch_count >= 2:
                print("Smoke test: stopping training after 2 batches.")
                break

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

                outputs = model(images)
                loss = criterion(outputs, targets)

                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == targets).sum().item()
                val_total += targets.size(0)

                val_batch_count += 1
                if args.smoke_test and val_batch_count >= 2:
                    print("Smoke test: stopping validation after 2 batches.")
                    break

        val_epoch_loss = val_loss / val_total
        val_epoch_acc = val_correct / val_total
        print(f"Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.4f}")

        # Save latest checkpoint
        checkpoint_state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_acc": best_val_acc,
            "val_acc": val_epoch_acc,
            "val_loss": val_epoch_loss
        }
        torch.save(checkpoint_state, latest_ckpt_path)

        # Save best checkpoint
        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            checkpoint_state["best_val_acc"] = best_val_acc
            torch.save(checkpoint_state, best_ckpt_path)
            print(f"=> New best model saved with Val Acc: {best_val_acc:.4f}")

if __name__ == "__main__":
    main()
