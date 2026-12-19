import os
import argparse
import json
import yaml
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# Import modules from src package
from hieroglyph.classification.cnn.dataset import (
    HieroglyphCropDataset,
    active_class_map,
    check_p3_contract,
    protocol_from_config,
    split_column_for,
)
from hieroglyph.classification.cnn.model import get_resnet50_model

def main():
    parser = argparse.ArgumentParser(description="Generate Predictions with Fine-tuned ResNet-50")
    parser.add_argument("--config", type=str, default="configs/cnn/resnet50_p1.yaml", help="Path to YAML config")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Define transforms (matching validation transforms)
    transform = transforms.Compose([
        transforms.Resize((config["data"]["img_size"], config["data"]["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    protocol = protocol_from_config(config)
    if protocol == "p3":
        check_p3_contract(config["data"]["csv_path"])

    # P1 test rows are split == test, UNKNOWN included.
    # P3 test rows are split_p3 == test, UNKNOWN included. Never use split for P3.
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

    test_dataset = HieroglyphCropDataset(
        csv_path=config["data"]["csv_path"],
        labels_map_path=config["data"]["labels_map_path"],
        split="test",
        transform=transform,
        protocol=protocol,
        class_map=class_map,
    )

    # Do NOT shuffle! Keep original index order
    test_loader = DataLoader(test_dataset, batch_size=config["training"]["batch_size"], shuffle=False, num_workers=2, pin_memory=True)

    # Convert the head index back to a Gardiner code. P1 indices are labels.json.
    # P3 indices are the shared class space, still codes that exist in labels.json.
    idx_to_label = {idx: label for label, idx in class_map.items()}

    # Initialize Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_resnet50_model(num_classes=len(class_map), pretrained=False).to(device)

    # Load best checkpoint weights
    best_ckpt_path = os.path.join(config["saving"]["checkpoint_dir"], "best_checkpoint.pth")
    if not os.path.exists(best_ckpt_path):
        raise FileNotFoundError(f"Best checkpoint not found at: {best_ckpt_path}")

    print(f"Loading weights from: {best_ckpt_path}")
    checkpoint = torch.load(best_ckpt_path, map_location=device)
    saved_map = checkpoint.get("class_to_idx")
    if saved_map is not None and saved_map != class_map:
        raise ValueError(
            "The checkpoint class map does not match the map built from crops.csv. "
            "Refuse to predict with mismatched indices."
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    crop_ids = []
    pred_labels = []
    scores = []
    top5_lists = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predicting"):
            images = batch["image"].to(device)
            batch_crop_ids = batch["crop_id"]

            outputs = model(images)
            probabilities = F.softmax(outputs, dim=1)

            # Retrieve top-5 candidates per sample
            top_k = min(5, probabilities.size(1))
            top5_probs, top5_indices = torch.topk(probabilities, k=top_k, dim=1)

            top5_probs = top5_probs.cpu().numpy()
            top5_indices = top5_indices.cpu().numpy()

            for i in range(images.size(0)):
                crop_ids.append(batch_crop_ids[i])

                # Top-1
                top1_idx = top5_indices[i][0]
                pred_labels.append(idx_to_label[top1_idx])
                scores.append(top5_probs[i][0])

                # Top-5 labels space-separated
                labels_top5 = [idx_to_label[idx] for idx in top5_indices[i]]
                top5_lists.append(" ".join(labels_top5))

    # Create a DataFrame from the collected values
    predictions_df = pd.DataFrame({
        "crop_id": crop_ids,
        "pred_label": pred_labels,
        "score": scores,
        "top5": top5_lists
    })

    # Ensure we match the exact test-set order and length defined in original CSV split
    original_df = pd.read_csv(config["data"]["csv_path"])
    original_test = original_df[original_df[split_column_for(protocol)] == "test"].copy()

    # Map predictions back onto the original ordered list of IDs to preserve split structure precisely
    merged_df = original_test[["crop_id"]].merge(predictions_df, on="crop_id", how="left")

    # Save output predictions to results/predictions/
    output_dir = config["saving"]["prediction_dir"]
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, config["saving"]["output_name"])

    merged_df.to_csv(output_path, index=False)
    print(f"Predictions saved successfully to {output_path} with {len(merged_df)} entries.")

if __name__ == "__main__":
    main()
