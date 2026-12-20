"""Train the Siamese MobileNetV2 of Track C and write its prediction files.

    python scripts/train_siamese.py --config configs/metric/siamese-mnv2_p1_seed0.yaml
    python scripts/train_siamese.py --config <config> --validation-only

Training uses the training signs of the protocol only. After every epoch the
validation signs are classified by nearest prototype, and the epoch with the best
validation macro-F1 is kept. The test signs are touched once, at the end, with
that epoch's network.

Output:
    results/predictions/validation/<run>.csv   predictions for the validation signs
    results/predictions/<run>.csv              predictions for the test signs
    models/metric/<run>.pt                     weights + prototypes (not in Git)
    models/metric/<run>.history.csv            loss and validation scores per epoch

With --validation-only the test signs are not touched. Use it while choosing
settings. Scores come from scripts/score_predictions.py (--split val for validation).
"""

from __future__ import annotations

import argparse
import copy
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hieroglyph.classification.metric.siamese import (
    EmbeddingNet,
    augment,
    build_prototypes,
    contrastive_loss,
    crop_cache,
    embed,
    load_config,
    read_rows,
    sample_pairs,
    set_seed,
    to_input,
)
from hieroglyph.classification.transformer.prototypes import (
    predict,
    prediction_table,
    run_file_name,
    split_rows,
)
from hieroglyph.data.labels import UNKNOWN
from hieroglyph.evaluation.metrics import macro_f1, top1_accuracy
from hieroglyph.evaluation.predictions import check_predictions
from hieroglyph.evaluation.scoring import expected_crop_ids, load_crops, load_labels
from hieroglyph.utils.paths import models_dir, results_dir


def validation_scores(
    val_embeddings: np.ndarray,
    val_labels: list[str],
    prototypes: np.ndarray,
    prototype_labels: list[str],
) -> dict[str, float]:
    """Top-1 and macro-F1 on the validation signs whose class has a training example.

    The same signs the scoring script calls ``main``, so the number that picks
    the epoch is the number the report is about.
    """
    known = set(prototype_labels)
    keep = [i for i, label in enumerate(val_labels) if label != UNKNOWN and label in known]
    predicted, _, _ = predict(val_embeddings[keep], prototypes, prototype_labels, top=1)
    truth = [val_labels[i] for i in keep]
    return {"val_top1": top1_accuracy(truth, predicted), "val_macro_f1": macro_f1(truth, predicted)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    file_name = run_file_name(config)
    protocol, device = config["protocol"], args.device
    set_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])

    crops = load_crops()
    cache = crop_cache(crops, config["image_size"])
    row_of = {crop_id: row for row, crop_id in enumerate(crops["crop_id"])}

    def cache_rows(rows: pd.DataFrame) -> np.ndarray:
        return np.array([row_of[crop_id] for crop_id in rows["crop_id"]])

    train = split_rows(crops, protocol, "train", labelled_only=True)
    val = split_rows(crops, protocol, "val")
    train_rows, val_rows = cache_rows(train), cache_rows(val)
    train_labels = train["label"].tolist()
    print(
        f"{file_name}: {len(train)} training signs in {train['label'].nunique()} classes, "
        f"{len(val)} validation signs, device {device}"
    )

    model = EmbeddingNet(config["embedding_size"]).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))

    # The pairs of every epoch are drawn up front from the seeded generator.
    epochs, per_epoch, batch = config["epochs"], config["pairs_per_epoch"], config["batch_size"]
    pairs = sample_pairs(train_labels, epochs * per_epoch, config["positive_fraction"], rng)
    pairs[:, :2] = train_rows[pairs[:, :2]]  # positions in `train` -> rows of the cache
    table = np.load(cache, mmap_mode="r")
    generator = torch.Generator(device=device).manual_seed(config["seed"])

    history, best = [], {"val_macro_f1": -1.0}
    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        total, steps = 0.0, 0
        for start in range((epoch - 1) * per_epoch, epoch * per_epoch, batch):
            chunk = pairs[start : min(start + batch, epoch * per_epoch)]
            # Both crops of every pair go through the same network in one batch.
            pixels = read_rows(table, np.concatenate([chunk[:, 0], chunk[:, 1]]), device)
            images = to_input(augment(pixels, generator))
            with torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
                embeddings = model(images).float()
            emb_a, emb_b = embeddings.chunk(2)
            same = torch.from_numpy(chunk[:, 2]).float().to(device)
            loss = contrastive_loss(emb_a, emb_b, same, config["margin"])
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            total, steps = total + loss.item(), steps + 1

        prototypes, prototype_labels = build_prototypes(
            embed(model, cache, train_rows, device), train_labels
        )
        scores = validation_scores(
            embed(model, cache, val_rows, device),
            val["label"].tolist(),
            prototypes,
            prototype_labels,
        )
        row = {
            "epoch": epoch,
            "loss": total / steps,
            **scores,
            "seconds": time.time() - started,
        }
        history.append(row)
        print(
            f"epoch {epoch:2d}  loss {row['loss']:.4f}  val top-1 {row['val_top1']:.3f}  "
            f"val macro-F1 {row['val_macro_f1']:.3f}  ({row['seconds']:.0f} s)",
            flush=True,
        )
        if scores["val_macro_f1"] > best["val_macro_f1"]:
            best = {**row, "state": copy.deepcopy(model.state_dict())}

    # Keep the epoch that was best on validation, then classify with it.
    model.load_state_dict(best["state"])
    print(f"kept epoch {best['epoch']} (val macro-F1 {best['val_macro_f1']:.3f})")
    train_emb = embed(model, cache, train_rows, device)
    prototypes, prototype_labels = build_prototypes(train_emb, train_labels)

    # One prediction file per way of building prototypes. With `style_prototypes`
    # the same network also gets one prototype per class and writing style (as
    # Track D's `-style` model), under the model name `<name>-style`.
    variants = {file_name: (prototypes, prototype_labels)}
    if config.get("style_prototypes", False):
        style_name = run_file_name({**config, "name": f"{config['name']}-style"})
        variants[style_name] = build_prototypes(train_emb, train_labels, train["style"].tolist())

    labels = load_labels()
    folders = {
        "val": results_dir() / "predictions" / "validation",
        "test": results_dir() / "predictions",
    }
    for split in ["val"] if args.validation_only else ["val", "test"]:
        rows = split_rows(crops, protocol, split)
        emb = embed(model, cache, cache_rows(rows), device)
        for name, (variant, variant_labels) in variants.items():
            table = prediction_table(rows["crop_id"].tolist(), emb, variant, variant_labels)
            # The same check the scoring script runs. A wrong file is never written.
            check_predictions(table, expected_crop_ids(crops, protocol, split), labels, split)
            folders[split].mkdir(parents=True, exist_ok=True)
            table.to_csv(folders[split] / name, index=False, float_format="%.6f")
            print(f"{len(table)} {split} predictions written to {folders[split] / name}")

    out = models_dir() / "metric" / file_name.replace(".csv", ".pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": best["state"],
            "prototypes": prototypes,
            "prototype_labels": prototype_labels,
            "config": config,
            "best_epoch": best["epoch"],
            "date": date.today().isoformat(),
            "torch": torch.__version__,
        },
        out,
    )
    pd.DataFrame(history).to_csv(out.with_suffix(".history.csv"), index=False, float_format="%.6f")
    print(f"Weights and prototypes saved to {out}")


if __name__ == "__main__":
    main()
