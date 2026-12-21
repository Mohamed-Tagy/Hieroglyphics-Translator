"""Fine-tune DINOv2 on the sign crops and write the prediction files.

    python scripts/finetune_dinov2.py --config configs/transformer/dinov2-small-ft_p1.yaml
    python scripts/finetune_dinov2.py --config <config> --seed 0
    python scripts/finetune_dinov2.py --config <config> --validation-only

Unlike the other Track D scripts, this one trains the DINOv2 network itself, so
it needs a GPU (about 20 minutes per seed for P1 and 5 for P3 on a 12 GB laptop
GPU). It trains once for every seed in the config, or only for --seed.

It needs the crops (scripts/build_dataset.py) and the linear layer of the same
protocol and seed (scripts/run_linear.py): training starts from that layer.

After every epoch the validation signs are scored with the shared scoring code,
and the epoch with the highest validation macro-F1 is the one that is kept.

Output, for every seed:
    results/predictions/validation/<run>.csv   predictions for the validation signs
    results/predictions/<run>.csv              predictions for the test signs
    models/transformer/<run>.pt                the kept weights (not in Git)
    models/transformer/<run>.history.json      loss and validation score per epoch

With --validation-only the test signs are not touched.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import torch

from hieroglyph.classification.transformer import finetune
from hieroglyph.classification.transformer.common import (
    prediction_frame,
    rank_classes,
    run_file_name,
    split_rows,
    write_predictions,
)
from hieroglyph.evaluation.scoring import load_crops, load_labels, score_run
from hieroglyph.utils.paths import models_dir, processed_dir
from hieroglyph.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, help="train this seed only (default: every seed)")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4, help="processes that read the crops")
    args = parser.parse_args()

    try:
        config = finetune.load_config(args.config)
        seeds = config["seeds"] if args.seed is None else [args.seed]
        file_names = {seed: run_file_name(config, seed) for seed in seeds}
    except ValueError as error:
        raise SystemExit(str(error))

    protocol, size, mode = config["protocol"], config["image_size"], config["resize_mode"]
    crops = load_crops()
    labels = load_labels()
    crop_dir = processed_dir() / "crops"
    train = split_rows(crops, protocol, "train", labelled_only=True)
    classes = sorted(set(train["label"]))
    number = {name: i for i, name in enumerate(classes)}
    train_data = finetune.CropDataset(
        [crop_dir / path for path in train["path"]],
        [number[label] for label in train["label"]],
        size,
        mode,
        config["augment"],
    )

    def predict(model: finetune.FineTunedDino, split: str):
        """Return the prediction table of one split, in the format of the contract."""
        rows = split_rows(crops, protocol, split)
        probabilities = finetune.class_probabilities(
            model,
            [crop_dir / path for path in rows["path"]],
            size,
            mode,
            args.device,
            workers=args.workers,
            half_precision=config["half_precision"],
        )
        top, values = rank_classes(probabilities, classes, 5)
        return prediction_frame(
            rows["crop_id"].tolist(), top[:, 0].tolist(), values[:, 0].tolist(), top.tolist()
        )

    for seed, file_name in file_names.items():
        set_seed(seed)
        run = file_name.replace(".csv", "")
        checkpoint = models_dir() / "transformer" / f"{run}.pt"
        layer = models_dir() / "transformer" / f"d_{config['start_from']}_{protocol}_seed{seed}.pt"
        if not layer.exists():
            raise SystemExit(f"{layer} is missing. Run scripts/run_linear.py for this protocol.")

        model = finetune.FineTunedDino(
            finetune.load_pretrained(config["model"], config["revision"]), len(classes)
        )
        finetune.start_head(model, layer, classes)
        loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=config["batch_size"],
            shuffle=True,  # a new random order of the training signs in every epoch
            drop_last=True,
            num_workers=args.workers,
            persistent_workers=args.workers > 0,
            pin_memory=args.device.startswith("cuda"),
            generator=torch.Generator().manual_seed(seed),
        )
        started = time.time()

        def validation_score(model: finetune.FineTunedDino) -> float:
            scores = score_run(crops, predict(model, "val"), protocol, "val")
            main_row = scores[scores["subset"] == "main"].iloc[0]
            print(
                f"  seed {seed}, {time.time() - started:5.0f} s: validation top-1 "
                f"{main_row['top1']:.4f}, macro-F1 {main_row['macro_f1']:.4f}",
                flush=True,
            )
            return float(main_row["macro_f1"])

        def keep(model: finetune.FineTunedDino, epoch: int) -> None:
            meta = {
                **{key: config[key] for key in finetune.CONFIG_KEYS if key != "seeds"},
                "seed": seed,
                "epoch": epoch,
                "date": date.today().isoformat(),
            }
            finetune.save_checkpoint(checkpoint, model, classes, meta)

        print(f"{run}: {len(train)} training signs, {len(classes)} classes", flush=True)
        history = finetune.fine_tune(model, loader, config, args.device, validation_score, keep)
        del loader

        # Go back to the kept epoch; the network object is reused, only its weights change.
        model, _, meta = finetune.load_checkpoint(checkpoint, model.backbone)
        history_file = checkpoint.with_suffix(".history.json")
        history_file.write_text(
            json.dumps({"kept_epoch": meta["epoch"], "history": history}, indent=1),
            encoding="utf-8",
        )
        print(f"  kept epoch {meta['epoch']}; weights saved to {checkpoint}")
        splits = ["val"] if args.validation_only else ["val", "test"]
        predictions = {split: predict(model, split) for split in splits}
        for path in write_predictions(predictions, crops, protocol, file_name, labels):
            print(f"  predictions written to {path}")


if __name__ == "__main__":
    main()
