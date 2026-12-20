"""Qualitative diagnostic overlays for Phase 2b.

Draws GT boxes (green) and predictions with score >= 0.25 (red) for the
requested image ids, both unsliced and best SAHI. Source images are never
modified; overlays are written to results/qualitative/val_diagnostic/.

Usage:
    python scripts/phase2b_qualitatives.py <root>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from hieroglyph.utils.paths import REPO_ROOT, processed_dir, results_dir

# Image ids and short names requested by the task.
TARGETS = {
    57: "meh_95",
    20: "meh_26",
    50: "meh_77",
}
SCORE_FLOOR = 0.25
GT_COLOR = (0, 160, 0)     # green
PRED_COLOR = (220, 0, 0)   # red


def _load_font(size: int = 18):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def _boxes_from_coco(
    coco: dict[str, Any], image_id: int
) -> list[list[float]]:
    """Return GT boxes as [x, y, w, h] for one image."""
    return [
        [float(a["bbox"][0]), float(a["bbox"][1]), float(a["bbox"][2]), float(a["bbox"][3])]
        for a in coco.get("annotations", [])
        if int(a["image_id"]) == int(image_id)
    ]


def _boxes_from_preds(
    preds: list[dict[str, Any]], image_id: int, score_floor: float
) -> list[tuple[list[float], float]]:
    """Return (box, score) for predictions above the score floor."""
    out = []
    for p in preds:
        if int(p["image_id"]) != int(image_id):
            continue
        if float(p["score"]) < score_floor:
            continue
        out.append(([float(v) for v in p["bbox"]], float(p["score"])))
    return out


def _draw(
    image: Image.Image,
    gt: list[list[float]],
    pred: list[tuple[list[float], float]],
    title: str,
) -> Image.Image:
    overlay = image.convert("RGB").copy()
    draw = ImageDraw.Draw(overlay)
    font = _load_font(20)
    small = _load_font(16)

    # Legend swatches at top-left.
    draw.rectangle([8, 8, 40, 24], fill=GT_COLOR)
    draw.text((46, 4), f"GT (n={len(gt)})", fill=(0, 0, 0), font=font)
    draw.rectangle([8, 36, 40, 52], fill=PRED_COLOR)
    draw.text((46, 30), f"Pred >= {SCORE_FLOOR} (n={len(pred)})", fill=(0, 0, 0), font=small)

    # GT boxes (green), thin.
    for x, y, w, h in gt:
        draw.rectangle([x, y, x + w, y + h], outline=GT_COLOR, width=2)

    # Predictions (red), wider so they read against GT.
    for box, score in pred:
        x, y, w, h = box
        draw.rectangle([x, y, x + w, y + h], outline=PRED_COLOR, width=3)
        label = f"{score:.2f}"
        draw.text((x + 2, max(0, y - 20)), label, fill=PRED_COLOR, font=small)

    # Title bar.
    draw.rectangle([0, 0, image.width, 64], fill=(255, 255, 255))
    draw.text((8, 8), title, fill=(0, 0, 0), font=font)
    return overlay


def run(root: Path) -> None:
    out_dir = results_dir() / "qualitative" / "val_diagnostic"
    out_dir.mkdir(parents=True, exist_ok=True)

    val_coco = json.loads(
        (REPO_ROOT / "data/splits/pages_val.json").read_text(encoding="utf-8")
    )
    pages_root = processed_dir() / "pages"

    unsliced_path = REPO_ROOT / "results/predictions/det_yolo26s_unsliced-val.json"
    unsliced = json.loads(unsliced_path.read_text(encoding="utf-8"))

    # Best SAHI: the Phase-2b winner is 2048/0.2 (single full-page slice, AP50 0.4913).
    # Fall back to the committed s1536-o0.4-i640 predictions if the grid file is absent.
    best_path = REPO_ROOT / "results/phase2b/batchB/predictions/p2b_s2048_o0.2.json"
    if not best_path.is_file():
        best_path = REPO_ROOT / "results/predictions/det_yolo26s_sahi-s1536-o0.4-i640-val.json"
    best = json.loads(best_path.read_text(encoding="utf-8"))

    summary: list[dict[str, Any]] = []
    for image_id, name in TARGETS.items():
        img_path = pages_root / next(
            im["file_name"] for im in val_coco["images"] if int(im["id"]) == image_id
        )
        with Image.open(img_path) as im:
            base = im.convert("RGB")
        gt = _boxes_from_coco(val_coco, image_id)
        for tag, preds in (("unsliced", unsliced), ("best_sahi", best)):
            pb = _boxes_from_preds(preds, image_id, SCORE_FLOOR)
            title = f"{name} (id={image_id}) - {tag} | GT={len(gt)} pred>={SCORE_FLOOR}={len(pb)}"
            overlay = _draw(base, gt, pb, title)
            out_path = out_dir / f"{name}_id{image_id}_{tag}.png"
            overlay.save(out_path)
            summary.append(
                {
                    "image_id": image_id,
                    "name": name,
                    "variant": tag,
                    "output": str(out_path),
                    "n_gt": len(gt),
                    "n_pred_ge_floor": len(pb),
                    "n_pred_total": sum(1 for p in preds if int(p["image_id"]) == image_id),
                    "max_score": max((float(p["score"]) for p in preds if int(p["image_id"]) == image_id), default=None),
                }
            )
            print(f"saved {out_path.name}: GT={len(gt)} pred>={SCORE_FLOOR}={len(pb)}")

    (out_dir / "qualitatives_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nSummary: {out_dir / 'qualitatives_summary.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?", default=None)
    args = ap.parse_args()
    run(args.root)