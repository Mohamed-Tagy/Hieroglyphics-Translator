"""SAHI sliced inference for Track E one-class YOLO detector."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sahi
import torch
import ultralytics
from PIL import Image, ImageOps
from sahi import AutoDetectionModel
from sahi.predict import LOW_MODEL_CONFIDENCE, get_sliced_prediction
from sahi.slicing import get_slice_bboxes

from hieroglyph.detection.yolo_data import get_sign_category_id
from hieroglyph.utils.paths import processed_dir, results_dir, splits_dir


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> tuple[str | None, bool | None]:
    try:
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
        return commit, dirty
    except Exception:
        return None, None


def default_sliced_output_path(
    model_tag: str,
    slice_size: int,
    overlap: float,
    split: str,
) -> Path:
    """Return standard SAHI prediction output path under results/predictions/."""
    return (
        results_dir()
        / "predictions"
        / f"det_{model_tag}_sahi-s{slice_size}-o{overlap}-{split}.json"
    )


def predict_sliced_coco(
    weights_path: Path,
    split: str = "val",
    *,
    slice_size: int = 1024,
    overlap: float = 0.2,
    slice_imgsz: int = 512,
    postprocess_type: str = "GREEDYNMM",
    match_metric: str = "IOS",
    match_threshold: float = 0.5,
    full_page_pass: bool = False,
    force_postprocess_type: bool = True,
    conf: float = 0.001,
    max_det: int = 3000,
    per_call_max_det: int = 3000,
    per_call_iou: float = 0.7,
    allow_test: bool = False,
    output_path: Path | None = None,
    device: str | None = None,
    gt_path: Path | None = None,
    pages_root: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run SAHI sliced inference on a COCO split and return (predictions, metadata)."""
    if split == "test" and not allow_test:
        raise ValueError(
            "Refusing to run sliced inference on 'test' split without allow_test=True"
        )
    if split == "test" and output_path is not None and output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing test prediction file: {output_path}"
        )

    coco_path = gt_path or (splits_dir() / f"pages_{split}.json")
    with coco_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    category_id = get_sign_category_id(coco, source_name=coco_path.name)
    resolved_pages = pages_root or (processed_dir() / "pages")
    resolved_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(weights_path),
        confidence_threshold=conf,
        device=resolved_device,
        image_size=slice_imgsz,
    )

    # Phase 2e (part 3): make the PER-CALL max_det explicit and actually reach model.predict.
    # SAHI's UltralyticsDetectionModel.perform_batch_inference builds kwargs WITHOUT
    # max_det/iou, so Ultralytics defaults (max_det=1000) applied per slice. We temporarily
    # patch YOLO.__call__ (class-level, because obj(...) resolves __call__ on the type) to
    # inject max_det=per_call_max_det and count slice calls that hit that per-call cap.
    # Defensive: if there is no real YOLO (mocks/tests), skip silently.
    _slice_cap_hits = {"n_slices_at_per_call_cap": 0, "max_boxes_in_any_slice_call": 0}
    _yolo_cls = type(getattr(detection_model, "model", None)) if getattr(detection_model, "model", None) is not None else None
    _orig_yolo_call = getattr(_yolo_cls, "__call__", None) if _yolo_cls is not None else None
    _yolo_patched = False

    if _orig_yolo_call is not None and _yolo_cls is not None:
        def _yolo_call_patched(self, *a, **kw):
            kw["max_det"] = per_call_max_det
            # Phase 2f (part 2): SAHI also omits iou, so Ultralytics defaulted it to 0.5.
            # Make the per-slice NMS iou explicit and match the plain-unsliced behavior.
            kw["iou"] = per_call_iou
            res = _orig_yolo_call(self, *a, **kw)
            try:
                n = (sum(len(r.boxes) for r in res if getattr(r, "boxes", None) is not None)
                     if isinstance(res, list)
                     else (len(res.boxes) if getattr(res, "boxes", None) is not None else 0))
            except Exception:
                n = 0
            if n >= per_call_max_det:
                _slice_cap_hits["n_slices_at_per_call_cap"] += 1
            _slice_cap_hits["max_boxes_in_any_slice_call"] = max(_slice_cap_hits["max_boxes_in_any_slice_call"], n)
            return res

        _yolo_cls.__call__ = _yolo_call_patched
        _yolo_patched = True

    predictions: list[dict[str, Any]] = []
    per_page_counts: list[int] = []
    slices_per_page: list[int] = []
    t0 = time.perf_counter()

    for img in coco["images"]:
        img_path = resolved_pages / img["file_name"]
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing page image: {img_path}")

        with Image.open(img_path) as pil_im:
            pil_im = ImageOps.exif_transpose(pil_im)
            im_w, im_h = pil_im.size
        n_slices = len(
            get_slice_bboxes(
                image_height=im_h,
                image_width=im_w,
                slice_height=slice_size,
                slice_width=slice_size,
                overlap_height_ratio=overlap,
                overlap_width_ratio=overlap,
            )
        )
        if full_page_pass:
            n_slices += 1
        slices_per_page.append(n_slices)

        res = get_sliced_prediction(
            str(img_path),
            detection_model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=overlap,
            overlap_width_ratio=overlap,
            perform_standard_pred=full_page_pass,
            postprocess_type=postprocess_type,
            postprocess_match_metric=match_metric,
            postprocess_match_threshold=match_threshold,
            force_postprocess_type=force_postprocess_type,
            verbose=0,
        )

        page_preds: list[dict[str, Any]] = []
        for pred in res.object_prediction_list:
            x, y, w, h = (float(v) for v in pred.bbox.to_xywh())
            score = float(pred.score.value)
            if not all(math.isfinite(v) for v in (x, y, w, h, score)):
                continue
            if w <= 0.0 or h <= 0.0 or not (0.0 <= score <= 1.0):
                continue
            page_preds.append(
                {
                    "image_id": int(img["id"]),
                    "category_id": category_id,
                    "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    "score": round(score, 6),
                }
            )

        page_preds.sort(key=lambda r: r["score"], reverse=True)
        if len(page_preds) > max_det:
            page_preds = page_preds[:max_det]
        per_page_counts.append(len(page_preds))
        predictions.extend(page_preds)

    total_time = time.perf_counter() - t0
    if _yolo_patched and _yolo_cls is not None:
        _yolo_cls.__call__ = _orig_yolo_call
    n_pages = len(coco["images"])
    git_commit, git_dirty = _git_info()

    effective_pp_type = postprocess_type
    effective_match_metric = match_metric
    if (
        not force_postprocess_type
        and float(conf) < float(LOW_MODEL_CONFIDENCE)
        and postprocess_type != "NMS"
    ):
        effective_pp_type = "NMS"
        effective_match_metric = "IOU"

    pages_hit_max_det = sum(1 for c in per_page_counts if c >= max_det)
    # pages_hit_max_det measures limit (b): post-merge per-page count >= max_det (the post-merge trim).
    # The per-call cap (limit a) is tracked separately in _slice_cap_hits.
    # Evaluator cap (limit c) = pycocotools params.maxDets[2] = 3000, applied by the evaluator, not here.

    cfg_snapshot = {
        "weights_path": str(weights_path),
        "split": split,
        "slice_size": slice_size,
        "overlap": overlap,
        "slice_imgsz": slice_imgsz,
        "postprocess_type": postprocess_type,
        "match_metric": match_metric,
        "match_threshold": match_threshold,
        "force_postprocess_type": force_postprocess_type,
        "full_page_pass": full_page_pass,
        "conf": conf,
        "max_det": max_det,
    }
    cfg_hash = hashlib.sha256(
        json.dumps(cfg_snapshot, sort_keys=True).encode("utf-8")
    ).hexdigest()

    meta: dict[str, Any] = {
        "weights_path": str(weights_path.resolve()),
        "weights_sha256": _sha256_file(weights_path),
        "split": split,
        "slice_size": slice_size,
        "overlap": overlap,
        "slice_imgsz": slice_imgsz,
        "force_postprocess_type": bool(force_postprocess_type),
        "requested_postprocess_type": postprocess_type,
        "requested_match_metric": match_metric,
        "effective_postprocess_type": effective_pp_type,
        "effective_match_metric": effective_match_metric,
        "postprocess_type": effective_pp_type,
        "match_metric": effective_match_metric,
        "match_threshold": match_threshold,
        "full_page_pass": full_page_pass,
        "conf": float(conf),
        "iou": (float(per_call_iou) if per_call_iou is not None else None),
        "iou_note": "Per-slice Ultralytics NMS iou injected by sahi_infer (limit a). "
                   "SAHI previously did not pass iou, so Ultralytics defaulted to 0.5 (PREDICT_IOU).",
        "max_det": int(max_det),
        "per_call_max_det": int(per_call_max_det),
        "per_call_iou": (float(per_call_iou) if per_call_iou is not None else None),
        "per_call_iou_note": "limit (a): NMS iou passed to each model.predict call (per slice). "
                           "Default 0.7; SAHI previously omitted it, so Ultralytics default 0.5 applied per slice.",
        "per_call_max_det_note": "limit (a): max_det passed to each model.predict call (per slice). "
                                "Default 3000; SAHI previously did not pass it, so Ultralytics default 1000 applied per slice.",
        "pages_hit_max_det": pages_hit_max_det,
        "pages_hit_max_det_limit": "b",
        "pages_hit_max_det_note": "limit (b): post-merge per-page count >= max_det (after slice merge + postprocess + post-merge trim).",
        "slices_hit_per_call_cap": _slice_cap_hits["n_slices_at_per_call_cap"],
        "max_boxes_in_any_slice_call": _slice_cap_hits["max_boxes_in_any_slice_call"],
        "evaluator_maxdets": [100, 1000, 3000],
        "evaluator_cap_note": "limit (c): pycocotools params.maxDets[2]=3000 per image, applied by the evaluator (coco_eval), not here.",
        "max_det_hit": bool(pages_hit_max_det > 0),
        "sahi_version": getattr(sahi, "__version__", None),
        "ultralytics_version": getattr(ultralytics, "__version__", None),
        "torch_version": str(torch.__version__),
        "runtime_per_page_sec": round(total_time / n_pages, 4) if n_pages else 0.0,
        "total_runtime_sec": round(total_time, 4),
        "slices_per_page": slices_per_page,
        "avg_slices_per_page": round(sum(slices_per_page) / n_pages, 2) if n_pages else 0.0,
        "total_predictions": len(predictions),
        "max_predictions_per_image": max(per_page_counts) if per_page_counts else 0,
        "per_page_counts": per_page_counts,
        "config_hash": cfg_hash,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "date": datetime.now(timezone.utc).isoformat(),
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(predictions, f)
        with output_path.with_suffix(".meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    return predictions, meta
