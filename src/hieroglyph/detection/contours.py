"""Standalone classical contour-based hieroglyph sign detector for Track A.

Implements a resolution-adaptive multi-mode foreground extraction, morphological
grouping, geometric plausibility scoring, NMS/containment post-processing, and
COCO evaluation helper without modifying Track E detection modules.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from hieroglyph.utils.paths import processed_dir, results_dir, splits_dir

_VALID_FG_MODES = ("adaptive_inv", "otsu_inv", "morph_gradient", "canny_dilate")


@dataclass(frozen=True)
class ContourDetectorConfig:
    """Hyperparameters for the classical contour sign detector."""

    fg_mode: str = "adaptive_inv"
    clahe_clip: float = 2.0
    blur_ksize: int = 3
    adaptive_block_frac: float = 0.025
    adaptive_c: float = 10.0
    grad_ksize: int = 3
    canny_low: float = 50.0
    canny_high: float = 150.0
    canny_dilate_ksize: int = 3
    remove_lines: bool = True
    line_len_frac: float = 0.12
    strip_oversized_cc: bool = True
    max_frame_side_frac: float = 0.22
    open_ksize: int = 0
    close_ksize: int = 5
    close_frac: float = 0.0
    min_side_px: int = 6
    min_area_frac: float = 0.00004
    max_area_frac: float = 0.03
    min_aspect: float = 0.15
    max_aspect: float = 7.5
    min_fill: float = 0.05
    max_fill: float = 0.92
    target_area_frac: float = 0.0006
    nms_iou: float = 0.35
    contain_thresh: float = 0.85
    min_score: float = 0.001
    max_det: int = 1000

    def __post_init__(self) -> None:
        if self.fg_mode not in _VALID_FG_MODES:
            raise ValueError(f"Unknown fg_mode '{self.fg_mode}'; expected one of {_VALID_FG_MODES}")
        if self.max_det < 1:
            raise ValueError(f"max_det must be >= 1, got {self.max_det}")

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> ContourDetectorConfig:
        """Create ``ContourDetectorConfig`` from a flat or nested YAML config dict."""
        if not raw:
            return cls()
        section = raw.get("detector", raw)
        src = section if isinstance(section, dict) else raw
        valid = {f.name: f for f in dataclasses.fields(cls)}
        kwargs: dict[str, Any] = {}
        for k, val in src.items():
            if k not in valid:
                continue
            ftype = valid[k].type
            if ftype == "bool":
                kwargs[k] = bool(val)
            elif ftype == "int":
                kwargs[k] = int(val)
            elif ftype == "float":
                kwargs[k] = float(val)
            else:
                kwargs[k] = str(val)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters to a JSON-friendly dict."""
        return dataclasses.asdict(self)


def load_contour_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file for the contour detector."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _read_data_version() -> str | None:
    """Read ``data_tag`` from ``data/splits/summary.json`` if present."""
    summary_path = splits_dir() / "summary.json"
    if not summary_path.is_file():
        return None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        tag = summary.get("data_tag")
        return str(tag) if tag else None
    except Exception:
        return None


def _resolve_sign_category_id(coco: dict[str, Any], source_name: str = "COCO") -> int:
    """Look up the integer ``category_id`` for category ``'sign'`` dynamically."""
    categories = coco.get("categories", [])
    for cat in categories:
        if str(cat.get("name", "")).strip().lower() == "sign":
            return int(cat["id"])
    if len(categories) == 1:
        return int(categories[0]["id"])
    raise ValueError(f"Could not find 'sign' category in {source_name}")


def load_page_grayscale(
    img_path: str | Path,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
) -> np.ndarray:
    """Load a page image via PIL with EXIF orientation into a ``uint8`` grayscale array."""
    path = Path(img_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing page image on disk: {path}")
    with Image.open(path) as im:
        transposed = ImageOps.exif_transpose(im)
        work = transposed if transposed is not None else im
        if work.mode == "P" and "transparency" in work.info:
            work = work.convert("RGBA")
        if work.mode in ("RGBA", "LA", "PA"):
            rgba = work.convert("RGBA")
            white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            gray_pil = Image.alpha_composite(white_bg, rgba).convert("L")
        else:
            gray_pil = work.convert("L")
        gray = np.asarray(gray_pil, dtype=np.uint8)

    if expected_height is not None and expected_width is not None:
        assert (gray.shape[0], gray.shape[1]) == (int(expected_height), int(expected_width)), (
            f"Page dimension mismatch for {path}: got (H={gray.shape[0]}, W={gray.shape[1]}), "
            f"expected (H={expected_height}, W={expected_width})"
        )
    return gray


def _make_odd(val: int, minimum: int = 3, maximum: int | None = None) -> int:
    """Clamp integer ``val`` and enforce odd parity."""
    v = max(int(val), minimum)
    if maximum is not None:
        v = min(v, maximum)
    return v if (v % 2 == 1) else (v + 1 if (maximum is None or v < maximum) else v - 1)


def _extract_foreground_mask(gray: np.ndarray, cfg: ContourDetectorConfig) -> np.ndarray:
    """Produce initial binary uint8 foreground mask (0 or 255) according to ``cfg.fg_mode``."""
    h, w = gray.shape[:2]
    work = gray
    if cfg.clahe_clip > 0.0:
        clahe = cv2.createCLAHE(clipLimit=float(cfg.clahe_clip), tileGridSize=(8, 8))
        work = clahe.apply(work)

    if cfg.blur_ksize >= 3:
        k_blur = _make_odd(cfg.blur_ksize, minimum=3)
        work = cv2.GaussianBlur(work, (k_blur, k_blur), 0)

    if cfg.fg_mode == "adaptive_inv":
        raw_block = int(round(math.sqrt(float(w) * float(h)) * cfg.adaptive_block_frac))
        block_size = _make_odd(raw_block, minimum=15, maximum=101)
        binary = cv2.adaptiveThreshold(
            work,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            float(cfg.adaptive_c),
        )
        # If background is dark stone (foreground fraction > 65%), try light-on-dark adaptive
        if float(np.count_nonzero(binary)) > 0.65 * float(w * h):
            binary = cv2.adaptiveThreshold(
                work,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size,
                -float(cfg.adaptive_c),
            )
        return binary

    if cfg.fg_mode == "otsu_inv":
        _, binary = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if float(np.count_nonzero(binary)) > 0.60 * float(w * h):
            binary = cv2.bitwise_not(binary)
        return binary

    if cfg.fg_mode == "morph_gradient":
        gk = max(3, int(cfg.grad_ksize))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gk, gk))
        grad = cv2.morphologyEx(work, cv2.MORPH_GRADIENT, kernel)
        _, binary = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    if cfg.fg_mode == "canny_dilate":
        if cfg.canny_low <= 0.0:
            med = float(np.median(work))
            low = max(10.0, 0.67 * med)
            high = min(245.0, max(low + 20.0, 1.33 * med))
        else:
            low, high = float(cfg.canny_low), float(cfg.canny_high)
        edges = cv2.Canny(work, low, high)
        if cfg.canny_dilate_ksize >= 2:
            dk = int(cfg.canny_dilate_ksize)
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k_dil)
        return edges

    raise ValueError(f"Unsupported fg_mode: {cfg.fg_mode}")


def _remove_ruled_lines(binary: np.ndarray, line_len_frac: float) -> np.ndarray:
    """Subtract long horizontal and vertical column/register divider lines."""
    h, w = binary.shape[:2]
    v_len = max(25, int(round(float(h) * float(line_len_frac))))
    h_len = max(25, int(round(float(w) * float(line_len_frac))))

    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))

    v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
    h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
    lines = cv2.bitwise_or(v_lines, h_lines)

    if np.any(lines):
        pad_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        lines = cv2.dilate(lines, pad_k, iterations=1)
        return cv2.subtract(binary, lines)
    return binary


def _strip_oversized_components(binary: np.ndarray, max_side_frac: float) -> np.ndarray:
    """Remove page borders or giant background blobs before morphological closing."""
    h, w = binary.shape[:2]
    max_w = float(w) * float(max_side_frac)
    max_h = float(h) * float(max_side_frac)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary

    keep = np.ones(num_labels, dtype=np.uint8)
    keep[0] = 0
    comp_w = stats[:, cv2.CC_STAT_WIDTH]
    comp_h = stats[:, cv2.CC_STAT_HEIGHT]
    oversized = (comp_w > max_w) | (comp_h > max_h)
    oversized[0] = False
    if not np.any(oversized):
        return binary

    keep[oversized] = 0
    return (keep[labels] * 255).astype(np.uint8)


def _rect_sum(integral_img: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    """O(1) box sum over ``[y:y+h, x:x+w]`` from an ``(H+1, W+1)`` OpenCV integral image."""
    x2, y2 = x + w, y + h
    return float(
        integral_img[y2, x2] - integral_img[y, x2] - integral_img[y2, x] + integral_img[y, x]
    )


def _nms_and_containment(
    boxes_xywh: np.ndarray,
    scores: np.ndarray,
    *,
    nms_iou: float,
    contain_thresh: float,
    max_det: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy score-sorted IoU NMS and inner-fragment containment suppression."""
    if boxes_xywh.shape[0] == 0:
        return boxes_xywh, scores

    order = np.argsort(-scores, kind="mergesort")
    x1 = boxes_xywh[:, 0]
    y1 = boxes_xywh[:, 1]
    x2 = x1 + boxes_xywh[:, 2]
    y2 = y1 + boxes_xywh[:, 3]
    areas = np.maximum(boxes_xywh[:, 2] * boxes_xywh[:, 3], 1e-6)

    keep_indices: list[int] = []
    for idx in order.tolist():
        if not keep_indices:
            keep_indices.append(idx)
            if len(keep_indices) >= max_det:
                break
            continue

        kept = np.asarray(keep_indices, dtype=np.int32)
        xx1 = np.maximum(x1[idx], x1[kept])
        yy1 = np.maximum(y1[idx], y1[kept])
        xx2 = np.minimum(x2[idx], x2[kept])
        yy2 = np.minimum(y2[idx], y2[kept])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h

        union = areas[idx] + areas[kept] - inter
        ious = inter / np.maximum(union, 1e-6)
        if np.any(ious > nms_iou):
            continue

        if contain_thresh < 1.0:
            # Suppress lower-scoring fragment heavily contained inside an accepted sign box
            contained_in_kept = inter / areas[idx]
            if np.any(contained_in_kept > contain_thresh):
                continue

        keep_indices.append(idx)
        if len(keep_indices) >= max_det:
            break

    keep_arr = np.asarray(keep_indices, dtype=np.int32)
    return boxes_xywh[keep_arr], scores[keep_arr]


def detect_signs_on_image(
    gray: np.ndarray,
    cfg: ContourDetectorConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect candidate hieroglyph sign boxes ``(N, 4)`` in ``[x, y, w, h]`` and scores ``(N,)``."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape[:2]
    page_area = float(max(w_img * h_img, 1))

    binary = _extract_foreground_mask(gray, cfg)

    if cfg.remove_lines:
        binary = _remove_ruled_lines(binary, cfg.line_len_frac)

    if cfg.open_ksize >= 2:
        ok = int(cfg.open_ksize)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)

    if cfg.strip_oversized_cc:
        binary = _strip_oversized_components(binary, cfg.max_frame_side_frac)

    # Pre-close foreground mask used for realistic stroke-fill estimation
    fg_unit = (binary > 0).astype(np.uint8)

    if cfg.close_frac > 0.0:
        ck = int(round(math.sqrt(page_area) * cfg.close_frac))
        ck = max(2, min(ck, 21))
    else:
        ck = int(cfg.close_ksize)

    if ck >= 2:
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (ck, ck))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
    else:
        closed = binary

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    # Precompute Sobel gradient magnitude and integral images once for O(1) box scoring
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    p95_grad = float(np.percentile(grad_mag, 95))
    norm_grad = np.clip(grad_mag / (p95_grad + 1e-6), 0.0, 1.5).astype(np.float32)

    fg_integral = cv2.integral(fg_unit, sdepth=cv2.CV_64F)
    grad_integral = cv2.integral(norm_grad, sdepth=cv2.CV_64F)

    log_target_area = math.log10(max(cfg.target_area_frac, 1e-6))

    cand_boxes: list[list[float]] = []
    cand_scores: list[float] = []

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < cfg.min_side_px or bh < cfg.min_side_px:
            continue

        box_area = float(bw * bh)
        area_frac = box_area / page_area
        if area_frac < cfg.min_area_frac or area_frac > cfg.max_area_frac:
            continue

        aspect = float(bw) / float(bh)
        if aspect < cfg.min_aspect or aspect > cfg.max_aspect:
            continue

        fg_pixels = _rect_sum(fg_integral, x, y, bw, bh)
        fill = fg_pixels / box_area
        if fill < cfg.min_fill or fill > cfg.max_fill:
            continue

        mean_grad = _rect_sum(grad_integral, x, y, bw, bh) / box_area
        s_edge = min(max(mean_grad, 0.0), 1.0)

        log_diff = (math.log10(max(area_frac, 1e-7)) - log_target_area) / 0.85
        s_area = math.exp(-0.5 * log_diff * log_diff)

        fill_diff = (fill - 0.38) / 0.28
        s_fill = math.exp(-0.5 * fill_diff * fill_diff)

        raw_score = 0.40 * s_area + 0.25 * s_fill + 0.35 * s_edge
        score = float(min(max(raw_score, 0.001), 1.0))
        if score < cfg.min_score:
            continue

        cand_boxes.append([float(x), float(y), float(bw), float(bh)])
        cand_scores.append(score)

    if not cand_boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)

    boxes_arr = np.asarray(cand_boxes, dtype=np.float32)
    scores_arr = np.asarray(cand_scores, dtype=np.float32)
    return _nms_and_containment(
        boxes_arr,
        scores_arr,
        nms_iou=cfg.nms_iou,
        contain_thresh=cfg.contain_thresh,
        max_det=cfg.max_det,
    )


def predict_contours_coco(
    cfg: ContourDetectorConfig,
    *,
    split: str = "val",
    output_path: Path | None = None,
    config_name: str = "contour_baseline",
    allow_test: bool = False,
) -> list[dict[str, Any]]:
    """Run the classical contour detector on ``pages_<split>.json`` and optionally write COCO JSON."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid split '{split}'; expected 'train', 'val', or 'test'")
    if split == "test" and not allow_test:
        raise ValueError(
            "Refusing to run contour detector on 'test' split without explicit allow_test=True"
        )
    if split == "test" and output_path is not None and output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing test prediction file: {output_path}")

    coco_path = splits_dir() / f"pages_{split}.json"
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    category_id = _resolve_sign_category_id(coco, source_name=coco_path.name)
    pages_root = processed_dir() / "pages"

    predictions: list[dict[str, Any]] = []
    num_pages_hit_max_det = 0

    for img_info in coco["images"]:
        img_path = pages_root / img_info["file_name"]
        gray = load_page_grayscale(
            img_path,
            expected_width=int(img_info["width"]),
            expected_height=int(img_info["height"]),
        )

        boxes, scores = detect_signs_on_image(gray, cfg)
        if boxes.shape[0] >= cfg.max_det:
            num_pages_hit_max_det += 1

        image_id = int(img_info["id"])
        for (x, y, bw, bh), s in zip(boxes.tolist(), scores.tolist()):
            if bw <= 0.0 or bh <= 0.0:
                continue
            score_clamped = round(min(max(float(s), 0.0), 1.0), 6)
            predictions.append(
                {
                    "image_id": image_id,
                    "category_id": int(category_id),
                    "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                    "score": score_clamped,
                }
            )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(predictions), encoding="utf-8")

        meta_path = output_path.with_suffix(".meta.json")
        meta = {
            "model": config_name,
            "method": "classical_contours",
            "split": split,
            "detector": cfg.to_dict(),
            "num_predictions": len(predictions),
            "num_pages": len(coco["images"]),
            "avg_predictions_per_page": round(len(predictions) / max(len(coco["images"]), 1), 2),
            "num_pages_hit_max_det": num_pages_hit_max_det,
            "data_version": _read_data_version(),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return predictions


def default_contour_output_path(variant: str, split: str) -> Path:
    """Return ``results/predictions/det_contour_<variant>-<split>.json``."""
    clean_variant = variant.replace("_", "-")
    if clean_variant.startswith("contour-"):
        clean_variant = clean_variant[len("contour-") :]
    return results_dir() / "predictions" / f"det_contour_{clean_variant}-{split}.json"


def _mean_valid(arr: np.ndarray) -> float:
    """Compute mean over entries ``> -1`` as in ``pycocotools`` ``_summarize``."""
    valid = arr[arr > -1]
    return float(np.mean(valid)) if valid.size > 0 else 0.0


def evaluate_coco_predictions(
    coco_gt_path: str | Path,
    predictions: Sequence[dict[str, Any]] | str | Path,
) -> dict[str, float]:
    """Evaluate COCO bbox predictions at both ``maxDets=100`` and ``maxDets=1000``.

    Computes ``mAP@0.5``, ``mAP@0.5:0.95``, and ``AR`` directly from
    ``COCOeval.eval['precision']`` / ``recall`` so ``maxDets=1000`` does not hit
    ``pycocotools.COCOeval.summarize``'s hardcoded ``maxDets=100`` lookup bug.
    """
    gt_path = Path(coco_gt_path)
    if isinstance(predictions, (str, Path)):
        pred_list = json.loads(Path(predictions).read_text(encoding="utf-8"))
    else:
        pred_list = list(predictions)

    if len(pred_list) == 0:
        return {
            "num_preds": 0.0,
            "map50_d100": 0.0,
            "map50_95_d100": 0.0,
            "ar_d100": 0.0,
            "map50_d1000": 0.0,
            "map50_95_d1000": 0.0,
            "ar_d1000": 0.0,
        }

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))
        coco_dt = coco_gt.loadRes(pred_list)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        # Evaluating once with maxDets=[1, 100, 1000] yields exact precision/recall
        # tensors at index 1 (maxDets=100) and index 2 (maxDets=1000) simultaneously!
        ev.params.maxDets = [1, 100, 1000]
        ev.evaluate()
        ev.accumulate()

    precision = ev.eval["precision"]  # shape: (T=10, R=101, K=1, A=4, M=3)
    recall = ev.eval["recall"]  # shape: (T=10, K=1, A=4, M=3)
    # A=0 corresponds to areaRng='all'; T=0 corresponds to IoU=0.50
    return {
        "num_preds": float(len(pred_list)),
        "map50_d100": _mean_valid(precision[0, :, :, 0, 1]),
        "map50_95_d100": _mean_valid(precision[:, :, :, 0, 1]),
        "ar_d100": _mean_valid(recall[:, :, 0, 1]),
        "map50_d1000": _mean_valid(precision[0, :, :, 0, 2]),
        "map50_95_d1000": _mean_valid(precision[:, :, :, 0, 2]),
        "ar_d1000": _mean_valid(recall[:, :, 0, 2]),
    }
