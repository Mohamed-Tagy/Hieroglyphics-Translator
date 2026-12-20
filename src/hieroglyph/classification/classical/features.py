"""HOG and spatial-projection feature extraction for Track A classical classifiers."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

from hieroglyph.utils import paths


@dataclass(frozen=True)
class HogFeatureConfig:
    """Configuration for aspect-preserving HOG and optional spatial-projection features."""

    img_size: int = 64
    resize_mode: str = "letterbox"
    orientations: int = 9
    pixels_per_cell: int = 8
    cells_per_block: int = 2
    block_norm: str = "L2-Hys"
    transform_sqrt: bool = True
    use_projections: bool = False

    def __post_init__(self) -> None:
        if self.img_size < 16:
            raise ValueError(f"img_size must be >= 16, got {self.img_size}")
        if self.resize_mode not in ("letterbox", "stretch"):
            raise ValueError(
                f"resize_mode must be 'letterbox' or 'stretch', got '{self.resize_mode}'"
            )
        if self.orientations < 1:
            raise ValueError(f"orientations must be >= 1, got {self.orientations}")
        if self.pixels_per_cell < 2:
            raise ValueError(f"pixels_per_cell must be >= 2, got {self.pixels_per_cell}")
        if self.cells_per_block < 1:
            raise ValueError(f"cells_per_block must be >= 1, got {self.cells_per_block}")
        if (self.img_size // self.pixels_per_cell) < self.cells_per_block:
            raise ValueError(
                f"img_size={self.img_size} with pixels_per_cell={self.pixels_per_cell} "
                f"yields fewer cells than cells_per_block={self.cells_per_block}"
            )

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> HogFeatureConfig:
        """Build ``HogFeatureConfig`` from a config dictionary, ignoring unrelated keys."""
        if not cfg:
            return cls()
        valid_keys = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in cfg.items() if k in valid_keys}
        return cls(
            img_size=int(filtered.get("img_size", 64)),
            resize_mode=str(filtered.get("resize_mode", "letterbox")),
            orientations=int(filtered.get("orientations", 9)),
            pixels_per_cell=int(filtered.get("pixels_per_cell", 8)),
            cells_per_block=int(filtered.get("cells_per_block", 2)),
            block_norm=str(filtered.get("block_norm", "L2-Hys")),
            transform_sqrt=bool(filtered.get("transform_sqrt", True)),
            use_projections=bool(filtered.get("use_projections", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return dataclasses.asdict(self)

    def cache_tag(self) -> str:
        """Deterministic short tag describing feature settings."""
        proj = "proj1" if self.use_projections else "proj0"
        sqrt = "sq1" if self.transform_sqrt else "sq0"
        return (
            f"sz{self.img_size}_{self.resize_mode}_o{self.orientations}"
            f"_ppc{self.pixels_per_cell}_cpb{self.cells_per_block}_{proj}_{sqrt}"
        )


def prepare_grayscale_pil(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation, composite any transparency over white, and convert to ``'L'``."""
    transposed = ImageOps.exif_transpose(img)
    if transposed is not None:
        img = transposed

    if img.mode == "L":
        return img

    if img.mode == "P" and "transparency" in img.info:
        img = img.convert("RGBA")

    if img.mode in ("RGBA", "LA", "PA"):
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white_bg, rgba).convert("L")

    if img.mode in ("I", "I;16", "I;16L", "I;16B", "F"):
        arr = np.asarray(img, dtype=np.float32)
        if arr.size == 0:
            return Image.new("L", (1, 1), 255)
        lo, hi = float(arr.min()), float(arr.max())
        if hi > lo:
            scaled = ((arr - lo) * (255.0 / (hi - lo))).clip(0.0, 255.0).astype(np.uint8)
        else:
            scaled = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(scaled, mode="L")

    return img.convert("RGB").convert("L")


def compute_border_median(gray_arr: np.ndarray) -> int:
    """Return median pixel intensity (0..255) along the outer 1-pixel perimeter."""
    if gray_arr.size == 0:
        return 255
    h, w = gray_arr.shape[:2]
    if h <= 2 or w <= 2:
        border = gray_arr.ravel()
    else:
        border = np.concatenate(
            [gray_arr[0, :], gray_arr[-1, :], gray_arr[1:-1, 0], gray_arr[1:-1, -1]]
        )
    return int(np.clip(round(float(np.median(border))), 0, 255))


def preprocess_crop_canvas(
    gray: Image.Image,
    img_size: int = 64,
    resize_mode: str = "letterbox",
) -> tuple[np.ndarray, int, int, int]:
    """Resize grayscale PIL crop onto an ``(img_size, img_size)`` float32 canvas in ``[0, 1]``.

    Returns ``(canvas_float, pad_val_uint8, orig_w, orig_h)``.
    """
    orig_w, orig_h = gray.size
    if orig_w <= 0 or orig_h <= 0:
        canvas = np.ones((img_size, img_size), dtype=np.float32)
        return canvas, 255, max(orig_w, 1), max(orig_h, 1)

    gray_arr = np.asarray(gray, dtype=np.uint8)
    pad_val = compute_border_median(gray_arr)

    if resize_mode == "letterbox":
        scale = float(img_size) / float(max(orig_w, orig_h))
        new_w = max(1, min(img_size, int(round(orig_w * scale))))
        new_h = max(1, min(img_size, int(round(orig_h * scale))))
        resample = Image.Resampling.BOX if scale < 0.5 else Image.Resampling.BILINEAR
        resized = gray.resize((new_w, new_h), resample=resample)
        canvas_u8 = np.full((img_size, img_size), pad_val, dtype=np.uint8)
        x0 = (img_size - new_w) // 2
        y0 = (img_size - new_h) // 2
        canvas_u8[y0 : y0 + new_h, x0 : x0 + new_w] = np.asarray(resized, dtype=np.uint8)
    elif resize_mode == "stretch":
        scale_min = min(float(img_size) / float(orig_w), float(img_size) / float(orig_h))
        resample = Image.Resampling.BOX if scale_min < 0.5 else Image.Resampling.BILINEAR
        resized = gray.resize((img_size, img_size), resample=resample)
        canvas_u8 = np.asarray(resized, dtype=np.uint8)
    else:
        raise ValueError(f"Unknown resize_mode '{resize_mode}'")

    canvas_float = canvas_u8.astype(np.float32) * (1.0 / 255.0)
    return canvas_float, pad_val, orig_w, orig_h


def _pool_1d(vec: np.ndarray, bins: int) -> np.ndarray:
    """Average-pool a 1-D float32 array into ``bins`` segments."""
    n = vec.shape[0]
    if n % bins == 0:
        return vec.reshape(bins, n // bins).mean(axis=1).astype(np.float32, copy=False)
    return np.array([chunk.mean() for chunk in np.array_split(vec, bins)], dtype=np.float32)


def _pool_2d(grid: np.ndarray, bins: int) -> np.ndarray:
    """Average-pool a square 2-D float32 array into a flattened ``(bins * bins,)`` grid."""
    h, w = grid.shape
    if h % bins == 0 and w % bins == 0:
        bh, bw = h // bins, w // bins
        return (
            grid.reshape(bins, bh, bins, bw)
            .mean(axis=(1, 3))
            .reshape(bins * bins)
            .astype(np.float32, copy=False)
        )
    rows = np.array_split(grid, bins, axis=0)
    pooled = [
        float(cell.mean()) for r_strip in rows for cell in np.array_split(r_strip, bins, axis=1)
    ]
    return np.asarray(pooled, dtype=np.float32)


def extract_projection_features(
    canvas_float: np.ndarray,
    pad_val: int,
    orig_w: int,
    orig_h: int,
) -> np.ndarray:
    """Extract 83-D spatial foreground profiles, 4x4 coarse density, and intrinsic geometry."""
    fg = np.abs(canvas_float - (float(pad_val) / 255.0))
    fg = fg / (float(fg.max()) + 1e-6)

    row_profile = _pool_1d(fg.mean(axis=1), 32)  # 32-D
    col_profile = _pool_1d(fg.mean(axis=0), 32)  # 32-D
    coarse_grid = _pool_2d(fg, 4)  # 16-D

    denom = float(max(orig_w, orig_h, 1))
    geom = np.array(
        [
            math.log((float(orig_w) + 1.0) / (float(orig_h) + 1.0)),
            float(orig_w) / denom,
            float(orig_h) / denom,
        ],
        dtype=np.float32,
    )  # 3-D
    return np.concatenate([row_profile, col_profile, coarse_grid, geom]).astype(
        np.float32, copy=False
    )


def extract_single_feature(
    image_or_path: Image.Image | str | Path,
    cfg: HogFeatureConfig,
) -> np.ndarray:
    """Extract 1-D ``float32`` feature vector for a single PIL image or disk path."""
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as raw_img:
            gray = prepare_grayscale_pil(raw_img)
    else:
        gray = prepare_grayscale_pil(image_or_path)

    canvas_float, pad_val, orig_w, orig_h = preprocess_crop_canvas(
        gray,
        img_size=cfg.img_size,
        resize_mode=cfg.resize_mode,
    )

    hog_input = np.maximum(canvas_float, 1e-6) if cfg.transform_sqrt else canvas_float
    hog_vec = hog(
        hog_input,
        orientations=cfg.orientations,
        pixels_per_cell=(cfg.pixels_per_cell, cfg.pixels_per_cell),
        cells_per_block=(cfg.cells_per_block, cfg.cells_per_block),
        block_norm=cfg.block_norm,
        transform_sqrt=cfg.transform_sqrt,
        feature_vector=True,
    ).astype(np.float32, copy=False)

    if cfg.use_projections:
        proj_vec = extract_projection_features(canvas_float, pad_val, orig_w, orig_h)
        feat = np.concatenate([hog_vec, proj_vec])
    else:
        feat = hog_vec

    if not np.all(np.isfinite(feat)):
        feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    return feat.astype(np.float32, copy=False)


def feature_dimension(cfg: HogFeatureConfig) -> int:
    """Compute exact output feature dimensionality for ``cfg``."""
    dummy = Image.new("L", (cfg.img_size, cfg.img_size), 255)
    return int(extract_single_feature(dummy, cfg).shape[0])


def _extract_chunk(
    items: Sequence[Image.Image | str | Path],
    cfg: HogFeatureConfig,
) -> np.ndarray:
    """Extract a stacked ``(len(items), D)`` float32 block for one thread chunk."""
    rows = [extract_single_feature(item, cfg) for item in items]
    return np.vstack(rows).astype(np.float32, copy=False)


def extract_features_batch(
    items: Sequence[Image.Image | str | Path],
    cfg: HogFeatureConfig,
    *,
    n_jobs: int = -1,
    chunk_size: int = 256,
) -> np.ndarray:
    """Extract ``(N, D)`` ``float32`` features in parallel across CPU threads."""
    n = len(items)
    if n == 0:
        return np.empty((0, feature_dimension(cfg)), dtype=np.float32)
    if n <= 32 or n_jobs == 1:
        return _extract_chunk(items, cfg)

    chunks = [items[i : i + chunk_size] for i in range(0, n, chunk_size)]
    blocks = joblib.Parallel(n_jobs=n_jobs, prefer="threads")(
        joblib.delayed(_extract_chunk)(chunk, cfg) for chunk in chunks
    )
    return np.vstack(blocks).astype(np.float32, copy=False)


def extract_features_cached(
    crop_ids: Sequence[str],
    image_paths: Sequence[Path],
    cfg: HogFeatureConfig,
    *,
    cache_dir: Path | None = None,
    use_cache: bool = True,
    n_jobs: int = -1,
) -> np.ndarray:
    """Extract ``(N, D)`` float32 features for disk crops with order-verified ``.npz`` caching.

    Feature extraction is purely per-image and label-free; no statistics across
    samples are computed here. ``StandardScaler`` is always fitted downstream on
    ``train`` rows only.
    """
    if len(crop_ids) != len(image_paths):
        raise ValueError("crop_ids and image_paths must have identical length")
    if len(crop_ids) == 0:
        return np.empty((0, feature_dimension(cfg)), dtype=np.float32)

    if not use_cache:
        return extract_features_batch(image_paths, cfg, n_jobs=n_jobs)

    resolved_cache_dir = cache_dir or (paths.data_dir() / "interim" / "classical")
    resolved_cache_dir.mkdir(parents=True, exist_ok=True)

    payload = json.dumps(
        {"cfg": cfg.to_dict(), "ids": list(crop_ids)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha1(payload).hexdigest()[:16]
    cache_path = resolved_cache_dir / f"hog_{cfg.cache_tag()}_n{len(crop_ids)}_{digest}.npz"

    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as archive:
                cached_ids = archive["crop_ids"].tolist()
                if cached_ids == list(crop_ids):
                    return archive["X"].astype(np.float32, copy=False)
        except Exception:
            pass

    X = extract_features_batch(image_paths, cfg, n_jobs=n_jobs)
    np.savez(
        cache_path,
        X=X,
        crop_ids=np.asarray(list(crop_ids), dtype="U64"),
    )
    return X
