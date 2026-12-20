"""Turn one sign crop into the square, scaled picture that DINOv2 takes as input.

Crops on disk have many sizes and shapes (a water ripple is five times wider
than it is tall). The network needs a square picture of a fixed size, so each
crop is padded to a square, resized, and scaled the way the network was trained.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

# Mean and standard deviation of the ImageNet colour channels. DINOv2 was trained
# on pictures scaled with these numbers, so the same scaling is used here.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

RESIZE_MODES = ("pad", "stretch")


def border_colour(image: Image.Image) -> tuple[int, int, int]:
    """Return the median colour of the outermost ring of pixels of an image."""
    pixels = np.asarray(image.convert("RGB"))
    ring = np.concatenate([pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]])
    red, green, blue = np.median(ring, axis=0)
    return int(red), int(green), int(blue)


def pad_to_square(image: Image.Image) -> Image.Image:
    """Return an RGB square with the image in the middle.

    The added area gets the border colour of the image, so the padding does not
    draw a hard edge around the sign. The sign keeps its shape.
    """
    image = image.convert("RGB")
    width, height = image.size
    side = max(width, height)
    if width == height:
        return image
    square = Image.new("RGB", (side, side), border_colour(image))
    square.paste(image, ((side - width) // 2, (side - height) // 2))
    return square


def prepare_image(image: Image.Image, size: int, resize_mode: str) -> torch.Tensor:
    """Return the network input for one crop: a float tensor of shape (3, size, size).

    ``resize_mode`` is ``"pad"`` (pad to a square, then resize; the sign keeps its
    shape) or ``"stretch"`` (resize straight to a square; the sign is distorted).
    """
    if resize_mode not in RESIZE_MODES:
        raise ValueError(f"resize_mode must be one of {RESIZE_MODES}, not {resize_mode!r}")
    image = pad_to_square(image) if resize_mode == "pad" else image.convert("RGB")
    image = image.resize((size, size), Image.Resampling.BICUBIC)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (pixels - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
        IMAGENET_STD, dtype=np.float32
    )
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
