"""How a crop becomes the tensor that the CNN reads."""

from __future__ import annotations

from torchvision import transforms

from hieroglyph.classification.transformer.images import pad_to_square

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
RESIZE_MODES = ("stretch", "pad")


def build_transform(
    img_size: int,
    resize: str = "stretch",
    train: bool = False,
    hflip: bool = True,
    rotation: float = 15,
) -> transforms.Compose:
    """Return the function that turns a PIL crop into a normalised tensor.

    ``resize`` is ``stretch`` (force the crop into a square, its shape changes) or
    ``pad`` (first pad it to a square with its border colour, as Track D does, so the
    sign keeps its shape). With ``train`` the crop is also flipped left to right half
    of the time (``hflip``) and turned by a random angle up to ``rotation`` degrees.
    """
    if resize not in RESIZE_MODES:
        raise ValueError(f"resize must be one of {RESIZE_MODES}, got {resize!r}.")
    steps = []
    if resize == "pad":
        steps.append(transforms.Lambda(pad_to_square))
    steps.append(transforms.Resize((img_size, img_size)))
    if train and hflip:
        steps.append(transforms.RandomHorizontalFlip())
    if train and rotation:
        steps.append(transforms.RandomRotation(rotation))
    steps += [transforms.ToTensor(), transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    return transforms.Compose(steps)
