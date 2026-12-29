from pathlib import Path
from typing import List, Union

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image

_COMPOSE_TYPES = (transforms.Compose,)
try:
    from torchvision.transforms.v2 import Compose as ComposeV2
except ModuleNotFoundError as exc:
    if exc.name != "torchvision.transforms.v2":
        raise
else:
    _COMPOSE_TYPES += (ComposeV2,)

ImageInput = Union[str, Path, Image.Image, np.ndarray, torch.Tensor]


def copy_image(image):
    return image.clone() if torch.is_tensor(image) else image.copy()


def _copy_pil(image):
    # Keep the existing RGB fallback for other modes such as CMYK.
    if image.mode in ("L", "RGB", "RGBA"):
        return image.copy()
    return image.convert("RGB")


def load_image(image: ImageInput):
    """Keep the input representation expected by the user's first transform."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            return _copy_pil(source)
    if isinstance(image, Image.Image):
        return _copy_pil(image)
    if torch.is_tensor(image):
        if image.ndim != 3 or image.shape[0] not in (1, 3, 4):
            raise ValueError("Expected one CHW tensor with 1, 3 or 4 channels")
    elif isinstance(image, np.ndarray):
        if image.ndim != 2 and not (image.ndim == 3 and image.shape[-1] in (1, 3, 4)):
            raise ValueError("Expected an HW or HWC NumPy image with 1, 3 or 4 channels")
    else:
        raise TypeError("Expected a path, PIL image, NumPy array or CHW tensor")
    if 0 in image.shape:
        raise ValueError("Image dimensions must be positive")
    return copy_image(image)


def to_displayable(img):
    """Snapshot the display pixels without changing the pipeline input."""
    if isinstance(img, Image.Image):
        return img.copy()
    if isinstance(img, np.ndarray):
        if img.dtype.kind == "f":
            img = img.astype(np.float32, copy=False)
        return to_pil_image(img).copy()
    if torch.is_tensor(img):
        if img.ndim != 3:
            raise ValueError("Tensor image must have shape (C, H, W)")
        pixels = img.detach().cpu()
        if pixels.is_floating_point():
            pixels = pixels.float()
        return to_pil_image(pixels).copy()
    raise TypeError("Unsupported image type for display")


def unwrap_transforms(transform) -> List:
    """Expand nested v1/v2 Compose in execution order, keeping random groups intact."""
    # Subclasses may override how (or whether) their children run.
    if type(transform) not in _COMPOSE_TYPES:
        return [transform]

    steps = []
    for child in transform.transforms:
        steps.extend(unwrap_transforms(child))
    return steps


def get_transform_names(transforms: List) -> List[str]:
    """
    Get readable class names for each transform.
    """
    return [t.__class__.__name__ for t in transforms]
