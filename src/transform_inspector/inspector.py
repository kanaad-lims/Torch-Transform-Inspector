from pathlib import Path
from typing import Optional, Tuple, Union

from matplotlib.figure import Figure

from .utils import (
    ImageInput,
    copy_image,
    load_image,
    unwrap_transforms,
    to_displayable,
    get_transform_names,
)
from .visualization import show_image_grid


def _append_panels(output, title, images, titles):
    """Expand image collections for display only, preserving their original order."""
    if isinstance(output, (list, tuple)):
        if not output:
            raise ValueError(f"{title} returned an empty image collection")
        for index, item in enumerate(output, start=1):
            _append_panels(item, f"{title} [{index}/{len(output)}]", images, titles)
        return

    images.append(to_displayable(output))
    titles.append(title)


def inspect_transforms(
    image: ImageInput,
    transform,
    cols: int = 3,
    *,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: Optional[float] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Figure:
    """
    Visualize step-by-step effects of torchvision transforms on an image.

    Nested v1/v2 Compose pipelines expand into individual steps. Conditional
    and random containers run as a single step under their own control.
    Lists and tuples get one panel per image. The next transform receives
    the original collection, including its type and order.

    Args:
        image: Path, PIL image, HWC NumPy array, or CHW tensor (including tv_tensors.Image).
        transform: Single torchvision transform or v1/v2 Compose pipeline.
        cols: Number of columns in the visualization grid.
        figsize: Figure width and height in inches.
        dpi: Resolution of the figure and raster exports.
        save_path: Optional output file, with format inferred from its extension.
        show: Set to False to render without opening a window.

    Returns:
        The Matplotlib figure for further editing or saving.
    """
    # 1. Load a working copy
    img = load_image(image)

    # 2. Unwrap transform pipeline
    transforms_list = unwrap_transforms(transform)
    transform_names = get_transform_names(transforms_list)

    # 3. Apply transforms one-by-one and collect images
    images = [to_displayable(img)]
    current = img

    titles = ["Original"]
    for t, name in zip(transforms_list, transform_names):
        current = t(current)
        _append_panels(current, name, images, titles)

    return show_image_grid(
        images=images, titles=titles, cols=cols, figsize=figsize,
        dpi=dpi, save_path=save_path, show=show,
    )


def inspect_random(
    image: ImageInput,
    transform,
    n: int = 6,
    cols: int = 3,
    *,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: Optional[float] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Figure:
    """
    Visualize randomness by applying the full transform pipeline multiple times.
    Each sample shows all its final images in order.

    Args:
        image: Path, PIL image, HWC NumPy array, or CHW tensor (including tv_tensors.Image).
        transform: Single torchvision transform or v1/v2 Compose pipeline.
        n: Number of random samples to generate.
        cols: Number of columns in the visualization grid.
        figsize: Figure width and height in inches.
        dpi: Resolution of the figure and raster exports.
        save_path: Optional output file, with format inferred from its extension.
        show: Set to False to render without opening a window.

    Returns:
        The Matplotlib figure for further editing or saving.
    """
    # Load a working copy
    img = load_image(image)

    images = []
    titles = []

    for i in range(n):
        out = transform(copy_image(img) if i < n - 1 else img)
        _append_panels(out, f"Sample {i+1}", images, titles)

    return show_image_grid(
        images=images, titles=titles, cols=cols, figsize=figsize,
        dpi=dpi, save_path=save_path, show=show,
    )
