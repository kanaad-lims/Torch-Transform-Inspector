import math
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image


def show_image_grid(
    images: List[Image.Image],
    titles: List[str],
    cols: int = 3,
    figsize: Optional[Tuple[float, float]] = None,
    *,
    dpi: Optional[float] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> Figure:
    """
    Display images in a matplotlib grid with titles.

    Args:
        images: List of PIL Images.
        titles: List of titles corresponding to images.
        cols: Number of columns in the grid.
        figsize: Width and height in inches.
        dpi: Optional figure and export resolution.
        save_path: Optional file to save before displaying.
        show: Whether to use an interactive pyplot window.
    """
    if len(images) != len(titles):
        raise ValueError("Number of images and titles must match")

    num_images = len(images)
    cols = min(cols, num_images)
    rows = math.ceil(num_images / cols)

    if figsize is None:
        figsize = (4 * cols, 4 * rows)

    # Recalculate title margins on each draw, including interactive resizes.
    if show:
        fig = plt.figure(figsize=figsize, dpi=dpi, constrained_layout=True)
    else:
        # Keep hidden figures out of pyplot's window registry, even in notebooks.
        fig = Figure(figsize=figsize, dpi=dpi, constrained_layout=True)
        FigureCanvasAgg(fig)

    try:
        axes = fig.subplots(rows, cols, squeeze=False).ravel()
        for ax in axes:
            ax.axis("off")
        for ax, img, title in zip(axes, images, titles):
            if img.mode == "L":
                # Keep brightness comparable across panels, including uniform images.
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(img)
            ax.set_anchor("N")
            ax.set_title(title, fontsize=10)

        if save_path is not None:
            fig.savefig(save_path, dpi=dpi)
        if show:
            plt.show()
        return fig
    except Exception:
        if show:
            plt.close(fig)
        raise
