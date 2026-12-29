from .utils import (
    ImageInput,
    copy_image,
    load_image,
    unwrap_transforms,
    to_displayable,
    get_transform_names,
)
from .visualization import show_image_grid


def inspect_transforms(
    image: ImageInput,
    transform,
    cols: int = 3,
):
    """
    Visualize step-by-step effects of torchvision transforms on an image.

    Nested v1/v2 Compose pipelines expand into individual steps. Conditional
    and random containers run as a single step under their own control.

    Args:
        image: Path, PIL image, HWC NumPy array, or CHW tensor (including tv_tensors.Image).
        transform: Single torchvision transform or v1/v2 Compose pipeline.
        cols: Number of columns in the visualization grid.
    """
    # 1. Load a working copy
    img = load_image(image)

    # 2. Unwrap transform pipeline
    transforms_list = unwrap_transforms(transform)
    transform_names = get_transform_names(transforms_list)

    # 3. Apply transforms one-by-one and collect images
    images = [to_displayable(img)]
    current = img

    for t in transforms_list:
        current = t(current)
        images.append(to_displayable(current))

    # 4. Titles: Original + transform names
    titles = ["Original"] + transform_names

    # 5. Display
    show_image_grid(images=images, titles=titles, cols=cols)


def inspect_random(
    image: ImageInput,
    transform,
    n: int = 6,
    cols: int = 3,
):
    """
    Visualize randomness by applying the full transform pipeline multiple times.

    Args:
        image: Path, PIL image, HWC NumPy array, or CHW tensor (including tv_tensors.Image).
        transform: Single torchvision transform or v1/v2 Compose pipeline.
        n: Number of random samples to generate.
        cols: Number of columns in the visualization grid.
    """
    # Load a working copy
    img = load_image(image)

    images = []
    titles = []

    for i in range(n):
        out = transform(copy_image(img) if i < n - 1 else img)
        images.append(to_displayable(out))
        titles.append(f"Sample {i+1}")

    show_image_grid(images=images, titles=titles, cols=cols)
