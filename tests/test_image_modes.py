from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image
from torchvision import transforms

from transform_inspector import inspect_random, inspect_transforms
from transform_inspector.visualization import show_image_grid


@pytest.mark.parametrize("inspect", [inspect_transforms, inspect_random])
@pytest.mark.parametrize("kind", ["pil", "path", "str"])
@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_preserve_channels(inspect, kind, mode, request):
    image = Image.new(mode, (3, 1))
    image.putdata([64, 128, 192] if mode == "L" else
                  [(20, 40, 60, alpha) for alpha in (0, 128, 255)])
    source = image
    if kind != "pil":
        with NamedTemporaryFile(suffix=".png", delete=False) as file:
            path = Path(file.name)
            request.addfinalizer(path.unlink)
            image.save(file, format="PNG")
        source = path if kind == "path" else str(path)

    def to_tensor(x):
        assert x.mode == mode
        assert x.tobytes() == image.tobytes()
        return transforms.ToTensor()(x)

    with patch("transform_inspector.inspector.show_image_grid") as grid:
        inspect(source, to_tensor)
    for panel in grid.call_args.kwargs["images"]:
        assert panel.mode == mode
        np.testing.assert_array_equal(panel, image)


def test_render_grayscale_and_alpha():
    gray = Image.new("L", (4, 4), 128)
    rgba = Image.new("RGBA", (4, 4), (255, 0, 0, 96))
    with patch.object(plt, "show"):
        show_image_grid([gray, rgba], ["Gray", "Alpha"])
    fig = plt.gcf()
    try:
        fig.canvas.draw()
        grayscale = fig.axes[0].images[0]
        assert grayscale.get_cmap().name == "gray"
        assert grayscale.get_clim() == (0, 255)
        np.testing.assert_array_equal(fig.axes[1].images[0].get_array(), rgba)
    finally:
        plt.close(fig)
