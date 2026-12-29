from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from transform_inspector import inspect_random, inspect_transforms
from transform_inspector.utils import load_image


@pytest.mark.parametrize("inspect", [inspect_transforms, inspect_random])
@pytest.mark.parametrize("kind", ["path", "array", "tensor", "tv_image"])
def test_native_inputs(inspect, kind, request):
    image = Image.new("RGB", (12, 8), "red")
    if kind == "path":
        with NamedTemporaryFile(suffix=".png", delete=False) as file:
            source = Path(file.name)
            request.addfinalizer(source.unlink)
            image.save(file, format="PNG")
        expected = Image.Image
    elif kind == "array":
        source = np.array(image)
        expected = np.ndarray
    else:
        source = transforms.ToTensor()(image)
        if kind == "tv_image":
            source = pytest.importorskip("torchvision.tv_tensors").Image(source)
        expected = type(source)

    def crop(x):
        assert type(x) is expected
        if isinstance(x, np.ndarray):
            x = transforms.ToTensor()(x)
        return transforms.CenterCrop(4)(x)

    with patch("transform_inspector.inspector.show_image_grid") as grid:
        inspect(source, crop)
    panels = grid.call_args.kwargs["images"]
    assert panels[-1].size == (4, 4)
    assert all(panel.getpixel((0, 0)) == (255, 0, 0) for panel in panels)


@pytest.mark.parametrize("inspect", [inspect_transforms, inspect_random])
@pytest.mark.parametrize("tensor", [True, False])
def test_in_place_transform_is_isolated(inspect, tensor):
    source = torch.zeros(3, 8, 12) if tensor else np.zeros((8, 12, 3), np.float32)

    def brighten(x):
        x += 0.25
        return x

    with patch("transform_inspector.inspector.show_image_grid") as grid:
        inspect(source, brighten)
    assert source.max() == 0
    panels = grid.call_args.kwargs["images"]
    if inspect is inspect_transforms:
        assert panels[0].getpixel((0, 0)) == (0, 0, 0)
        panels = panels[1:]
    assert all(img.getpixel((0, 0)) == (63, 63, 63) for img in panels)


def test_reject_batch_and_wrong_layout():
    with pytest.raises(ValueError, match="CHW"):
        load_image(torch.zeros(2, 3, 8, 12))
    with pytest.raises(ValueError, match="HWC"):
        load_image(np.zeros((3, 8, 12)))
