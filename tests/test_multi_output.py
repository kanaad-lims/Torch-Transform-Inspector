from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image
from torchvision import transforms

from transform_inspector import inspect_random, inspect_transforms


@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("crop_name,count", [("FiveCrop", 5), ("TenCrop", 10)])
@pytest.mark.parametrize("tensor", [False, True])
def test_crop_panels_match_torchvision(version, crop_name, count, tensor):
    api = transforms if version == "v1" else pytest.importorskip("torchvision.transforms.v2")
    image = Image.fromarray(np.arange(80, dtype=np.uint8).reshape(8, 10))
    crop = getattr(api, crop_name)(4)
    expected = crop(image)
    source = transforms.PILToTensor()(image) if tensor else image

    with patch("transform_inspector.inspector.show_image_grid") as grid:
        inspect_transforms(source, crop)

    panels = grid.call_args.kwargs
    assert panels["titles"] == ["Original"] + [
        f"{crop_name} [{i}/{count}]" for i in range(1, count + 1)
    ]
    assert len(panels["images"]) == count + 1
    for actual, reference in zip(panels["images"][1:], expected):
        np.testing.assert_array_equal(actual, reference)


def test_next_step_receives_original_collection_once():
    image = Image.new("RGB", (8, 8), "red")
    crops = transforms.FiveCrop(4)(image)
    calls = []

    def select_center(items):
        assert items is crops
        calls.append(items)
        items[-1].putpixel((0, 0), (0, 0, 0))
        return items[-1]

    pipeline = transforms.Compose([lambda _: crops, select_center])
    with patch("transform_inspector.inspector.show_image_grid") as grid:
        inspect_transforms(image, pipeline)
    images = grid.call_args.kwargs["images"]
    assert len(calls) == 1
    assert len(images) == 7
    assert images[-2].getpixel((0, 0)) == (255, 0, 0)
    assert images[-1].getpixel((0, 0)) == (0, 0, 0)


def test_random_groups_outputs_by_sample():
    image = Image.new("RGB", (8, 8))
    with patch("transform_inspector.inspector.show_image_grid") as grid:
        inspect_random(image, lambda x: [x, x.crop((0, 0, 4, 4))], n=2)
    panels = grid.call_args.kwargs
    assert panels["titles"] == [
        "Sample 1 [1/2]", "Sample 1 [2/2]", "Sample 2 [1/2]", "Sample 2 [2/2]"
    ]
    assert [x.size for x in panels["images"]] == [(8, 8), (4, 4)] * 2


def test_empty_collection():
    with pytest.raises(ValueError, match="empty image collection"):
        inspect_transforms(Image.new("RGB", (4, 4)), lambda _: [])
