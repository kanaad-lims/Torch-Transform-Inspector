from unittest.mock import patch

import pytest
import torch
from PIL import Image
from torchvision import transforms

from transform_inspector import inspect_random, inspect_transforms


@pytest.fixture(params=["v1", "v2"])
def api(request):
    if request.param == "v1":
        return transforms
    return pytest.importorskip("torchvision.transforms.v2")


@patch("transform_inspector.inspector.show_image_grid")
def test_compose_steps(grid, api):
    image = Image.new("RGB", (12, 10))
    pipeline = api.Compose([api.Resize((8, 6)), api.CenterCrop(4)])
    inspect_transforms(image, pipeline)

    panels = grid.call_args.kwargs
    assert panels["titles"] == ["Original", "Resize", "CenterCrop"]
    assert [img.size for img in panels["images"]] == [(12, 10), (6, 8), (4, 4)]


@patch("transform_inspector.inspector.show_image_grid")
def test_nested_compose_preserves_order_and_randomness(grid, api):
    image = Image.new("RGB", (10, 8))
    image.putpixel((2, 1), (255, 0, 0))
    pipeline = api.Compose([
        api.CenterCrop(6),
        api.Compose([
            api.RandomHorizontalFlip(p=0.5),
            api.Compose([api.Pad(1)]),
        ]),
        api.CenterCrop(6),
    ])
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        expected = pipeline(image)
        state = torch.get_rng_state()
        torch.default_generator.manual_seed(42)
        inspect_transforms(image, pipeline)
        assert torch.equal(torch.get_rng_state(), state)

    panels = grid.call_args.kwargs
    assert panels["titles"] == [
        "Original", "CenterCrop", "RandomHorizontalFlip", "Pad", "CenterCrop"
    ]
    assert [img.size for img in panels["images"]] == [
        (10, 8), (6, 6), (6, 6), (8, 8), (6, 6)
    ]
    assert panels["images"][-1].tobytes() == expected.tobytes()


@patch("transform_inspector.inspector.show_image_grid")
def test_mixed_compose_keeps_random_apply_intact(grid):
    v2 = pytest.importorskip("torchvision.transforms.v2")
    pipeline = transforms.Compose([
        v2.Compose([
            transforms.Compose([transforms.CenterCrop(6)]),
            v2.RandomApply([v2.Compose([v2.CenterCrop(2)])], p=0),
        ]),
    ])
    inspect_transforms(Image.new("RGB", (8, 8)), pipeline)
    panels = grid.call_args.kwargs
    assert panels["titles"] == ["Original", "CenterCrop", "RandomApply"]
    assert panels["images"][-1].size == (6, 6)


@patch("transform_inspector.inspector.show_image_grid")
def test_custom_compose_keeps_its_execution_logic(grid):
    class SkipGroup(transforms.Compose):
        def __call__(self, image):
            return image

    pipeline = transforms.Compose([SkipGroup([transforms.CenterCrop(2)])])
    inspect_transforms(Image.new("RGB", (8, 8)), pipeline)
    assert grid.call_args.kwargs["titles"] == ["Original", "SkipGroup"]
    assert grid.call_args.kwargs["images"][-1].size == (8, 8)


@patch("transform_inspector.inspector.show_image_grid")
def test_single_random_container_keeps_its_probability(grid, api):
    image = Image.new("RGB", (12, 10))
    inspect_transforms(image, api.RandomApply([api.CenterCrop(4)], p=0))
    assert grid.call_args.kwargs["titles"] == ["Original", "RandomApply"]
    assert grid.call_args.kwargs["images"][-1].size == image.size


@patch("transform_inspector.inspector.show_image_grid")
def test_random_samples_match_native_pipeline(grid, api):
    image = Image.new("RGB", (8, 8))
    image.putpixel((0, 0), (255, 0, 0))
    pipeline = api.Compose([api.RandomHorizontalFlip()])
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        expected = [pipeline(image).tobytes() for _ in range(4)]
        torch.default_generator.manual_seed(42)
        inspect_random(image, pipeline, n=4)
    assert [img.tobytes() for img in grid.call_args.kwargs["images"]] == expected


@patch("transform_inspector.inspector.show_image_grid")
def test_v2_image_and_dtype_steps(grid):
    v2 = pytest.importorskip("torchvision.transforms.v2")
    if not hasattr(v2, "ToImage"):
        pytest.skip("ToImage unavailable on early v2 releases")
    image = Image.new("RGB", (8, 8), (255, 0, 0))
    pipeline = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    inspect_transforms(image, pipeline)
    panels = grid.call_args.kwargs
    assert panels["titles"] == ["Original", "ToImage", "ToDtype"]
    assert [img.tobytes() for img in panels["images"]] == [image.tobytes()] * 3
