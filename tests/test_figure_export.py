from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure
from PIL import Image
from torchvision import transforms

from transform_inspector import inspect_random, inspect_transforms


@pytest.fixture
def output(request):
    with NamedTemporaryFile(suffix=".png", delete=False) as file:
        path = Path(file.name)
    request.addfinalizer(path.unlink)
    return path


@pytest.mark.parametrize("inspect", [inspect_transforms, inspect_random])
def test_hidden_export_and_reuse(inspect, output):
    before = plt.get_fignums()
    kwargs = {"n": 2} if inspect is inspect_random else {}
    with patch.object(plt, "show") as show:
        fig = inspect(
            Image.new("RGB", (16, 16), "red"), transforms.CenterCrop(8),
            figsize=(6, 3), dpi=120, save_path=output, show=False, **kwargs
        )
    show.assert_not_called()
    assert plt.get_fignums() == before
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2
    assert fig.dpi == 120
    assert tuple(fig.get_size_inches()) == (6, 3)
    with Image.open(output) as image:
        assert image.format == "PNG"
        assert image.size == (720, 360)

    fig.suptitle("Edited after inspection")
    pdf = BytesIO()
    fig.savefig(pdf, format="pdf")
    assert pdf.getvalue().startswith(b"%PDF")


def test_save_before_default_show(output):
    def check_saved():
        assert output.stat().st_size > 0

    with patch.object(plt, "show", side_effect=check_saved) as show:
        fig = inspect_random(Image.new("L", (8, 8)), transforms.CenterCrop(4),
                             1, 1, save_path=str(output))
    try:
        show.assert_called_once_with()
        assert fig is plt.gcf()
        assert tuple(fig.get_size_inches()) == (4, 4)
    finally:
        plt.close(fig)


def test_failed_export_closes_only_the_new_figure(output):
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="unsupported_format"):
        inspect_transforms(Image.new("RGB", (8, 8)), transforms.CenterCrop(4),
                           save_path=output.with_suffix(".unsupported_format"))
    assert plt.get_fignums() == before


@pytest.mark.parametrize("show", [True, False])
def test_titles_stay_clear_after_resize(show):
    pipeline = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomHorizontalFlip(p=1),
        transforms.RandomRotation((0, 0)),
        transforms.CenterCrop(224),
    ])
    with patch.object(plt, "show"):
        fig = inspect_transforms(
            Image.new("RGB", (300, 400)), pipeline,
            figsize=(15, 10), dpi=150, show=show,
        )
    try:
        for width, height in [(2250, 1500), (1908, 1110), (1200, 650)]:
            fig.set_size_inches(width / fig.dpi, height / fig.dpi)
            fig.canvas.draw()
            panels = [ax for ax in fig.axes if ax.images]
            labels = [ax.title.get_window_extent() for ax in panels]
            for label in labels:
                assert label.y1 < fig.bbox.y1
                assert not any(label.overlaps(ax.bbox) for ax in panels)
            assert labels[3].y0 == pytest.approx(labels[4].y0, abs=1)
    finally:
        plt.close(fig)
