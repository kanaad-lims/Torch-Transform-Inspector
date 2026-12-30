<p align="center">
  <img src="https://raw.githubusercontent.com/kanaad-lims/Torch-Transform-Inspector/main/tti_logo.png" alt="Torch Transform Inspector logo" width="160" />
</p>

<h1 align="center">Torch Transform Inspector</h1>

<div align="center">
  <a href="https://pepy.tech/projects/torch-transform-inspect">
    <img src="https://static.pepy.tech/personalized-badge/torch-transform-inspect?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads" />
  </a>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=FFD43B" alt="Python 3.8+" />
  <img src="https://img.shields.io/github/license/kanaad-lims/Torch-Transform-Inspector?style=flat-square" alt="License" />
  <img src="https://img.shields.io/pypi/v/torch-transform-inspect?style=flat-square&logo=pypi&logoColor=white&label=PyPI" alt="PyPI Version" />
  <img src="https://img.shields.io/github/stars/kanaad-lims/Torch-Transform-Inspector?style=flat-square&logo=github" alt="GitHub Stars" />
  <img src="https://img.shields.io/github/forks/kanaad-lims/Torch-Transform-Inspector?style=flat-square&logo=github" alt="GitHub Forks" />
  <a href="https://deepwiki.com/kanaad-lims/Torch-Transform-Inspector">
    <img src="https://img.shields.io/badge/Docs-DeepWiki-4B32C3?style=flat-square&logo=readthedocs&logoColor=white" alt="DeepWiki Documentation" />
  </a>
</div>

---

**Torch Transform Inspector** visualizes each step of a torchvision v1 or v2 image pipeline in a labeled Matplotlib grid. With one function call, you can see which crop cut off your subject or how much a color adjustment changed the image.

Use `inspect_transforms(image, pipeline)` to compare intermediate steps or `inspect_random(image, pipeline)` to compare repeated runs. Both functions let you save the grid and return an editable figure, so you can reuse your existing pipeline without writing custom plotting code.

[View on PyPI](https://pypi.org/project/torch-transform-inspect/) · [What's new in 0.2.0](https://github.com/kanaad-lims/Torch-Transform-Inspector/blob/main/CHANGELOG.md)

https://github.com/user-attachments/assets/ded626a5-22f7-4150-a01c-4db5fb057225

---

## Installation
```bash
pip install torch-transform-inspect
```

Import the two inspectors in Python.
```python
from transform_inspector import inspect_transforms, inspect_random
```

> **Note:** The PyPI package name (`torch-transform-inspect`) is different from the Python import name (`transform_inspector`).

---

## Why this library?

Use the grid to answer questions like these.

- Which transform introduced distortion?
- Did the crop remove the subject?
- How much does the same image vary across training samples?

---

## Basic Usage

Replace `path/to/image.jpg` with a local RGB image. If you already have a pipeline, pass it directly to `inspect_transforms()`.

```python
from torchvision import transforms
from transform_inspector import inspect_transforms

transform_pipeline = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224, scale=(0.3, 0.6), ratio=(0.5, 1.5)),
    transforms.RandomHorizontalFlip(p=1.0),
    transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.1, hue=0.4),
    transforms.RandomRotation(degrees=75),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
])

inspect_transforms("path/to/image.jpg", transform_pipeline, cols=3)
```

<p align="center">
<img src="https://github.com/kanaad-lims/Torch-Transform-Inspector/blob/3b8ecfc0a388d752121d99d1a97c01fdc6afef5d/transformed-verstappen.png" alt="Image Transformation Output" width="1000">
</p>

### What this does

1. Loads the image
2. Applies each transform one by one
3. Displays intermediate outputs in a grid
4. Labels each image with the transform name

### Nested pipelines with torchvision v2

You can group transforms for reuse. The inspector expands standard v1 and v2 `Compose` groups in execution order, even when you mix the two APIs.

```python
from torchvision.transforms import v2
from transform_inspector import inspect_transforms

augmentation = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.RandomRotation(30),
])
pipeline = v2.Compose([v2.Resize(256), augmentation, v2.CenterCrop(224)])

inspect_transforms("path/to/image.jpg", pipeline)
```

This produces five panels, including the original. Containers such as `RandomApply` and `RandomChoice` appear as one step so they retain control over which transforms run.

### Multiple outputs

```python
from torchvision import transforms
from transform_inspector import inspect_transforms

crops = transforms.Compose([transforms.Resize(256), transforms.FiveCrop(128)])
inspect_transforms("path/to/image.jpg", crops, cols=3)
```

The grid shows the original, the resized image, and five numbered crops. `TenCrop` works the same way. If a transform returns a list or tuple of images, the inspector displays each image separately and passes the original collection to the next transform.

---

## Inspecting Randomness

Reuse `transform_pipeline` from **Basic Usage** to compare six runs on the same image.
```python
from transform_inspector import inspect_random

inspect_random("path/to/image.jpg", transform_pipeline, n=6, cols=3)
```

Each run starts from a fresh copy of the input. The grid shows only the final outputs, grouped by sample. A deterministic pipeline produces identical samples. Random transforms consume random draws as they run.

---

## Features

- Inspect a single transform or a nested torchvision v1/v2 pipeline.
- Preserve grayscale and RGBA channels and inspect multiple crops side by side.
- Run transforms on a working copy to protect the original image from in-place edits.
- Display grids in scripts, Jupyter notebooks, and Google Colab, or save them without opening a window.

<p align="center">
<img src="https://github.com/kanaad-lims/Torch-Transform-Inspector/blob/9d18623c89e4aaf26103606a0048b0407e946782/Google-Colab-testing.png" alt="Image Transformation Output" width="1000">
</p>

---

## API Reference

| Function | What the grid shows |
|---|---|
| `inspect_transforms(image, transform, cols=3)` | Original image and each intermediate output |
| `inspect_random(image, transform, n=6, cols=3)` | Final outputs from `n` runs of the full pipeline |

Only `image` and `transform` are required. Both functions return a Matplotlib `Figure`. Use `cols` to set the maximum number of columns.

### Image inputs

Pass one image at a time. Choose a first transform that accepts the input type.

| Input | Expected format |
|---|---|
| `str` or `pathlib.Path` | Local image file opened with Pillow |
| `PIL.Image.Image` | Grayscale (`L`), RGB, and RGBA are preserved. Other modes convert to RGB. |
| `numpy.ndarray` | `(H, W)` or `(H, W, C)` |
| `torch.Tensor` or `torchvision.tv_tensors.Image` | `(C, H, W)` |

Arrays and tensors can have 1, 3, or 4 channels. For accurate previews, use `uint8` values in [0, 255] or floating-point values in [0, 1]. The inspector does not reverse `Normalize`. To check colors, look at the panel immediately before normalization.

### Figure options

Both functions accept these optional keyword arguments.

| Option | Default | Purpose |
|---|---|---|
| `figsize` | `None` | Width and height in inches. The default allocates 4 × 4 inches per grid cell. |
| `dpi` | `None` | Figure and raster export resolution. Defaults to Matplotlib settings. |
| `save_path` | `None` | Save before displaying. The filename extension selects the format, such as PNG, PDF, or SVG. |
| `show` | `True` | Set to `False` to create the figure without opening a window. |

Reuse the v2 pipeline above to save a PNG, then add a title to the same figure and export a PDF without running the transforms again.

```python
fig = inspect_transforms(
    "path/to/image.jpg", pipeline, figsize=(12, 8), dpi=150,
    save_path="transforms.png", show=False,
)
fig.suptitle("Training augmentations")
fig.savefig("experiment.pdf")
```

---

## Requirements

- Python ≥ 3.8
- PyTorch ≥ 1.10 and a compatible torchvision ≥ 0.11
- NumPy, Pillow, and Matplotlib

The v2 examples and `tv_tensors.Image` require a torchvision version that provides those APIs.

---

## License

MIT License

---

## Quick Start Example
```python
# Install
# pip install torch-transform-inspect

from torchvision import transforms
from transform_inspector import inspect_transforms, inspect_random

# Define your transform pipeline
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
])

# Visualize step-by-step
inspect_transforms("path/to/image.jpg", transform)

# Visualize randomness
inspect_random("path/to/image.jpg", transform, n=9)
```

---

## Use Cases

### 1. **Debugging Transform Pipelines**

See exactly which transform is causing unexpected behavior.

### 2. **Tuning Augmentation Strength**

Visually assess if your augmentations are too aggressive or too subtle.

### 3. **Educational Purposes**

Great for teaching and understanding how different transforms work.

### 4. **Dataset Preparation**

Ensure your preprocessing pipeline produces the expected results before training.

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## Support

For issues, questions, or feature requests, please open an issue on the GitHub repository.

---

## Acknowledgments

Built with ❤️ for the PyTorch computer vision community.
