# Changelog

## 0.2.0 (30/12/2026)

### Added

- Inspect torchvision v2 pipelines alongside v1. Standard nested `Compose` groups now show each transform in execution order, including mixed v1/v2 pipelines.
- Pass a `pathlib.Path`, NumPy image, PyTorch tensor, or `torchvision.tv_tensors.Image` directly to either inspector.
- View numbered panels for `FiveCrop`, `TenCrop`, and other transforms that return lists or tuples of images. Subsequent transforms still receive the original collection.
- Set `figsize` and `dpi`, export with `save_path`, or use `show=False` to render without opening a window.

### Changed

- Both inspectors now return a Matplotlib `Figure` instead of `None`. Existing calls still display the grid by default.
- Grayscale (`L`) and RGBA files and PIL images now retain their channels. If your pipeline requires RGB, convert the image explicitly before inspection.
- NumPy is now a direct dependency.

### Fixed

- Grayscale previews use a consistent brightness scale across panels.
- Working copies and display snapshots isolate in-place edits from the original image, earlier panels, and subsequent random samples.
- Grid spacing adapts when the figure is resized to reduce clipped and overlapping titles.

## 0.1.0

Initial release of `torch-transform-inspect`.

- `inspect_transforms()` displayed the original image and each step of a torchvision v1 pipeline.
- `inspect_random()` displayed the final outputs of repeated pipeline runs.
- Both functions accepted image paths and PIL images and displayed a Matplotlib grid with configurable columns.
