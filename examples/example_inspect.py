import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms, tv_tensors
from torchvision.transforms import v2
from transform_inspector import inspect_transforms, inspect_random

image = r"path_to_image"

# Legacy torchvision v1
pipeline_v1 = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(p=1.0),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.ColorJitter(hue=0.35),
])

# Modern torchvision v2
pipeline_v2 = v2.Compose([
    v2.Resize(256),
    v2.RandomHorizontalFlip(),
    v2.RandomRotation(30),
    v2.CenterCrop(224),
])

# inspect_transforms(image, pipeline_v1, cols=3)
# inspect_transforms(image, pipeline_v2, cols=3)

# Nested Compose pipeline
pipeline = v2.Compose([
    v2.Resize(256),
    v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.RandomRotation(30),
    ]),
    v2.CenterCrop(224),
])

# inspect_transforms(image, pipeline, cols=3)


## 2. Visualizing different image formats
# Prepare different input formats
pil_image = Image.open(image)
numpy_image = np.array(pil_image)
tensor_image = transforms.ToTensor()(pil_image)
tv_image = tv_tensors.Image(tensor_image)
path_image = Path(image)

# Pipeline for tensor and TVTensor inputs
tensor_pipeline = v2.Compose([
    v2.Resize((256, 256), antialias=True),
    v2.RandomHorizontalFlip(p=1.0),
    v2.CenterCrop(224),
    v2.ColorJitter(brightness=0.3),
])

# Test 1: Pathlib
# print("Testing Pathlib input")
# inspect_transforms(path_image, pipeline_v2, cols=3)

# # Test 2: NumPy
# print("Testing NumPy input")
# inspect_transforms(numpy_image, pipeline_v2, cols=3)

# # Test 3: PyTorch Tensor
# print("Testing Tensor input")
# inspect_transforms(tensor_image, tensor_pipeline, cols=3)

# # Test 4: TVTensor
# print("Testing TVTensor input")
# inspect_transforms(tv_image, tensor_pipeline, cols=3)

# FiveCrop
pipeline_five = v2.Compose([
    v2.Resize(256),
    v2.FiveCrop(128),
])
# inspect_transforms(image, pipeline_five, cols=3)

# TenCrop
pipeline_ten = v2.Compose([
    v2.Resize(256),
    v2.TenCrop(128),
])
# inspect_transforms(image, pipeline_ten, cols=4)


inspect_transforms(
    image,
    pipeline_v2,
    figsize=(15, 10),
    dpi=150,
    save_path="transforms.png",
)

fig = inspect_transforms(image, pipeline_v2, show=False)
fig.savefig("experiment.pdf")