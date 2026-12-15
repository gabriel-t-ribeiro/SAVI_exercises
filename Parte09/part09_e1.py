#!/usr/bin/env python3

import os.path
import random
#from torch.utils.data import (Dataset)
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import glob
import matplotlib.pyplot as plt

# 1. Deterministic split pattern (always sort before shuffling!)
raw_paths = ["b.jpg", "a.jpg", "d.jpg", "c.jpg"]
raw_paths.sort()
random.Random(0).shuffle(raw_paths)

cls = ['butterfly', 'chicken', 'elephant', 'horse', 'spider']

# because cls is a list
train_path = []
for c in cls:
    train_path.extend(glob.glob(f"animals/{c}/*.jpg"))


# centering images
img = Image.open(train_path[0]).convert("RGB")


# 2. Image transform pipeline
tf = transform = transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),                          # PIL [0,255] HWC -> Tensor [0,1] CHW
    transforms.Normalize([0.5] * 3, [0.5] * 3),     # [0,1] -> [-1,1]
])

tensor = tf(img)  # shape: (3, 64, 64)



# 3. Inverse normalization for plotting
def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    # tensor shape: (3, H, W) in [-1, 1] -> (H, W, 3) in [0, 1]
    img = tensor * 0.5 + 0.5
    return img.clamp(0.0, 1.0).permute(1, 2, 0)

class AnimalDataset(torch.utils.data.Dataset):
    def __init__(self, split: str, transform=None):
        # 1. Collect (path, label_idx) pairs for your 5 classes
        # 2. Sort + shuffle with random.Random(0)
        # 3. Slice 70% (train), 20% (val), or 10% (test) into self.samples
        # 4. Store self.transform = transform
        pass

    def __len__(self) -> int:
        # Return total number of samples in this split
        return len(self.samples)

    def __getitem__(self, idx: int):
        # 1. Get (path, label) = self.samples[idx]
        # 2. Open image with Image.open(path).convert("RGB")
        # 3. Apply self.transform(img) if not None
        # 4. Return (tensor, label)
        pass

plt.imshow(denormalize(tensor))
plt.axis("off")
plt.show()
