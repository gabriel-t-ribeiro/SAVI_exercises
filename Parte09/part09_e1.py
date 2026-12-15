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
    def __init__(self, split: str, classes: list[str] = cls, transform=None):
        samples = []
        for label, c in enumerate(classes):
            for path in glob.glob(f"animals/{c}/*.jpg"):
                samples.append((path, label))

        samples.sort()
        random.Random(0).shuffle(samples)

        n = len(samples)
        train_end = int(0.7 * n)
        val_end = int(0.9 * n)

        if split == "train":
            self.samples = samples[:train_end]
        elif split == "val":
            self.samples = samples[train_end:val_end]
        elif split == "test":
            self.samples = samples[val_end:]
        else:
            raise ValueError(f"Unknown split '{split}'. Use 'train', 'val', or 'test'.")

        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


if __name__ == "__main__":
    train_ds = AnimalDataset(split="train", transform=tf)
    val_ds = AnimalDataset(split="val", transform=tf)
    test_ds = AnimalDataset(split="test", transform=tf)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    sample_tensor, sample_label = train_ds[0]
    print(f"Sample shape: {sample_tensor.shape}, label: {sample_label} ({cls[sample_label]})")

    plt.imshow(denormalize(sample_tensor))
    plt.title(cls[sample_label])
    plt.axis("off")
    plt.show()

