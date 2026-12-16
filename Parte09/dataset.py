#!/usr/bin/env python3

import glob
import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = ["butterfly", "chicken", "elephant", "horse", "spider"]


class AnimalDataset(Dataset):
    def __init__(
        self,
        root_dir: str = "animals",
        split: str = "train",
        classes: list[str] = CLASSES,
        transform=None,
    ):
        self.classes = classes
        root_dir = os.path.expanduser(root_dir)

        samples = []
        for label, c in enumerate(classes):
            pattern = os.path.join(root_dir, c, "*.jpg")
            for path in glob.glob(pattern):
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

        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((64, 64)),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ])
        else:
            self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = transforms.CenterCrop(min(img.size))(img)
        img = self.transform(img)
        return img, label


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Undo Normalize([0.5]*3, [0.5]*3) so matplotlib shows true colors."""
    img = tensor * 0.5 + 0.5
    return img.clamp(0.0, 1.0).permute(1, 2, 0)


if __name__ == "__main__":
    train_ds = AnimalDataset(split="train")
    val_ds = AnimalDataset(split="val")
    test_ds = AnimalDataset(split="test")
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    x, y = train_ds[0]
    print(f"Sample shape: {tuple(x.shape)} | label: {y} ({CLASSES[y]})")
