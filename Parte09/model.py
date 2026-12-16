#!/usr/bin/env python3

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import CLASSES


class ModelFullyConnected(nn.Module):
    """MLP architecture matching the saved best_mlp.pt checkpoint."""

    def __init__(self, num_classes: int = len(CLASSES)):
        super().__init__()
        self.fc1 = nn.Linear(3 * 64 * 64, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)  # (N, 3, 64, 64) -> (N, 12288)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)         # Raw logits (NO softmax)


class ModelConvNet(nn.Module):
    """CNN architecture (16 -> 32 -> 64) matching the saved best_cnn.pt checkpoint."""

    def __init__(self, num_classes: int = len(CLASSES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # -> 16x32x32
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # -> 32x16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # -> 64x8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 64), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


if __name__ == "__main__":
    for cls_model in (ModelFullyConnected, ModelConvNet):
        m = cls_model()
        n_params = sum(p.numel() for p in m.parameters())
        out = m(torch.randn(1, 3, 64, 64))
        print(f"{cls_model.__name__:20s} | params: {n_params:,} | out shape: {tuple(out.shape)}")
