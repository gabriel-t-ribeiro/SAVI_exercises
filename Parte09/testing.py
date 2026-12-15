#!/usr/bin/env python3

import torch
import torch.nn as nn
import torch.nn.functional as F

class TinyMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)     # Flatten (N, C, H, W) -> (N, C*H*W)
        x = F.relu(self.fc1(x))
        return self.fc2(x)            # Return raw logits (NO softmax here)

model = TinyMLP(in_features=3 * 64 * 64, num_classes=5)
num_params = sum(p.numel() for p in model.parameters())
print(f"TinyMLP parameters: {num_params:,}")

dummy_img = torch.randn(3, 64, 64)
logits = model(dummy_img.unsqueeze(0))          # Shape: (1, 5)
probs = F.softmax(logits, dim=1)                # Sums to 1.0 along class dim
pred_class = torch.argmax(probs, dim=1).item()  # Integer in {0..4}
print(f"Logits: {logits.detach().numpy().round(3)}")
print(f"Probs:  {probs.detach().numpy().round(3)} (sum={probs.sum().item():.4f})")
print(f"Predicted class: {pred_class}")