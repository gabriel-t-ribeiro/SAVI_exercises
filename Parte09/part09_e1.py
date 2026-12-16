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

import math
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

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

    # plt.imshow(denormalize(sample_tensor))
    # plt.title(cls[sample_label])
    # plt.axis("off")
    # plt.show()

class ShapeMLP(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(3 * 64 * 64, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)     # (N, 3, 64, 64) -> (N, 12288)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)            # Raw logits (NO softmax here)

mlp_model = ShapeMLP(num_classes=(len(cls)))
print(f"ShapeMLP parameters: {sum(p.numel() for p in mlp_model.parameters()):,}")

# Pass a single image from train_ds (requires batch dim via unsqueeze(0))
img_tensor, true_label = train_ds[0]
logits = mlp_model(img_tensor.unsqueeze(0))         # Shape: (1, 3)
probs = F.softmax(logits, dim=1)                    # Sums to 1.0
pred_idx = torch.argmax(probs, dim=1).item()

print(f"True: {cls[true_label]} | Predicted (untrained): {cls[pred_idx]}")
print(f"Probs: {probs.detach().numpy().round(3)} (sum={probs.sum().item():.4f})")

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(mlp_model.parameters(), lr=1e-3)

if not os.path.exists("best_mlp.pt"):
    train_losses, val_losses = [], []
    best_val_loss = float("inf")

    for epoch in range(20):
        # --- Train Epoch ---
        mlp_model.train()
        running_train = 0.0
        for x_batch, y_batch in train_loader:
            logits = mlp_model(x_batch)
            loss = criterion(logits, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_train += loss.item()
        train_loss = running_train / len(train_loader)

        # --- Validation Epoch ---
        mlp_model.eval()
        running_val = 0.0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                running_val += criterion(mlp_model(x_batch), y_batch).item()
        val_loss = running_val / len(val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"epoch_idx": epoch, "model_state_dict": mlp_model.state_dict()}, "best_mlp.pt")

        print(f"Epoch {epoch:2d} | train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f}")

    print(f"(Expected random initial loss for {len(cls)} classes: ln({len(cls)}) = {math.log(len(cls)):.4f})")
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Cross-Entropy Loss"); plt.legend(); plt.grid(alpha=0.3)
    plt.show()
else:
    print("\n Found existing best_mlp.pt — skipping training.")


# Reload best checkpoint saved during Step 3
ckpt = torch.load("best_mlp.pt", weights_only=True)
mlp_model.load_state_dict(ckpt["model_state_dict"])
print(f"Loaded best_mlp.pt from epoch {ckpt['epoch_idx']}")

test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
mlp_model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for x_batch, y_batch in test_loader:
        preds = mlp_model(x_batch).argmax(dim=1)
        y_true.extend(y_batch.tolist())
        y_pred.extend(preds.tolist())

print(f"Test Accuracy: {accuracy_score(y_true, y_pred):.1%}")
print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))
print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=cls))

from torchinfo import summary

class ShapeConvNet(nn.Module):
    def __init__(self, num_classes: int = len(cls)):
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

cnn_model = ShapeConvNet()
summary(cnn_model, input_size=(1, 3, 64, 64))

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(cnn_model.parameters(), lr=1e-3)
for epoch in range(10):
    cnn_model.train()
    for x_batch, y_batch in train_loader:
        optimizer.zero_grad()
        loss = criterion(cnn_model(x_batch), y_batch)
        loss.backward()
        optimizer.step()

torch.save({"model_state_dict": cnn_model.state_dict()}, "best_cnn.pt")

cnn_model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for x_batch, y_batch in test_loader:
        y_true.extend(y_batch.tolist())
        y_pred.extend(cnn_model(x_batch).argmax(dim=1).tolist())
print(f"ShapeConvNet Test Accuracy: {accuracy_score(y_true, y_pred):.1%}")

