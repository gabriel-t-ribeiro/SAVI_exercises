#!/usr/bin/env python3

import os
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_ds,
        val_ds,
        out_dir: str = "runs/cnn",
        lr: float = 1e-3,
        batch_size: int = 32,
    ):
        self.model = model
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.best_file = os.path.join(out_dir, "best.pt")

        self.train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        self.val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        for x_batch, y_batch in tqdm(self.train_loader, desc="Train", leave=False):
            logits = self.model(x_batch)
            loss = self.criterion(logits, y_batch)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    def val_epoch(self) -> float:
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in self.val_loader:
                logits = self.model(x_batch)
                total_loss += self.criterion(logits, y_batch).item()
        return total_loss / len(self.val_loader)

    def train(self, epochs: int = 20):
        best_val_loss = float("inf")
        train_losses, val_losses = [], []

        for epoch in range(epochs):
            t_loss = self.train_epoch()
            v_loss = self.val_epoch()
            train_losses.append(t_loss)
            val_losses.append(v_loss)

            if v_loss < best_val_loss:
                best_val_loss = v_loss
                torch.save(
                    {"epoch_idx": epoch, "model_state_dict": self.model.state_dict()},
                    self.best_file,
                )

            print(f"Epoch {epoch + 1:2d}/{epochs} | train_loss: {t_loss:.4f} | val_loss: {v_loss:.4f}")

        plt.figure()
        plt.plot(train_losses, label="Train Loss")
        plt.plot(val_losses, label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-Entropy Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(self.out_dir, "loss_curves.png"))
        plt.show()

    def evaluate(self, test_ds, class_names: list[str]):
        ckpt = torch.load(self.best_file, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])

        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
        self.model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for x_batch, y_batch in test_loader:
                preds = self.model(x_batch).argmax(dim=1)
                y_true.extend(y_batch.tolist())
                y_pred.extend(preds.tolist())

        print(f"Test Accuracy: {accuracy_score(y_true, y_pred):.1%}")
        print(classification_report(y_true, y_pred, target_names=class_names))

        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, "confusion_matrix.png"))
        plt.show()
