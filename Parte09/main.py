#!/usr/bin/env python3

import argparse
from dataset import AnimalDataset, CLASSES
from model import ModelConvNet, ModelFullyConnected
from trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate animal classifiers.")
    parser.add_argument("--model", choices=["mlp", "cnn"], default="cnn")
    parser.add_argument("--data-dir", default="animals")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_ds = AnimalDataset(args.data_dir, split="train")
    val_ds = AnimalDataset(args.data_dir, split="val")
    test_ds = AnimalDataset(args.data_dir, split="test")

    if args.model == "mlp":
        model = ModelFullyConnected(num_classes=len(CLASSES))
    else:
        model = ModelConvNet(num_classes=len(CLASSES))

    trainer = Trainer(model, train_ds, val_ds, out_dir=f"runs/{args.model}", lr=args.lr)
    trainer.train(epochs=args.epochs)
    trainer.evaluate(test_ds, CLASSES)


if __name__ == "__main__":
    main()
