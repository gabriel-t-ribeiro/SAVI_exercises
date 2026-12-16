#!/usr/bin/env python3

import sys
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from dataset import CLASSES
from model import ModelConvNet


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image.jpg>")
        sys.exit(1)

    img_path = sys.argv[1]

    # 1. Create the model and load your trained weights from runs/cnn/best.pt
    model = ModelConvNet(num_classes=len(CLASSES))
    ckpt = torch.load("runs/cnn/best.pt", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 2. Open the image and apply the EXACT same preprocessing as training
    img = Image.open(img_path).convert("RGB")
    img = transforms.CenterCrop(min(img.size))(img)
    transform = transforms.Compose([transforms.Resize((64, 64)),
                                    transforms.ToTensor(),
                                    transforms.Normalize([0.5] * 3, [0.5] *3)])
    tensor = transform(img).unsqueeze(0)

    # 3. Run inference without tracking gradients and convert logits -> probabilities
    with torch.no_grad():
        # TODO 6g: logits = model(tensor)
        logits = model(tensor)
        # TODO 6h: probs = F.softmax(logits, dim=1).squeeze(0)
        probs = F.softmax(logits, dim=1).squeeze(0)

    # 4. Print the winning class and all class probabilities
    # TODO 6i: pred_idx = torch.argmax(probs).item()
    pred_idx = torch.argmax(probs).item()
    print(f"Predicted: {CLASSES[pred_idx]} ({probs[pred_idx]:.1%})")
    # TODO 6j: print predicted animal and loop over zip(CLASSES, probs.tolist())
    for name, p in zip(CLASSES, probs.tolist()):
        print(f"{name:10s}: {p:.1%}")


if __name__ == "__main__":
    main()
