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
    # TODO 6a: load "runs/cnn/best.pt" with torch.load(..., weights_only=True)
    # TODO 6b: call model.load_state_dict(ckpt["model_state_dict"])
    # TODO 6c: switch to inference mode with model.eval()

    # 2. Open the image and apply the EXACT same preprocessing as training
    img = Image.open(img_path).convert("RGB")
    # TODO 6d: crop the largest centered square using transforms.CenterCrop(min(img.size))(img)
    # TODO 6e: build transform = transforms.Compose([Resize((64, 64)), ToTensor(), Normalize([0.5]*3, [0.5]*3)])
    # TODO 6f: apply transform and add batch dimension with .unsqueeze(0) -> shape (1, 3, 64, 64)

    # 3. Run inference without tracking gradients and convert logits -> probabilities
    with torch.no_grad():
        # TODO 6g: logits = model(tensor)
        # TODO 6h: probs = F.softmax(logits, dim=1).squeeze(0)
        pass

    # 4. Print the winning class and all class probabilities
    # TODO 6i: pred_idx = torch.argmax(probs).item()
    # TODO 6j: print predicted animal and loop over zip(CLASSES, probs.tolist())


if __name__ == "__main__":
    main()
