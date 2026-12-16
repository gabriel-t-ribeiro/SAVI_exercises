# SAVI - Part 9: Hands-On PyTorch & Clean Python Engineering Guide

- **Math & Equations:** All formal derivations, parameter counts, and formulas live in [part09_math.md](part09_math.md).
- **Official Docs:** [PyTorch Tutorials](https://pytorch.org/tutorials/beginner/basics/intro.html) · [PyTorch Local Install](https://pytorch.org/get-started/locally/)

---

## 0. Why We Organize the Code This Way (Software Architecture & Python Standards)

In a quick prototype (`part09_e1.py`), everything sits in one 230-line script. That works once, but in **Part 10** and **Assignment 2** you will swap datasets, compare 5+ architectures, and tune hyperparameters. Keeping everything in one file becomes unmaintainable.

Instead, we split the program into **5 single-responsibility modules**:

```text
Parte09/
├── dataset.py          # 1. Data I/O: reads disk, crops, normalizes, splits 70/20/10
├── model.py            # 2. Architectures: ModelFullyConnected & ModelConvNet
├── trainer.py          # 3. Engine: DataLoader, training loop, validation, best.pt, metrics
├── main.py             # 4. Entry Point: CLI flags (--model mlp|cnn) wiring 1+2+3 together
├── predict.py          # 5. Inference: loads best.pt to classify a single photo
└── runs/               # Output artifacts (checkpoints & plots, separated by experiment)
    ├── mlp/best.pt
    └── cnn/best.pt
```

### Python Standards Used Throughout This Repo
1. **`if __name__ == "__main__":` guard:** Every module (`dataset.py`, `model.py`, `main.py`, `predict.py`) puts its test/run code inside this block. That way `from model import ModelConvNet` imports the class *without* accidentally executing training or test code.
2. **Type hints (`split: str`, `-> torch.Tensor`):** Documents expected inputs/outputs right in the signature and enables IDE autocomplete.
3. **Single Source of Truth (`CLASSES`):** Defined once in `dataset.py` and imported everywhere else (`model.py`, `main.py`, `predict.py`). Switching from 5 animals to 10 animals is a 1-line edit.
4. **No hardcoded `~` paths:** `os.path.expanduser("~/datasets/animals")` expands `~` safely on macOS/Linux/Windows.

---

## Step 1: `dataset.py` — How PyTorch Loads & Transforms Images

### Dataset Folder Layout
```text
animals/
├── butterfly/ (000.jpg, 001.jpg, ...)
├── chicken/
├── elephant/
├── horse/
└── spider/
```

### How `Dataset` Works Under the Hood
PyTorch's `torch.utils.data.Dataset` is an **abstract interface** requiring three dunder ("double-underscore") methods:
- `__init__`: runs **once** at startup. **Never** load all images into RAM here—only store lightweight `(file_path, integer_label)` pairs!
- `__len__`: returns `len(self.samples)` so `DataLoader` knows how many batches exist.
- `__getitem__(idx)`: called **on-the-fly** for each index `idx`. Opens one image from disk, crops/resizes/normalizes it, and returns `(tensor, label)`.

### Lesson 1.1: Collect & Deterministically Split `(path, label)` Pairs
- **Why & What:** `glob.glob` returns filenames in arbitrary filesystem order (which differs between macOS and Linux). Even with a fixed random seed, shuffling two differently ordered lists produces **different splits** (data leakage!). Always `.sort()` first, then shuffle with `random.Random(0)`.
- **Your Task:** Inside `AnimalDataset.__init__`, collect `(path, label)` pairs, sort, shuffle, and slice `70% / 20% / 10%`.
- **Hint:** `os.path.join(root_dir, c, "*.jpg")` inside `glob.glob(...)`, then `samples.sort()` → `random.Random(0).shuffle(samples)`.

<details>
<summary>Check Code & Run Output</summary>

```python
samples = []
for label, c in enumerate(classes):
    for path in glob.glob(os.path.join(root_dir, c, "*.jpg")):
        samples.append((path, label))

samples.sort()
random.Random(0).shuffle(samples)

n = len(samples)
train_end, val_end = int(0.7 * n), int(0.9 * n)
```
Run `python dataset.py` → Expected:
`Train: 1400 | Val: 400 | Test: 200`
</details>

### Lesson 1.2: PIL vs. OpenCV & Tensor Shapes (`CHW` vs `HWC`)
- **Why & What:**
  - **OpenCV** loads images as NumPy arrays in **`(H, W, C)`** shape and **BGR** color order (`uint8` `0..255`).
  - **PyTorch** expects **`(C, H, W)`** shape and **RGB** order (`float32` `[-1, 1]`).
  - `Image.open(path).convert("RGB")` guarantees 3 channels (even if an image is grayscale or RGBA with an alpha channel).
  - `transforms.CenterCrop(min(img.size))(img)` cuts out the largest centered square *before* `Resize((64, 64))` so wide/tall photos don't get squashed.
- **Your Task:** In `__getitem__`, open as `"RGB"`, center-crop, apply `self.transform`, and write `denormalize(tensor)` to convert `(3, H, W)` in `[-1, 1]` back to `(H, W, 3)` in `[0, 1]` for `matplotlib`.
- **Hint:** `(tensor * 0.5 + 0.5).clamp(0.0, 1.0).permute(1, 2, 0)`.

<details>
<summary>Check Code & Run Output</summary>

```python
def __getitem__(self, idx: int):
    path, label = self.samples[idx]
    img = Image.open(path).convert("RGB")
    img = transforms.CenterCrop(min(img.size))(img)
    return self.transform(img), label
```
Run `python dataset.py` → Expected:
`Sample shape: (3, 64, 64) | label: ...`
</details>

---

## Step 2: `model.py` — How `nn.Module` Works

### How `nn.Module` Works Under the Hood
When you subclass `nn.Module` and assign `self.fc1 = nn.Linear(...)` inside `__init__`, PyTorch's `__setattr__` automatically registers all weights and biases into `model.parameters()`. That's how `optimizer = Adam(model.parameters())` and `model.state_dict()` know every parameter in your network!
- **Never** call `model.forward(x)` directly—always call `model(x)` (`__call__` runs PyTorch hooks and `train`/`eval` mode machinery before calling `forward`).
- **Never** put `Softmax` at the end of `forward()`—`nn.CrossEntropyLoss` expects **raw logits** and applies `LogSoftmax` internally for numerical stability.

### Lesson 2.1: Flatten & `unsqueeze(0)` for Single Images
- **Why & What:** PyTorch layers always expect a **batch dimension** `N` first: `(N, C, H, W)`. For a single `(3, 64, 64)` image, `img.unsqueeze(0)` inserts a size-1 dimension at axis `0` → `(1, 3, 64, 64)`. Inside `ModelFullyConnected.forward`, `x.view(x.size(0), -1)` flattens `(N, 3, 64, 64)` → `(N, 12288)` while keeping `N` untouched.
- **Your Task:** Implement `ModelFullyConnected.forward(self, x)` and test it with `fake_img.unsqueeze(0)`.
- **Hint:** `x = x.view(x.size(0), -1)`.

<details>
<summary>Check Code & Run Output</summary>

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = x.view(x.size(0), -1)
    x = F.relu(self.fc1(x))
    x = F.relu(self.fc2(x))
    return self.fc3(x)
```
Run `python model.py` → Expected:
`ModelFullyConnected  | params: 1,582,277 | out shape: (1, 5)`
</details>

---

## Step 3: `trainer.py` — DataLoader, The 5-Line Loop & Evaluation

### How `DataLoader` & Autograd Work Under the Hood
- `DataLoader(train_ds, batch_size=32, shuffle=True)` calls `__getitem__` 32 times, stacks `(3, 64, 64)` tensors into `(32, 3, 64, 64)`, and reshuffles every epoch (only for training—never shuffle validation/test!).
- During `loss = criterion(logits, y_batch)`, PyTorch builds a dynamic computation graph. `loss.backward()` walks that graph backwards and **adds** (`+=`) gradients into `param.grad`. That's why `optimizer.zero_grad()` is mandatory on every batch!

### Lesson 3.1: The 5-Line Training Step vs. `val_epoch`
- **Why & What:**
  - `model.train()` activates `Dropout` (randomly zeroes 50% of neurons).
  - `model.eval()` + `with torch.no_grad():` disables `Dropout` and stops building the autograd graph (saving RAM and CPU time).
- **Your Task:** Fill in `train_epoch()` and `val_epoch()` in `trainer.py`.
- **Hint:** `logits = self.model(x_batch)` → `loss = self.criterion(logits, y_batch)` → `self.optimizer.zero_grad()` → `loss.backward()` → `self.optimizer.step()`.

<details>
<summary>Check Code</summary>

```python
# Inside train_epoch():
logits = self.model(x_batch)
loss = self.criterion(logits, y_batch)
self.optimizer.zero_grad()
loss.backward()
self.optimizer.step()
total_loss += loss.item()
```
</details>

### Lesson 3.2: Checkpointing (`best.pt`) & Test Metrics
- **Why & What:** Overfitting means `train_loss` keeps dropping while `val_loss` starts climbing (dashed line below). Saving `model.state_dict()` whenever `val_loss` hits a new minimum lets `evaluate()` reload the best weights before running once on `test_ds`.

  ![Training curves for ModelFullyConnected](docs/training_fully_connected.png)
  ![Confusion Matrix for ModelFullyConnected](docs/confusion_matrix_fully_connected.png)

- **Your Task:** Save `{"epoch_idx": epoch, "model_state_dict": self.model.state_dict()}` with `torch.save`, reload with `torch.load(..., weights_only=True)`, and compute `accuracy_score`, `confusion_matrix`, and `classification_report`.
- **Hint:** `preds = self.model(x_batch).argmax(dim=1)`.

---

## Step 4 & 5: `ModelConvNet` & `main.py` — CNNs + CLI Experiments

### Why CNNs Beat MLPs on Images
`ModelFullyConnected` destroys 2D pixel neighborhoods by flattening immediately. `ModelConvNet` uses `nn.Conv2d(..., kernel_size=3, padding=1)` + `nn.MaxPool2d(2)` to slide small shared filters across the image—learning edges, then textures, then object parts with **5× fewer parameters** (though more FLOPs; see [part09_math.md](part09_math.md#6-convolutional-neural-networks--dropout-exercise-5)).

![Typical CNN Architecture](docs/typical_cnn.png)
![ModelConvNet Diagram](docs/model_conv_net.png)

### Lesson 5.1: Wire Everything with `argparse` in `main.py`
- **Why & What:** Using `argparse` lets you run experiments from the terminal without editing code, saving each run's `best.pt` and plots into its own `runs/<model>/` folder.
- **Your Task:** Run both models and compare their test accuracy, loss curves, and confusion matrices:

  ![Training curves for ModelConvNet](docs/training_conv_net.png)
  ![Confusion Matrix for ModelConvNet](docs/confusion_matrix_conv_net.png)

- **Hint:**
  ```bash
  python main.py --model mlp --epochs 20
  python main.py --model cnn --epochs 20
  ```

---

## Step 6: `predict.py` — YOUR TURN! Single-Image Inference & OOD Test

Open [predict.py](predict.py). Everything is wired up—fill in `TODO 6a–6j` below!

### Lesson 6.1: Load `runs/cnn/best.pt` (`TODO 6a–6c`)
- **Why & What:** `ModelConvNet()` starts with random weights. You must load your saved `state_dict` from `runs/cnn/best.pt` and call `model.eval()` so `Dropout(0.5)` is turned off.
- **Your Task:** Fill in `TODO 6a–6c` in `predict.py`.
- **Hint:** `ckpt = torch.load("runs/cnn/best.pt", weights_only=True)` → `model.load_state_dict(ckpt["model_state_dict"])` → `model.eval()`.
<details>
<summary>Check Solution (6a–6c)</summary>

```python
ckpt = torch.load("runs/cnn/best.pt", weights_only=True)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```
</details>

### Lesson 6.2: Match Training Preprocessing (`TODO 6d–6f`)
- **Why & What:** If you skip `CenterCrop` or `Normalize([0.5]*3, [0.5]*3)`, the input numbers are in the wrong scale/geometry and predictions will be garbage. `.unsqueeze(0)` adds the batch dimension `(3, 64, 64) → (1, 3, 64, 64)`.
- **Your Task:** Fill in `TODO 6d–6f` in `predict.py`.
- **Hint:** `img = transforms.CenterCrop(min(img.size))(img)` then `tensor = transform(img).unsqueeze(0)`.
<details>
<summary>Check Solution (6d–6f)</summary>

```python
img = transforms.CenterCrop(min(img.size))(img)
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])
tensor = transform(img).unsqueeze(0)
```
</details>

### Lesson 6.3: Forward Pass, `softmax`, and `squeeze(0)` (`TODO 6g–6h`)
- **Why & What:** Because we added a batch dimension of `1` with `.unsqueeze(0)`, `model(tensor)` returns shape `(1, 5)`. Calling `.squeeze(0)` removes that size-1 batch dimension so `probs` becomes a clean 1D vector of shape `(5,)`—making `probs[pred_idx]` and `probs.tolist()` work directly.
- **Your Task:** Fill in `TODO 6g–6h` inside `with torch.no_grad():`.
- **Hint:** `logits = model(tensor)` → `probs = F.softmax(logits, dim=1).squeeze(0)`.
<details>
<summary>Check Solution (6g–6h)</summary>

```python
with torch.no_grad():
    logits = model(tensor)
    probs = F.softmax(logits, dim=1).squeeze(0)
```
</details>

### Lesson 6.4: Print Probabilities & Test an Unseen Cat (`TODO 6i–6j`)
- **Why & What:** Softmax forces probabilities to sum to `100%` across the 5 known animals—it has **no "I don't know" class** (Closed-World Assumption).
- **Your Task:** Fill in `TODO 6i–6j` and run `predict.py` on a horse and an unseen cat.
- **Hint:** `pred_idx = torch.argmax(probs).item()`.
<details>
<summary>Check Solution & Run Commands</summary>

```python
pred_idx = torch.argmax(probs).item()
print(f"Predicted: {CLASSES[pred_idx]} ({probs[pred_idx]:.1%})")
for name, p in zip(CLASSES, probs.tolist()):
    print(f"  {name:10s}: {p:.1%}")
```
Run in terminal:
```bash
python predict.py animals/horse/000.jpg
python predict.py animals/cat/000.jpg
```
</details>

---

## Step 7: What Comes Next — Domain Shift (Assignment 2 Preview)

A `ModelConvNet` trained on clean product photos ([Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html)) hit **91%** on test photos, but dropped to **24%** on simulated box faces:

![Domain shift between clean product photos and simulated box faces](docs/boxes.png)

**For Part 10:** List every visual difference you see (lighting, perspective, blur, borders, occlusion) and think about how **data augmentation** (`transforms.RandomPerspective`, `ColorJitter`, etc.) can teach the network to handle them.

---

## Step 8: Bonus — Welch Labs–Style Visualizations

Inspired by Welch Labs' ResNet video (*["The most cited paper of the century is a brilliant hack"](https://youtu.be/QgH9sr7G13Q)*). Every snippet plugs into `dataset.py` + `model.py` + `runs/cnn/best.pt`.

| Visualization | Time | Best Run |
|---|---|---|
| **8.1** Learned `Conv1` Filters & Feature Maps | **Short** (< 1 s) | In class |
| **8.2** Saliency Map (Pixel Attribution) | **Short** (< 1 s) | In class |
| **8.3** Gradient Flow Across Layers | **Short** (< 1 s) | In class |
| **8.4** 2D PCA Embedding Space | **Short–Medium** (1–5 s) | In class |
| **8.5** 3D Loss Landscape Surface | **Long** (30 s – 2 min) | At home |

<details>
<summary>8.1–8.5 Runnable Visualization Snippets</summary>

### 8.1 Learned Filters & Feature Maps (Short)
```python
import torch, matplotlib.pyplot as plt
from dataset import AnimalDataset, CLASSES
from model import ModelConvNet

model = ModelConvNet()
model.load_state_dict(torch.load("runs/cnn/best.pt", weights_only=True)["model_state_dict"])
model.eval()

conv1 = model.features[0]
img_tensor, true_label = AnimalDataset(split="test")[0]
weights = conv1.weight.detach().clone()
weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-8)

with torch.no_grad():
    fmaps = torch.relu(conv1(img_tensor.unsqueeze(0))).squeeze(0)

fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
for i in range(8):
    axes[0, i].imshow(weights[i].permute(1, 2, 0).numpy()); axes[0, i].set_title(f"Filter {i}", fontsize=8); axes[0, i].axis("off")
    axes[1, i].imshow(fmaps[i].numpy(), cmap="viridis"); axes[1, i].set_title(f"Map {i}", fontsize=8); axes[1, i].axis("off")
fig.suptitle(f"Conv1 Filters & Feature Maps ({CLASSES[true_label]})")
plt.tight_layout(); plt.show()
```

### 8.2 Saliency Map (Short)
```python
import torch, matplotlib.pyplot as plt
from dataset import AnimalDataset, CLASSES, denormalize
from model import ModelConvNet

model = ModelConvNet()
model.load_state_dict(torch.load("runs/cnn/best.pt", weights_only=True)["model_state_dict"])
model.eval()

img_tensor, true_label = AnimalDataset(split="test")[0]
img = img_tensor.unsqueeze(0).clone().requires_grad_(True)
logits = model(img)
pred_class = logits.argmax(dim=1).item()
model.zero_grad(); logits[0, pred_class].backward()

saliency = img.grad.detach().abs().max(dim=1)[0].squeeze(0)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3.5))
ax1.imshow(denormalize(img_tensor).numpy()); ax1.set_title(f"True: {CLASSES[true_label]}"); ax1.axis("off")
ax2.imshow(saliency.numpy(), cmap="hot"); ax2.set_title(f"Saliency (Pred: {CLASSES[pred_class]})"); ax2.axis("off")
plt.tight_layout(); plt.show()
```

### 8.3 Gradient Flow Across Layers (Short)
```python
import torch, torch.nn as nn, matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dataset import AnimalDataset
from model import ModelConvNet

model = ModelConvNet()
x_batch, y_batch = next(iter(DataLoader(AnimalDataset(split="train"), batch_size=32, shuffle=True)))
loss = nn.CrossEntropyLoss()(model(x_batch), y_batch)
model.zero_grad(); loss.backward()

names, norms = [], []
for name, p in model.named_parameters():
    if "weight" in name and p.grad is not None:
        names.append(name.replace(".weight", "")); norms.append(p.grad.norm().item())

plt.figure(figsize=(8, 3.5)); plt.bar(names, norms, color="steelblue")
plt.xticks(rotation=25, ha="right"); plt.ylabel(r"$\|\nabla_W \mathcal{L}\|_2$"); plt.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.show()
```

### 8.4 2D PCA Embedding Space (Short–Medium)
```python
import torch, matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from dataset import AnimalDataset, CLASSES
from model import ModelConvNet

model = ModelConvNet()
model.load_state_dict(torch.load("runs/cnn/best.pt", weights_only=True)["model_state_dict"])
model.eval()

embeddings, labels = [], []
with torch.no_grad():
    for x_b, y_b in DataLoader(AnimalDataset(split="test"), batch_size=32):
        embeddings.append(model.classifier[:-1](model.features(x_b)))
        labels.extend(y_b.tolist())

X_2d = PCA(n_components=2).fit_transform(torch.cat(embeddings, dim=0).numpy())
plt.figure(figsize=(6, 5))
for c, name in enumerate(CLASSES):
    mask = [l == c for l in labels]
    plt.scatter(X_2d[mask, 0], X_2d[mask, 1], label=name, alpha=0.8, s=35)
plt.xlabel("PC 1"); plt.ylabel("PC 2"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()
```

### 8.5 3D Loss Landscape Surface (Long)
```python
import numpy as np, torch, torch.nn as nn, matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dataset import AnimalDataset
from model import ModelConvNet

model = ModelConvNet()
model.load_state_dict(torch.load("runs/cnn/best.pt", weights_only=True)["model_state_dict"])
model.eval()
X_eval, y_eval = next(iter(DataLoader(AnimalDataset(split="val"), batch_size=64)))
criterion = nn.CrossEntropyLoss()

base = [p.detach().clone() for p in model.parameters()]
d1, d2 = [torch.randn_like(p) for p in base], [torch.randn_like(p) for p in base]
for a, b, p in zip(d1, d2, base):
    pn = p.norm() + 1e-8
    a.mul_(pn / (a.norm() + 1e-8)); b.mul_(pn / (b.norm() + 1e-8))

grid_n = 15
alphas, betas = np.linspace(-1.0, 1.0, grid_n), np.linspace(-1.0, 1.0, grid_n)
Z = np.zeros((grid_n, grid_n))
with torch.no_grad():
    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            for p, p0, u, v in zip(model.parameters(), base, d1, d2):
                p.copy_(p0 + a * u + b * v)
            Z[i, j] = criterion(model(X_eval), y_eval).item()
    for p, p0 in zip(model.parameters(), base):
        p.copy_(p0)

A, B = np.meshgrid(alphas, betas, indexing="ij")
ax = plt.figure(figsize=(7, 5)).add_subplot(111, projection="3d")
ax.plot_surface(A, B, Z, cmap="viridis", edgecolor="none", alpha=0.9)
ax.set_xlabel(r"$\alpha$"); ax.set_ylabel(r"$\beta$"); ax.set_zlabel("Loss")
plt.tight_layout(); plt.show()
```
</details>
