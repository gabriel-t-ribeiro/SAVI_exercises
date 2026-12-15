# SAVI - Part 9: Introduction to PyTorch & Neural Networks for Image Classification

Official PyTorch Installation & Tutorials:
- [PyTorch Get Started Locally](https://pytorch.org/get-started/locally/)
- [PyTorch Official Basics Tutorial](https://pytorch.org/tutorials/beginner/basics/intro.html)

Welcome to Part 9! In Assignment 1 (*Trabalho 1*), your perception system learned to determine **where** each box is located in 3D space. In Assignment 2 (*Trabalho 2*), your system will determine **what** is inside each box by classifying the product photographs printed on its faces. To solve this, we need an **image classifier**.

In this lab, you will build a complete, modular deep learning pipeline in **PyTorch** using a different problem—recognizing **animals** in photographs—so you master every building block before adapting it to the box-face dataset in Part 10 and Assignment 2.

| Class | Focus |
|---|---|
| **Part 9 (This Lab)** | Load data (`Dataset`), define a network (`Model`), train it (`Trainer`), evaluate metrics, and upgrade to a CNN |
| **Part 10** | Improve generalization (data augmentation, regularization, transfer learning) and begin Assignment 2 |

> **Keep your code in a Git repository:** Part 10 builds directly on the modular codebase you write today.

---

## Preparation (Before Class)

1. **Install the required libraries** in your Python virtual environment:
   ```bash
   pip install torch torchvision torchinfo scikit-learn matplotlib seaborn tqdm colorama pillow
   ```
   A dedicated GPU is **not** required for this lab (each training run takes seconds to a few minutes on a laptop CPU). If you have an NVIDIA GPU (CUDA) or Apple Silicon (MPS), check [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) for the optimal installation command.

2. **Extract the dataset:** Unzip [animals.zip](animals.zip) (39 MB) into `~/datasets` so that `~/datasets/animals/horse` exists. These images are strictly for course use—do **not** commit them to Git or redistribute them.

3. **Verify your PyTorch installation:**
   ```python
   import torch
   print("PyTorch version:", torch.__version__)
   print("CUDA available:", torch.cuda.is_available())
   print("MPS available (Apple Silicon):", torch.backends.mps.is_available())
   ```

---

## 0. The Big Picture & Core Mathematical Foundations

### 0.1 Engineering Intuition: From Parametric Models to Deep Learning
In Part 5 (Optimization), we fit a mathematical model to data by minimizing a cost function over a small set of parameters—for example, a 2D line $y = mx + b$ has just $2$ parameters, each with a clear physical meaning (slope and intercept).

Why can't we write a hand-crafted equation like $y = mx + b$ to distinguish a *horse* from a *spider* in a $64 \times 64$ RGB photograph?
- An image lives in a $3 \times 64 \times 64 = 12{,}288$-dimensional pixel space.
- Variations in lighting, viewpoint, scale, background clutter, and pose make the boundary between animal classes wildly non-linear.

A **Neural Network** replaces the hand-crafted physical model with a **generic, high-capacity function approximator** $f(\mathbf{x}; \boldsymbol{\theta})$ parameterized by millions of learnable weights $\boldsymbol{\theta}$. Instead of encoding rules manually, we feed the network thousands of labeled examples and let gradient-based optimization sculpt $\boldsymbol{\theta}$ to minimize classification error.

### 0.2 The Modular PyTorch Pipeline
Every clean PyTorch project separates responsibilities into four core components:

```
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. DATA PIPELINE (Exercise 1)                                           │
│    Raw Images on Disk ──► Dataset (__getitem__) ──► DataLoader          │
│                           Crop, Resize, Normalize   Batches (N×C×H×W)   │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Mini-batch (X, y)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. FORWARD PASS (Exercises 2 & 5)                                       │
│    Model(X) ──► Raw Scores / Logits z ∈ ℝ^(N×K)                         │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Compare z against ground truth y
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. TRAINING LOOP / TRAINER (Exercise 3)                                 │
│    Loss L(z, y) ──► zero_grad() ──► L.backward() ──► optimizer.step()   │
│    (Cross-Entropy)   (Clear old)     (Backprop ∇L)    (Update θ)        │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Monitor Validation Loss → Save best.pt
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4. EVALUATION & INFERENCE (Exercises 4 & 6)                             │
│    Load best.pt ──► model.eval() + torch.no_grad() ──► Test Set Metrics │
│                     (Accuracy, Confusion Matrix, Precision, Recall, F1) │
└─────────────────────────────────────────────────────────────────────────┘
```

### 0.3 Foundational Math: Empirical Risk Minimization & Gradient Descent
Given a training dataset $\mathcal{D}_{\text{train}} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^{M}$ where $\mathbf{x}^{(i)} \in \mathbb{R}^{C \times H \times W}$ is an input image tensor and $y^{(i)} \in \{0, 1, \dots, K-1\}$ is its ground-truth class index:

1. **Forward Model:** The network maps an input image to a vector of $K$ unnormalized scores (**logits**):
   $$\mathbf{z} = f(\mathbf{x}; \boldsymbol{\theta}) \in \mathbb{R}^K$$

2. **Empirical Risk (Objective Function):** We measure how wrong the network is over a mini-batch $\mathcal{B}$ of $N$ images using the average loss:
   $$\mathcal{L}_{\mathcal{B}}(\boldsymbol{\theta}) = \frac{1}{N} \sum_{i \in \mathcal{B}} \ell\big(f(\mathbf{x}^{(i)}; \boldsymbol{\theta}),\; y^{(i)}\big)$$

3. **Gradient-Based Optimization:** Because $\mathcal{L}_{\mathcal{B}}$ is differentiable with respect to every weight in $\boldsymbol{\theta}$, we compute the gradient $\nabla_{\boldsymbol{\theta}} \mathcal{L}_{\mathcal{B}}$ via the chain rule (**backpropagation**) and step in the direction that decreases the loss:
   $$\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} - \eta \, \nabla_{\boldsymbol{\theta}} \mathcal{L}_{\mathcal{B}}(\boldsymbol{\theta}^{(t)})$$
   where $\eta > 0$ is the **learning rate**. In practice, we use **Adam**, an adaptive optimizer that maintains per-parameter moving averages of the first moment (mean) and second moment (uncentered variance) of the gradients for faster, more stable convergence.

---

## 1. Exercise 1: Loading & Preprocessing Data with `Dataset`

Reference: [PyTorch Datasets & DataLoaders Tutorial](https://pytorch.org/tutorials/beginner/basics/data_tutorial.html)

The dataset contains 400 photographs for each of 10 animal classes (from [Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10)), organized by folder name:
```text
animals/
├── butterfly/ (000.jpg, 001.jpg, ...)
├── cat/
├── chicken/
├── cow/
├── dog/
├── elephant/
├── horse/
├── sheep/
├── spider/
└── squirrel/
```
For fast iteration in this lab, we start with **5 classes**: `['butterfly', 'chicken', 'elephant', 'horse', 'spider']`, mapped to integer labels $0, 1, 2, 3, 4$. Define this list in **one single place** so switching to all 10 classes later requires editing only one line.

### 1.1 Physical & Engineering Intuition
Neural networks operate on fixed-size, floating-point tensors stacked into batches. Raw photographs from the wild violate every assumption a network expects:
- They have arbitrary resolutions and aspect ratios (portrait, landscape, panorama).
- Pixel intensities are unsigned 8-bit integers in $[0, 255]$, which causes large initial activations and unstable gradients.
- Reading files sequentially from disk in folder order would group all butterflies together, then all chickens, etc.—causing catastrophic oscillation during mini-batch training and invalid train/val/test splits.

### 1.2 Rigorous Mathematical Formulation

1. **Aspect-Ratio-Preserving Center Crop:**
   Given an image of width $W$ and height $H$, let $S = \min(W, H)$. The centered square crop extracts the region:
   $$x \in \left[\frac{W - S}{2},\; \frac{W + S}{2}\right], \qquad y \in \left[\frac{H - S}{2},\; \frac{H + S}{2}\right]$$
   which is then resampled to $64 \times 64$ pixels.

2. **Channel-Wise Standardization (`Normalize`):**
   `transforms.ToTensor()` first scales pixel intensities from $\{0, \dots, 255\}$ to $x_c \in [0, 1]$. Then `transforms.Normalize(mean, std)` applies an affine transformation to each channel $c \in \{R, G, B\}$:
   $$y_c = \frac{x_c - \mu_c}{\sigma_c}$$
   With $\mu_c = 0.5$ and $\sigma_c = 0.5$:
   $$y_c = \frac{x_c - 0.5}{0.5} = 2 x_c - 1 \in [-1, 1]$$
   Centering inputs around $0$ ensures gradients have balanced signs and prevents zig-zagging during optimization.

3. **Inverse Normalization (for Visualization):**
   To display a normalized tensor back as an RGB image in $[0, 1]$, solve $y_c = (x_c - \mu_c) / \sigma_c$ for $x_c$:
   $$x_c = y_c \cdot \sigma_c + \mu_c$$
   For $\mu_c = \sigma_c = 0.5$, this simplifies to $x_c = 0.5\, y_c + 0.5$.

4. **Disjoint Dataset Partitioning:**
   We partition the full dataset $\mathcal{D}$ into three strictly disjoint subsets ($\mathcal{D}_{\text{train}} \cap \mathcal{D}_{\text{val}} = \emptyset$, etc.):

   | Split | Fraction | Purpose |
   |---|---|---|
   | **Train** | 70% | Compute gradients and update network weights $\boldsymbol{\theta}$ |
   | **Validation** | 20% | Monitor generalization, tune hyperparameters, and select the best checkpoint |
   | **Test** | 10% | Measure final unbiased performance **once**, after all design decisions are frozen |

### 1.3 Answers to the Professor's Conceptual Questions
- **(1b) Why not resize directly to $64 \times 64$ without center-cropping first?**
  Directly resizing a non-square image (e.g., $600 \times 300$) to $64 \times 64$ applies different horizontal and vertical scale factors, **distorting the aspect ratio**. A horse becomes squashed or stretched, destroying the geometric proportions (limb ratios, body shape) that the classifier relies on. Center-cropping to the largest square preserves natural geometry.
- **(1c) What do the three tensor dimensions mean, and how does this differ from OpenCV?**
  A PyTorch image tensor has shape **`(C, H, W)`** = `(3, 64, 64)` (Channels, Height, Width) in **RGB** order, with `float32` values in $[-1.0, 1.0]$ after normalization. In contrast, OpenCV uses **`(H, W, C)`** in **BGR** order with `uint8` values in $[0, 255]$. (When displaying a PyTorch tensor with `matplotlib`, you must permute `(C, H, W) -> (H, W, C)` via `tensor.permute(1, 2, 0)`.)
- **(1d) Why use a fixed random seed, why shuffle, and why sort `glob.glob` before shuffling?**
  - *Why shuffle?* Without shuffling, the first 70% of examples would only contain the first 3–4 animal classes, and the test set (last 10%) would only contain `spider`!
  - *Why a fixed seed (`random.Random(0).shuffle(...)`)?* If the split changed on every run, you could never fairly compare two models (differences might just be an easier/harder test split), and worse, a checkpoint trained on Run 1's training set would leak into Run 2's validation/test set (**data leakage**).
  - *Why sort `glob.glob` before shuffling?* `glob.glob` returns filenames in arbitrary filesystem/OS order (which varies across macOS, Linux, and Windows). Even with a fixed seed, shuffling two differently ordered input lists produces **different** splits. Sorting first guarantees 100% deterministic, cross-platform reproducibility.
- **(1e) Inverse normalization & visually confusable animals:**
  Applying $x = y \cdot \sigma + \mu$ restores true colors. Looking at the $5 \times 5$ mosaic, classes with similar backgrounds or silhouettes at $64 \times 64$ resolution (e.g., `elephant` vs `horse` on grass/dirt, or `butterfly` vs `spider` on foliage/branches) are naturally the easiest to confuse.

### 1.4 API Mechanics & Progressive Tutorial Step 1: `ShapeDataset`
Just like Open3D's ICP tutorial uses a shared point cloud demo across all steps, **every code block in Exercises 1–6 builds on a single self-contained synthetic dataset** (`ShapeDataset`: 3 classes — `circle`, `square`, `triangle` drawn in memory with PIL). You can copy-paste these blocks sequentially into one file (or run each step with the previous definitions) and later swap `ShapeDataset` for your `animals` folder loader in class.

```python
import random
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageDraw
from torchvision import transforms
import matplotlib.pyplot as plt

CLASSES = ["circle", "square", "triangle"]

class ShapeDataset(Dataset):
    def __init__(self, split: str = "train", num_per_class: int = 80):
        # 1. Build deterministic list of (class_idx, seed) items, sort, then shuffle
        items = [(c, c * 1000 + i) for c in range(len(CLASSES)) for i in range(num_per_class)]
        items.sort()
        random.Random(0).shuffle(items)

        n_train = int(0.7 * len(items))
        n_val = int(0.2 * len(items))
        if split == "train":
            self.items = items[:n_train]
        elif split == "val":
            self.items = items[n_train : n_train + n_val]
        else:
            self.items = items[n_train + n_val :]

        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),                      # [0,255] HWC -> [0,1] CHW
            transforms.Normalize([0.5] * 3, [0.5] * 3), # [0,1] -> [-1,1]
        ])

    def __len__(self) -> int:
        return len(self.items)

    def _make_synthetic_pil(self, class_idx: int, seed: int) -> Image.Image:
        rng = random.Random(seed)
        bg = (rng.randint(20, 60), rng.randint(20, 60), rng.randint(20, 60))
        fg = (rng.randint(150, 255), rng.randint(150, 255), rng.randint(150, 255))
        img = Image.new("RGB", (120, 80), color=bg)  # Non-square to test center-crop!
        draw = ImageDraw.Draw(img)
        cx, cy, r = rng.randint(45, 75), rng.randint(30, 50), rng.randint(14, 24)
        if class_idx == 0:
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fg)
        elif class_idx == 1:
            draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fg)
        else:
            draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=fg)
        return img

    def __getitem__(self, idx: int):
        class_idx, seed = self.items[idx]
        img = self._make_synthetic_pil(class_idx, seed)
        # Aspect-ratio-preserving center crop to largest square (80x80)
        img = transforms.CenterCrop(min(img.size))(img)
        return self.transform(img), class_idx

train_ds = ShapeDataset("train")
val_ds   = ShapeDataset("val")
test_ds  = ShapeDataset("test")
print(f"Splits -> train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

img_tensor, label = train_ds[0]
print(f"Sample shape: {tuple(img_tensor.shape)}, min: {img_tensor.min():.2f}, max: {img_tensor.max():.2f}, label: {CLASSES[label]}")

# Inverse normalization for 3x3 mosaic preview
fig, axes = plt.subplots(3, 3, figsize=(5, 5))
for ax, i in zip(axes.flat, range(9)):
    x, y = train_ds[i]
    img_rgb = (x * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy()
    ax.imshow(img_rgb)
    ax.set_title(CLASSES[y], fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

---

## 2. Exercise 2: Defining a Neural Network with `Model`

Reference: [PyTorch Build the Neural Network Tutorial](https://pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)

### 2.1 Physical & Engineering Intuition
We start with the simplest neural architecture: a **Multi-Layer Perceptron (MLP)** or **Fully Connected Network (`ModelFullyConnected`)**. Every pixel in the flattened $3 \times 64 \times 64 = 12{,}288$ vector connects to every neuron in the first hidden layer.

Why do we insert `nn.ReLU()` between consecutive `nn.Linear` layers?
- A composition of linear transformations is still just a single linear transformation: $\mathbf{W}_2(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = \mathbf{W}_{\text{eq}}\mathbf{x} + \mathbf{b}_{\text{eq}}$.
- Without a non-linear activation function, a 100-layer network has the exact same expressive power as a 1-layer linear classifier. **ReLU** introduces piecewise-linear non-linearity, allowing the network to carve complex decision boundaries in high-dimensional space.

### 2.2 Rigorous Mathematical Formulation

1. **Architecture of `ModelFullyConnected`:**

   | Layer | Operation | Output Shape |
   |---|---|---|
   | Input | Batch of $N$ RGB images | $N \times 3 \times 64 \times 64$ |
   | Flatten | `x.view(x.size(0), -1)` | $N \times 12{,}288$ |
   | Hidden 1 | `nn.Linear(12288, 512)` + `nn.ReLU()` | $N \times 512$ |
   | Hidden 2 | `nn.Linear(512, 128)` + `nn.ReLU()` | $N \times 128$ |
   | Output | `nn.Linear(128, 5)` | $N \times 5$ (Logits $\mathbf{z}$) |

2. **Affine Transformation & ReLU:**
   Each `nn.Linear(d_in, d_out)` computes:
   $$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{b}, \qquad \mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}},\; \mathbf{b} \in \mathbb{R}^{d_{\text{out}}}$$
   followed by element-wise **Rectified Linear Unit (ReLU)**:
   $$\mathrm{ReLU}(h_i) = \max(0, h_i)$$

3. **Manual Parameter Count Calculation (Exercise 2b):**
   Each linear layer has $d_{\text{in}} \times d_{\text{out}}$ weights plus $d_{\text{out}}$ biases:
   - Layer 1: $12{,}288 \times 512 + 512 = 6{,}291{,}456 + 512 = 6{,}291{,}968$
   - Layer 2: $512 \times 128 + 128 = 65{,}536 + 128 = 65{,}664$
   - Layer 3: $128 \times 5 + 5 = 640 + 5 = 645$
   - **Total Parameters:** $6{,}291{,}968 + 65{,}664 + 645 = \mathbf{6{,}358{,}277}$ (~6.36 million parameters!).

4. **Logits to Probabilities (Softmax):**
   The final linear layer outputs unconstrained real numbers $\mathbf{z} = [z_1, \dots, z_K]^T \in \mathbb{R}^K$ (**logits**). To interpret them as a valid probability distribution ($\sum_i p_i = 1,\; p_i \in (0, 1)$), we apply the **Softmax** function:
   $$p_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$
   The predicted class is $\hat{y} = \arg\max_i p_i = \arg\max_i z_i$ (since $\exp$ is strictly monotonic).

### 2.3 Answers to the Professor's Conceptual Questions
- **(2c) Why use `image.unsqueeze(0)` for a single image?**
  PyTorch layers expect a leading **batch dimension** $N$. A single image has shape `(3, 64, 64)`; `unsqueeze(0)` inserts a dimension of size $1$ at axis $0$, turning it into `(1, 3, 64, 64)`.
- **(2e) Why does the predicted class change every time you run the script on the same image?**
  Because we have not trained the network yet! Every time you instantiate `ModelFullyConnected()`, PyTorch initializes the weights $\mathbf{W}$ and biases $\mathbf{b}$ with **random numbers** (e.g., Kaiming/He uniform initialization). Different random weights produce different random logits and therefore different `argmax` predictions.

### 2.4 API Mechanics & Progressive Tutorial Step 2: `ShapeMLP`
*(Continues directly from Step 1 using `train_ds` and `CLASSES`.)*

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ShapeMLP(nn.Module):
    def __init__(self, num_classes: int = len(CLASSES)):
        super().__init__()
        self.fc1 = nn.Linear(3 * 64 * 64, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)     # (N, 3, 64, 64) -> (N, 12288)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)            # Raw logits (NO softmax here)

mlp_model = ShapeMLP()
print(f"ShapeMLP parameters: {sum(p.numel() for p in mlp_model.parameters()):,}")

# Pass a single image from train_ds (requires batch dim via unsqueeze(0))
img_tensor, true_label = train_ds[0]
logits = mlp_model(img_tensor.unsqueeze(0))         # Shape: (1, 3)
probs = F.softmax(logits, dim=1)                    # Sums to 1.0
pred_idx = torch.argmax(probs, dim=1).item()

print(f"True: {CLASSES[true_label]} | Predicted (untrained): {CLASSES[pred_idx]}")
print(f"Probs: {probs.detach().numpy().round(3)} (sum={probs.sum().item():.4f})")
```

---

## 3. Exercise 3: Training with `Trainer`

Reference: [PyTorch Optimization Loop Tutorial](https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)

### 3.1 Physical & Engineering Intuition
Training is an iterative loop of four steps: **predict $\to$ measure error $\to$ compute gradients (backpropagation) $\to$ update weights**.

- **Epoch:** One complete pass through the entire training dataset.
- **Mini-batch:** A small subset of $N = 64$ images processed in parallel. Using mini-batches balances gradient estimation noise against GPU/CPU vectorization efficiency.
- **Overfitting:** With $6.36$ million parameters and only $\sim 1{,}400$ training images, `ModelFullyConnected` has enough capacity to **memorize** the exact pixels and background noise of the training photos rather than learning general animal features.

### 3.2 Rigorous Mathematical Formulation

1. **Cross-Entropy Loss (`nn.CrossEntropyLoss`):**
   For a single example with logits $\mathbf{z} \in \mathbb{R}^K$ and ground-truth class $y \in \{0, \dots, K-1\}$, the Cross-Entropy Loss is the negative log-likelihood of the true class:
   $$\mathcal{L}_{\text{CE}}(\mathbf{z}, y) = -\ln(p_y) = -\ln\left(\frac{e^{z_y}}{\sum_{j=1}^K e^{z_j}}\right) = -z_y + \ln\left(\sum_{j=1}^K e^{z_j}\right)$$
   > **Important API Rule:** `nn.CrossEntropyLoss` applies `LogSoftmax` internally using the numerically stable *Log-Sum-Exp* trick. **Never** apply `F.softmax` to your model's output before passing it to `nn.CrossEntropyLoss`—doing so applies Softmax twice and severely degrades gradients!

2. **Expected Initial Loss (Untrained Network):**
   Before training, random weights assign roughly uniform probability $p_y \approx \frac{1}{K}$ to every class. For $K = 5$ animals:
   $$\mathcal{L}_{\text{initial}} \approx -\ln\left(\frac{1}{5}\right) = \ln(5) \approx \mathbf{1.6094}$$
   Checking that your Epoch 0 loss starts near $\ln(K)$ is a classic deep learning sanity check.

### 3.3 Answers to the Professor's Conceptual Questions
- **(3b) What does each of the 5 core training lines do, and what happens without `zero_grad()`?**
  ```python
  predicted_logits = self.model(image_tensor)          # 1. Forward pass: compute logits z
  batch_loss = self.loss(predicted_logits, label_tensor) # 2. Compute scalar Cross-Entropy loss
  self.optimizer.zero_grad()                           # 3. Clear gradients from previous batch
  batch_loss.backward()                                # 4. Backprop: compute ∂L/∂θ for all weights
  self.optimizer.step()                                # 5. Update weights θ using Adam
  ```
  **Without `zero_grad()`:** PyTorch **accumulates** (adds) new gradients onto the existing `.grad` buffers by default (useful for multi-step gradient accumulation). If you forget `zero_grad()`, gradients from all previous batches pile up, causing the optimizer to take increasingly corrupted, unstable steps.
- **(3c) Why overfit 20 images for 50 epochs first?**
  A 6M-parameter network *must* be able to memorize 20 images and drive training loss near $0$. If it cannot, you immediately know there is a bug in your pipeline (e.g., wrong labels, detached graph, forgotten `optimizer.step()`, or double Softmax) without wasting minutes training on the full dataset.
- **(3d) Why `model.eval()` and `torch.no_grad()` during validation?**
  `model.eval()` switches layers like **Dropout** (disables random neuron dropping) and **BatchNorm** (uses running statistics instead of batch statistics) into deterministic inference mode. Wrapping the validation loop in `with torch.no_grad():` disables autograd graph construction, saving memory and speeding up evaluation. Always call `model.train()` again before the next training epoch.
- **(3e) Why does validation loss rise while training loss keeps falling?**
  ![Training curves for ModelFullyConnected](docs/training_fully_connected.png)
  This is **overfitting**: after a few epochs, the network stops learning generalizable visual patterns and starts memorizing training-set quirks (specific backgrounds, lighting, exact pixel positions). Training error approaches zero, while error on unseen validation images worsens.
- **(3f) What happens with learning rates $\eta = 0.1$ vs $\eta = 10^{-5}$?**
  - **Too high ($\eta = 0.1$):** The parameter updates overshoot the valleys of the loss landscape. The loss oscillates wildly, plateaus at a high value (near $\ln 5$), or diverges to `NaN`.
  - **Too low ($\eta = 10^{-5}$):** The steps are minuscule. The loss decreases extremely slowly and fails to reach a good minimum within 20 epochs (**underfitting**).

### 3.4 API Mechanics & Progressive Tutorial Step 3: `Trainer` Loop
*(Continues from Steps 1–2: trains `mlp_model` on `train_ds` / `val_ds` and plots loss curves.)*

```python
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(mlp_model.parameters(), lr=1e-3)

train_losses, val_losses = [], []
best_val_loss = float("inf")

for epoch in range(10):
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

print(f"(Expected random initial loss for {len(CLASSES)} classes: ln({len(CLASSES)}) = {math.log(len(CLASSES)):.4f})")
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Cross-Entropy Loss"); plt.legend(); plt.grid(alpha=0.3)
plt.show()
```

---

## 4. Exercise 4: Evaluating the Model

Reference: [scikit-learn Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)

### 4.1 Physical & Engineering Intuition
Because of overfitting, the weights at the **last epoch** are rarely the best ones. During training, we save a **checkpoint** (`best.pt`) every time validation loss hits a new minimum, and reload it before touching the **test set**.

While **Cross-Entropy Loss** is ideal for gradient optimization (smooth and differentiable), it is hard for humans to interpret. On the test set, we evaluate discrete classification metrics: **Accuracy**, **Confusion Matrix**, **Precision**, **Recall**, and **$F_1$-score**.

### 4.2 Rigorous Mathematical Formulation
From the $K \times K$ **Confusion Matrix** $\mathbf{C}$ (where row $i$ = true class, column $j$ = predicted class), for any class $c$:
- **True Positives ($TP_c$):** $C_{c,c}$ (diagonal entry — correctly classified as $c$).
- **False Positives ($FP_c$):** $\sum_{i \neq c} C_{i,c}$ (rest of column $c$ — other classes wrongly predicted as $c$).
- **False Negatives ($FN_c$):** $\sum_{j \neq c} C_{c,j}$ (rest of row $c$ — true $c$ examples missed and predicted as something else).

From these counts, we compute:
$$\text{Accuracy} = \frac{\sum_{c} TP_c}{\text{Total Samples}}$$
$$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}, \qquad \text{Recall}_c = \frac{TP_c}{TP_c + FN_c}, \qquad F_{1,c} = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

Note that $F_1$ is the **harmonic mean** of Precision and Recall: unlike an arithmetic average, it penalizes extreme imbalance (if either Precision or Recall is near $0$, $F_1$ is near $0$).

### 4.3 Answers to the Professor's Conceptual Questions
- **(4b) Random baseline vs `ModelFullyConnected`:**
  With $K = 5$ balanced classes, random guessing yields $\frac{1}{5} = \mathbf{20\%}$ accuracy. `ModelFullyConnected` achieves **$39\%\text{–}51\%$**—better than chance, proving it learned some color/global statistics, but far too weak for practical use.
- **(4c) Reading the Confusion Matrix:**
  ![Confusion Matrix for ModelFullyConnected](docs/confusion_matrix_fully_connected.png)
  Off-diagonal entries reveal systematic confusions (e.g., animals sharing similar color palettes or outdoor backgrounds).
- **(4d) What does high Precision + low Recall mean in plain words?**
  Suppose the `elephant` class has **90% Precision** and **25% Recall**:
  - *High Precision (90%):* Whenever the model *does* predict "elephant", it is almost always right (very few false alarms).
  - *Low Recall (25%):* It is overly conservative and **misses 75% of all actual elephants**, misclassifying them as horses or chickens.

### 4.4 API Mechanics & Progressive Tutorial Step 4: Test Evaluation
*(Continues from Step 3: reloads `best_mlp.pt` and evaluates on `test_ds`.)*

```python
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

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
print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=CLASSES))
```

---

## 5. Exercise 5: Improving the Network — Convolutional Neural Networks (CNNs)

Reference: [PyTorch `nn.Conv2d` Documentation](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)

### 5.1 Physical & Engineering Intuition
Why did `ModelFullyConnected` stall around $45\%$ accuracy?
1. **Destroyed Spatial Topology:** Flattening a $64 \times 64$ image into a 1D vector throws away 2D neighborhood relationships. Pixels that are vertically adjacent become separated by 64 indices.
2. **No Translation Equivariance:** If a horse shifts 5 pixels to the right, it activates completely different input weights—forcing the MLP to re-learn what a horse looks like at every single pixel coordinate!

A **Convolutional Neural Network (CNN)** solves both problems using two inductive biases:
- **Local Connectivity:** Small $3 \times 3$ filters look at local pixel neighborhoods (just like the Sobel/Gaussian kernels from Part 2, except the filter weights are **learned** via backpropagation).
- **Weight Sharing:** The exact same $3 \times 3$ filter slides across the entire image, so a feature detector (e.g., an edge, texture, or leg) works regardless of where the object appears.

![Typical CNN Architecture](docs/typical_cnn.png)
*Figure: [Aphex34](https://commons.wikimedia.org/wiki/File:Typical_cnn.png), CC BY-SA 4.0. Spatial resolution shrinks progressively via pooling while the number of channels (feature maps) grows.*

### 5.2 Rigorous Mathematical Formulation

1. **2D Convolution & Output Spatial Size:**
   For an input feature map of height $H_{\text{in}}$, kernel size $k$, padding $p$, and stride $s$:
   $$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1$$
   With $k = 3$, $p = 1$, $s = 1$, we get $H_{\text{out}} = H_{\text{in}}$ (spatial dimensions are preserved).
   Then `nn.MaxPool2d(kernel_size=2)` ($k=2, s=2, p=0$) halves both $H$ and $W$, providing local translation invariance and reducing computation.

2. **Architecture of `ModelConvNet`:**

   | Block / Layer | Output Shape | Learnable Parameters |
   |---|---|---|
   | Input | $N \times 3 \times 64 \times 64$ | — |
   | `Conv2d(3, 32, 3, padding=1)` + `ReLU` + `MaxPool2d(2)` | $N \times 32 \times 32 \times 32$ | $(3 \cdot 3 \cdot 3 + 1) \times 32 = 896$ |
   | `Conv2d(32, 64, 3, padding=1)` + `ReLU` + `MaxPool2d(2)` | $N \times 64 \times 16 \times 16$ | $(3 \cdot 3 \cdot 32 + 1) \times 64 = 18{,}496$ |
   | `Conv2d(64, 128, 3, padding=1)` + `ReLU` + `MaxPool2d(2)` | $N \times 128 \times 8 \times 8$ | $(3 \cdot 3 \cdot 64 + 1) \times 128 = 73{,}856$ |
   | Flatten | $N \times 8{,}192$ | $0$ |
   | `Linear(8192, 128)` + `ReLU` + `Dropout(0.5)` | $N \times 128$ | $(8{,}192 + 1) \times 128 = 1{,}048{,}704$ |
   | `Linear(128, 5)` | $N \times 5$ | $(128 + 1) \times 5 = 645$ |
   | **Total** | | **$\mathbf{1{,}142{,}597}$ (~1.14M)** |

   ![ModelConvNet Diagram](docs/model_conv_net.png)

3. **Inverted Dropout (`nn.Dropout(p=0.5)`):**
   During `model.train()`, each neuron output is independently zeroed with probability $p = 0.5$ and the remaining outputs are scaled by $\frac{1}{1-p} = 2$ so the expected activation magnitude stays unchanged. This prevents co-adaptation of neurons and acts as an ensemble regularizer. During `model.eval()`, Dropout becomes the identity function.

### 5.3 Answers to the Professor's Conceptual Questions
- **(5c & 5d) Comparing `ModelConvNet` vs `ModelFullyConnected`:**
  ![Training curves for ModelConvNet](docs/training_conv_net.png)
  ![Confusion Matrix for ModelConvNet](docs/confusion_matrix_conv_net.png)

  | Network | Test Accuracy (5 splits) |
  |---|---|
  | `ModelFullyConnected` | $39\% \text{ to } 51\%$ |
  | `ModelConvNet` | **$65\% \text{ to } 78\%$** |

  Because the CNN learns hierarchical spatial features (edges $\to$ textures/wings/legs $\to$ object parts), it dramatically reduces off-diagonal confusions and reaches a much lower validation loss before overfitting.
- **(5e) Which network has more parameters, which takes longer to train, and why are they NOT the same?**
  - **More parameters:** `ModelFullyConnected` ($\sim 6.36\text{M}$) has **5.5× more parameters** than `ModelConvNet` ($\sim 1.14\text{M}$).
  - **Slower to train:** `ModelConvNet` takes **longer per epoch**!
  - **Why?** Parameter count $\neq$ computational cost (**FLOPs**). In a fully connected layer, each weight is multiplied **once** per image. In a convolutional layer, a small $3 \times 3$ kernel is **reused** across every spatial location ($64 \times 64 = 4{,}096$ times in Conv1 alone!). Weight sharing makes CNNs parameter-efficient, but sliding filters across 2D feature maps requires far more multiply-accumulate operations.
- **(5f) Scaling from 5 animals to 10 animals:**
  With 10 classes, the random-guessing baseline drops from $\frac{1}{5} = \mathbf{20\%}$ to $\frac{1}{10} = \mathbf{10\%}$. Test accuracy typically **decreases** because the decision space is more crowded and visually similar quadrupeds (`cat`, `dog`, `cow`, `horse`, `sheep`) introduce harder fine-grained confusions.

### 5.4 API Mechanics & Progressive Tutorial Step 5: `ShapeConvNet`
*(Swaps `ShapeMLP` for `ShapeConvNet` on the exact same `train_loader` / `val_loader` / `test_loader` from Steps 1–4.)*

```python
import torch
import torch.nn as nn
from torchinfo import summary
from sklearn.metrics import accuracy_score

class ShapeConvNet(nn.Module):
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
```

---

## 6. Exercise 6: Inference on Your Own Photos & Out-of-Distribution (OOD) Failure

### 6.1 Physical & Engineering Intuition
Deploying a trained model on real-world photos exposes two critical engineering pitfalls:
1. **Preprocessing Skew:** If you forget the center-crop, resize, or `Normalize([0.5]*3, [0.5]*3)` at inference time, the input distribution shifts completely and the model's predictions become garbage.
2. **The Closed-World Assumption:** Softmax forces the network to distribute $100\%$ of its probability mass across the $K=5$ known classes. It has **no built-in concept of "unknown"**.

### 6.2 Answers to the Professor's Conceptual Questions
- **(6b) What happens when you feed a photo of a `cat` (unseen during training)?**
  The network will classify it as one of the 5 known animals (often `horse` or `chicken` due to fur/ear/pose similarities), frequently with **surprisingly high confidence** (e.g., $70\%\text{–}95\%$).
- **How could we enable the network to answer "I don't know"?**
  1. **Confidence / Entropy Thresholding:** Reject predictions where $\max_i p_i < \tau$ (e.g., $\tau = 0.8$) or where Softmax entropy $H(\mathbf{p}) = -\sum_i p_i \ln p_i$ is high.
  2. **Explicit "Unknown / Background" Class:** Add a $(K+1)$-th class trained on diverse negative/non-target images.
  3. **Out-of-Distribution (OOD) Detection:** Use temperature scaling, energy-based scores ($E(\mathbf{z}) = -\ln \sum_j e^{z_j}$), or distance in feature-embedding space (e.g., Mahalanobis distance) to flag inputs far from the training manifold.

### 6.3 API Mechanics & Progressive Tutorial Step 6: Inference on New & Unseen Images
*(Continues from Step 5: loads `best_cnn.pt` and tests both a known shape and an unseen `star` / cross shape.)*

```python
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import transforms

ckpt = torch.load("best_cnn.pt", weights_only=True)
cnn_model.load_state_dict(ckpt["model_state_dict"])
cnn_model.eval()

infer_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

def predict_pil(pil_img: Image.Image, label_note: str):
    cropped = transforms.CenterCrop(min(pil_img.size))(pil_img)
    tensor = infer_transform(cropped).unsqueeze(0)  # (1, 3, 64, 64)
    with torch.no_grad():
        probs = F.softmax(cnn_model(tensor), dim=1).squeeze(0)
    pred = torch.argmax(probs).item()
    print(f"[{label_note}] Predicted: {CLASSES[pred]} | probs = { {c: round(p, 3) for c, p in zip(CLASSES, probs.tolist())} }")

# 1. Known class (circle)
img_circle = Image.new("RGB", (100, 100), color=(35, 35, 35))
ImageDraw.Draw(img_circle).ellipse([30, 30, 70, 70], fill=(220, 200, 180))
predict_pil(img_circle, "Known: circle")

# 2. Unseen OOD shape (cross/plus — never seen in training!)
img_cross = Image.new("RGB", (100, 100), color=(35, 35, 35))
draw = ImageDraw.Draw(img_cross)
draw.rectangle([45, 20, 55, 80], fill=(220, 200, 180))
draw.rectangle([20, 45, 80, 55], fill=(220, 200, 180))
predict_pil(img_cross, "Unseen OOD: cross")
```

---

## 7. What Comes Next: Domain Shift & The Box Problem (Assignment 2 Preview)

A `ModelConvNet` identical to Exercise 5 was trained on clean product photographs ([Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), CC BY 4.0) and achieved **91% test accuracy**. When evaluated on the exact same product categories printed on the faces of boxes seen by the simulator camera, accuracy collapsed to **24%**:

![Domain shift between clean product photos and simulated box faces](docs/boxes.png)

*Above each image is the ground-truth label; below it is the network's prediction.*

### The Core Concept: Domain Shift
A high test-set accuracy only guarantees performance on data drawn from the **same distribution** as the test set. When deployment images differ visually from training images (**Domain Shift**), neural networks fail sharply.

**Preparation for Part 10 (Bring this list to the next class):**
Inspect the figure above carefully. List every visual difference between the clean studio product photos and the simulated box-face crops (e.g., *perspective/rotation, lighting/shadows, blur/low resolution, partial cropping/occlusion, color cast, background borders*), and for each one, think about how you can **augment the training images** so the network learns to be invariant to it.

---

## 8. Bonus: Welch Labs–Style Neural Network Visualizations

Inspired by Welch Labs' ResNet visualization video (*["The most cited paper of the century is a brilliant hack"](https://youtu.be/QgH9sr7G13Q)*), these five visualizations **build directly on `cnn_model`, `test_ds`, `test_loader`, and `CLASSES` from Steps 1–6** so you can inspect your trained CNN immediately.

| # | Visualization | Computational Time | Best Run |
|---|---|---|---|
| **8.1** | Learned Filters & Feature Maps | **Short** (< 1 s) | In class |
| **8.2** | Saliency Map (Pixel Attribution) | **Short** (< 1 s) | In class |
| **8.3** | Gradient Flow Across Layers | **Short** (< 1 s) | In class |
| **8.4** | 2D Embedding Space (PCA / t-SNE) | **Short–Medium** (1–5 s) | In class |
| **8.5** | 3D Loss Landscape Surface | **Long** (30 s – 2 min on CPU for a real dataset) | At home |

---

### 8.1 Learned Filters & Feature Maps
> **Computational time: Short (< 1 s — safe to run in class)**

Visualizes the $3 \times 3$ RGB filters of `Conv1` and the intermediate 2D activation maps produced when an image passes through a convolutional layer.

```python
import torch
import matplotlib.pyplot as plt

# Uses cnn_model and test_ds from Steps 1 & 5
conv1 = cnn_model.features[0]                    # First Conv2d(3, 16, 3, padding=1)
img_tensor, true_label = test_ds[0]

# 1. Extract learned 3x3 RGB filters: shape (16, 3, 3, 3)
weights = conv1.weight.detach().clone()
weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-8)

# 2. Forward pass through Conv1 + ReLU: shape (16, 64, 64)
with torch.no_grad():
    fmaps = torch.relu(conv1(img_tensor.unsqueeze(0))).squeeze(0)

fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
for i in range(8):
    axes[0, i].imshow(weights[i].permute(1, 2, 0).numpy())
    axes[0, i].set_title(f"Filter {i}", fontsize=8)
    axes[0, i].axis("off")

    axes[1, i].imshow(fmaps[i].numpy(), cmap="viridis")
    axes[1, i].set_title(f"Map {i}", fontsize=8)
    axes[1, i].axis("off")

fig.suptitle(f"Conv1 Filters & Feature Maps (Input: {CLASSES[true_label]})")
plt.tight_layout()
plt.show()
```

---

### 8.2 Saliency Map (Which Pixels Drove the Prediction?)
> **Computational time: Short (< 1 s — safe to run in class)**

Computes the gradient of the winning class logit with respect to the input pixels, $\left|\frac{\partial z_{\hat{y}}}{\partial \mathbf{x}}\right|$, revealing whether the network is looking at the animal or cheating by looking at the background.

```python
import torch
import matplotlib.pyplot as plt

# Uses cnn_model and test_ds from Steps 1 & 5
cnn_model.eval()
img_tensor, true_label = test_ds[0]
img = img_tensor.unsqueeze(0).clone().requires_grad_(True)

logits = cnn_model(img)
pred_class = logits.argmax(dim=1).item()

cnn_model.zero_grad()
logits[0, pred_class].backward()

# Collapse RGB gradients via max absolute value per pixel: shape (64, 64)
saliency = img.grad.detach().abs().max(dim=1)[0].squeeze(0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3.5))
ax1.imshow((img_tensor.permute(1, 2, 0) * 0.5 + 0.5).clamp(0, 1))
ax1.set_title(f"Input ({CLASSES[true_label]})")
ax1.axis("off")

ax2.imshow(saliency.numpy(), cmap="hot")
ax2.set_title(f"Saliency (Pred: {CLASSES[pred_class]})")
ax2.axis("off")

plt.tight_layout()
plt.show()
```

---

### 8.3 Gradient Flow Across Layers
> **Computational time: Short (< 1 s — safe to run in class)**

Measures the $L_2$ norm of the gradient $\|\nabla_{\mathbf{W}_l} \mathcal{L}\|_2$ in every layer after a single `backward()` call—the classic diagnostic for **vanishing** or **exploding** gradients.

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Uses cnn_model and train_loader from Steps 3 & 5
cnn_model.train()
criterion = nn.CrossEntropyLoss()
x_batch, y_batch = next(iter(train_loader))

loss = criterion(cnn_model(x_batch), y_batch)
cnn_model.zero_grad()
loss.backward()

layer_names, grad_norms = [], []
for name, param in cnn_model.named_parameters():
    if "weight" in name and param.grad is not None:
        layer_names.append(name.replace(".weight", ""))
        grad_norms.append(param.grad.norm().item())

plt.figure(figsize=(8, 3.5))
plt.bar(layer_names, grad_norms, color="steelblue")
plt.xticks(rotation=25, ha="right")
plt.ylabel(r"Gradient $L_2$ Norm $\|\nabla_W \mathcal{L}\|_2$")
plt.title("Gradient Flow Across ShapeConvNet Layers")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
```

---

### 8.4 2D Embedding Space (PCA / t-SNE)
> **Computational time: Short–Medium (1–5 s — safe to run in class)**

Projects high-dimensional penultimate-layer features (e.g., the 128-D vector before the final `nn.Linear(128, 5)`) into 2D to visualize class separation and see where unseen/OOD classes (like `cat`) land.

```python
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Uses cnn_model, test_loader, and CLASSES from Steps 4 & 5
# Extract 64-D penultimate features (everything before the final Linear layer)
cnn_model.eval()
embeddings, labels = [], []
with torch.no_grad():
    for x_batch, y_batch in test_loader:
        feat = cnn_model.features(x_batch)
        feat = cnn_model.classifier[:-1](feat)  # Flatten -> Linear -> ReLU -> Dropout(off)
        embeddings.append(feat)
        labels.extend(y_batch.tolist())

X_2d = PCA(n_components=2).fit_transform(torch.cat(embeddings, dim=0).numpy())

plt.figure(figsize=(6, 5))
for c, name in enumerate(CLASSES):
    mask = [l == c for l in labels]
    plt.scatter(X_2d[mask, 0], X_2d[mask, 1], label=name, alpha=0.8, s=35)

plt.xlabel("PC 1"); plt.ylabel("PC 2")
plt.title("2D PCA of ShapeConvNet Test-Set Embeddings")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.show()
```

---

### 8.5 3D Loss Landscape Surface (Filter-Normalized Slice)
> **Computational time: Long (~30 s – 2 min on CPU for a real dataset & 25×25 grid — best run at home; the tiny demo below runs in ~2 s)**

Evaluates the loss $\mathcal{L}(\boldsymbol{\theta}^* + \alpha \boldsymbol{\delta} + \beta \boldsymbol{\eta})$ on a 2D grid around your trained weights $\boldsymbol{\theta}^*$ along two random directions $(\boldsymbol{\delta}, \boldsymbol{\eta})$. Comparing this surface for `ModelFullyConnected` vs. `ModelConvNet` makes the geometry of optimization immediately visible.

```python
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Uses cnn_model and val_loader from Steps 3 & 5
criterion = nn.CrossEntropyLoss()
X_eval, y_eval = next(iter(val_loader))  # Single validation batch for fast demo

base_params = [p.detach().clone() for p in cnn_model.parameters()]
dir1 = [torch.randn_like(p) for p in base_params]
dir2 = [torch.randn_like(p) for p in base_params]
for d1, d2, p in zip(dir1, dir2, base_params):
    p_norm = p.norm() + 1e-8
    d1.mul_(p_norm / (d1.norm() + 1e-8))
    d2.mul_(p_norm / (d2.norm() + 1e-8))

grid_n = 15  # Increase to 25-31 at home for smoother surfaces
alphas = np.linspace(-1.0, 1.0, grid_n)
betas = np.linspace(-1.0, 1.0, grid_n)
Z = np.zeros((grid_n, grid_n))

cnn_model.eval()
with torch.no_grad():
    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            for p, p0, d1, d2 in zip(cnn_model.parameters(), base_params, dir1, dir2):
                p.copy_(p0 + a * d1 + b * d2)
            Z[i, j] = criterion(cnn_model(X_eval), y_eval).item()

# Restore original weights
with torch.no_grad():
    for p, p0 in zip(cnn_model.parameters(), base_params):
        p.copy_(p0)

A, B = np.meshgrid(alphas, betas, indexing="ij")
fig = plt.figure(figsize=(7, 5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(A, B, Z, cmap="viridis", edgecolor="none", alpha=0.9)
ax.set_xlabel(r"$\alpha$ (Direction 1)")
ax.set_ylabel(r"$\beta$ (Direction 2)")
ax.set_zlabel("Cross-Entropy Loss")
ax.set_title("2D Slice of ShapeConvNet Loss Landscape")
plt.tight_layout()
plt.show()
```

---

## Homework & Key Takeaways

### Before Next Class
1. Finish all exercises in Part 9—**Part 10** builds directly on your codebase.
2. Read the Assignment 2 (*Trabalho 2*) specification and test the new simulator as soon as they are published.
3. *(Optional)* Log your training runs and compare experiments using [Weights & Biases](https://docs.wandb.ai/quickstart/).

### What We Learned in Part 9
- **Modular PyTorch architecture:** `Dataset` $\to$ `DataLoader` $\to$ `Model` $\to$ `Trainer` $\to$ `Evaluation`.
- **Data hygiene:** Deterministic train/val/test splits (`sort` + fixed-seed `shuffle`), aspect-ratio-preserving crops, and channel normalization.
- **The training loop:** Forward pass, Cross-Entropy Loss, `zero_grad()`, backpropagation (`backward()`), and Adam (`step()`).
- **Diagnostics:** Overfitting on 20 samples as a sanity check, reading train vs. validation loss curves, and saving the best checkpoint (`best.pt`).
- **Evaluation:** Confusion matrices, Precision, Recall, and $F_1$-score.
- **CNNs vs. MLPs:** Why local connectivity and weight sharing dramatically improve image classification with fewer parameters (though higher FLOPs).
- **Generalization limits:** Closed-world Softmax overconfidence on OOD inputs and Domain Shift on real/simulated scenes.
