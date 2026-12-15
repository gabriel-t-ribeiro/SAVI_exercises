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

### 1.4 API Mechanics & Runnable Tutorial Snippet
To create a custom dataset, subclass `torch.utils.data.Dataset` and implement `__init__`, `__len__`, and `__getitem__`. Run this self-contained example to see deterministic shuffling, transforms, and denormalization in action:

```python
import random
import torch
from PIL import Image
from torchvision import transforms

# 1. Deterministic split pattern (always sort before shuffling!)
raw_paths = ["b.jpg", "a.jpg", "d.jpg", "c.jpg"]
raw_paths.sort()
random.Random(0).shuffle(raw_paths)
print("Deterministically shuffled paths:", raw_paths)

# 2. Image transform pipeline on a synthetic 120x80 RGB image
dummy_pil = Image.new("RGB", (120, 80), color=(200, 100, 50))
transform = transforms.Compose([
    transforms.CenterCrop(min(dummy_pil.size)),     # Largest centered square (80x80)
    transforms.Resize((64, 64)),
    transforms.ToTensor(),                          # PIL [0,255] HWC -> Tensor [0,1] CHW
    transforms.Normalize([0.5] * 3, [0.5] * 3),     # [0,1] -> [-1,1]
])

tensor = transform(dummy_pil)
print(f"Tensor shape: {tuple(tensor.shape)}, min: {tensor.min():.2f}, max: {tensor.max():.2f}")

# 3. Inverse normalization for plotting
def denormalize(t: torch.Tensor) -> torch.Tensor:
    # (3, H, W) in [-1, 1] -> (H, W, 3) in [0, 1]
    return (t * 0.5 + 0.5).clamp(0.0, 1.0).permute(1, 2, 0)

img_for_plot = denormalize(tensor)
print(f"Plot-ready shape: {tuple(img_for_plot.shape)}, min: {img_for_plot.min():.2f}, max: {img_for_plot.max():.2f}")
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

### 2.4 API Mechanics & Runnable Tutorial Snippet
```python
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

### 3.4 API Mechanics & Runnable Tutorial Snippet
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Synthetic dataset: 128 random 16-D feature vectors across 5 classes
X_train = torch.randn(128, 16)
y_train = torch.randint(0, 5, (128,))
X_val   = torch.randn(32, 16)
y_val   = torch.randint(0, 5, (32,))

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_val, y_val),     batch_size=32, shuffle=False)

model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 5))
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 1. One training epoch
model.train()
train_loss = 0.0
for x_batch, y_batch in train_loader:
    logits = model(x_batch)
    loss = criterion(logits, y_batch)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    train_loss += loss.item()
print(f"Train loss: {train_loss / len(train_loader):.4f} (expected near ln(5) ≈ 1.6094)")

# 2. One validation pass (no weight updates, no autograd graph)
model.eval()
val_loss = 0.0
with torch.no_grad():
    for x_batch, y_batch in val_loader:
        val_loss += criterion(model(x_batch), y_batch).item()
print(f"Val loss:   {val_loss / len(val_loader):.4f}")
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

### 4.4 API Mechanics & Runnable Tutorial Snippet
```python
import tempfile
from pathlib import Path
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report

# 1. Saving and reloading a model checkpoint
model = nn.Linear(16, 3)
ckpt_path = Path(tempfile.gettempdir()) / "demo_best.pt"
torch.save({"model_name": "DemoLinear", "epoch_idx": 7, "model_state_dict": model.state_dict()}, ckpt_path)

loaded = torch.load(ckpt_path, weights_only=True)
model.load_state_dict(loaded["model_state_dict"])
print(f"Reloaded {loaded['model_name']} from epoch {loaded['epoch_idx']}")

# 2. Computing confusion matrix and classification report on synthetic predictions
class_names = ["butterfly", "chicken", "elephant"]
y_true = [0, 0, 0, 1, 1, 1, 2, 2, 2]
y_pred = [0, 0, 1, 1, 1, 2, 2, 0, 2]

print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))
print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=class_names))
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

### 5.4 API Mechanics & Runnable Tutorial Snippet
```python
import torch
import torch.nn as nn
from torchinfo import summary

# A single Conv -> ReLU -> MaxPool block
block = nn.Sequential(
    nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),
)

x = torch.randn(1, 3, 64, 64)
print("Output shape:", tuple(block(x).shape))  # (1, 32, 32, 32)

# Inspect layer shapes, parameter counts, and FLOPs with torchinfo
summary(block, input_size=(1, 3, 64, 64))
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

### 6.3 API Mechanics & Runnable Tutorial Snippet
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# Minimal dummy classifier + identical preprocessing pipeline
class_names = ["butterfly", "chicken", "elephant", "horse", "spider"]
model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 64 * 64, len(class_names)))
model.eval()

# Synthetic RGB image (replace with Image.open("my_photo.jpg").convert("RGB"))
img = Image.new("RGB", (200, 150), color=(120, 180, 90))
transform = transforms.Compose([
    transforms.CenterCrop(min(img.size)),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

tensor = transform(img).unsqueeze(0)  # (1, 3, 64, 64)
with torch.no_grad():
    probs = F.softmax(model(tensor), dim=1).squeeze(0)

pred_idx = torch.argmax(probs).item()
print(f"Predicted: {class_names[pred_idx]} ({probs[pred_idx]:.1%})")
for name, p in zip(class_names, probs.tolist()):
    print(f"  {name:10s}: {p:.1%}")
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

Inspired by Welch Labs' ResNet visualization video (*["The most cited paper of the century is a brilliant hack"](https://youtu.be/QgH9sr7G13Q)*), these five standalone scripts let you inspect what is happening *inside* your PyTorch networks. Every snippet below is **self-contained and runnable out-of-the-box** on synthetic data—swap the dummy `model` / `x` with your trained `best.pt` and real animal images to inspect your actual classifier.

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
import torch.nn as nn
import matplotlib.pyplot as plt

# Dummy 1-layer conv block (replace with your trained model.conv1)
conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
dummy_img = torch.randn(1, 3, 64, 64)

# 1. Extract learned 3x3 RGB filters: shape (16, 3, 3, 3)
weights = conv1.weight.detach().clone()
weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-8)

# 2. Forward pass to get feature maps: shape (1, 16, 64, 64)
with torch.no_grad():
    fmaps = torch.relu(conv1(dummy_img)).squeeze(0)

fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
for i in range(8):
    axes[0, i].imshow(weights[i].permute(1, 2, 0).numpy())
    axes[0, i].set_title(f"Filter {i}", fontsize=8)
    axes[0, i].axis("off")

    axes[1, i].imshow(fmaps[i].numpy(), cmap="viridis")
    axes[1, i].set_title(f"Map {i}", fontsize=8)
    axes[1, i].axis("off")

fig.suptitle("Top: Learned 3x3 Filters | Bottom: Feature Map Activations")
plt.tight_layout()
plt.show()
```

---

### 8.2 Saliency Map (Which Pixels Drove the Prediction?)
> **Computational time: Short (< 1 s — safe to run in class)**

Computes the gradient of the winning class logit with respect to the input pixels, $\left|\frac{\partial z_{\hat{y}}}{\partial \mathbf{x}}\right|$, revealing whether the network is looking at the animal or cheating by looking at the background.

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(16 * 32 * 32, 5)
)
model.eval()

# Input image with gradient tracking enabled
img = torch.randn(1, 3, 64, 64, requires_grad=True)
logits = model(img)
pred_class = logits.argmax(dim=1).item()

# Backpropagate from the winning logit back to the input pixels
model.zero_grad()
logits[0, pred_class].backward()

# Collapse RGB gradients via max absolute value per pixel: shape (64, 64)
saliency = img.grad.detach().abs().max(dim=1)[0].squeeze(0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3.5))
ax1.imshow((img.detach().squeeze(0).permute(1, 2, 0) * 0.5 + 0.5).clamp(0, 1))
ax1.set_title("Input Image")
ax1.axis("off")

ax2.imshow(saliency.numpy(), cmap="hot")
ax2.set_title(f"Saliency Map (Class {pred_class})")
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

model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(32 * 16 * 16, 64), nn.ReLU(), nn.Linear(64, 5)
)
criterion = nn.CrossEntropyLoss()

# Single forward + backward pass on a dummy mini-batch
x = torch.randn(8, 3, 64, 64)
y = torch.randint(0, 5, (8,))
loss = criterion(model(x), y)
model.zero_grad()
loss.backward()

layer_names, grad_norms = [], []
for name, param in model.named_parameters():
    if "weight" in name and param.grad is not None:
        layer_names.append(name.replace(".weight", ""))
        grad_norms.append(param.grad.norm().item())

plt.figure(figsize=(7, 3.5))
plt.bar(layer_names, grad_norms, color="steelblue")
plt.ylabel(r"Gradient $L_2$ Norm $\|\nabla_W \mathcal{L}\|_2$")
plt.title("Gradient Flow Across Network Layers")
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

# Synthetic 128-D embeddings for 5 classes (50 samples each)
torch.manual_seed(0)
class_names = ["butterfly", "chicken", "elephant", "horse", "spider"]
embeddings, labels = [], []
for c in range(5):
    center = torch.randn(1, 128) * 2.0
    embeddings.append(center + torch.randn(50, 128))
    labels.extend([c] * 50)

X_emb = torch.cat(embeddings, dim=0).numpy()  # Shape: (250, 128)
X_2d = PCA(n_components=2).fit_transform(X_emb)

plt.figure(figsize=(6, 5))
for c, name in enumerate(class_names):
    mask = [l == c for l in labels]
    plt.scatter(X_2d[mask, 0], X_2d[mask, 1], label=name, alpha=0.75, s=25)

plt.xlabel("PC 1")
plt.ylabel("PC 2")
plt.title("2D Projection of Penultimate-Layer Feature Embeddings")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

---

### 8.5 3D Loss Landscape Surface (Filter-Normalized Slice)
> **Computational time: Long (~30 s – 2 min on CPU for a real dataset & 25×25 grid — best run at home; the tiny demo below runs in ~2 s)**

Evaluates the loss $\mathcal{L}(\boldsymbol{\theta}^* + \alpha \boldsymbol{\delta} + \beta \boldsymbol{\eta})$ on a 2D grid around your trained weights $\boldsymbol{\theta}^*$ along two random directions $(\boldsymbol{\delta}, \boldsymbol{\eta})$. Comparing this surface for `ModelFullyConnected` vs. `ModelConvNet` makes the geometry of optimization immediately visible.

```python
import copy
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 5))
criterion = nn.CrossEntropyLoss()
X_eval = torch.randn(64, 16)
y_eval = torch.randint(0, 5, (64,))

# Save base weights θ* and generate two random filter-normalized directions δ, η
base_params = [p.detach().clone() for p in model.parameters()]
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

model.eval()
with torch.no_grad():
    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            for p, p0, d1, d2 in zip(model.parameters(), base_params, dir1, dir2):
                p.copy_(p0 + a * d1 + b * d2)
            Z[i, j] = criterion(model(X_eval), y_eval).item()

# Restore original weights
with torch.no_grad():
    for p, p0 in zip(model.parameters(), base_params):
        p.copy_(p0)

A, B = np.meshgrid(alphas, betas, indexing="ij")
fig = plt.figure(figsize=(7, 5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(A, B, Z, cmap="viridis", edgecolor="none", alpha=0.9)
ax.set_xlabel(r"$\alpha$ (Direction 1)")
ax.set_ylabel(r"$\beta$ (Direction 2)")
ax.set_zlabel("Cross-Entropy Loss")
ax.set_title("2D Slice of the Neural Network Loss Landscape")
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
