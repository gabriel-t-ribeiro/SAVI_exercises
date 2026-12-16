# SAVI - Part 9: Mathematical & Theoretical Foundations

> Companion to [README.md](README.md). This document explains **where every equation comes from**, walks through **worked numerical examples**, and includes **visual diagrams** so the math connects directly to your PyTorch code.

---

## 1. Empirical Risk Minimization & Gradient Descent

### Intuition: Why Gradient Descent?
In Part 5 (fitting a 2D line $y = mx + b$), we had $2$ parameters. In Part 9, `ModelConvNet` has **hundreds of thousands** of weights $\boldsymbol{\theta}$. We cannot guess them by hand—instead, we define a smooth **loss landscape** $\mathcal{L}(\boldsymbol{\theta})$ that measures how wrong the network is, and roll downhill using its **gradient** (slope):

```text
  Loss L(θ)
    ▲
    │  ╲
    │   ╲  θ⁽⁰⁾ (random start: high loss)
    │    ●───► step = -η · ∇L(θ)
    │        ╲
    │         ╲   θ* (minimum: low loss)
    │          ╰───●───╯
    └──────────────────────────► Weights θ
```

### Formal Formulation
Given a training dataset $\mathcal{D}_{\text{train}} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^{M}$ where $\mathbf{x}^{(i)} \in \mathbb{R}^{C \times H \times W}$ is an image tensor and $y^{(i)} \in \{0, 1, \dots, K-1\}$ is its class index:

1. **Forward Model:** Maps an image to $K$ unnormalized scores (**logits**):
   $$\mathbf{z} = f(\mathbf{x}; \boldsymbol{\theta}) \in \mathbb{R}^K$$

2. **Mini-Batch Empirical Risk:** Over a mini-batch $\mathcal{B}$ of $N$ images, we average the per-sample loss $\ell$:
   $$\mathcal{L}_{\mathcal{B}}(\boldsymbol{\theta}) = \frac{1}{N} \sum_{i \in \mathcal{B}} \ell\big(f(\mathbf{x}^{(i)}; \boldsymbol{\theta}),\; y^{(i)}\big)$$

3. **Gradient Descent Update:** Using the chain rule (**backpropagation**), `loss.backward()` computes $\nabla_{\boldsymbol{\theta}} \mathcal{L}_{\mathcal{B}}$, and `optimizer.step()` updates every weight:
   $$\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} - \eta \, \nabla_{\boldsymbol{\theta}} \mathcal{L}_{\mathcal{B}}(\boldsymbol{\theta}^{(t)})$$
   where $\eta > 0$ is the **learning rate** (`lr=1e-3`):
   - Too large ($\eta = 0.1$): steps overshoot the valley and the loss bounces or explodes.
   - Too small ($\eta = 10^{-5}$): steps are tiny and training stalls (**underfitting**).

   **Adam** improves on plain gradient descent by keeping an adaptive per-weight step size using running averages of both the gradient (1st moment) and squared gradient (2nd moment).

---

## 2. Data Preprocessing Math (Exercise 1)

### 2.1 Aspect-Ratio-Preserving Center Crop
Given an image of width $W$ and height $H$, let $S = \min(W, H)$. The centered square crop extracts:
$$x \in \left[\frac{W - S}{2},\; \frac{W + S}{2}\right], \qquad y \in \left[\frac{H - S}{2},\; \frac{H + S}{2}\right]$$

```text
  Original (e.g. 120×80)         CenterCrop(80)          Resize(64×64)
  ┌───┬───────────┬───┐          ┌───────────┐           ┌─────────┐
  │cut│  square   │cut│   ───►   │   80×80   │   ───►    │  64×64  │
  │   │   80×80   │   │          │           │           │         │
  └───┴───────────┴───┘          └───────────┘           └─────────┘
```
*Why not resize `120×80 → 64×64` directly?* Because horizontal pixels would shrink by $64/120 = 0.53\times$ while vertical pixels shrink by $64/80 = 0.80\times$, squashing the animal's proportions.

### 2.2 Standardization & Inverse Normalization
1. `ToTensor()` scales `uint8` pixels $\{0, \dots, 255\} \to x_c \in [0, 1]$.
2. `Normalize(mean=0.5, std=0.5)` centers each channel $c \in \{R, G, B\}$ around $0$:
   $$y_c = \frac{x_c - \mu_c}{\sigma_c} = \frac{x_c - 0.5}{0.5} = 2x_c - 1 \in [-1, 1]$$
   - Dark pixel ($x_c = 0.0$) $\to y_c = -1.0$
   - Mid-gray ($x_c = 0.5$) $\to y_c = 0.0$
   - Bright pixel ($x_c = 1.0$) $\to y_c = +1.0$
3. **Inverse (for `denormalize()`):** Solving for $x_c$:
   $$x_c = y_c \cdot \sigma_c + \mu_c = 0.5\, y_c + 0.5 \in [0, 1]$$

---

## 3. Multi-Layer Perceptron, ReLU & Softmax (Exercise 2)

### 3.1 Why ReLU Is Mandatory
Each linear layer computes an affine map $\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{b}$. Without a non-linearity between layers, stacking two linear layers collapses into one:
$$\mathbf{W}_2(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = \underbrace{(\mathbf{W}_2\mathbf{W}_1)}_{\mathbf{W}_{\text{eq}}}\mathbf{x} + \underbrace{(\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)}_{\mathbf{b}_{\text{eq}}}$$
**ReLU** breaks linearity with a simple hinge at zero:
$$\mathrm{ReLU}(h) = \max(0, h) = \begin{cases} h & \text{if } h > 0 \\ 0 & \text{if } h \le 0 \end{cases}$$

### 3.2 Parameter Count (Professor's `12288 → 512 → 128 → 5`)
Every `nn.Linear(d_in, d_out)` has $d_{\text{in}} \times d_{\text{out}}$ weights plus $d_{\text{out}}$ biases:
- Layer 1: $12{,}288 \times 512 + 512 = 6{,}291{,}968$
- Layer 2: $512 \times 128 + 128 = 65{,}664$
- Layer 3: $128 \times 5 + 5 = 645$
- **Total:** $\mathbf{6{,}358{,}277}$ parameters.

### 3.3 Softmax: Turning Raw Logits into Probabilities
The network outputs raw scores (**logits**) $\mathbf{z} \in \mathbb{R}^K$ that can be negative or greater than $1$. **Softmax** exponentiates each score (making all values $> 0$ and amplifying the largest) and divides by the sum (making them sum to $1$):
$$p_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}, \qquad \sum_{i=1}^K p_i = 1$$

**Worked Numerical Example (3 classes):** Suppose $\mathbf{z} = [2.0,\; 1.0,\; 0.1]$:
- $e^{2.0} = 7.389$, $e^{1.0} = 2.718$, $e^{0.1} = 1.105$ $\implies \text{Sum} = 11.212$
- $\mathbf{p} = \left[\frac{7.389}{11.212},\; \frac{2.718}{11.212},\; \frac{1.105}{11.212}\right] = [\mathbf{0.659},\; \mathbf{0.242},\; \mathbf{0.099}]$ (sums to $1.000$).

---

## 4. Cross-Entropy Loss & Overfitting (Exercise 3)

### 4.1 Why $-\ln(p_y)$?
For ground-truth class $y$, Cross-Entropy Loss measures how surprised the model is by the true answer:
$$\mathcal{L}_{\text{CE}}(\mathbf{z}, y) = -\ln(p_y) = -\ln\left(\frac{e^{z_y}}{\sum_{j=1}^K e^{z_j}}\right) = -z_y + \ln\left(\sum_{j=1}^K e^{z_j}\right)$$

Look at what $-\ln(p_y)$ does numerically:
- If the network is **confident and right** ($p_y = 0.99$): $\mathcal{L} = -\ln(0.99) = \mathbf{0.01}$ (almost zero penalty).
- If the network is **guessing randomly** among $K=5$ classes ($p_y = 0.20$): $\mathcal{L} = -\ln(0.20) = \ln(5) \approx \mathbf{1.6094}$ *(your Epoch 0 sanity check!)*.
- If the network is **confidently wrong** ($p_y = 0.01$): $\mathcal{L} = -\ln(0.01) = \mathbf{4.61}$ (huge penalty, creating a strong gradient to fix the weights).

### 4.2 Visualizing the Loss Curve & Overfitting
![Training curves for ModelFullyConnected](docs/training_fully_connected.png)
- **Underfitting (left side):** Both train and val loss are high.
- **Sweet Spot (dashed line):** Validation loss hits its minimum—this is where `best.pt` is saved.
- **Overfitting (right side):** Train loss keeps falling toward $0$ (memorizing background pixels), while validation loss climbs.

<details>
<summary>Runnable Visual: Plot -ln(p) Cross-Entropy Penalty Curve</summary>

```python
import numpy as np, matplotlib.pyplot as plt

p = np.linspace(0.01, 1.0, 200)
loss = -np.log(p)

plt.figure(figsize=(6, 3.5))
plt.plot(p, loss, lw=2, color="crimson")
plt.axvline(0.2, color="gray", linestyle="--", label="Random guess (p=0.2 → ln(5)≈1.61)")
plt.scatter([0.2], [-np.log(0.2)], color="black", zorder=5)
plt.xlabel("Predicted probability $p_y$ for the true class")
plt.ylabel(r"Cross-Entropy Loss $-\ln(p_y)$")
plt.title("Why Confidently Wrong Predictions Get Heavily Penalized")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()
```
</details>

---

## 5. Confusion Matrix, Precision, Recall & $F_1$ (Exercise 4)

![Confusion Matrix for ModelConvNet](docs/confusion_matrix_conv_net.png)

From the $K \times K$ Confusion Matrix $\mathbf{C}$ (row $i$ = true class, column $j$ = predicted class), for any class $c$:
- **$TP_c = C_{c,c}$** (diagonal: correctly predicted as $c$).
- **$FP_c = \sum_{i \neq c} C_{i,c}$** (rest of column $c$: false alarms).
- **$FN_c = \sum_{j \neq c} C_{c,j}$** (rest of row $c$: missed true examples).

$$\text{Accuracy} = \frac{\sum_{c} TP_c}{\text{Total Samples}}$$
$$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}, \qquad \text{Recall}_c = \frac{TP_c}{TP_c + FN_c}, \qquad F_{1,c} = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

**Why Harmonic Mean ($F_1$) instead of simple average?**
Suppose a model has $\text{Precision} = 1.00$ and $\text{Recall} = 0.02$ (it only predicts "horse" when 100% sure, missing 98% of horses):
- Arithmetic average: $\frac{1.00 + 0.02}{2} = 0.51$ (misleadingly high).
- Harmonic mean ($F_1$): $\frac{2 \cdot 1.00 \cdot 0.02}{1.00 + 0.02} = \mathbf{0.039}$ (correctly flags failure!).

---

## 6. Convolutional Neural Networks & Dropout (Exercise 5)

![Typical CNN Architecture](docs/typical_cnn.png)

### 6.1 2D Convolution Output Spatial Size
For an input of height $H_{\text{in}}$, kernel size $k$, zero-padding $p$, and stride $s$:
$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1$$
- In our `Conv2d` layers ($k=3, p=1, s=1$):
  $$H_{\text{out}} = \frac{H_{\text{in}} + 2(1) - 3}{1} + 1 = H_{\text{in}} \quad (\text{size preserved!})$$
- In `MaxPool2d(kernel_size=2)` ($k=2, p=0, s=2$):
  $$H_{\text{out}} = \frac{H_{\text{in}} - 2}{2} + 1 = \frac{H_{\text{in}}}{2} \quad (\text{halves } 64 \to 32 \to 16 \to 8)$$

### 6.2 Why Fewer Parameters ≠ Faster Training
| Architecture | Parameters | Why? |
|---|---|---|
| `ModelFullyConnected` ($12288 \to 512 \to 128 \to 5$) | **$6{,}358{,}277$** | Every pixel gets its own private weight, used **once** per image. |
| `ModelConvNet` ($3 \to 32 \to 64 \to 128 \to 128 \to 5$) | **$1{,}142{,}597$** | A tiny $3 \times 3$ kernel has few weights, **reused** across all $64 \times 64 = 4{,}096$ pixel positions (more FLOPs!). |

### 6.3 Inverted Dropout (`nn.Dropout(p=0.5)`)
During `model.train()`, each neuron is multiplied by a Bernoulli mask $m_i \sim \text{Bernoulli}(1-p)$ and scaled by $\frac{1}{1-p} = 2$:
$$\tilde{h}_i = \frac{m_i}{1 - p} h_i$$
Scaling by $\frac{1}{1-p}$ keeps the **expected sum** $\mathbb{E}[\tilde{h}_i] = h_i$ identical between `model.train()` and `model.eval()` (when Dropout is turned off).
