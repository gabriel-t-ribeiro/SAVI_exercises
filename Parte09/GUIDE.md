# SAVI Part 9 — Codecademy-Style Step-by-Step Coding Guide

Your workspace is now organized cleanly so you can finish **Step 6 (`predict.py`)** right away, and also use **Steps 1–5** as a modular template for Part 10:

```text
Parte09/
├── dataset.py          # Step 1 (Done): AnimalDataset + CLASSES + denormalize
├── model.py            # Step 2 & 5 (Done): ModelFullyConnected + ModelConvNet
├── trainer.py          # Step 3 & 4 (Done): Trainer (train, val, best.pt, evaluate)
├── main.py             # Step 3–5 (Done): CLI entry point (--model mlp|cnn)
├── runs/
│   ├── mlp/best.pt     # Your trained MLP weights
│   └── cnn/best.pt     # Your trained CNN weights
├── predict.py          # Step 6 (YOUR TURN!): Classify your own photos + cat OOD test
└── part09_e1.py        # Your original prototype (kept as backup)
```

---

## Step 1: `dataset.py` — Load, Crop, Normalize & Split Images

### Lesson 1.1: Collect `(image_path, label)` pairs
- **Why & What:** PyTorch needs a list of every image file paired with its integer class index (`0..4`).
- **Your Task:** Loop over `enumerate(classes)`, build the glob pattern, and append `(path, label)` to `samples`.
- **Hint:** Use `os.path.join(root_dir, c, "*.jpg")` inside `glob.glob(...)`.
<details>
<summary>Check Solution & Output</summary>

```python
samples = []
for label, c in enumerate(classes):
    pattern = os.path.join(root_dir, c, "*.jpg")
    for path in glob.glob(pattern):
        samples.append((path, label))
```
</details>

### Lesson 1.2: Deterministic Split (`70% / 20% / 10%`)
- **Why & What:** `glob.glob` returns files in random OS order. Sorting first, then shuffling with a fixed seed (`0`), guarantees the exact same split every time you run.
- **Your Task:** Sort `samples`, shuffle with `random.Random(0)`, and slice `[:train_end]`, `[train_end:val_end]`, `[val_end:]`.
- **Hint:** `train_end = int(0.7 * len(samples))` and `val_end = int(0.9 * len(samples))`.
<details>
<summary>Check Solution & Output</summary>

```python
samples.sort()
random.Random(0).shuffle(samples)
n = len(samples)
train_end, val_end = int(0.7 * n), int(0.9 * n)
```
Run `python dataset.py` → Expected:
`Train: 1400 | Val: 400 | Test: 200`
</details>

### Lesson 1.3: Center-Crop + Resize + Normalize in `__getitem__`
- **Why & What:** Resizing a wide photo directly to `64x64` squashes the animal. Cropping the largest centered square first preserves proportions; `Normalize([0.5]*3, [0.5]*3)` scales pixels to `[-1, 1]`.
- **Your Task:** Open the image as `"RGB"`, crop `min(img.size)`, then apply `self.transform(img)`.
- **Hint:** `transforms.CenterCrop(min(img.size))(img)`.
<details>
<summary>Check Solution & Output</summary>

```python
img = Image.open(path).convert("RGB")
img = transforms.CenterCrop(min(img.size))(img)
img = self.transform(img)
return img, label
```
Run `python dataset.py` → Expected:
`Sample shape: (3, 64, 64) | label: ...`
</details>

---

## Step 2: `model.py` — Build `ModelFullyConnected`

### Lesson 2.1: Flatten & Linear Layers
- **Why & What:** A fully connected network expects a 1D vector per image (`3 * 64 * 64 = 12,288` numbers), not a 3D `(3, 64, 64)` tensor.
- **Your Task:** In `forward(self, x)`, flatten `x` while keeping the batch dimension `x.size(0)`, pass through `fc1` + `ReLU`, `fc2` + `ReLU`, and return `fc3(x)` (raw logits, **no Softmax**).
- **Hint:** `x = x.view(x.size(0), -1)`.
<details>
<summary>Check Solution & Output</summary>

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

## Step 3: `trainer.py` — The 5-Line Training Loop

### Lesson 3.1: Forward, Loss, Zero Grad, Backward, Step
- **Why & What:** Every PyTorch training step runs the exact same 5 lines. Forgetting `zero_grad()` causes gradients from old batches to pile up!
- **Your Task:** Inside `train_epoch()`, loop over `self.train_loader` and execute those 5 lines in order.
- **Hint:** `logits = self.model(x_batch)` → `loss = self.criterion(logits, y_batch)` → `self.optimizer.zero_grad()` → `loss.backward()` → `self.optimizer.step()`.
<details>
<summary>Check Solution</summary>

```python
logits = self.model(x_batch)
loss = self.criterion(logits, y_batch)
self.optimizer.zero_grad()
loss.backward()
self.optimizer.step()
total_loss += loss.item()
```
</details>

### Lesson 3.2: Validation Without Gradients
- **Why & What:** During validation we never update weights. `model.eval()` turns off Dropout, and `with torch.no_grad():` saves memory and speeds up evaluation.
- **Your Task:** Call `self.model.eval()`, wrap the `self.val_loader` loop in `with torch.no_grad():`, and sum `self.criterion(logits, y_batch).item()`.
- **Hint:** Never call `.backward()` or `.step()` inside `val_epoch()`.

---

## Step 4: `trainer.py` — Save `best.pt` & Evaluate on Test Set

### Lesson 4.1: Checkpointing & Test Metrics
- **Why & What:** Because of overfitting, the last epoch is rarely the best. Saving `best.pt` whenever `val_loss` hits a new low lets `evaluate()` reload the best weights before touching `test_ds`.
- **Your Task:** Save `{"epoch_idx": epoch, "model_state_dict": self.model.state_dict()}` with `torch.save(...)`, then reload with `torch.load(self.best_file, weights_only=True)`.
- **Hint:** Use `preds = self.model(x_batch).argmax(dim=1)` to convert logits to class indices `0..4`.

---

## Step 5: `model.py` & `main.py` — Upgrade to `ModelConvNet`

### Lesson 5.1: 3 Conv Blocks + Pooling + Dropout
- **Why & What:** Convolutions preserve 2D spatial neighborhoods and share $3 \times 3$ filters across the whole image, jumping accuracy from ~45% to ~70%+.
- **Your Task:** Stack 3 blocks of `Conv2d(..., kernel_size=3, padding=1) → ReLU → MaxPool2d(2)` (`3→16→32→64`), then `Flatten()`, `Linear(64*8*8, 64)`, `ReLU()`, `Dropout(0.5)`, `Linear(64, num_classes)`.
- **Hint:** Run `python main.py --model cnn --epochs 20` to train and save into `runs/cnn/`.
<details>
<summary>Check Output</summary>

Run `python model.py` → Expected:
`ModelConvNet         | params: 285,829 | out shape: (1, 5)`
</details>

---

## Step 6: `predict.py` — YOUR TURN! Classify Your Own Photos (+ a Cat)

Open `predict.py`. Everything is wired up—fill in the **4 micro-tasks** below, one by one!

### Lesson 6.1: Load Your Trained `best.pt` (`TODO 6a–6c`)
- **Why & What:** `ModelConvNet()` starts with random weights. You must load your trained weights from `runs/cnn/best.pt` and switch Dropout off with `model.eval()`.
- **Your Task:** Fill in `TODO 6a`, `6b`, and `6c` in `predict.py`.
- **Hint:**
  - `ckpt = torch.load("runs/cnn/best.pt", weights_only=True)`
  - `model.load_state_dict(ckpt["model_state_dict"])`
  - `model.eval()`
<details>
<summary>Check Solution (6a–6c)</summary>

```python
ckpt = torch.load("runs/cnn/best.pt", weights_only=True)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```
</details>

### Lesson 6.2: Preprocess the Photo Exactly Like Training (`TODO 6d–6f`)
- **Why & What:** If you forget `CenterCrop` or `Normalize([0.5]*3, [0.5]*3)`, the network sees completely different pixel numbers and fails. And PyTorch always expects a batch dimension: `(1, 3, 64, 64)`.
- **Your Task:** Fill in `TODO 6d`, `6e`, and `6f` in `predict.py`.
- **Hint:**
  - `img = transforms.CenterCrop(min(img.size))(img)`
  - `transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])`
  - `tensor = transform(img).unsqueeze(0)`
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

### Lesson 6.3: Run Forward Pass & Convert Logits to Probabilities (`TODO 6g–6h`)
- **Why & What:** `model(tensor)` returns raw logits (arbitrary positive/negative numbers). `F.softmax(..., dim=1)` turns them into probabilities that sum to `1.0` (`100%`).
- **Your Task:** Fill in `TODO 6g` and `6h` inside `with torch.no_grad():`.
- **Hint:** `.squeeze(0)` removes the batch dimension so `probs` has shape `(5,)` instead of `(1, 5)`.
<details>
<summary>Check Solution (6g–6h)</summary>

```python
with torch.no_grad():
    logits = model(tensor)
    probs = F.softmax(logits, dim=1).squeeze(0)
```
</details>

### Lesson 6.4: Print the Winner & Test an Unseen Cat! (`TODO 6i–6j`)
- **Why & What:** `torch.argmax(probs).item()` gives the winning class index (`0..4`).
- **Your Task:** Fill in `TODO 6i` and `6j`, then test `predict.py` on:
  1. A known animal from `animals/horse/000.jpg` (or your own photo).
  2. An **unseen** cat photo: `animals/cat/000.jpg`!
- **Hint:**
  - `pred_idx = torch.argmax(probs).item()`
  - `print(f"Predicted: {CLASSES[pred_idx]} ({probs[pred_idx]:.1%})")`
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
Notice how on `cat/000.jpg`, Softmax still forces the probabilities to sum to `100%` and picks one of the 5 known animals—often with high confidence!
</details>
