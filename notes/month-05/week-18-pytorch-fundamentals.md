# Week 18: PyTorch Fundamentals

[⬅ Week 17](week-17-neural-networks-and-backprop.md) · [Month 5 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 19 ➡](week-19-optimization-and-regularization.md)

> **Goal of this week:** move from hand-written backprop to PyTorch, the framework used for almost all modern deep learning research and most production work. You will build a clean, reusable training script.
> **Time:** 10–14 hours · **Deliverable:** a reusable `train.py` template that trains an MLP on handwritten digits (MNIST or Fashion-MNIST).

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [Why PyTorch](#1-why-pytorch)
2. [Installing PyTorch](#2-installing-pytorch)
3. [Tensors](#3-tensors-)
4. [Shapes: view, reshape, squeeze, permute](#4-shapes-view-reshape-squeeze-permute-)
5. [Devices: CPU and GPU](#5-devices-cpu-and-gpu-)
6. [Autograd](#6-autograd-)
7. [`nn.Module`: building models](#7-nnmodule-building-models-)
8. [Loss functions](#8-loss-functions-)
9. [Optimizers](#9-optimizers-)
10. [`Dataset` and `DataLoader`](#10-dataset-and-dataloader-)
11. [The training and validation loop](#11-the-training-and-validation-loop-)
12. [`train()` and `eval()` modes](#12-train-and-eval-modes-)
13. [Saving and loading: checkpoints](#13-saving-and-loading-checkpoints-)
14. [Reproducibility](#14-reproducibility-)
15. [Debugging shapes and common errors](#15-debugging-shapes-and-common-errors-)
16. [Sanity checks before long training](#16-sanity-checks-before-long-training-)
17. [Deliverable: `train.py` template](#17-deliverable-trainpy-template)
18. [Exercises](#18-exercises)
19. [Common mistakes](#19-common-mistakes)
20. [Self-check](#20-self-check)

---

## 1. Why PyTorch

PyTorch is your micrograd from Week 17, scaled up:

| micrograd (Week 17) | PyTorch |
|---|---|
| `Value` (one number) | `torch.Tensor` (arrays of any shape) |
| `.backward()` with topological sort | `.backward()` with the same idea, on tensors |
| `Neuron`, `Layer`, `MLP` with `parameters()` | `nn.Module` with `.parameters()` |
| `p.data -= lr * p.grad` | `optimizer.step()` |
| `p.grad = 0` | `optimizer.zero_grad()` |
| Pure Python, slow | C++ / CUDA, runs on GPUs |

| Framework | Notes |
|---|---|
| **PyTorch** | Most research and many companies. Pythonic, easy to debug. Our main tool |
| TensorFlow / Keras 🟢 | Common in older production systems. Keras is a simple high-level API |
| JAX 🟢 | Functional style, used at Google DeepMind for large research |

---

## 2. Installing PyTorch

Get the exact command for your system from <https://pytorch.org/get-started/locally/>.

```bat
:: CPU only (works everywhere, enough for this month)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

:: NVIDIA GPU: copy the CUDA command from pytorch.org instead
```

```python
import torch
print(torch.__version__)              # e.g. 2.16.0+cpu
print(torch.cuda.is_available())      # True only with an NVIDIA GPU and the CUDA build
```

> No GPU? Use **Google Colab** or **Kaggle** notebooks for free GPUs (Runtime → Change runtime type → GPU). Everything this month also runs on a laptop CPU, just slower.

---

## 3. Tensors 🔴

A **tensor** is PyTorch's NumPy array, with two extras: it can live on a GPU, and it can track gradients.

### Creating tensors

```python
import torch

torch.tensor([[1.0, 2.0], [3.0, 4.0]])     # from a list
torch.zeros(2, 3)
torch.ones(2, 3)
torch.randn(2, 3)                           # standard normal
torch.rand(2, 3)                            # uniform [0, 1)
torch.arange(0, 10, 2)                      # [0, 2, 4, 6, 8]
torch.linspace(0, 1, 5)
torch.eye(3)
torch.zeros_like(some_tensor)               # same shape and type as another tensor
```

### Attributes

```python
t = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
t.shape          # torch.Size([2, 2])
t.dtype          # torch.float32
t.device         # cpu
t.ndim           # 2
t.numel()        # 4 elements
```

### Data types

| dtype | Use |
|---|---|
| `torch.float32` | **Default for model inputs and weights** |
| `torch.float16`, `torch.bfloat16` | Mixed-precision training (Week 19) |
| `torch.int64` (`torch.long`) | **Class labels** and indices |
| `torch.bool` | Masks |

`torch.tensor([1, 2])` creates `int64`, and `torch.tensor([1.0, 2.0])` creates `float32`. Mixing them in a loss causes errors (section 15).

### Operations (same ideas as NumPy)

```python
t @ t            # matrix multiply → [[7, 10], [15, 22]]
t * t            # element-wise
t.sum(), t.mean(), t.max()
t.mean(dim=0)    # PyTorch uses "dim" where NumPy uses "axis"
t.argmax(dim=1)
torch.cat([t, t], dim=0)
torch.stack([t, t])
t.mean().item()  # a Python number from a one-element tensor → 2.5
```

Broadcasting works exactly as in NumPy (Month 1, Week 3).

### NumPy interop

```python
import numpy as np
n = np.array([1.0, 2.0])
t = torch.from_numpy(n)       # shares memory with n
n[0] = 99
print(t)                       # tensor([99., 2.], dtype=torch.float64)  ← changed too!

t2 = torch.tensor(n)           # a copy
back = t2.numpy()              # to NumPy (CPU tensors only)
```

`from_numpy` keeps NumPy's `float64`. Convert with `.float()` before feeding a model, which expects `float32`.

---

## 4. Shapes: view, reshape, squeeze, permute 🔴

Shape handling is the daily work of deep learning.

| Operation | Example | Result |
|---|---|---|
| `view` / `reshape` | `torch.arange(6).view(2, 3)` | `[[0,1,2],[3,4,5]]` |
| `-1` (infer) | `x.view(-1, 64)` | Keeps the total size |
| `flatten` | `x.flatten(start_dim=1)` | `(B, 1, 28, 28)` → `(B, 784)` |
| `unsqueeze` | `x.unsqueeze(0)` | `(3,)` → `(1, 3)`: add a batch dimension |
| `squeeze` | `x.squeeze(1)` | `(B, 1)` → `(B,)` |
| `permute` | `img.permute(2, 0, 1)` | `(H, W, C)` → `(C, H, W)` |
| `transpose` / `.T` | `x.transpose(0, 1)` | Swap two dims |

`view` needs the tensor's memory to be laid out contiguously and fails after `permute` or `transpose`. `reshape` always works (copying if needed). When in doubt, use `reshape`.

### The shapes you will see constantly

| Data | Shape convention |
|---|---|
| Tabular batch | `(batch, features)` |
| Image batch | `(batch, channels, height, width)`, e.g. `(64, 1, 28, 28)` |
| Sequence batch | `(batch, time, features)` |
| Classification logits | `(batch, n_classes)` |
| Class labels | `(batch,)` as `int64` |

---

## 5. Devices: CPU and GPU 🔴

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
# Apple silicon: "mps" if torch.backends.mps.is_available()

model = model.to(device)          # moves all parameters
xb, yb = xb.to(device), yb.to(device)
```

**Rule:** the model and its inputs must be on the **same device**. Otherwise you get `Expected all tensors to be on the same device`.

Move results back for NumPy or plotting: `out.detach().cpu().numpy()`.

---

## 6. Autograd 🔴

PyTorch records the operations on tensors that have `requires_grad=True` and builds the graph for you, exactly like `Value` in Week 17.

### The Week 17 neuron, now in PyTorch

```python
x = torch.tensor(2.0, requires_grad=True)
w = torch.tensor(-3.0, requires_grad=True)
b = torch.tensor(6.8813735870195432, requires_grad=True)

o = torch.tanh(x * w + b)
o.backward()
print(o.item(), x.grad.item(), w.grad.item())     # 0.7071 -1.5 1.0  (same as by hand)
```

### Gradients accumulate (same as micrograd)

```python
x = torch.tensor(3.0, requires_grad=True)
for _ in range(2):
    y = x ** 2
    y.backward()
print(x.grad)      # tensor(12.)  = 6 + 6, NOT 6
```

That is why every training loop calls `optimizer.zero_grad()`.

### Turning tracking off

| Tool | Use |
|---|---|
| `with torch.no_grad():` | Evaluation and inference: no graph, less memory, faster |
| `torch.inference_mode()` | Like `no_grad`, slightly faster, for pure inference |
| `t.detach()` | A copy of the values cut off from the graph |
| `t.item()` | A plain Python number |

### Only scalars call `.backward()` directly

The loss must be a single number (a mean or sum over the batch). For a non-scalar output you'd have to pass a gradient tensor, which you rarely need.

---

## 7. `nn.Module`: building models 🔴

### Quick: `nn.Sequential`

```python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(64, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 10),          # outputs logits for 10 classes
)
```

### Flexible: subclass `nn.Module`

```python
class MLP(nn.Module):
    def __init__(self, n_in=64, hidden=128, n_out=10, p_drop=0.0):
        super().__init__()                          # always call this first
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)

model = MLP()
logits = model(torch.randn(64, 64))        # call the model, never model.forward(...)
print(logits.shape)                        # torch.Size([64, 10])
print(sum(p.numel() for p in model.parameters()))     # 26,122 parameters
```

- Layers assigned as attributes in `__init__` are **registered** automatically, so `model.parameters()` finds them.
- Store a list of layers in `nn.ModuleList`, not a plain Python list, or the parameters won't be registered.
- Calling `model(x)` runs `forward` plus PyTorch's hooks. This works through `__call__` (Month 1, Week 2: dunder methods).

### Common layers

| Layer | Purpose |
|---|---|
| `nn.Linear(in, out)` | Fully connected: `x @ Wᵀ + b` |
| `nn.ReLU()`, `nn.GELU()`, `nn.Tanh()`, `nn.Sigmoid()` | Activations |
| `nn.Dropout(p)` | Regularization (Week 19) |
| `nn.BatchNorm1d(n)`, `nn.LayerNorm(n)` | Normalization (Week 19) |
| `nn.Embedding(vocab, dim)` | Lookup table for tokens (Week 20) |
| `nn.Flatten()` | `(B, C, H, W)` → `(B, C·H·W)` |
| `nn.Conv2d`, `nn.MaxPool2d` | Images (Month 6) |

### Inspecting a model

```python
print(model)                                  # the layer structure
for name, p in model.named_parameters():
    print(name, tuple(p.shape))               # net.0.weight (128, 64), net.0.bias (128,), ...
```

> `nn.Linear` stores its weight as `(out_features, in_features)` and computes `x @ W.T + b`.

---

## 8. Loss functions 🔴

| Task | Model output | Loss | Target format |
|---|---|---|---|
| Multi-class | Raw **logits** `(B, C)` | `nn.CrossEntropyLoss()` | Class indices `(B,)`, `int64` |
| Binary / multi-label | Raw **logits** `(B,)` or `(B, K)` | `nn.BCEWithLogitsLoss()` | Floats 0.0/1.0, same shape |
| Regression | Numbers | `nn.MSELoss()`, `nn.L1Loss()`, `nn.HuberLoss()` | Floats, same shape |

> ⚠️ `CrossEntropyLoss` applies **log-softmax inside**. Pass raw logits. Adding your own softmax before it is a classic bug: it trains badly but doesn't crash.

```python
import torch.nn.functional as F
logits = torch.tensor([[2.0, 1.0, 0.1]])
target = torch.tensor([0])
print(F.cross_entropy(logits, target))                    # 0.4170
print(F.nll_loss(F.log_softmax(logits, dim=1), target))   # 0.4170, the same thing in two steps
```

This matches the 0.417 you computed by hand in Month 2 (Week 8).

### The starting loss to expect

With random small weights, every class gets about the same probability, so the loss starts near `−ln(1/C) = ln(C)`. For 10 classes that is **2.3026**. If your first loss is far from that, something is wrong with the output layer or the initialization.

---

## 9. Optimizers 🔴

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)        # a strong default
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
```

Every step:

```python
optimizer.zero_grad()     # clear old gradients
loss.backward()           # compute new gradients
optimizer.step()          # update the parameters
```

How the optimizers differ, and how to pick learning rates and schedules, is Week 19.

---

## 10. `Dataset` and `DataLoader` 🔴

### `Dataset`: how to get one example

Write a class with `__len__` and `__getitem__`:

```python
from torch.utils.data import Dataset, DataLoader

class DigitsDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]
```

For data already in tensors, `TensorDataset(X_tensor, y_tensor)` does this for you.

### `DataLoader`: batching, shuffling, parallel loading

```python
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)    # shuffle training data every epoch
val_dl = DataLoader(val_ds, batch_size=256)                     # no shuffle needed for evaluation

xb, yb = next(iter(train_dl))
print(xb.shape, yb.shape, xb.dtype, yb.dtype)
# torch.Size([64, 64]) torch.Size([64]) torch.float32 torch.int64
```

| Argument | Meaning |
|---|---|
| `batch_size` | Examples per step. 32–256 is typical |
| `shuffle=True` | New random order each epoch (training only) |
| `num_workers` | Background processes for loading. On Windows, needs the `if __name__ == "__main__":` guard |
| `drop_last=True` | Drop the last incomplete batch |
| `pin_memory=True` | Faster copies to a GPU |

### The digits data used in this note

To keep everything runnable offline, the examples use scikit-learn's **8×8 digits** (1,797 images). The deliverable uses **MNIST** (70,000 images of 28×28) from `torchvision`. Same code, bigger data.

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype("float32")                 # pixels 0–16 → 0–1
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.15, random_state=0, stratify=y_tr)

train_ds, val_ds, test_ds = DigitsDataset(X_tr, y_tr), DigitsDataset(X_va, y_va), DigitsDataset(X_te, y_te)
print(len(train_ds), len(val_ds), len(test_ds))     # 1221 216 360
```

### MNIST with torchvision

```python
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.ToTensor(),                         # PIL image → (1, 28, 28) float in [0, 1]
    transforms.Normalize((0.1307,), (0.3081,)),    # MNIST mean and std
])
mnist_train = datasets.MNIST("data", train=True, download=True, transform=transform)
mnist_test = datasets.MNIST("data", train=False, download=True, transform=transform)
# Fashion-MNIST: datasets.FashionMNIST(...) with the same arguments
```

Split a validation set off the training data with `torch.utils.data.random_split(mnist_train, [55000, 5000], generator=torch.Generator().manual_seed(0))`.

---

## 11. The training and validation loop 🔴

One function that runs an epoch in either mode:

```python
def run_epoch(model, loader, loss_fn, optimizer=None, device="cpu"):
    """Train if an optimizer is given, otherwise evaluate. Returns (mean loss, accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(yb)        # weight by batch size
            correct += (logits.argmax(dim=1) == yb).sum().item()
            count += len(yb)
    return total_loss / count, correct / count
```

```python
torch.manual_seed(0)
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=256)
test_dl = DataLoader(test_ds, batch_size=256)

model = MLP()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

print("initial val loss:", run_epoch(model, val_dl, loss_fn)[0])     # 2.3026 = ln(10)

for epoch in range(1, 31):
    train_loss, train_acc = run_epoch(model, train_dl, loss_fn, optimizer)
    val_loss, val_acc = run_epoch(model, val_dl, loss_fn)
    print(f"epoch {epoch:2d}  train {train_loss:.4f} / {train_acc:.3f}   val {val_loss:.4f} / {val_acc:.3f}")
```

Results on the 8×8 digits (CPU, about 40 seconds):

| Epoch | Train loss | Train acc | Val loss | Val acc |
|:-:|:-:|:-:|:-:|:-:|
| 1 | 2.205 | 0.398 | 2.035 | 0.806 |
| 5 | 0.413 | 0.898 | 0.396 | 0.917 |
| 10 | 0.164 | 0.958 | 0.244 | 0.921 |
| 20 | 0.076 | 0.982 | 0.160 | 0.958 |
| 30 | 0.039 | 0.995 | 0.158 | 0.963 |

Final **test accuracy: 0.964**. Train loss keeps falling while validation loss flattens after epoch 20: the start of overfitting. Week 19 shows how to handle that.

### Why `loss.item() * len(yb)`

The last batch may be smaller. Weighting each batch's mean loss by its size gives the true average over the epoch.

---

## 12. `train()` and `eval()` modes 🔴

Some layers behave differently while training:

| Layer | `model.train()` | `model.eval()` |
|---|---|---|
| `Dropout` | Randomly zeros activations | Does nothing |
| `BatchNorm` | Uses batch statistics, updates running averages | Uses the saved running averages |

```python
model.train()   # before training batches
model.eval()    # before validation, testing or inference
```

> `model.eval()` does **not** stop gradient tracking. Use it **together with** `torch.no_grad()`. The `run_epoch` function above handles both.

Forgetting `model.eval()` makes validation scores noisy (dropout still active) and can make BatchNorm models predict badly.

---

## 13. Saving and loading: checkpoints 🔴

### Save the weights (the recommended way)

```python
torch.save(model.state_dict(), "model.pt")

model = MLP()                                    # rebuild the same architecture
model.load_state_dict(torch.load("model.pt", weights_only=True))
model.eval()
```

A `state_dict` is an ordered dictionary of every parameter and buffer (`net.0.weight`, ...). `weights_only=True` loads tensors only, which is safer: never load untrusted checkpoint files without it.

### A full checkpoint, to resume training

```python
torch.save({
    "epoch": epoch,
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict(),   # Adam's running averages
    "val_loss": val_loss,
}, "checkpoint.pt")

ckpt = torch.load("checkpoint.pt", weights_only=True)
model.load_state_dict(ckpt["model_state"])
optimizer.load_state_dict(ckpt["optimizer_state"])
start_epoch = ckpt["epoch"] + 1
```

### Keep the best model, not the last

Save whenever the validation loss improves. This is **model checkpointing**, and with "stop after `k` epochs without improvement" it becomes **early stopping**.

```python
best_val = float("inf")
patience, bad_epochs = 5, 0
for epoch in range(1, 101):
    run_epoch(model, train_dl, loss_fn, optimizer)
    val_loss, _ = run_epoch(model, val_dl, loss_fn)
    if val_loss < best_val:
        best_val, bad_epochs = val_loss, 0
        torch.save(model.state_dict(), "best.pt")
    else:
        bad_epochs += 1
        if bad_epochs >= patience:
            print("early stop at epoch", epoch)
            break
```

---

## 14. Reproducibility 🟡

```python
import random, numpy as np, torch

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)            # also seeds CUDA
    # for exact repeatability on GPU (slower):
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
```

Even with seeds, results can differ slightly across machines, PyTorch versions and GPUs. Report the mean over a few seeds for any comparison that matters.

---

## 15. Debugging shapes and common errors 🔴

### Print shapes as data flows

```python
x = torch.randn(64, 1, 8, 8)
print("input", x.shape)
x = nn.Flatten()(x);             print("flatten", x.shape)    # (64, 64)
x = nn.Linear(64, 128)(x);       print("linear", x.shape)     # (64, 128)
```

### Errors you will meet (and their real messages)

| Error | Cause | Fix |
|---|---|---|
| `mat1 and mat2 shapes cannot be multiplied (40x8 and 64x10)` | Input not flattened, or wrong `in_features` | `nn.Flatten()` first, or fix the layer size |
| `expected scalar type Long but found Float` (or a similar `RuntimeError`) | Class labels are floats for `CrossEntropyLoss` | `y.long()` |
| `Expected all tensors to be on the same device` | Model on GPU, data on CPU (or vice versa) | `.to(device)` both |
| `Can't call numpy() on Tensor that requires grad` | Converting a tracked tensor | `.detach().cpu().numpy()` |
| `element 0 of tensors does not require grad` | Calling `backward()` on something not connected to parameters | Check you didn't use `.item()`, `.detach()` or `no_grad` in the forward |
| `Trying to backward through the graph a second time` | Reusing a graph after `backward()` | Recompute the forward each step |
| Loss is `nan` | Learning rate too high, `log(0)`, bad data | Lower the LR, use the built-in losses, check inputs |

The `(40x8 and 64x10)` example comes from passing a `(5, 8, 8)` tensor straight into `nn.Linear(64, 10)`: PyTorch treated it as 40 rows of 8 features.

---

## 16. Sanity checks before long training 🔴

These catch most bugs in minutes instead of hours (Karpathy's *A Recipe for Training Neural Networks*).

| Check | What you expect |
|---|---|
| **Initial loss** | About `ln(n_classes)`: 2.3026 for 10 classes |
| **Overfit one batch** | Train repeatedly on one batch of 64. Loss should drop to about 0 |
| **Shapes** | Logits `(B, C)`, labels `(B,)` as `int64` |
| **Look at the data** | Plot a few inputs with their labels after all transforms |
| **Baseline** | A simple model (logistic regression) for comparison |
| **Loss goes down** | On the first few hundred steps |

### Overfit a single batch

```python
torch.manual_seed(0)
model = MLP()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
xb, yb = next(iter(train_dl))
for i in range(200):
    loss = loss_fn(model(xb), yb)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
print(loss.item())        # about 0.0
```

If the model can't memorize 64 examples, there is a bug (labels misaligned, a missing activation, a wrong loss, the optimizer not attached to the model's parameters).

---

## 17. Deliverable: `train.py` template

Build one script you will reuse (with small changes) for the rest of the course.

### Layout

```text
pytorch-mlp/
├── train.py          ← the template below
├── models.py         ← MLP (and later CNNs)
├── data.py           ← dataset loading
├── checkpoints/
├── results.ipynb     ← plots and analysis
└── README.md
```

### `train.py`

```python
"""Train an MLP on MNIST. Usage: python train.py --epochs 10 --lr 1e-3 --hidden 256"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MLP(nn.Module):
    def __init__(self, n_in=784, hidden=256, n_out=10, p_drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)


def get_loaders(batch_size, seed, data_dir="data", fashion=False):
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    ds_cls = datasets.FashionMNIST if fashion else datasets.MNIST
    full_train = ds_cls(data_dir, train=True, download=True, transform=tf)
    test = ds_cls(data_dir, train=False, download=True, transform=tf)
    train, val = random_split(full_train, [55_000, 5_000], generator=torch.Generator().manual_seed(seed))
    return (DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(val, batch_size=1024),
            DataLoader(test, batch_size=1024))


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            count += len(yb)
    return total_loss / count, correct / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fashion", action="store_true")
    p.add_argument("--out", default="checkpoints")
    args = p.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    train_dl, val_dl, test_dl = get_loaders(args.batch_size, args.seed, fashion=args.fashion)
    model = MLP(hidden=args.hidden, p_drop=args.dropout).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    init_loss, _ = run_epoch(model, val_dl, loss_fn, device)
    print(f"device={device}  params={sum(p.numel() for p in model.parameters()):,}  initial val loss={init_loss:.3f}")

    history, best_val, bad = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, loss_fn, device)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        print(f"epoch {epoch:2d}  train {tr_loss:.4f}/{tr_acc:.4f}  val {va_loss:.4f}/{va_acc:.4f}  {time.time() - t0:.1f}s")

        if va_loss < best_val:
            best_val, bad = va_loss, 0
            torch.save({"epoch": epoch, "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(), "args": vars(args)}, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break

    ckpt = torch.load(out / "best.pt", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    te_loss, te_acc = run_epoch(model, test_dl, loss_fn, device)
    print(f"best epoch {ckpt['epoch']}  test loss {te_loss:.4f}  test acc {te_acc:.4f}")
    (out / "history.json").write_text(json.dumps({"history": history, "test_acc": te_acc, "args": vars(args)}, indent=2))


if __name__ == "__main__":
    main()
```

The argument parser lets you run experiments from the command line without editing code (`argparse`, Month 1 Week 1). The early-stopping, checkpoint and evaluation logic is the same as in sections 11 and 13, which were checked on the digits data. The MNIST download was not tested on the machine used to write these notes (torchvision wasn't installed), so run it once before relying on it.

What to expect on MNIST: an MLP like this usually reaches roughly **97–98% test accuracy** within 10 epochs. On Fashion-MNIST, expect roughly 88–90%.

### `results.ipynb`

1. Load `history.json`. Plot train and validation loss and accuracy per epoch.
2. Show a confusion matrix on the test set (`sklearn.metrics.ConfusionMatrixDisplay`). Which digits get confused?
3. Show 16 misclassified test images with their true and predicted labels.
4. Compare against a logistic regression baseline (scikit-learn, or `nn.Linear(784, 10)` alone).
5. Run `--hidden 64`, `256`, `1024` and compare.

### Deliverable checklist

- [ ] `train.py` runs end to end from the command line.
- [ ] Initial loss printed and close to 2.30.
- [ ] Overfit-one-batch check passes.
- [ ] Train and validation curves saved and plotted.
- [ ] Best checkpoint saved and reloaded for the test score.
- [ ] Early stopping works.
- [ ] Confusion matrix and misclassified examples.
- [ ] Baseline comparison.
- [ ] README with your test accuracy.
- [ ] Pushed to GitHub (without the `data/` and `checkpoints/` folders: add them to `.gitignore`).

---

## 18. Exercises

1. Create a `(3, 4)` tensor of random numbers. Compute the mean of each column.
2. What is the difference between `torch.from_numpy(a)` and `torch.tensor(a)`?
3. Reshape an image batch of shape `(32, 1, 28, 28)` for an `nn.Linear` layer. What shape do you need?
4. Convert an image of shape `(28, 28, 3)` into PyTorch's channel-first layout.
5. Use autograd to find the derivative of `y = x³ + 2x` at `x = 2`.
6. Why does a 10-class classifier start with a loss of about 2.30?
7. What is wrong with `loss = nn.CrossEntropyLoss()(torch.softmax(logits, 1), y)`?
8. Count the parameters of `nn.Linear(784, 256)`.
9. Why call `model.eval()` before validation? Does it disable gradients?
10. What is the difference between saving `model` and saving `model.state_dict()`?
11. Your model can't overfit a single batch of 32 examples. List three likely causes.
12. Write the four lines that make up one training step.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | `t = torch.randn(3, 4); t.mean(dim=0)` |
| 2 | `from_numpy` shares memory (changes show up in both); `tensor` copies |
| 3 | `(32, 784)` with `x.flatten(1)` or `x.view(32, -1)` |
| 4 | `img.permute(2, 0, 1)` → `(3, 28, 28)` |
| 5 | `x = torch.tensor(2.0, requires_grad=True); (x**3 + 2*x).backward(); x.grad` → `14` |
| 6 | Uniform predictions give `−ln(1/10) = ln 10 ≈ 2.3026` |
| 7 | Softmax is applied twice (the loss already includes log-softmax) |
| 8 | `784·256 + 256 = 200,960` |
| 9 | It switches dropout and BatchNorm to inference behavior. No, use `torch.no_grad()` as well |
| 10 | `state_dict` stores only the weights (portable, recommended); saving the whole model pickles the class and breaks easily when code changes |
| 11 | Labels misaligned with inputs, the optimizer built on a different model's parameters, missing `zero_grad`/`step`, a wrong loss or output size, learning rate far too high or too low |
| 12 | `logits = model(xb)`, `loss = loss_fn(logits, yb)`, `optimizer.zero_grad(); loss.backward()`, `optimizer.step()` |

---

## 19. Common mistakes

| Mistake | Fix |
|---|---|
| Softmax before `CrossEntropyLoss` | Pass raw logits |
| Labels as floats for `CrossEntropyLoss` | `.long()` |
| Forgetting `optimizer.zero_grad()` | Gradients accumulate. Zero them every step |
| Forgetting `model.eval()` and `no_grad()` | Use both for evaluation |
| Model and data on different devices | `.to(device)` both |
| Plain Python list of layers | `nn.ModuleList` |
| Calling `model.forward(x)` | Call `model(x)` |
| `view` after `permute` fails | Use `reshape` or `.contiguous().view(...)` |
| Averaging batch losses without weighting by batch size | `loss.item() * len(yb)` |
| Keeping the last epoch's weights | Save and reload the best validation checkpoint |
| Long training before sanity checks | Check the initial loss and overfit one batch first |
| Committing datasets and checkpoints to Git | `.gitignore` them |

---

## 20. Self-check

- [ ] I can create tensors and know the default dtypes.
- [ ] I can reshape, flatten, unsqueeze and permute confidently.
- [ ] I can move a model and data to a device.
- [ ] I can use autograd and explain gradient accumulation.
- [ ] I can write an `nn.Module` with `__init__` and `forward`.
- [ ] I pick the right loss and target format for each task.
- [ ] I can write `Dataset` and `DataLoader` code.
- [ ] I can write a train/validation loop from memory.
- [ ] I know what `train()` and `eval()` change.
- [ ] I can save and load checkpoints and implement early stopping.
- [ ] I run sanity checks before long training.
- [ ] My `train.py` template works on MNIST and is on GitHub.

### Quick quiz

1. Which dtype do class labels need for `CrossEntropyLoss`? **`torch.long` (int64).**
2. What does `optimizer.zero_grad()` do? **Clears the gradients from the previous step.**
3. What is the expected starting loss for 100 classes? **`ln(100) ≈ 4.61`.**
4. Which mode makes dropout inactive? **`model.eval()`.**
5. What should you save to reload a model later? **`model.state_dict()` (plus the optimizer state to resume training).**

### 🎥 Parallel learning

- Official PyTorch tutorials: *Learn the Basics* (tensors, datasets, autograd, building models, optimization) at pytorch.org/tutorials.
- Andrej Karpathy, *A Recipe for Training Neural Networks* (blog post) for the sanity checks.
- *Dive into Deep Learning* (d2l.ai), chapters 2–5 in the PyTorch version.
- fast.ai, *Practical Deep Learning for Coders*, lessons 1–3 for a top-down view.

[⬅ Week 17](week-17-neural-networks-and-backprop.md) · [Month 5 index](README.md) · [Next: Week 19 ➡](week-19-optimization-and-regularization.md)
