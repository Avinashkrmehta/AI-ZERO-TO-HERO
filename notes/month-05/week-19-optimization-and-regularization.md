# Week 19: Optimization, Normalization and Regularization

[⬅ Week 18](week-18-pytorch-fundamentals.md) · [Month 5 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 20 ➡](week-20-diagnosing-training-and-makemore.md)

> **Goal of this week:** learn the tools that make networks train fast and generalize well: optimizers, learning-rate schedules, initialization, normalization layers, dropout and weight decay. You test each one with controlled experiments instead of taking claims on faith.
> **Time:** 10–14 hours · **Deliverable:** an experiment comparison notebook (same model, different optimizers and regularizers).

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [How to run a fair experiment](#1-how-to-run-a-fair-experiment-)
2. [Mini-batch SGD](#2-mini-batch-sgd-)
3. [Momentum](#3-momentum-)
4. [RMSProp and Adam](#4-rmsprop-and-adam-)
5. [AdamW and weight decay](#5-adamw-and-weight-decay-)
6. [Optimizer results side by side](#6-optimizer-results-side-by-side-)
7. [Learning rate: the most important hyperparameter](#7-learning-rate-the-most-important-hyperparameter-)
8. [Learning-rate schedules and warmup](#8-learning-rate-schedules-and-warmup-)
9. [Weight initialization](#9-weight-initialization-)
10. [Batch normalization](#10-batch-normalization-)
11. [Layer normalization](#11-layer-normalization-)
12. [Dropout](#12-dropout-)
13. [Other regularizers](#13-other-regularizers-)
14. [Batch size](#14-batch-size-)
15. [Mixed precision](#15-mixed-precision-)
16. [A default recipe](#16-a-default-recipe-)
17. [Deliverable: experiment comparison notebook](#17-deliverable-experiment-comparison-notebook)
18. [Exercises](#18-exercises)
19. [Common mistakes](#19-common-mistakes)
20. [Self-check](#20-self-check)

```python
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
```

---

## 1. How to run a fair experiment 🔴

Change **one thing at a time**, keep everything else fixed, and use the same data split and seed.

### The shared setup for this week

All results below come from this setup on the 8×8 digits (1,797 images, 10 classes), on a CPU:

```python
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

train_full = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))            # 1,257 images
train_small = TensorDataset(torch.tensor(X_tr[:300]), torch.tensor(y_tr[:300]))  # 300, to provoke overfitting
val = TensorDataset(torch.tensor(X_va), torch.tensor(y_va))                   # 540 images


def make_model(norm=None, p_drop=0.0, hidden=256, depth=3, init=None):
    layers, d = [], 64
    for _ in range(depth):
        layers.append(nn.Linear(d, hidden))
        if norm == "bn":
            layers.append(nn.BatchNorm1d(hidden))
        if norm == "ln":
            layers.append(nn.LayerNorm(hidden))
        layers.append(nn.ReLU())
        if p_drop:
            layers.append(nn.Dropout(p_drop))
        d = hidden
    layers.append(nn.Linear(d, 10))
    model = nn.Sequential(*layers)
    for m in model:
        if isinstance(m, nn.Linear) and init == "zeros":
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        if isinstance(m, nn.Linear) and init == "he":
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu"); nn.init.zeros_(m.bias)
    return model


def train(model, optimizer, ds, epochs=30, scheduler=None, batch_size=64, seed=0):
    torch.manual_seed(seed)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            loss = loss_fn(model(xb), yb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        if scheduler is not None:
            scheduler.step()                        # per-epoch schedule
        model.eval()
        with torch.no_grad():
            Xt, yt = ds.tensors
            Xv, yv = val.tensors
            history.append((loss_fn(model(Xt), yt).item(),
                            loss_fn(model(Xv), yv).item(),
                            (model(Xv).argmax(1) == yv).float().mean().item()))
    return history          # list of (train loss, val loss, val accuracy) per epoch
```

### Rules for honest comparisons

| Rule | Why |
|---|---|
| Same data split, same seed, same number of epochs | Otherwise you measure luck |
| Tune the learning rate **for each optimizer** | Each optimizer has a different good range |
| Look at validation, not training, metrics | Training loss rewards memorizing |
| Repeat with 3+ seeds for close calls | Single runs are noisy |
| Log everything (Week 20: TensorBoard, W&B) | You will forget what you ran |

---

## 2. Mini-batch SGD 🔴

**Stochastic gradient descent** estimates the gradient from a small random **batch** instead of the whole dataset:

```text
w ← w − lr · ∇loss(batch)
```

| Term | Meaning |
|---|---|
| **Step / iteration** | One update from one batch |
| **Epoch** | One full pass over the training data |
| Steps per epoch | `ceil(n_train / batch_size)` |

The gradient from a batch is **noisy**. The noise is not all bad: it helps escape sharp, poor minima. But plain SGD is slow when the loss surface is a long narrow valley (the zigzag from Month 2, Week 6).

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
```

---

## 3. Momentum 🔴

Keep a running "velocity" so updates continue in directions that have been consistent:

```text
v ← β·v + ∇loss          (β ≈ 0.9)
w ← w − lr·v
```

**Picture:** a ball rolling downhill builds speed along the valley floor, and the side-to-side zigzag cancels out.

| | Plain SGD | SGD + momentum |
|---|---|---|
| Narrow valleys | Zigzags | Smooth, faster |
| Flat regions | Crawls | Keeps rolling |
| Effective step | `lr` | About `lr / (1 − β)` = 10× larger with β = 0.9 |

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
```

With `lr = 0.01`, plain SGD barely moved in 20 epochs (val accuracy 0.66), while momentum at the same `lr` reached 0.95 (table in section 6).

**Nesterov momentum** (`nesterov=True`) looks ahead before computing the gradient. A small, free improvement.

---

## 4. RMSProp and Adam 🔴

### The problem

One global learning rate fits some parameters badly: some get huge gradients, others tiny ones.

### RMSProp: a learning rate per parameter

Keep a running average of each parameter's **squared** gradient and divide by its square root:

```text
s ← ρ·s + (1 − ρ)·g²
w ← w − lr · g / (√s + ε)
```

Parameters with large gradients take smaller steps, parameters with small gradients take larger ones.

### Adam = momentum + RMSProp

```text
m ← β₁·m + (1 − β₁)·g          first moment (momentum),   β₁ = 0.9
v ← β₂·v + (1 − β₂)·g²         second moment (scale),     β₂ = 0.999
m̂ = m / (1 − β₁ᵗ),  v̂ = v / (1 − β₂ᵗ)    bias correction for early steps
w ← w − lr · m̂ / (√v̂ + ε)
```

The bias correction matters at the start: `m` and `v` begin at 0, so without it the first steps would be far too small.

| Optimizer | Typical learning rate | Notes |
|---|---|---|
| SGD | 0.01–0.1 | Needs tuning and a schedule. Often generalizes very well |
| SGD + momentum | 0.01–0.1 | The classic choice for CNNs (Month 6) |
| RMSProp | 1e-3 | Common in reinforcement learning |
| **Adam** | **1e-3** (3e-4 is popular) | Robust default, little tuning |
| **AdamW** | 1e-3 to 3e-4 | **Default for transformers** |

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

### Adam from scratch (to see there's no magic)

```python
class AdamScratch:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr, (self.b1, self.b2), self.eps = lr, betas, eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (v_hat.sqrt() + self.eps)

    def zero_grad(self):
        for p in self.params:
            p.grad = None
```

Swap it into your training loop in place of `torch.optim.Adam`. On a small network trained for 200 steps (lr 1e-2), the two loss curves matched to within 5e-7 at every step: 1.149 → 0.319 at step 50 → 0.0056 at step 200.

---

## 5. AdamW and weight decay 🔴

**Weight decay** shrinks weights a little every step, which is L2 regularization (Month 3, Week 10): it keeps the model simpler.

With plain SGD, "add `λw` to the gradient" and "shrink `w` by `lr·λ`" are the same. With Adam they are **not**: the penalty gradient gets divided by `√v̂` like everything else, so parameters with big gradients barely get regularized.

**AdamW** fixes this by applying the decay **directly** to the weights, separately from the Adam update:

```text
w ← w − lr · (m̂ / (√v̂ + ε)  +  λ·w)
```

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
```

| | `Adam(weight_decay=λ)` | `AdamW(weight_decay=λ)` |
|---|---|---|
| How decay is applied | Added to the gradient, then rescaled | Applied directly to the weights |
| Regularization effect | Uneven, often weak | As intended |
| Use | Avoid for regularization | ✅ The standard |

Common practice: don't apply weight decay to biases and normalization parameters. Pass two parameter groups:

```python
decay, no_decay = [], []
for name, p in model.named_parameters():
    (no_decay if p.ndim == 1 else decay).append(p)      # biases and norm weights are 1-D
optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": 0.01},
    {"params": no_decay, "weight_decay": 0.0},
], lr=1e-3)
```

---

## 6. Optimizer results side by side 🔴

Same 3-layer MLP (256 units), same data and seed, **20 epochs** on the full training set:

| Optimizer | Train loss after 5 epochs | Final train loss | Final val loss | Final val acc |
|---|:-:|:-:|:-:|:-:|
| SGD, lr 0.01 | 2.289 | 2.240 | 2.242 | 0.663 |
| SGD, lr 0.1 | 1.686 | 0.120 | 0.174 | 0.948 |
| SGD + momentum 0.9, lr 0.01 | 2.038 | 0.143 | 0.196 | 0.950 |
| RMSProp, lr 1e-3 | **0.083** | 0.010 | 0.096 | 0.970 |
| Adam, lr 1e-3 | 0.155 | 0.015 | 0.098 | 0.970 |
| AdamW, lr 1e-3, wd 0.01 | 0.156 | 0.016 | 0.099 | 0.970 |
| Adam, lr **0.1** (too high) | 2.148 | 1.557 | 1.595 | 0.382 |

What this shows:

- **Plain SGD with a small learning rate barely learns** in 20 epochs. Raising its learning rate 10× fixes most of it.
- **Momentum** gives SGD at `lr = 0.01` the speed of SGD at `lr = 0.1`.
- **Adaptive optimizers** (RMSProp, Adam, AdamW) learn much faster early and reach the best validation scores here.
- **Adam with a learning rate 100× too high fails**, even though Adam is called "robust". The learning rate still matters most.
- AdamW and Adam are almost identical here because `wd = 0.01` is light and the dataset is easy.

> On large vision tasks, well-tuned SGD with momentum and a schedule often matches or beats Adam on final accuracy. For transformers, AdamW is standard. Don't over-generalize from one small experiment, including this one.

---

## 7. Learning rate: the most important hyperparameter 🔴

| Too small | Just right | Too large |
|---|---|---|
| Loss falls very slowly | Steady fall | Loss bounces, rises, or becomes `nan` |

```text
loss │\                             ╱╲  ╱╲  too large
     │ \___ too small ‾‾‾‾‾‾‾‾‾‾   ╱  ╲╱
     │  \
     │   \_______ just right
     └────────────────────── steps
```

### Finding it

1. **LR range test (learning-rate finder):** increase the learning rate exponentially over a few hundred steps, from about 1e-6 to 1, and plot the loss. Pick a value roughly **10× below** where the loss starts to blow up. Week 20 does this on the makemore model.
2. **Grid on a log scale:** try 1e-4, 3e-4, 1e-3, 3e-3, 1e-2 for a few epochs each.
3. **Start from known defaults:** Adam 1e-3 or 3e-4, SGD with momentum 0.1 (with BatchNorm) or 0.01.

When you change the batch size a lot, the best learning rate usually changes too: larger batches often tolerate larger learning rates.

---

## 8. Learning-rate schedules and warmup 🔴

Large steps early to make progress, smaller steps later to settle into a minimum.

| Schedule | Shape | PyTorch |
|---|---|---|
| **Step decay** | Drop by 10× at set epochs | `StepLR(opt, step_size=30, gamma=0.1)` |
| **Exponential** | Multiply by `γ` each epoch | `ExponentialLR(opt, gamma=0.95)` |
| **Cosine** | Smooth curve from max to near 0 | `CosineAnnealingLR(opt, T_max=epochs)` |
| **One-cycle** | Warm up, then cosine down | `OneCycleLR(opt, max_lr, total_steps)` |
| **Reduce on plateau** | Drop when validation stops improving | `ReduceLROnPlateau(opt, factor=0.1, patience=5)` |
| **Linear warmup + decay** | Ramp up, then decay | `LambdaLR` with your own function |

### Warmup

Start with a tiny learning rate and ramp up over the first few hundred or thousand steps. At the start, Adam's moment estimates are unreliable and weights are random, so large steps can throw training off course. Warmup is standard for transformers.

```python
warmup_steps = 10
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup_steps))
# lr multiplier at steps 0, 4, 9, 20: 0.1, 0.5, 1.0, 1.0
```

### One-cycle in numbers

```python
opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=100)
# learning rate at steps 0, 10, 30, 60, 99: 0.004, 0.030, 0.100, 0.059, ~0.0
```

It rises for the first 30% of steps, then falls to almost zero.

### Per step or per epoch?

| Called | Schedules |
|---|---|
| Once per **epoch** (after the epoch loop) | `StepLR`, `CosineAnnealingLR` with `T_max=epochs` |
| Once per **step** (after `optimizer.step()`) | `OneCycleLR`, warmup with `LambdaLR` over steps |
| With a metric | `ReduceLROnPlateau.step(val_loss)` |

Calling a per-step schedule once per epoch (or the reverse) is a common silent bug.

### An honest result

SGD with momentum at `lr = 0.1`, 20 epochs:

| Schedule | Final val loss | Final val acc |
|---|:-:|:-:|
| Constant | 0.069 | 0.981 |
| Cosine decay | 0.076 | 0.978 |

Here cosine decay was **slightly worse**, well within noise. On an easy problem with few epochs, a good constant learning rate is already enough. Schedules pay off most on long training runs and large models, where they are close to universal.

---

## 9. Weight initialization 🟡

The starting weights decide whether signals survive the trip through many layers.

### All zeros: the symmetry problem

If every weight starts at 0, every neuron in a layer computes the same output and gets the same gradient, so they stay identical forever. The network behaves like one neuron per layer.

| Init (3 layers, SGD lr 0.05, 15 epochs) | Final val acc |
|---|:-:|
| All zeros | **0.102** (random guessing) |
| PyTorch default | 0.828 |
| **He (Kaiming) normal** | **0.969** |

### Scale matters

Each layer multiplies the signal. If weights are slightly too big, activations grow layer after layer (**explode**). Slightly too small, and they shrink to zero (**vanish**). Gradients do the same on the way back (Week 20 measures this).

| Init | Weight std | Designed for |
|---|---|---|
| **Xavier / Glorot** | `sqrt(2 / (fan_in + fan_out))` | tanh, sigmoid |
| **He / Kaiming** | `sqrt(2 / fan_in)` | **ReLU** (the 2 makes up for ReLU zeroing half the inputs) |
| PyTorch `nn.Linear` default | Uniform, about `1 / sqrt(3·fan_in)` std | A safe general choice, but smaller than He |

```python
for m in model.modules():
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        nn.init.zeros_(m.bias)
```

PyTorch's default was much slower here than He initialization, because it is a little too small for a ReLU network trained with plain SGD. With Adam, or with normalization layers, initialization matters much less: that is one reason normalization layers became standard.

### Output layer tip

Initialize the last layer's weights **small** (for example ×0.01) so the first predictions are close to uniform and the initial loss is close to `ln(n_classes)`. Week 20's makemore model does this.

---

## 10. Batch normalization 🔴

### The idea

Normalize each feature **across the batch** to mean 0 and variance 1, then let the network rescale it with two learned parameters `γ` (scale) and `β` (shift):

```text
μ_B, σ²_B = mean and variance of the feature over the batch
x̂ = (x − μ_B) / sqrt(σ²_B + ε)
y = γ · x̂ + β
```

Usually placed after a linear (or convolutional) layer and before the activation.

### Why it helps

| Benefit | Detail |
|---|---|
| Faster, more stable training | Activations stay in a healthy range layer after layer |
| Higher learning rates work | Less sensitivity to weight scale and initialization |
| Mild regularization | Batch statistics add noise |
| Makes deep plain networks trainable | See below |

A **6-layer** MLP trained with plain SGD (`lr = 0.05`, 15 epochs):

| Normalization | Train loss after 5 epochs | Final val acc |
|---|:-:|:-:|
| None | 2.302 (not learning) | **0.133** |
| **BatchNorm** | 0.018 | **0.983** |
| LayerNorm | 0.121 | 0.983 |

Without normalization, the deep network didn't learn at all with this setup. With either normalization layer, it reached 98%.

### Train vs eval behavior

| Mode | Statistics used |
|---|---|
| `model.train()` | The current batch's mean and variance, and running averages are updated |
| `model.eval()` | The **running averages** saved during training |

```python
bn = nn.BatchNorm1d(3)
x = torch.randn(8, 3) * 5 + 10          # features with mean about 10
bn.train(); out_train = bn(x)            # mean of each output column ≈ 0
bn.eval();  out_eval = bn(x)             # uses running stats, mean ≈ [5.3, 6.7, 5.4]
print(bn.running_mean)                   # ≈ [0.96, 1.06, 0.86] after a single batch
```

After one batch the running mean has moved only 10% of the way (`momentum=0.1`) from 0 toward about 10. In eval mode, the outputs are far from normalized. This is why a BatchNorm model must see many training batches before its eval mode works, and why forgetting `model.eval()` changes predictions.

### Weaknesses

- Breaks with **tiny batches** (statistics are too noisy): fewer than about 16 examples per batch is risky.
- Behaves differently in training and inference, which causes subtle bugs.
- Awkward for sequences of varying length. Transformers use LayerNorm instead.

---

## 11. Layer normalization 🔴

Normalize across the **features of each single example**, not across the batch:

```text
BatchNorm: for each feature, statistics over the batch      (column-wise)
LayerNorm: for each example, statistics over its features   (row-wise)
```

```text
          features →
batch  ┌───────────────┐
  ↓    │ x x x x x x x │ ← LayerNorm normalizes each row
       │ x x x x x x x │
       └───────────────┘
         ↑ BatchNorm normalizes each column
```

| | BatchNorm | LayerNorm |
|---|---|---|
| Statistics over | The batch | Each example's features |
| Depends on batch size | Yes | **No** |
| Same in train and eval | No | **Yes** |
| Standard in | CNNs | **Transformers, RNNs** |

```python
nn.LayerNorm(256)       # normalized_shape = number of features
```

**RMSNorm** 🟢 skips the mean subtraction and only rescales by the root mean square. It is slightly cheaper and used in many modern language models (Llama).

---

## 12. Dropout 🔴

### The idea

During training, randomly set each activation to 0 with probability `p`, and scale the survivors by `1 / (1 − p)` so the expected value is unchanged. At evaluation, do nothing.

```python
drop = nn.Dropout(0.5)
x = torch.ones(1, 10)
drop.train(); print(drop(x))     # e.g. [0, 0, 2, 0, 0, 0, 2, 2, 0, 2]: survivors scaled to 2
drop.eval();  print(drop(x))     # [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]: unchanged
```

### Why it works

- Neurons can't rely on any single partner, so they learn more robust, redundant features.
- It acts like training a huge ensemble of thinner networks and averaging them.

### Typical values

| Where | `p` |
|---|---|
| Fully connected hidden layers | 0.2–0.5 |
| Transformers (attention and residuals) | 0.0–0.1 |
| Input layer | 0–0.2 |
| Small data, big model | Higher |

Dropout slows training (noisier gradients), so you may need more epochs.

---

## 13. Other regularizers 🟡

### Regularization results (only 300 training images, 100 epochs, AdamW lr 1e-3)

| Setup | Final train loss | Final val loss | Best val acc |
|---|:-:|:-:|:-:|
| No regularization | 0.0007 | 0.262 | 0.952 |
| Dropout 0.5 | 0.0018 | **0.158** | 0.957 |
| Weight decay 0.1 | 0.0012 | 0.241 | 0.950 |
| Dropout 0.5 + weight decay 0.1 | 0.0027 | **0.158** | **0.959** |

- All models memorize the 300 images (train loss near 0).
- **Dropout cut the validation loss by about 40%**, so the predictions are much better calibrated, although accuracy rose only slightly.
- Weight decay helped little at this strength on this problem. Its effect depends a lot on the value and the training length. Tune it rather than assuming.

### The full toolbox

| Method | Idea |
|---|---|
| **More data** | The most reliable fix for overfitting |
| **Data augmentation** | Create varied copies (flip, crop, rotate images). Month 6 |
| **Early stopping** | Keep the best validation checkpoint (Week 18) |
| **Weight decay** | Penalize large weights |
| **Dropout** | Randomly drop activations |
| **Label smoothing** | Train toward 0.9 / 0.1 instead of 1 / 0: `nn.CrossEntropyLoss(label_smoothing=0.1)` |
| **Smaller model** | Fewer parameters |
| **Gradient clipping** | Stability more than regularization (Week 20) |

---

## 14. Batch size 🟡

| Small batches (8–64) | Large batches (512–8192) |
|---|---|
| Noisy gradients (can help generalization) | Smooth gradients |
| More updates per epoch | Fewer updates per epoch |
| Less memory | More memory, better hardware use |
| Slower per epoch on GPUs | Faster per epoch |
| Smaller learning rate | Often a larger learning rate (with warmup) |

A common rule of thumb: when you multiply the batch size by `k`, try multiplying the learning rate by about `k` (for SGD) or `√k` (for Adam), and add warmup. Treat these as starting points to tune, not laws.

**Gradient accumulation** simulates a large batch on small hardware: run several small batches, call `loss.backward()` on each (gradients add up), and call `optimizer.step()` only every `k` batches. Divide each loss by `k` so the result is an average.

---

## 15. Mixed precision 🟡

Use 16-bit numbers for most of the computation: about half the memory and much faster on modern GPUs.

| Type | Bits | Range | Notes |
|---|:-:|---|---|
| `float32` | 32 | Large | Default |
| `float16` | 16 | Small (overflows past about 65,000) | Needs **loss scaling** to avoid gradients rounding to 0 |
| `bfloat16` | 16 | Same range as float32, less precision | Usually no loss scaling needed. Preferred on new hardware |

```python
# GPU with float16
scaler = torch.amp.GradScaler("cuda")
for xb, yb in train_dl:
    xb, yb = xb.cuda(), yb.cuda()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        loss = loss_fn(model(xb), yb)
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

# CPU (or modern GPUs) with bfloat16, no scaler
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    out = model(xb)          # out.dtype is torch.bfloat16
```

`autocast` runs matrix multiplications in 16-bit but keeps sensitive operations (sums, softmax, losses) in 32-bit. The weights stay in float32. Only the CPU bfloat16 line was run for these notes; the GPU snippet needs a CUDA machine.

---

## 16. A default recipe 🔴

When starting a new problem with an MLP or small network:

```text
1. Optimizer: AdamW, lr = 1e-3 (or 3e-4), weight_decay = 0.01
2. Init: PyTorch defaults (He if you use plain SGD on a deep ReLU net)
3. Normalization: BatchNorm for MLPs/CNNs, LayerNorm for sequences/transformers
4. Activation: ReLU (GELU in transformers)
5. Schedule: short warmup + cosine decay for long runs; constant is fine for quick tests
6. Regularization: dropout 0.1–0.3 if the train/val gap is large; early stopping always
7. Batch size: 64–256
8. Sanity checks first (Week 18): initial loss ≈ ln(C), overfit one batch
9. Then tune: learning rate first, then model size, then regularization
```

---

## 17. Deliverable: experiment comparison notebook

**Goal:** a notebook of controlled experiments on one fixed model and dataset, with plots and conclusions.

### Setup

Use MNIST or Fashion-MNIST with your Week 18 `train.py` functions, or the 8×8 digits for speed. Fix the seed, data split, epochs and model. Record train loss, validation loss and validation accuracy **per epoch**.

### Experiments

1. **Optimizers:** SGD, SGD + momentum, RMSProp, Adam, AdamW. **Tune the learning rate for each** on a small grid (`[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]`) and compare at their best values. Plot validation loss curves on one chart.
2. **Learning rate sweep:** for Adam, final validation accuracy against learning rate on a log axis. Mark where training diverges.
3. **Schedules:** constant vs step decay vs cosine vs one-cycle (with warmup), at the same peak learning rate. Plot the learning rate itself over time next to the loss.
4. **Initialization:** zeros vs default vs He, on a 6-layer ReLU MLP with plain SGD.
5. **Normalization:** none vs BatchNorm vs LayerNorm, on a 6-layer MLP, with SGD and with Adam.
6. **Regularization:** on a reduced training set (for example 2,000 MNIST images), compare none, dropout (0.2, 0.5), weight decay (1e-4, 1e-2, 1e-1), and early stopping. Plot train vs validation loss to show the overfitting gap shrinking.
7. **Batch size:** 16, 64, 256, 1024 at a fixed learning rate, then with the learning rate scaled. Report time per epoch too.
8. **Your Adam from scratch** vs `torch.optim.Adam`: plot both loss curves.
9. **Seeds:** rerun your two best configurations with 3 seeds each and report mean ± std.

### Results table template

| Experiment | Setting | Best val acc | Final val loss | Epoch of best | Time |
|---|---|:-:|:-:|:-:|:-:|
| Optimizer | AdamW lr 1e-3 | | | | |
| ... | | | | | |

### Conclusion (8–12 sentences)

- Which change helped the most? Which did nothing?
- Did any result contradict what you expected or what this note says?
- What is your default recipe now, and why?

### Deliverable checklist

- [ ] One fixed model, dataset, split and seed.
- [ ] Learning rate tuned per optimizer.
- [ ] Optimizer, schedule, initialization, normalization, regularization and batch-size experiments.
- [ ] Curves plotted (validation loss and accuracy per epoch).
- [ ] From-scratch Adam matches PyTorch's.
- [ ] Top configurations repeated across seeds.
- [ ] Results table and written conclusion.
- [ ] Pushed to GitHub.

---

## 18. Exercises

1. With 1,257 training examples and a batch size of 64, how many steps are in one epoch?
2. Momentum with β = 0.9: roughly how much larger is the effective step size than plain SGD?
3. Explain in one sentence why Adam divides by `√v̂`.
4. Why does Adam need bias correction in its first steps?
5. What is the difference between `Adam(weight_decay=0.01)` and `AdamW(weight_decay=0.01)`?
6. Your loss becomes `nan` after 50 steps. What is the first thing to try?
7. Why does initializing all weights to zero fail?
8. What is He initialization's standard deviation for a layer with 256 inputs?
9. Why does BatchNorm behave differently in training and evaluation?
10. Why do transformers use LayerNorm rather than BatchNorm?
11. Dropout with `p = 0.5` keeps an activation of 3.0. What value does it output during training?
12. You double the batch size. What might you change about the learning rate?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | `ceil(1257 / 64) = 20` |
| 2 | About `1 / (1 − 0.9) = 10×` |
| 3 | It gives each parameter its own step size: smaller steps where gradients are consistently large |
| 4 | `m` and `v` start at 0, so early estimates are biased toward 0 and steps would be too small |
| 5 | Adam adds the decay to the gradient, where it gets rescaled unevenly; AdamW applies it directly to the weights |
| 6 | Lower the learning rate (by about 10×), then check for `log(0)`, bad inputs and missing gradient clipping |
| 7 | All neurons in a layer compute the same thing and receive the same gradient, so they never become different |
| 8 | `sqrt(2/256) ≈ 0.088` |
| 9 | In training it uses the batch's statistics; in evaluation it uses running averages so single predictions don't depend on the batch |
| 10 | LayerNorm doesn't depend on batch size or sequence padding and behaves the same in training and inference |
| 11 | `3.0 / (1 − 0.5) = 6.0` |
| 12 | Try a somewhat larger learning rate (with warmup), then tune |

---

## 19. Common mistakes

| Mistake | Fix |
|---|---|
| Comparing optimizers at one shared learning rate | Tune the learning rate for each |
| `Adam(weight_decay=...)` for regularization | Use `AdamW` |
| Calling a per-step scheduler once per epoch | Match the scheduler to where you call `.step()` |
| No warmup for large models or large batches | Add linear warmup |
| Zero or huge initialization | PyTorch defaults or He/Xavier |
| BatchNorm with batch size 2–4 | Larger batches, or LayerNorm/GroupNorm |
| Forgetting `model.eval()` with BatchNorm or Dropout | Always switch modes |
| Dropout before the final output layer at a high rate | Keep it on hidden layers, moderate values |
| Drawing conclusions from one seed | Repeat close comparisons |
| Changing several things at once | One change per experiment |

---

## 20. Self-check

- [ ] I can explain SGD, momentum, RMSProp, Adam and AdamW, and write the Adam update.
- [ ] I can explain why AdamW exists.
- [ ] I can find a good learning rate and recognize too small and too large.
- [ ] I can use step, cosine, one-cycle and plateau schedules, and add warmup.
- [ ] I can explain the zero-init symmetry problem and He/Xavier initialization.
- [ ] I can explain BatchNorm, its train/eval difference, and when to use LayerNorm instead.
- [ ] I can explain dropout's scaling and where to use it.
- [ ] I know the other regularizers (augmentation, label smoothing, early stopping).
- [ ] I can explain the trade-offs of batch size and gradient accumulation.
- [ ] I can enable mixed precision.
- [ ] My experiment notebook is on GitHub.

### Quick quiz

1. Default optimizer for transformers? **AdamW.**
2. What does warmup do? **Starts with a small learning rate and ramps it up over the first steps.**
3. Which initialization suits ReLU? **He (Kaiming).**
4. Which normalization doesn't depend on the batch? **LayerNorm.**
5. What does dropout do at evaluation time? **Nothing (it is turned off).**

### 🎥 Parallel learning

- Andrej Karpathy, *Neural Networks: Zero to Hero*, lecture 4: "Building makemore Part 3: Activations & Gradients, BatchNorm".
- *Dive into Deep Learning* (d2l.ai), chapter 12 "Optimization Algorithms" and section 8.5 "Batch Normalization".
- Original papers (worth skimming): Adam (Kingma & Ba, 2014), Batch Normalization (Ioffe & Szegedy, 2015), Dropout (Srivastava et al., 2014), Decoupled Weight Decay / AdamW (Loshchilov & Hutter, 2017).

[⬅ Week 18](week-18-pytorch-fundamentals.md) · [Month 5 index](README.md) · [Next: Week 20 ➡](week-20-diagnosing-training-and-makemore.md)
