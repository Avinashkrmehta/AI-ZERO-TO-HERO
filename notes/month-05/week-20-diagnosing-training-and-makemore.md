# Week 20: Diagnosing Training and Building makemore

[⬅ Week 19](week-19-optimization-and-regularization.md) · [Month 5 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Month 6 ➡](../month-06/README.md)

> **Goal of this week:** learn to tell why a network isn't training (vanishing or exploding gradients, bad learning rates, dead or saturated neurons), and build your first language model: a character-level name generator following Karpathy's *makemore* lectures 2–4.
> **Time:** 10–14 hours · **Deliverable:** a character-level model (bigram, then MLP) with an experiment log.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

**Part A: Diagnosing training**

1. [The debugging mindset](#1-the-debugging-mindset-)
2. [Reading loss curves](#2-reading-loss-curves-)
3. [Vanishing and exploding gradients](#3-vanishing-and-exploding-gradients-)
4. [Saturated and dead neurons](#4-saturated-and-dead-neurons-)
5. [Gradient clipping](#5-gradient-clipping-)
6. [Tools to look inside: hooks, histograms, update ratios](#6-tools-to-look-inside-hooks-histograms-update-ratios-)
7. [Experiment tracking: TensorBoard and Weights & Biases](#7-experiment-tracking-tensorboard-and-weights--biases-)
8. [A troubleshooting checklist](#8-a-troubleshooting-checklist-)

**Part B: makemore, a character-level language model**

9. [What a language model is](#9-what-a-language-model-is-)
10. [The dataset and vocabulary](#10-the-dataset-and-vocabulary-)
11. [Model 1: bigram by counting](#11-model-1-bigram-by-counting-)
12. [Evaluating with negative log-likelihood](#12-evaluating-with-negative-log-likelihood-)
13. [Sampling new names](#13-sampling-new-names-)
14. [Model 2: bigram as a neural network](#14-model-2-bigram-as-a-neural-network-)
15. [Model 3: the MLP language model (Bengio et al. 2003)](#15-model-3-the-mlp-language-model-bengio-et-al-2003-)
16. [Finding the learning rate](#16-finding-the-learning-rate-)
17. [Train, dev and test splits](#17-train-dev-and-test-splits-)
18. [Improving the MLP](#18-improving-the-mlp-)
19. [TensorFlow and JAX (awareness)](#19-tensorflow-and-jax-)

**Part C: Practice**

20. [Deliverable: makemore with an experiment log](#20-deliverable-makemore-with-an-experiment-log)
21. [Exercises](#21-exercises)
22. [Common mistakes](#22-common-mistakes)
23. [Self-check](#23-self-check)
24. [Month 5 checkpoint](#24-month-5-checkpoint)

```python
import math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
```

---

# Part A: Diagnosing training

## 1. The debugging mindset 🔴

Neural network bugs rarely crash. The code runs, the loss goes down a little, and the result is just worse than it should be. So you need habits that **expose** problems.

| Habit | Why |
|---|---|
| Start small and simple | Fewer places for bugs to hide |
| Check the initial loss | Should be about `ln(n_classes)` (Week 18) |
| Overfit one batch first | Proves the model **can** learn |
| Change one thing at a time | Know what caused a change (Week 19) |
| Look at the data, predictions and gradients | Numbers hide surprises |
| Log every run | Compare runs instead of guessing |

---

## 2. Reading loss curves 🔴

| What you see | Likely cause | What to try |
|---|---|---|
| Loss flat from the start | LR far too low, dead network, bug (labels, missing `step()`) | Raise the LR, check gradients, overfit one batch |
| Loss falls, then explodes to `nan` | LR too high, no clipping, `log(0)` | Lower the LR, clip gradients, use built-in losses |
| Loss very noisy | LR too high or batch too small | Lower the LR or raise the batch size |
| Train ↓, validation ↓ then ↑ | **Overfitting** | More data, regularization, early stopping (Week 19) |
| Train and validation both high and flat | **Underfitting** | Bigger model, train longer, higher LR, check features |
| Validation better than train | Dropout active in training only, or easy validation set | Usually fine. Check the split |
| Sudden drops at fixed epochs | Step learning-rate schedule | Expected |
| A "hockey stick" first few steps | Bad initialization (initial loss too high) | Smaller last-layer init |

```text
  overfitting                      underfitting                too-high LR
loss│ val ╱                     loss│ ‾‾‾‾‾‾‾ val          loss│   ╱╲  ╱╲ nan
    │\__╱                           │ ‾‾‾‾‾‾‾ train            │  ╱  ╲╱
    │ \____ train                   │                          │ /
    └────── epochs                  └────── epochs             └────── steps
```

Plot loss on a **log scale** to see late progress, and **smooth** noisy step-level curves with a moving average.

---

## 3. Vanishing and exploding gradients 🔴

During backprop, the gradient is multiplied by each layer's local derivative on the way back. Across many layers, a factor slightly below 1 shrinks it toward 0 (**vanishing**), and a factor slightly above 1 blows it up (**exploding**).

```text
gradient at layer 1 ≈ (factor)^(depth) × gradient at the top
0.8²⁰ ≈ 0.01      1.2²⁰ ≈ 38      0.5²⁰ ≈ 0.000001
```

### Measured on a 20-layer network (width 64)

Gradient norm of the **first** and **last** hidden layer's weights after one backward pass:

| Network | First layer | Last layer | Verdict |
|---|:-:|:-:|---|
| Sigmoid, default init | 9.5e-19 | 8.3e-02 | **Vanishing**: the first layer gets essentially nothing |
| ReLU, PyTorch default init | 1.7e-09 | 3.1e-02 | Vanishing (default init is too small for 20 ReLU layers) |
| ReLU, weights std 0.5 | 6.2e+16 | 5.2e+17 | **Exploding** |
| ReLU, **He init** (std `sqrt(2/64)`) | 8.8e-02 | 3.4e-01 | ✅ Healthy |

```python
def first_last_grad_norm(act, depth=20, init_std=None):
    layers = []
    for _ in range(depth):
        lin = nn.Linear(64, 64)
        if init_std is not None:
            nn.init.normal_(lin.weight, 0, init_std)
            nn.init.zeros_(lin.bias)
        layers += [lin, act()]
    model = nn.Sequential(*layers, nn.Linear(64, 1))
    loss = model(torch.randn(128, 64)).pow(2).mean()
    loss.backward()
    linears = [m for m in model if isinstance(m, nn.Linear)]
    return linears[0].weight.grad.norm().item(), linears[-2].weight.grad.norm().item()

torch.manual_seed(0)
print(first_last_grad_norm(nn.Sigmoid))
print(first_last_grad_norm(nn.ReLU, init_std=math.sqrt(2 / 64)))
```

Why sigmoid vanishes: its derivative is at most **0.25**, so twenty layers multiply the gradient by at most `0.25²⁰ ≈ 10⁻¹²`.

### Fixes

| Problem | Fixes |
|---|---|
| Vanishing | ReLU/GELU instead of sigmoid/tanh, He init, normalization layers, **residual connections** (Month 6), LSTMs/GRUs for sequences |
| Exploding | Lower LR, proper init, normalization, **gradient clipping** |

---

## 4. Saturated and dead neurons 🔴

### Saturated tanh/sigmoid

When inputs to tanh are large, outputs sit at ±1 where the slope is almost 0. Those neurons barely learn.

```python
torch.manual_seed(0)
h = torch.randn(1000, 100)
for std in [1.0, (5 / 3) / math.sqrt(100)]:           # naive vs "Kaiming for tanh"
    a = torch.tanh(h @ (torch.randn(100, 100) * std))
    print(f"std {std:.3f}: saturated fraction {(a.abs() > 0.97).float().mean():.3f}")
# std 1.000: 0.833   ← 83% of activations are stuck near ±1
# std 0.167: 0.206
```

`5/3` is PyTorch's recommended **gain** for tanh: `nn.init.calculate_gain("tanh")`.

### Dead ReLUs

A ReLU neuron whose input is negative for every example outputs 0 and gets 0 gradient forever. Causes: a too-high learning rate knocked its bias very negative, or bad initialization.

| Check | How |
|---|---|
| Fraction of saturated tanh units | `(a.abs() > 0.97).float().mean()` |
| Dead ReLU units | Units whose output is 0 for **every** example in a big batch |
| Histogram of activations per layer | Should look spread out, not piled at the edges or at 0 |

Fixes: better initialization, normalization layers, lower learning rate, Leaky ReLU or GELU.

---

## 5. Gradient clipping 🔴

If the **total** gradient norm is larger than a threshold, scale all gradients down so the norm equals the threshold. The direction is kept, only the size is limited.

```python
loss.backward()
total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

```python
p = torch.nn.Parameter(torch.ones(3))
(p * 100).sum().backward()                      # gradient [100, 100, 100], norm 173.2
before = torch.nn.utils.clip_grad_norm_([p], max_norm=1.0)
print(before.item(), p.grad.norm().item())      # 173.21  1.0
```

- `clip_grad_norm_` **returns the norm before clipping**. Log it: sudden spikes warn of instability.
- Typical `max_norm`: 0.5–5. Transformers usually use 1.0.
- Essential for RNNs and transformers. Call it **after** `backward()` and **before** `step()`.

---

## 6. Tools to look inside: hooks, histograms, update ratios 🟡

### Gradient norms per layer

```python
for name, p in model.named_parameters():
    if p.grad is not None:
        print(f"{name:<20} grad norm {p.grad.norm():.2e}   weight norm {p.norm():.2e}")
```

### Update-to-data ratio (from Karpathy's lecture)

How big is each update compared with the weight itself?

```text
ratio = (lr × grad).std() / weight.std()
```

A healthy value is roughly **1e-3** (log10 ≈ −3). Much smaller: learning too slowly. Much larger (1e-1): the weights are being thrown around. Plot it per layer over training.

```python
ratios = {}
with torch.no_grad():
    for name, p in model.named_parameters():
        if p.ndim == 2 and p.grad is not None:
            ratios[name] = ((lr * p.grad).std() / p.std()).log10().item()
```

### Forward hooks: capture activations without changing the model

```python
activations = {}

def save_output(name):
    def hook(module, inputs, output):
        activations[name] = output.detach()
    return hook

for i, layer in enumerate(model):
    if isinstance(layer, nn.Tanh):
        layer.register_forward_hook(save_output(f"tanh_{i}"))

model(xb)
for name, a in activations.items():
    plt.hist(a.flatten().numpy(), bins=50, alpha=0.5, label=name)
plt.legend(); plt.title("Activation histograms"); plt.show()
```

`register_full_backward_hook` does the same for gradients.

---

## 7. Experiment tracking: TensorBoard and Weights & Biases 🟡

After a dozen runs you won't remember which settings produced which curve. Track them.

### TensorBoard (free, local)

```python
# pip install tensorboard
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(log_dir="runs/adamw_lr1e-3")
for epoch in range(epochs):
    # ... train ...
    writer.add_scalar("loss/train", train_loss, epoch)
    writer.add_scalar("loss/val", val_loss, epoch)
    writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
    for name, p in model.named_parameters():
        writer.add_histogram(f"weights/{name}", p, epoch)
writer.close()
```

```bat
tensorboard --logdir runs
```

Then open <http://localhost:6006>. Each subfolder of `runs/` appears as a separate run you can overlay.

### Weights & Biases (hosted, free tier)

```python
# pip install wandb ; wandb login
import wandb
wandb.init(project="makemore", config={"lr": 0.1, "n_hidden": 200, "n_embd": 10})
for step in range(steps):
    # ... train ...
    wandb.log({"train_loss": loss.item(), "lr": lr})
wandb.finish()
```

| | TensorBoard | Weights & Biases |
|---|---|---|
| Where | Your machine | Cloud dashboard |
| Setup | One install | Install + account |
| Comparing many runs | OK | Excellent (tables, filters, sweeps) |
| Sharing | Manual | A link |

Neither was installed when these notes were checked, so these snippets are untested. A simple **CSV or JSON log** (like `history.json` in Week 18) is fine when you're starting out.

### What to record for every run

Config (all hyperparameters, seed, data version), code version (git commit), metrics per step or epoch, final scores, runtime, and a one-line note on **why** you ran it.

---

## 8. A troubleshooting checklist 🔴

```text
□ Data: inputs and labels line up? Normalized? Plotted a few examples?
□ Shapes: logits (B, C), labels (B,) int64?
□ Loss: right loss? raw logits (no double softmax)?
□ Initial loss ≈ ln(C)?
□ Can it overfit one batch?
□ zero_grad → backward → (clip) → step, in that order, every step?
□ model.train() for training, model.eval() + no_grad() for evaluation?
□ Learning rate: tried 10× higher and 10× lower?
□ Gradients: any layer with tiny or huge norms? any nan?
□ Activations: saturated or dead units?
□ Scheduler stepped at the right frequency?
□ Compared against a simple baseline?
```

---

# Part B: makemore, a character-level language model

This part follows Andrej Karpathy's *makemore* lectures (Neural Networks: Zero to Hero, lectures 2–3). Watch the videos alongside these notes and type everything yourself.

## 9. What a language model is 🔴

A **language model** assigns probabilities to sequences of tokens. Using the chain rule of probability (Month 2, Week 7):

```text
P(e, m, m, a, <end>) = P(e) · P(m | e) · P(m | e, m) · P(a | e, m, m) · P(<end> | e, m, m, a)
```

So all it needs is: **given the context so far, predict a probability distribution over the next token.**

| Model | Context it sees |
|---|---|
| **Bigram** | Only the previous character |
| n-gram | The previous `n − 1` characters (by counting) |
| **MLP (Bengio 2003)** | A fixed window of previous characters, through learned embeddings |
| RNN / LSTM 🟢 | Everything so far, through a hidden state |
| **Transformer** (Month 7) | Everything so far, through attention |

GPT works on exactly the same principle, at the level of subword tokens and with billions of parameters. This week you build the small version.

---

## 10. The dataset and vocabulary 🔴

`names.txt` has 32,033 first names, one per line.

```python
import urllib.request, os
if not os.path.exists("names.txt"):
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt", "names.txt")

words = open("names.txt").read().splitlines()
print(len(words), words[:5])                                   # 32033 ['emma', 'olivia', 'ava', 'isabella', 'sophia']
print(min(len(w) for w in words), max(len(w) for w in words))  # 2 15
```

### Vocabulary

26 lowercase letters plus one special token `.` that marks both the **start** and the **end** of a name:

```python
chars = sorted(set("".join(words)))
stoi = {s: i + 1 for i, s in enumerate(chars)}    # 'a' → 1, ..., 'z' → 26
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}
print(len(stoi))                                    # 27
```

"emma" becomes the training pairs `.→e, e→m, m→m, m→a, a→.`. That's 5 examples from one 4-letter name. The whole file gives **228,146** character pairs.

---

## 11. Model 1: bigram by counting 🔴

Count how often each character follows each other character, in a `27 × 27` table:

```python
N = torch.zeros((27, 27), dtype=torch.int32)
for w in words:
    chs = ["."] + list(w) + ["."]
    for c1, c2 in zip(chs, chs[1:]):
        N[stoi[c1], stoi[c2]] += 1
```

The most common pairs:

| Pair | Count | Meaning |
|---|:-:|---|
| `n.` | 6,763 | Names often end in "n" |
| `a.` | 6,640 | ...or in "a" |
| `an` | 5,438 | "an" is common inside names |
| `.a` | 4,410 | Many names start with "a" |
| `e.` | 3,983 | Or end in "e" |

Turn counts into probabilities by normalizing each row:

```python
P = (N + 1).float()                  # +1 = smoothing, so nothing has probability 0
P /= P.sum(dim=1, keepdim=True)      # each row now sums to 1
```

`keepdim=True` keeps `P.sum(1)` as shape `(27, 1)` so broadcasting divides each **row** by its own sum (Month 1, Week 3). With `keepdim=False` the shape would be `(27,)` and broadcasting would divide each **column** instead. It is a silent bug: the code runs and the probabilities are wrong.

Visualize `N` as a heatmap (`plt.imshow(N)`), labeling each cell with its pair and count, like Karpathy does.

---

## 12. Evaluating with negative log-likelihood 🔴

How good is the model? Use **the average negative log-likelihood** of the training pairs (Month 2, Week 8: maximum likelihood):

```text
NLL = −(1/n) Σ log P(next char | previous char)
```

```python
log_likelihood, n = 0.0, 0
for w in words:
    chs = ["."] + list(w) + ["."]
    for c1, c2 in zip(chs, chs[1:]):
        log_likelihood += torch.log(P[stoi[c1], stoi[c2]])
        n += 1
print(f"{-log_likelihood / n:.4f}")      # 2.4544
```

| Model | Average NLL |
|---|:-:|
| Uniform guessing (`ln 27`) | 3.2958 |
| **Bigram counts** | **2.4544** |

Lower is better. NLL is exactly the **cross-entropy loss** you'll train neural networks with. `exp(2.4544) ≈ 11.6` is the **perplexity**: the model is as unsure as choosing among about 12 characters each time.

### Why smoothing

Without `+1`, a pair that never appears (like `jq`) has probability 0, and a name containing it gets `log 0 = −∞`, an infinite loss. Smoothing is the same idea as Laplace smoothing in Naive Bayes (Month 4, Week 13).

---

## 13. Sampling new names 🔴

Start at `.`, sample the next character from its row of `P`, repeat until `.` is drawn again:

```python
g = torch.Generator().manual_seed(2147483647)
for _ in range(5):
    out, ix = [], 0
    while True:
        ix = torch.multinomial(P[ix], num_samples=1, replacement=True, generator=g).item()
        if ix == 0:
            break
        out.append(itos[ix])
    print("".join(out))
```

```text
cexze
momasurailezitynn
konimittain
llayn
ka
```

These are the same samples as in Karpathy's lecture (same seed). They look name-ish but bad: the model only remembers **one** previous character.

---

## 14. Model 2: bigram as a neural network 🔴

Rebuild the same model as a neural network trained with gradient descent. That framework scales; counting doesn't.

```python
# training pairs as tensors
xs, ys = [], []
for w in words:
    chs = ["."] + list(w) + ["."]
    for c1, c2 in zip(chs, chs[1:]):
        xs.append(stoi[c1]); ys.append(stoi[c2])
xs, ys = torch.tensor(xs), torch.tensor(ys)

g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27, 27), generator=g, requires_grad=True)

for step in range(100):
    x_onehot = F.one_hot(xs, num_classes=27).float()       # (228146, 27)
    logits = x_onehot @ W                                  # (228146, 27): log-counts
    loss = F.cross_entropy(logits, ys) + 0.01 * (W ** 2).mean()   # + regularization
    W.grad = None
    loss.backward()
    W.data += -50 * W.grad
# loss: 3.7686 at step 0 → 2.4901 after 100 steps
```

### What's going on

- One-hot times `W` just **selects a row** of `W`. So `W` plays the role of the log-count table.
- Softmax of that row gives the same kind of probabilities as the counting model.
- With more steps it approaches the counting model's 2.454. The regularization term keeps it slightly above (Karpathy's lecture ends near 2.48).
- The `0.01 · mean(W²)` term is L2 regularization. It pulls `W` toward 0, making predictions more uniform, which has the same effect as adding counts for smoothing.

The two approaches give the same model. The gradient approach can be extended to longer contexts and bigger networks.

---

## 15. Model 3: the MLP language model (Bengio et al. 2003) 🔴

### The idea

Use the **previous 3 characters** as context. Map each character to a learned **embedding** vector, concatenate them, and pass them through a hidden layer to predict the next character.

```text
context:  ". . e"   →  indices [0, 0, 5]
              │
     embedding table C  (27 × 10): each character → a 10-dim vector
              │
     concatenate → 30 numbers
              │
     hidden layer: tanh(x @ W1 + b1)    (30 → 200)
              │
     output layer: h @ W2 + b2          (200 → 27 logits)
              │
     softmax → probability of each next character
```

**Embeddings** let similar characters (vowels, for example) end up close together, so knowledge about one transfers to others. The same idea powers word embeddings (Month 6) and token embeddings in transformers (Month 7).

### Building the dataset with a context window

```python
block_size = 3      # how many previous characters the model sees

def build_dataset(words):
    X, Y = [], []
    for w in words:
        context = [0] * block_size          # start with "..."
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]    # slide the window
    return torch.tensor(X), torch.tensor(Y)
```

"emma" becomes:

| Context | Target |
|---|---|
| `...` | e |
| `..e` | m |
| `.em` | m |
| `emm` | a |
| `mma` | . |

### Splits

```python
random.seed(42)
random.shuffle(words)
n1, n2 = int(0.8 * len(words)), int(0.9 * len(words))
X_tr, Y_tr = build_dataset(words[:n1])        # 182,625 examples
X_dev, Y_dev = build_dataset(words[n1:n2])    #  22,655
X_te, Y_te = build_dataset(words[n2:])        #  22,866
```

### Parameters (with good initialization)

```python
g = torch.Generator().manual_seed(2147483647)
n_embd, n_hidden = 10, 200

C = torch.randn((27, n_embd), generator=g)
W1 = torch.randn((n_embd * block_size, n_hidden), generator=g) * (5 / 3) / (n_embd * block_size) ** 0.5
b1 = torch.randn(n_hidden, generator=g) * 0.01
W2 = torch.randn((n_hidden, 27), generator=g) * 0.01       # small → near-uniform first predictions
b2 = torch.zeros(27)
parameters = [C, W1, b1, W2, b2]
for p in parameters:
    p.requires_grad = True
print(sum(p.nelement() for p in parameters))                # 11,897
```

The scaling follows section 4: `W1` uses the tanh gain `5/3` divided by `√fan_in`, so the hidden layer doesn't saturate, and `W2` is tiny so the **initial loss is 3.29**, almost exactly `ln 27 = 3.2958`. With naive `torch.randn` initialization the initial loss is far higher (Karpathy shows about 27), and the first part of training is wasted squashing it down.

### Training with mini-batches

```python
for i in range(60_000):
    ix = torch.randint(0, X_tr.shape[0], (32,), generator=g)     # random mini-batch of 32
    emb = C[X_tr[ix]]                                             # (32, 3, 10)
    h = torch.tanh(emb.view(-1, n_embd * block_size) @ W1 + b1)   # (32, 200)
    logits = h @ W2 + b2                                          # (32, 27)
    loss = F.cross_entropy(logits, Y_tr[ix])

    for p in parameters:
        p.grad = None
    loss.backward()

    lr = 0.1 if i < 40_000 else 0.01                               # step decay
    for p in parameters:
        p.data += -lr * p.grad
```

`C[X_tr[ix]]` is **fancy indexing**: it looks up the embeddings for all 32 × 3 characters at once, giving shape `(32, 3, 10)`. `.view(-1, 30)` concatenates each example's three embeddings.

### Evaluate on full splits

```python
@torch.no_grad()
def split_loss(X, Y):
    h = torch.tanh(C[X].view(-1, n_embd * block_size) @ W1 + b1)
    return F.cross_entropy(h @ W2 + b2, Y).item()

print(split_loss(X_tr, Y_tr), split_loss(X_dev, Y_dev), split_loss(X_te, Y_te))
```

| Model | Train | Dev | Test |
|---|:-:|:-:|:-:|
| Bigram (counts, all data) | 2.454 | – | – |
| **MLP, 3-char context** (60,000 steps, about 90 s on a CPU) | **2.077** | **2.122** | **2.117** |

Train and dev are close, so the model is **underfitting** slightly: a bigger model or longer training should help (section 18). Karpathy reaches about 2.1–2.2 on dev with similar settings, and later lectures push it below 2.0.

### Sample from the MLP

```python
g = torch.Generator().manual_seed(2147483647 + 10)
for _ in range(8):
    context, out = [0] * block_size, []
    while True:
        h = torch.tanh(C[torch.tensor([context])].view(1, -1) @ W1 + b1)
        probs = F.softmax(h @ W2 + b2, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        context = context[1:] + [ix]
        if ix == 0:
            break
        out.append(itos[ix])
    print("".join(out))
```

```text
carmahzamilli   khi   milialaty   skanden   jazonte   deliah   jareei   nellara
```

Much more name-like than the bigram samples ("deliah", "nellara", "skanden"). Your output will differ if anything about the run differs.

---

## 16. Finding the learning rate 🔴

Karpathy's method: try learning rates spaced exponentially from 0.001 to 1, **one per step**, and plot the loss against the learning rate.

```python
lre = torch.linspace(-3, 0, 1000)
lrs = 10 ** lre                       # 0.001 → 1, evenly spaced on a log scale
lri, lossi = [], []
for i in range(1000):
    # ... forward and backward on a mini-batch, as above ...
    for p in parameters:
        p.data += -lrs[i] * p.grad
    lri.append(lre[i].item()); lossi.append(loss.item())

plt.plot(lri, lossi); plt.xlabel("log10(learning rate)"); plt.ylabel("loss"); plt.show()
```

The loss falls as the learning rate grows, reaches a low point, and then becomes unstable. Choose a learning rate a bit **below** the low point. In a quick 300-step version of this test (freshly initialized network, moving-average smoothing), the best region was around **0.1–0.14**, which supports `lr = 0.1` used above. The exact value is noisy; look for the region, not a precise number.

---

## 17. Train, dev and test splits 🔴

| Split | Share | Use |
|---|:-:|---|
| **Train** | 80% | Fit the parameters |
| **Dev** (validation) | 10% | Tune hyperparameters: embedding size, hidden size, learning rate, context length |
| **Test** | 10% | Report **once**, at the end |

Same rules as Month 3, Week 9. If train loss is much lower than dev loss, you're overfitting. If they're about equal and both high, the model is too small: scale it up.

---

## 18. Improving the MLP 🟡

Run each as a separate experiment and record the dev loss:

| Change | Expected effect |
|---|---|
| Hidden size 200 → 300 or 500 | Lower loss until it starts to overfit |
| Embedding size 10 → 20 or 30 | More expressive characters |
| Context length 3 → 5 or 8 | More history (more parameters in `W1`) |
| More steps, LR decay schedule | Lower loss |
| Batch size 32 → 64 or 128 | Smoother gradients |
| BatchNorm after the hidden layer | Karpathy lecture 4 |
| Visualize the 2-D embeddings (with `n_embd = 2`) | Vowels cluster together |

### Rewriting it with `nn.Module` 🟡

Once it works, rewrite the model in PyTorch style: `nn.Embedding(27, n_embd)`, `nn.Linear`, `nn.Tanh`, `torch.optim.AdamW`, your Week 18 training loop, and your Week 19 tricks. Comparing the two versions is a great exercise.

```python
class MLPLanguageModel(nn.Module):
    def __init__(self, vocab_size=27, block_size=3, n_embd=10, n_hidden=200):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, n_embd)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(block_size * n_embd, n_hidden), nn.Tanh(),
            nn.Linear(n_hidden, vocab_size),
        )

    def forward(self, idx):                       # idx: (B, block_size) int64
        return self.net(self.emb(idx))            # (B, vocab_size) logits
```

This class was not run for these notes; the hand-written version above was.

---

## 19. TensorFlow and JAX 🟢

| | PyTorch | TensorFlow / Keras | JAX |
|---|---|---|---|
| Style | Object-oriented, eager | Keras: high-level layers and `model.fit` | Functional: pure functions and transformations |
| Gradients | `loss.backward()` | `tf.GradientTape` | `jax.grad(loss_fn)` |
| Strengths | Research, flexibility, most new code | Mature deployment tools (TF Lite, TF Serving) | Speed with `jit`, large-scale TPU training |
| Learn now? | ✅ Yes | Read code when needed | Later, if you work with it |

The ideas (tensors, autograd, layers, optimizers, training loops) transfer directly.

---

# Part C: Practice

## 20. Deliverable: makemore with an experiment log

### Layout

```text
makemore/
├── names.txt
├── bigram.ipynb           ← counting model, NLL, sampling, neural bigram
├── mlp.ipynb              ← the Bengio MLP, LR finder, experiments
├── diagnostics.ipynb      ← gradient and activation experiments (Part A)
├── experiment_log.md
└── README.md
```

### `bigram.ipynb`

1. Load the data and build the vocabulary.
2. Count matrix and a labeled heatmap.
3. Probabilities with smoothing (check every row sums to 1).
4. NLL over the dataset: confirm about 2.454.
5. Sample 10 names.
6. Neural bigram: one-hot × `W`, cross-entropy, 200+ steps. Show it approaches the counting model's loss.
7. Show that removing the regularization term or the smoothing changes results, and explain why.

### `mlp.ipynb`

1. Build the context-window dataset and the 80/10/10 split.
2. Initialize as in section 15. Print the initial loss (≈ 3.29).
3. Train with mini-batches. Plot the training loss per step (smoothed) on a log scale.
4. Learning-rate finder plot.
5. Report train, dev and test loss.
6. Sample 20 names.
7. Run at least **5 experiments** from section 18, changing one thing each.
8. Train once with `n_embd = 2` and plot the 27 character embeddings as labeled points.
9. Rewrite the model with `nn.Module` and `AdamW`. Compare loss and code length.

### `diagnostics.ipynb`

1. The 20-layer gradient-norm table for sigmoid, ReLU default, too-large init and He init.
2. tanh saturation fractions for different init scales, with histograms.
3. In the makemore MLP, deliberately use naive initialization (`W2 = torch.randn(...)` with no scaling). Record the initial loss and the final dev loss compared with the good initialization.
4. Update-to-data ratios per layer over training.
5. Gradient clipping: log the gradient norm per step with and without clipping.

### `experiment_log.md`

| # | Date | Change | Train | Dev | Notes |
|:-:|---|---|:-:|:-:|---|
| 1 | | Baseline: block 3, emb 10, hidden 200, 60k steps | 2.077 | 2.122 | Slight underfitting |
| 2 | | hidden 300 | | | |
| 3 | | emb 20 | | | |
| 4 | | block 5 | | | |
| 5 | | 200k steps, decay at 100k | | | |

End with: **best configuration, test loss reported once, and three sample names you like.**

### Deliverable checklist

- [ ] Bigram counting model with NLL ≈ 2.454 and samples.
- [ ] Neural bigram converging toward the same loss.
- [ ] MLP with initial loss ≈ 3.29 and dev loss around 2.1–2.2.
- [ ] Learning-rate finder plot.
- [ ] Five or more logged experiments, one change each.
- [ ] 2-D embedding plot.
- [ ] `nn.Module` rewrite.
- [ ] Diagnostics notebook (gradient norms, saturation, bad init, update ratios, clipping).
- [ ] Test loss reported once, at the end.
- [ ] Pushed to GitHub.

---

## 21. Exercises

1. Validation loss starts rising at epoch 15 while training loss keeps falling. What's happening and what do you do?
2. Why does a 20-layer sigmoid network barely update its first layers?
3. What does `clip_grad_norm_` do to a gradient with norm 50 when `max_norm = 5`?
4. What healthy update-to-data ratio does Karpathy suggest?
5. How many training pairs does the name "ava" create for the bigram model? List them.
6. Why add 1 to every count before normalizing?
7. What is the NLL of a model that predicts every character with probability 1/27?
8. In `P /= P.sum(1, keepdim=True)`, what goes wrong without `keepdim=True`?
9. What does one-hot × `W` compute?
10. For `block_size = 3` and `n_embd = 10`, what shape is `C[X]` for a batch of 32? What does `.view(32, -1)` give?
11. Why initialize the output layer with tiny weights?
12. Train loss 2.08, dev loss 2.12. What would you try next?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | Overfitting. Use early stopping (keep the epoch-15 checkpoint), more regularization or more data |
| 2 | Sigmoid's derivative is at most 0.25, so the gradient shrinks by that factor (or more) per layer |
| 3 | Scales it by 5/50 = 0.1, giving norm 5, same direction |
| 4 | About 1e-3 (log10 ≈ −3) |
| 5 | 4: `.→a`, `a→v`, `v→a`, `a→.` |
| 6 | So unseen pairs get a small probability instead of 0, avoiding `log 0 = −∞` |
| 7 | `ln 27 ≈ 3.2958` |
| 8 | The sum has shape `(27,)` and broadcasting divides **columns** instead of rows. No error, wrong probabilities |
| 9 | It selects the row of `W` for that input character |
| 10 | `(32, 3, 10)`, then `(32, 30)` |
| 11 | So the first predictions are almost uniform and the initial loss is about `ln(vocab)`, not huge |
| 12 | They're close, so the model underfits: increase hidden or embedding size, context length, or training steps |

---

## 22. Common mistakes

| Mistake | Fix |
|---|---|
| Training for hours before sanity checks | Initial loss, overfit one batch, small run first |
| Sigmoid/tanh deep networks with naive init | ReLU/GELU, He init or tanh gain, normalization |
| Ignoring `nan` until the end | Check for `nan` and log the gradient norm every step |
| Clipping before `backward()` or after `step()` | `backward()` → clip → `step()` |
| Running dozens of experiments without logging | Record config and results every time |
| Forgetting the `.` start/end token | The model can't learn to start or stop names |
| `keepdim=False` when normalizing rows | Use `keepdim=True` |
| No smoothing in the bigram model | `+1` or regularization |
| Huge initial loss in the MLP | Scale the output layer down |
| Tuning on the test split | Use dev; test once |
| Comparing models trained for different numbers of steps | Fix the budget, or compare at equal steps |

---

## 23. Self-check

- [ ] I can diagnose common loss-curve shapes.
- [ ] I can measure and explain vanishing and exploding gradients.
- [ ] I can detect saturated tanh and dead ReLU units.
- [ ] I can use gradient clipping correctly.
- [ ] I can log runs with TensorBoard, W&B or a simple file.
- [ ] I can explain a language model through the chain rule of probability.
- [ ] I built the bigram model by counting and as a neural network.
- [ ] I can compute and interpret NLL and perplexity.
- [ ] I can sample from a model with `torch.multinomial`.
- [ ] I built the Bengio MLP with embeddings and a context window.
- [ ] I can find a learning rate with a range test.
- [ ] My makemore project and experiment log are on GitHub.

### Quick quiz

1. What does exploding gradient look like? **Gradient norms grow huge and the loss jumps or becomes `nan`.**
2. What does a language model predict? **A probability distribution over the next token given the context.**
3. The bigram counting model's NLL on names.txt? **About 2.454.**
4. What does an embedding table do? **Maps each token index to a learned vector.**
5. What should the initial loss be with 27 characters? **About `ln 27 ≈ 3.30`.**

### 🎥 Parallel learning

- Andrej Karpathy, *Neural Networks: Zero to Hero*: lecture 2 "makemore Part 1: bigrams", lecture 3 "makemore Part 2: MLP", lecture 4 "makemore Part 3: Activations & Gradients, BatchNorm".
- Andrej Karpathy, *A Recipe for Training Neural Networks* (blog post).
- Bengio et al., *A Neural Probabilistic Language Model* (2003): the paper the MLP model is based on.

---

## 24. Month 5 checkpoint

You are ready for Month 6 when you can do these without notes:

- [ ] Write a full PyTorch training loop with validation, checkpointing and early stopping, from memory.
- [ ] Explain backpropagation and implement it for a small network by hand.
- [ ] Explain SGD, momentum, Adam and AdamW, and pick a learning rate with a range test.
- [ ] Explain and use BatchNorm, LayerNorm, dropout and weight decay.
- [ ] Diagnose vanishing/exploding gradients and fix them.
- [ ] Train a character-level language model and sample from it.

The plan's midpoint checkpoint at the end of Month 6 adds transfer learning and CNNs on top of these.

[⬅ Week 19](week-19-optimization-and-regularization.md) · [Month 5 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Month 6 ➡](../month-06/README.md)
