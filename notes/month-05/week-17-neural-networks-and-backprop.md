# Week 17: Neural Networks and Backpropagation from Scratch

[⬅ Month 4 Week 16](../month-04/week-16-recommenders-time-series-sql.md) · [Month 5 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 18 ➡](week-18-pytorch-fundamentals.md)

> **Goal of this week:** understand exactly how a neural network learns by building one with no framework: first a tiny automatic-differentiation engine (micrograd style), then a full network in NumPy with backpropagation written by hand.
> **Time:** 10–14 hours · **Deliverable:** a micrograd-style repo with a working engine, a trained MLP, and gradient checks.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [From logistic regression to neural networks](#1-from-logistic-regression-to-neural-networks)
2. [The neuron](#2-the-neuron-)
3. [Activation functions](#3-activation-functions-)
4. [Layers and the multilayer perceptron (MLP)](#4-layers-and-the-multilayer-perceptron-mlp-)
5. [The forward pass and the loss](#5-the-forward-pass-and-the-loss-)
6. [Backpropagation: the chain rule on a graph](#6-backpropagation-the-chain-rule-on-a-graph-)
7. [A worked example by hand](#7-a-worked-example-by-hand-)
8. [Building micrograd: the `Value` class](#8-building-micrograd-the-value-class-)
9. [Automatic backward with topological sort](#9-automatic-backward-with-topological-sort-)
10. [Neuron, Layer and MLP on top of `Value`](#10-neuron-layer-and-mlp-on-top-of-value-)
11. [Training loop](#11-training-loop-)
12. [Vectorized backprop in NumPy](#12-vectorized-backprop-in-numpy-)
13. [Gradient checking](#13-gradient-checking-)
14. [Why depth helps (and the universal approximation idea)](#14-why-depth-helps-)
15. [Deliverable: micrograd-style repo](#15-deliverable-micrograd-style-repo)
16. [Exercises](#16-exercises)
17. [Common mistakes](#17-common-mistakes)
18. [Self-check](#18-self-check)

```python
import math
import random
import numpy as np
import matplotlib.pyplot as plt
```

---

## 1. From logistic regression to neural networks

In Month 3 (Week 10) you built logistic regression:

```text
z = w · x + b        (a weighted sum)
p = σ(z)             (squash to a probability)
```

That is **one neuron**. Its decision boundary is a straight line, so it can't separate data like two interleaving moons.

A **neural network** stacks many neurons in layers. The first layer turns the raw inputs into new features, the next layer combines those, and so on. The network **learns its own features**, which is the big difference from Months 3–4, where you built features by hand.

```text
inputs ──▶ [hidden layer 1] ──▶ [hidden layer 2] ──▶ [output]
  x            new features        better features      prediction
```

Everything else stays the same as before: a loss function (Month 2, Week 8), gradients (Month 2, Week 6), and gradient descent. The new part is how to compute gradients efficiently through many layers: **backpropagation**.

---

## 2. The neuron 🔴

```text
       x₁ ──w₁──┐
       x₂ ──w₂──┼──▶ Σ + b ──▶ z ──▶ activation f ──▶ output a = f(z)
       x₃ ──w₃──┘
```

```text
z = w₁x₁ + w₂x₂ + w₃x₃ + b       (pre-activation)
a = f(z)                          (activation)
```

- **Weights** `w` say how much each input matters.
- **Bias** `b` shifts the threshold.
- **Activation** `f` adds a bend (non-linearity).

```python
x = np.array([0.5, -1.0, 2.0])
w = np.array([0.2, 0.8, -0.5])
b = 0.1
z = w @ x + b                 # 0.1 − 0.8 − 1.0 + 0.1 = −1.6
a = max(0.0, z)               # ReLU → 0.0
```

### Why the activation is essential

Without it, stacking layers is pointless: two linear layers are just one linear layer.

```text
W₂ (W₁ x + b₁) + b₂  =  (W₂W₁) x + (W₂b₁ + b₂)  =  W x + b      still a straight line
```

The non-linearity between layers is what lets a network bend its decision boundary and learn curved patterns.

---

## 3. Activation functions 🔴

| Activation | Formula | Output range | Derivative | Notes |
|---|---|---|---|---|
| **Sigmoid** | `1 / (1 + e⁻ᶻ)` | (0, 1) | `σ(1 − σ)` | Output layer for binary classification. Saturates, so gradients vanish in deep nets |
| **Tanh** | `(eᶻ − e⁻ᶻ)/(eᶻ + e⁻ᶻ)` | (−1, 1) | `1 − tanh²` | Zero-centered. Also saturates |
| **ReLU** | `max(0, z)` | [0, ∞) | `1` if `z > 0`, else `0` | **Default for hidden layers.** Cheap, no saturation for `z > 0`. Neurons can "die" (stuck at 0) |
| **Leaky ReLU** | `max(0.01z, z)` | (−∞, ∞) | `1` or `0.01` | Fixes dying ReLU |
| **GELU** | `z · Φ(z)` (smooth ReLU) | about (−0.17, ∞) | smooth | Used in transformers (BERT, GPT) |
| **Softmax** | `eᶻⁱ / Σ eᶻʲ` | (0, 1), sums to 1 | `p − y` with cross-entropy | Output layer for multi-class |

Values at `z = [−2, 0, 2]`:

| | z = −2 | z = 0 | z = 2 |
|---|:-:|:-:|:-:|
| ReLU | 0 | 0 | 2 |
| Sigmoid | 0.119 | 0.5 | 0.881 |
| Tanh | −0.964 | 0 | 0.964 |
| GELU | −0.045 | 0 | 1.955 |

```python
z = np.linspace(-4, 4, 200)
gelu = 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))
for name, y in [("sigmoid", 1 / (1 + np.exp(-z))), ("tanh", np.tanh(z)),
                ("ReLU", np.maximum(0, z)), ("GELU", gelu)]:
    plt.plot(z, y, label=name)
plt.legend(); plt.grid(True); plt.title("Activation functions"); plt.show()
```

### Which one to use

| Place | Choice |
|---|---|
| Hidden layers | ReLU (or GELU in transformers) |
| Output, regression | None (linear) |
| Output, binary classification | Sigmoid (or none, using a loss that includes it) |
| Output, multi-class | Softmax (or none, using a loss that includes it) |

---

## 4. Layers and the multilayer perceptron (MLP) 🔴

A **layer** is many neurons that all receive the same inputs. Write it as one matrix multiplication (Month 2, Week 5):

```text
Z = X @ W + b          X: (batch, n_in)   W: (n_in, n_out)   b: (n_out,)   Z: (batch, n_out)
A = f(Z)
```

An **MLP** (also called a fully connected or dense network) chains layers:

```text
input (2) ──▶ hidden (16, ReLU) ──▶ hidden (16, ReLU) ──▶ output (1, sigmoid)
```

### Counting parameters

Each layer has `n_in × n_out` weights plus `n_out` biases.

| Layer | Weights | Biases | Total |
|---|:-:|:-:|:-:|
| 2 → 16 | 32 | 16 | 48 |
| 16 → 16 | 256 | 16 | 272 |
| 16 → 1 | 16 | 1 | 17 |
| **Total** | | | **337** |

### Terms

| Term | Meaning |
|---|---|
| **Input layer** | The features (not really a layer of neurons) |
| **Hidden layer** | Any layer between input and output |
| **Width** | Neurons per layer |
| **Depth** | Number of layers |
| **Logits** | The raw output scores before sigmoid or softmax |

---

## 5. The forward pass and the loss 🔴

The **forward pass** runs the input through every layer to get a prediction:

```python
def forward(X, W1, b1, W2, b2, W3, b3):
    z1 = X @ W1 + b1;  a1 = np.maximum(0, z1)        # hidden 1 (ReLU)
    z2 = a1 @ W2 + b2; a2 = np.maximum(0, z2)        # hidden 2 (ReLU)
    z3 = a2 @ W3 + b3; p = 1 / (1 + np.exp(-z3))     # output (sigmoid)
    return p
```

Then a **loss** measures how wrong the prediction is. Same losses as Months 2–3:

| Task | Output | Loss |
|---|---|---|
| Regression | One number | Mean squared error |
| Binary classification | Sigmoid probability | Binary cross-entropy |
| Multi-class | Softmax over classes | Cross-entropy |

Training = find the weights that minimize the loss, using gradient descent. That needs `∂loss/∂w` for **every** weight. A network can have billions of weights, so we need a fast way to get all those derivatives. That is backpropagation.

---

## 6. Backpropagation: the chain rule on a graph 🔴

You met this in Month 2 (Week 6, section 8). Now it becomes the core of the month.

### The idea

1. **Forward:** compute every intermediate value, from inputs to loss, and keep them.
2. **Backward:** start at the loss with gradient 1, and walk the graph **in reverse**. At each step, use the chain rule to pass the gradient back to the inputs of that operation.

```text
forward:   x ─▶ (*) ─▶ (+) ─▶ (tanh) ─▶ loss
backward:  x ◀─ (*) ◀─ (+) ◀─ (tanh) ◀─ 1.0
```

### Local rules for each operation

Every operation only needs to know its **local derivative** and the gradient arriving from above (`out.grad`).

| Operation | Forward | Backward (what each input receives) |
|---|---|---|
| Add | `out = a + b` | `a.grad += out.grad`, `b.grad += out.grad` (passes gradient through unchanged) |
| Multiply | `out = a · b` | `a.grad += b · out.grad`, `b.grad += a · out.grad` (swaps) |
| Power | `out = aᵏ` | `a.grad += k·aᵏ⁻¹ · out.grad` |
| Tanh | `out = tanh(a)` | `a.grad += (1 − out²) · out.grad` |
| ReLU | `out = max(0, a)` | `a.grad += (a > 0) · out.grad` (a gate) |
| Exp | `out = eᵃ` | `a.grad += out · out.grad` |

### Why `+=` and not `=`

If a value is used in several places, its gradient is the **sum** of the contributions from every path (Month 2: the multivariable chain rule). Using `=` would overwrite earlier contributions. This is the most common backprop bug.

### Why it is efficient

Backprop computes **all** gradients in roughly the cost of **one extra forward pass**. Computing each weight's derivative separately with finite differences would need one forward pass per weight: impossible for a million weights.

---

## 7. A worked example by hand 🔴

```text
a = 2,  b = −3,  c = 10,  f = −2
e = a · b          = −6
d = e + c          =  4
L = d · f          = −8
```

Backward, starting from `dL/dL = 1`:

| Step | Rule | Gradient |
|---|---|---|
| `L = d · f` | multiply: swap | `dL/dd = f = −2`, `dL/df = d = 4` |
| `d = e + c` | add: pass through | `dL/de = −2`, `dL/dc = −2` |
| `e = a · b` | multiply: swap, times incoming −2 | `dL/da = b · (−2) = 6`, `dL/db = a · (−2) = −4` |

So `∂L/∂a = 6`, `∂L/∂b = −4`, `∂L/∂c = −2`, `∂L/∂f = 4`. The micrograd engine below reproduces these exact numbers.

**Sanity check by nudging:** increase `a` by 0.001. Then `e = −6.003`, `d = 3.997`, `L = −7.994`. The loss rose by 0.006, which is `6 × 0.001`. ✔

### A neuron by hand

```text
x₁ = 2, w₁ = −3, x₂ = 0, w₂ = 1, b = 6.8814
n = x₁w₁ + x₂w₂ + b = 0.8814
o = tanh(n) = 0.7071
```

`do/dn = 1 − o² = 0.5`. Then:

| Gradient | Value | Why |
|---|:-:|---|
| `∂o/∂x₁` | `w₁ · 0.5 = −1.5` | multiply rule |
| `∂o/∂w₁` | `x₁ · 0.5 = 1.0` | |
| `∂o/∂x₂` | `w₂ · 0.5 = 0.5` | |
| `∂o/∂w₂` | `x₂ · 0.5 = 0.0` | the input was 0, so this weight had no effect |

---

## 8. Building micrograd: the `Value` class 🔴

This follows Andrej Karpathy's *micrograd* (lecture 1 of *Neural Networks: Zero to Hero*). Each `Value` stores a number, its gradient, the values it came from, and a function that pushes its gradient back to them.

```python
class Value:
    """A scalar that remembers how it was computed, so it can backpropagate."""

    def __init__(self, data, _children=(), _op="", label=""):
        self.data = data
        self.grad = 0.0                   # ∂(final output)/∂(this value)
        self._backward = lambda: None     # how to pass my grad to my children
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only constant powers"
        out = Value(self.data ** k, (self,), f"**{k}")
        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")
        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    # everything else is built from the operations above
    def __neg__(self):              return self * -1
    def __sub__(self, other):       return self + (-other)
    def __rsub__(self, other):      return other + (-self)
    def __radd__(self, other):      return self + other
    def __rmul__(self, other):      return self * other
    def __truediv__(self, other):   return self * other ** -1
    def __rtruediv__(self, other):  return other * self ** -1
```

### Notes

- **Closures:** each `_backward` function remembers `self`, `other` and `out` from the moment the operation ran.
- **Division** is multiplication by a power of −1, and subtraction is addition of a negative, so they need no new backward rules.
- `__radd__` and `__rmul__` make `2 + Value(3)` and `2 * Value(3)` work (Python calls them when the left operand isn't a `Value`).
- This handles **scalars only**. It is slow, but every step is visible. PyTorch (Week 18) does the same thing on whole tensors.

---

## 9. Automatic backward with topological sort 🔴

To run backward correctly, a node must be processed only **after** every node that depends on it. A **topological sort** orders the graph so that each node comes after its inputs. Walking that order **in reverse** gives the correct backward order.

```python
def backward(self):
    topo, visited = [], set()

    def build(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build(child)
            topo.append(v)              # a node is added after all its children

    build(self)
    self.grad = 1.0                     # dL/dL = 1
    for v in reversed(topo):
        v._backward()

Value.backward = backward
```

### Check against the hand example

```python
a, b, c, f = Value(2.0), Value(-3.0), Value(10.0), Value(-2.0)
e = a * b
d = e + c
L = d * f
L.backward()
print(L.data, a.grad, b.grad, c.grad, f.grad)    # -8.0 6.0 -4.0 -2.0 4.0
```

### The `+=` test

```python
a = Value(3.0)
b = a + a
b.backward()
print(a.grad)      # 2.0  (with "=" instead of "+=" you would wrongly get 1.0)
```

### Numerical check on a composite function

```python
def f(xv):
    x = Value(xv)
    y = (x * x * 3 + x.exp()) / (x + 2)
    return y, x

y, x = f(1.5)
y.backward()
h = 1e-6
numeric = (f(1.5 + h)[0].data - f(1.5 - h)[0].data) / (2 * h)
print(round(x.grad, 6), round(numeric, 6))     # 2.935039 2.935039
```

---

## 10. Neuron, Layer and MLP on top of `Value` 🔴

```python
class Neuron:
    def __init__(self, n_in, act="tanh"):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.act = act

    def __call__(self, x):
        z = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.act == "tanh":
            return z.tanh()
        if self.act == "relu":
            return z.relu()
        return z                                   # linear

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, n_in, n_out, act="tanh"):
        self.neurons = [Neuron(n_in, act) for _ in range(n_out)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, n_in, layer_sizes, act="tanh"):
        sizes = [n_in] + layer_sizes
        self.layers = [Layer(sizes[i], sizes[i + 1], act) for i in range(len(layer_sizes))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
```

```python
random.seed(1337)
model = MLP(3, [4, 4, 1])
print(len(model.parameters()))      # 41 = (3·4+4) + (4·4+4) + (4·1+1)
```

This structure (modules with a `parameters()` method, called like a function) is exactly how PyTorch's `nn.Module` works.

---

## 11. Training loop 🔴

```python
xs = [[2.0, 3.0, -1.0],
      [3.0, -1.0, 0.5],
      [0.5, 1.0, 1.0],
      [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]                 # desired outputs

for step in range(100):
    # 1. forward
    preds = [model(x) for x in xs]
    loss = sum((p - y) ** 2 for p, y in zip(preds, ys))

    # 2. zero the gradients (they accumulate with +=)
    for p in model.parameters():
        p.grad = 0.0

    # 3. backward
    loss.backward()

    # 4. update (gradient descent)
    for p in model.parameters():
        p.data -= 0.05 * p.grad

    if step in (0, 9, 49, 99):
        print(step, round(loss.data, 5))
```

Output with `random.seed(1337)`:

| Step | Loss |
|:-:|:-:|
| 0 | 7.808 |
| 9 | 0.164 |
| 49 | 0.0198 |
| 99 | 0.0085 |

Final predictions: `[0.957, −0.961, −0.945, 0.955]` against targets `[1, −1, −1, 1]`.

### The four steps of every training loop

```text
forward  →  zero grads  →  backward  →  update
```

You will write this loop again in PyTorch next week, and in every later month.

### Forgetting to zero gradients

Because gradients accumulate, skipping step 2 adds this step's gradients to all previous ones. The updates grow and training goes haywire. PyTorch has the same behavior (`optimizer.zero_grad()`).

---

## 12. Vectorized backprop in NumPy 🔴

micrograd shows the idea one number at a time. Real networks do the same with **matrices**, one batch at a time. Here is a 2 → 16 → 16 → 1 network on the two-moons data with every gradient written by hand.

### Matrix backprop rules

For `Z = X @ W + b`, with the incoming gradient `dZ` (same shape as `Z`):

```text
dW = Xᵀ @ dZ          shape (n_in, n_out), same as W
db = dZ summed over the batch
dX = dZ @ Wᵀ          passed to the previous layer
```

For `A = ReLU(Z)`: `dZ = dA * (Z > 0)`.

For sigmoid + binary cross-entropy at the output: `dZ = (p − y) / n` (the clean `p − y` from Month 2).

**Shape check:** every gradient has the same shape as the thing it is the gradient of. Use this to catch bugs.

### Code

```python
from sklearn.datasets import make_moons

X, y = make_moons(400, noise=0.15, random_state=0)
Y = y.reshape(-1, 1).astype(float)
rng = np.random.default_rng(0)
H = 16
W1 = rng.normal(0, np.sqrt(2 / 2), (2, H)); b1 = np.zeros(H)     # He initialization (Week 19)
W2 = rng.normal(0, np.sqrt(2 / H), (H, H)); b2 = np.zeros(H)
W3 = rng.normal(0, np.sqrt(1 / H), (H, 1)); b3 = np.zeros(1)
lr, n = 0.5, len(X)

for epoch in range(2001):
    # ---- forward ----
    z1 = X @ W1 + b1;  a1 = np.maximum(0, z1)
    z2 = a1 @ W2 + b2; a2 = np.maximum(0, z2)
    z3 = a2 @ W3 + b3; p = 1 / (1 + np.exp(-z3))
    loss = -np.mean(Y * np.log(p + 1e-12) + (1 - Y) * np.log(1 - p + 1e-12))

    # ---- backward ----
    dz3 = (p - Y) / n
    dW3 = a2.T @ dz3;  db3 = dz3.sum(axis=0)
    da2 = dz3 @ W3.T;  dz2 = da2 * (z2 > 0)
    dW2 = a1.T @ dz2;  db2 = dz2.sum(axis=0)
    da1 = dz2 @ W2.T;  dz1 = da1 * (z1 > 0)
    dW1 = X.T @ dz1;   db1 = dz1.sum(axis=0)

    # ---- update ----
    for param, grad in [(W1, dW1), (b1, db1), (W2, dW2), (b2, db2), (W3, dW3), (b3, db3)]:
        param -= lr * grad

    if epoch in (0, 100, 500, 2000):
        print(epoch, round(loss, 4), ((p > 0.5) == Y).mean())
```

| Epoch | Loss | Accuracy |
|:-:|:-:|:-:|
| 0 | 0.669 | 0.49 |
| 100 | 0.102 | 0.965 |
| 500 | 0.033 | 0.985 |
| 2000 | 0.029 | 0.988 |

Logistic regression (a straight line) can't get anywhere near this on moons. Two hidden layers learn the curved boundary.

> `param -= lr * grad` updates the array in place, which is why the loop over pairs works. `param = param - lr * grad` would only rebind the loop variable and nothing would change.

---

## 13. Gradient checking 🔴

Never trust hand-written backprop until you check it numerically (Month 2, Week 6):

```python
def loss_with_W1(W1_test):
    z1 = X @ W1_test + b1; a1 = np.maximum(0, z1)
    z2 = a1 @ W2 + b2;     a2 = np.maximum(0, z2)
    p = 1 / (1 + np.exp(-(a2 @ W3 + b3)))
    return -np.mean(Y * np.log(p + 1e-12) + (1 - Y) * np.log(1 - p + 1e-12))

i, j, eps = 0, 3, 1e-5
W_plus, W_minus = W1.copy(), W1.copy()
W_plus[i, j] += eps
W_minus[i, j] -= eps
numeric = (loss_with_W1(W_plus) - loss_with_W1(W_minus)) / (2 * eps)
print(dW1[i, j], numeric)        # match to about 9 decimal places (at the first epoch)
```

### Relative error

```text
relative error = |analytic − numeric| / max(|analytic|, |numeric|, 1e-8)
```

| Relative error | Meaning |
|---|---|
| < 1e-7 | ✅ Correct |
| 1e-7 to 1e-4 | Probably fine, check kinks (ReLU at exactly 0) |
| > 1e-4 | ❌ Bug |

Check a handful of random entries in every weight matrix. Use `float64` (NumPy's default) for checks: `float32` is too imprecise.

---

## 14. Why depth helps 🟡

### Universal approximation

A network with **one** hidden layer and enough neurons can approximate **any** continuous function as closely as you want. So in theory one wide layer is enough.

### In practice depth wins

Deep networks build features **hierarchically**: in images, early layers detect edges, middle layers detect shapes, and later layers detect objects. Depth reuses features, so it often needs far fewer neurons than one huge layer.

```text
pixels → edges → corners/textures → parts (eyes, wheels) → objects (faces, cars)
```

Depth also brings problems (vanishing gradients, harder optimization). Weeks 19–20 cover the fixes: good initialization, normalization, residual connections (Month 6) and better optimizers.

### Watch a network learn features

Plot the decision boundary of your NumPy network at epochs 0, 50, 200 and 2000 (reuse the boundary helper from Month 3, Week 10). Then plot what individual hidden neurons respond to: each one is a simple region, and the output layer combines them.

---

## 15. Deliverable: micrograd-style repo

### Layout

```text
micrograd-from-scratch/
├── engine.py          ← Value class with +, *, **, tanh, relu, exp, backward
├── nn.py              ← Neuron, Layer, MLP
├── numpy_mlp.py       ← vectorized network with manual backprop
├── tests/
│   └── test_engine.py ← gradient checks
├── demo.ipynb
└── README.md
```

### `tests/test_engine.py`

```python
import math
from engine import Value


def numeric_grad(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)


def check(expr):
    x = Value(1.3)
    out = expr(x)
    out.backward()
    numeric = numeric_grad(lambda v: expr(Value(v)).data, 1.3)
    assert abs(x.grad - numeric) < 1e-5, (x.grad, numeric)


def test_ops():
    check(lambda x: x * x + 3 * x)
    check(lambda x: (x ** 3) / (x + 2))
    check(lambda x: x.tanh() * x.exp())
    check(lambda x: (x * 2).relu() - x)


def test_reuse_accumulates():
    a = Value(3.0)
    (a + a).backward()
    assert a.grad == 2.0


def test_hand_example():
    a, b, c, f = Value(2.0), Value(-3.0), Value(10.0), Value(-2.0)
    L = (a * b + c) * f
    L.backward()
    assert (a.grad, b.grad, c.grad, f.grad) == (6.0, -4.0, -2.0, 4.0)
```

Run with `pip install pytest` and then `pytest`.

### `demo.ipynb` outline

1. **Hand example.** The `a, b, c, f` graph, gradients by hand and from the engine.
2. **Neuron example.** The tanh neuron, reproducing `−1.5, 1.0, 0.5, 0.0`.
3. **Tiny MLP training.** The 4-sample dataset, the loss curve over 100 steps.
4. **micrograd on moons.** Train `MLP(2, [16, 16, 1], act="relu")` on 100 moon points with a hinge or squared loss. Plot the decision boundary. (It is slow: that is why we vectorize.)
5. **NumPy MLP on moons.** The vectorized network, a loss curve, a decision boundary, and the gradient check.
6. **Experiments:**
   - Remove the activation functions. Show the boundary becomes a straight line.
   - Change the hidden size (2, 4, 16, 64) and the depth (1, 2, 3 hidden layers).
   - Try learning rates 0.01, 0.5 and 5.
   - Replace ReLU with tanh and sigmoid. Compare speed of learning.
7. **Optional: visualize the graph.** Karpathy's lecture shows how to draw the `Value` graph with `graphviz`.
8. **README.** What backprop is, in your own words, and what each file does.

### Deliverable checklist

- [ ] `engine.py` supports `+ − * / **`, `tanh`, `relu`, `exp`, and `backward()`.
- [ ] Tests pass, including the `a + a` accumulation test.
- [ ] `nn.py` with `Neuron`, `Layer`, `MLP` and `parameters()`.
- [ ] The tiny MLP trains to a loss near 0.
- [ ] `numpy_mlp.py` with manual backprop reaches about 98% on moons.
- [ ] Gradient check with relative error below 1e-7.
- [ ] Activation, width, depth and learning-rate experiments.
- [ ] README in your own words.
- [ ] Pushed to GitHub.

---

## 16. Exercises

1. Why can't a network without activation functions learn a curved boundary?
2. A layer maps 128 inputs to 64 outputs. How many parameters does it have?
3. Compute ReLU, sigmoid and tanh at `z = 1`.
4. For `L = (a + b) · c` with `a = 1, b = 2, c = −3`, compute all three gradients by hand.
5. For `L = a · a` with `a = 4`, what is `dL/da`? What would a backprop with `=` instead of `+=` give?
6. Write the backward rule for `out = a / b` in terms of `out.grad`.
7. Why does backprop process nodes in reverse topological order?
8. Why must gradients be zeroed before each backward pass?
9. For `Z = X @ W` with `X` shape `(32, 10)` and `W` shape `(10, 5)`, what are the shapes of `dZ`, `dW` and `dX`?
10. Why does ReLU's gradient act like a gate?
11. What relative error do you expect from a correct gradient check?
12. State the universal approximation idea in one sentence. Why do we still use deep networks?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | Stacked linear layers collapse into a single linear layer, so the boundary stays straight |
| 2 | `128·64 + 64 = 8,256` |
| 3 | ReLU 1, sigmoid ≈ 0.731, tanh ≈ 0.762 |
| 4 | `dL/da = c = −3`, `dL/db = −3`, `dL/dc = a + b = 3` |
| 5 | `2a = 8`. With `=` you'd get 4 (one path overwrites the other) |
| 6 | `a.grad += (1/b)·out.grad`, `b.grad += (−a/b²)·out.grad` |
| 7 | A node's gradient is complete only after every node that uses it has passed its gradient back |
| 8 | Gradients accumulate with `+=`, so old gradients would be added to new ones |
| 9 | `dZ`: (32, 5), `dW`: (10, 5), `dX`: (32, 10) |
| 10 | It passes the gradient through unchanged when the input was positive and blocks it (0) otherwise |
| 11 | Below about 1e-7 in float64 |
| 12 | One wide hidden layer can approximate any continuous function. Deep networks reuse features and need far fewer neurons in practice |

---

## 17. Common mistakes

| Mistake | Fix |
|---|---|
| `self.grad = ...` instead of `+=` in `_backward` | Always accumulate |
| Forgetting to zero gradients each step | Reset `p.grad = 0` (or `optimizer.zero_grad()`) |
| Forgetting `self.grad = 1.0` at the start of backward | Seed the output's gradient with 1 |
| No activation between layers | Add ReLU (or tanh) after each hidden layer |
| Sigmoid in every hidden layer of a deep net | Use ReLU; sigmoid saturates and gradients vanish |
| Gradient shape differs from parameter shape | Check shapes: they must match |
| `param = param - lr * grad` inside a loop over parameters | Update in place: `param -= lr * grad` |
| Trusting hand-written backprop | Gradient-check it |
| Gradient check in float32 | Use float64 |
| Learning rate too high (loss explodes to `nan`) | Lower it by 10× |

---

## 18. Self-check

- [ ] I can explain a neuron as "weighted sum + bias + activation".
- [ ] I can explain why activations are needed.
- [ ] I know when to use ReLU, GELU, tanh, sigmoid and softmax.
- [ ] I can count the parameters of an MLP.
- [ ] I can run backprop by hand on a small graph.
- [ ] I can write the local backward rule for `+`, `*`, `**`, `tanh`, `relu` and `exp`.
- [ ] I can explain why gradients accumulate and why we zero them.
- [ ] I built a `Value` engine with topological-sort backward.
- [ ] I trained an MLP built on my engine.
- [ ] I wrote vectorized backprop in NumPy and know the matrix rules.
- [ ] I gradient-checked my implementation.
- [ ] My micrograd repo is on GitHub.

### Quick quiz

1. What does backpropagation compute? **The gradient of the loss with respect to every parameter, using the chain rule in reverse.**
2. What is the backward rule for addition? **Each input receives the output's gradient unchanged.**
3. For `Z = X @ W`, what is `dW`? **`Xᵀ @ dZ`.**
4. Why `+=` in backward? **A value used in several places collects gradient from every path.**
5. The four steps of a training loop? **Forward, zero gradients, backward, update.**

### 🎥 Parallel learning

- Andrej Karpathy, *Neural Networks: Zero to Hero*, lecture 1: "The spelled-out intro to neural networks and backpropagation: building micrograd" (youtube.com/@AndrejKarpathy). Follow along and type everything.
- 3Blue1Brown, *Neural Networks*, chapters 1–4.
- *Dive into Deep Learning* (d2l.ai), chapter 5 "Multilayer Perceptrons".

[⬅ Month 4 Week 16](../month-04/week-16-recommenders-time-series-sql.md) · [Month 5 index](README.md) · [Next: Week 18 ➡](week-18-pytorch-fundamentals.md)
