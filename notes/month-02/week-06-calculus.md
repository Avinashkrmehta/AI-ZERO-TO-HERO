# Week 6: Calculus for Machine Learning

[⬅ Week 5](week-05-linear-algebra.md) · [Month 2 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 7 ➡](week-07-probability.md)

> **Goal of this week:** understand derivatives, gradients and the chain rule well enough to see exactly how a model learns. By Friday you will have done gradient descent by hand and in code.
> **Time:** 10–14 hours · **Deliverable:** a notebook that visualizes gradient descent.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [Why calculus matters in AI](#1-why-calculus-matters-in-ai)
2. [Functions and limits](#2-functions-and-limits-)
3. [The derivative](#3-the-derivative-)
4. [Derivative rules](#4-derivative-rules-)
5. [Numerical differentiation](#5-numerical-differentiation-)
6. [Partial derivatives and the gradient](#6-partial-derivatives-and-the-gradient-)
7. [The chain rule](#7-the-chain-rule-)
8. [Computational graphs and backpropagation by hand](#8-computational-graphs-and-backpropagation-by-hand-)
9. [Gradient descent](#9-gradient-descent-)
10. [Gradient descent in 2D](#10-gradient-descent-in-2d-)
11. [Jacobian and Hessian](#11-jacobian-and-hessian-)
12. [Integrals (basics)](#12-integrals-basics-)
13. [Taylor series (awareness)](#13-taylor-series-)
14. [Linear regression with gradient descent](#14-linear-regression-with-gradient-descent-)
15. [Deliverable: gradient descent visualized](#15-deliverable-gradient-descent-visualized)
16. [Exercises](#16-exercises)
17. [Common mistakes](#17-common-mistakes)
18. [Self-check](#18-self-check)

```python
import numpy as np
import matplotlib.pyplot as plt
```

---

## 1. Why calculus matters in AI

Training a model means **making a loss number smaller**. The loss depends on thousands or billions of weights. Calculus answers the question:

> *If I nudge this weight a tiny bit, does the loss go up or down, and by how much?*

That answer is the **derivative** (for one weight) or the **gradient** (for all weights). Then you move each weight a small step in the direction that lowers the loss. Repeat many times. This is **gradient descent**, the engine behind almost every model you will train.

```text
guess weights → compute loss → compute gradient → update weights → repeat
```

---

## 2. Functions and limits 🔴

### Function

A function turns an input into an output.

```python
def f(x):
    return x ** 2 + 1

print(f(3))     # 10
```

| Function | Rule | Where it appears |
|---|---|---|
| Linear | `y = w·x + b` | Neuron, linear regression |
| Quadratic | `y = x²` | Squared error |
| Exponential | `y = eˣ` | Softmax, growth |
| Logarithm | `y = ln(x)` | Log loss, entropy |
| Sigmoid | `1 / (1 + e⁻ˣ)` | Logistic regression |

### Limit (the idea, not the proof)

A limit asks: *as the input gets closer and closer to a point, what does the output approach?*

Example: `(x² − 1) / (x − 1)` is undefined at `x = 1` (0/0). But for `x` near 1 the values are near 2. Simplify: `(x−1)(x+1)/(x−1) = x + 1`, which approaches 2.

```python
for x in [0.9, 0.99, 0.999, 1.001]:
    print(x, (x**2 - 1) / (x - 1))     # 1.9, 1.99, 1.999, 2.001
```

Limits are how the derivative is defined. You rarely compute limits by hand in AI.

---

## 3. The derivative 🔴

### The idea in plain words

The derivative is the **slope** of a curve at one point, or the **instantaneous rate of change**.

- A car's position changes over time. The derivative of position is **speed**.
- The derivative of loss with respect to a weight is **how fast the loss changes when that weight changes**.

### Definition

```text
f'(x) = limit as h → 0 of  [ f(x + h) − f(x) ] / h
```

Slope of a tiny straight line between two very close points.

### Reading the sign

| `f'(x)` | The function is... | For minimizing, move... |
|---|---|---|
| Positive | Going up | Left (decrease x) |
| Negative | Going down | Right (increase x) |
| Zero | Flat (minimum, maximum or a saddle) | You may be at the bottom |

### Example: `f(x) = x²`

`f'(x) = 2x`.

| `x` | `f'(x)` | Meaning |
|:-:|:-:|---|
| −3 | −6 | Slope downhill to the right |
| 0 | 0 | Bottom of the bowl |
| 3 | 6 | Slope uphill to the right |

```python
x = np.linspace(-4, 4, 200)
plt.plot(x, x**2, label="f(x) = x²")
plt.plot(x, 2 * x, "--", label="f'(x) = 2x")
plt.axhline(0, color="gray", lw=0.5); plt.axvline(0, color="gray", lw=0.5)
plt.legend(); plt.grid(True); plt.show()
```

---

## 4. Derivative rules 🔴

You do not use the limit definition. You use rules.

| Function | Derivative | Example |
|---|---|---|
| Constant `c` | `0` | `d/dx 7 = 0` |
| `x` | `1` | |
| `xⁿ` (power rule) | `n·xⁿ⁻¹` | `d/dx x³ = 3x²` |
| `c·f(x)` | `c·f'(x)` | `d/dx 5x² = 10x` |
| `f + g` | `f' + g'` | `d/dx (x² + 3x) = 2x + 3` |
| `f · g` (product) | `f'g + fg'` | `d/dx (x·eˣ) = eˣ + x·eˣ` |
| `f / g` (quotient) | `(f'g − fg') / g²` | |
| `f(g(x))` (chain) | `f'(g(x))·g'(x)` | next section |
| `eˣ` | `eˣ` | the function is its own slope |
| `ln(x)` | `1/x` | |
| `sin x` / `cos x` | `cos x` / `−sin x` | |

### Derivatives you will use constantly in AI

| Function | Derivative |
|---|---|
| Squared error `(ŷ − y)²` w.r.t. `ŷ` | `2(ŷ − y)` |
| Sigmoid `σ(x)` | `σ(x)·(1 − σ(x))` |
| ReLU `max(0, x)` | `1` if `x > 0`, else `0` |
| `tanh(x)` | `1 − tanh²(x)` |
| `ln(x)` | `1/x` |

### Worked examples

1. `f(x) = 3x² + 2x − 5` → `f'(x) = 6x + 2`.
2. `f(x) = x³ − 4x` → `f'(x) = 3x² − 4`. Zero at `x = ±2/√3 ≈ ±1.155`.
3. `f(x) = (x − 3)²` → `f'(x) = 2(x − 3)`. Zero at `x = 3` (the minimum).

### Finding a minimum

Set the derivative to zero and solve. For `f(x) = x² − 6x + 10`: `f'(x) = 2x − 6 = 0` → `x = 3`. The minimum value is `f(3) = 1`.

For huge models you cannot solve that equation, so we walk downhill instead (gradient descent).

---

## 5. Numerical differentiation 🔴

You can **approximate** a derivative with tiny steps. This is useful to check your hand-derived formulas (called a **gradient check**).

```python
def numerical_derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)      # central difference: more accurate

f = lambda x: x ** 3
print(numerical_derivative(f, 2.0))     # about 12.0   (exact: 3 * 2² = 12)
```

| Method | Formula | Accuracy |
|---|---|---|
| Forward difference | `(f(x+h) − f(x)) / h` | Error about `h` |
| **Central difference** | `(f(x+h) − f(x−h)) / (2h)` | Error about `h²`, better |

### Choosing `h`

- Too big: the approximation is rough.
- Too small (below about `1e-10`): floating point rounding ruins it.
- Around `1e-5` is a good default.

### Gradient check pattern

```python
def check(f, df, x):
    num, exact = numerical_derivative(f, x), df(x)
    print(f"numerical={num:.6f} exact={exact:.6f} ok={np.isclose(num, exact, atol=1e-5)}")

check(lambda x: x**2 + 3*x, lambda x: 2*x + 3, 1.5)
check(np.sin, np.cos, 0.7)
check(lambda x: 1 / (1 + np.exp(-x)),
      lambda x: (1 / (1 + np.exp(-x))) * (1 - 1 / (1 + np.exp(-x))), 0.3)
```

You will use this idea in Month 5 to test your own backpropagation code.

---

## 6. Partial derivatives and the gradient 🔴

### Many inputs

Real models have many inputs. `f(x, y) = x² + 3y` has two.

A **partial derivative** measures the effect of changing **one input while holding the others fixed**.

```text
∂f/∂x : treat y as a constant, differentiate with respect to x
∂f/∂y : treat x as a constant, differentiate with respect to y
```

For `f(x, y) = x² + 3y`:

- `∂f/∂x = 2x`
- `∂f/∂y = 3`

For `f(x, y) = x²·y + y³`:

- `∂f/∂x = 2xy`
- `∂f/∂y = x² + 3y²`

### The gradient

Put all partial derivatives in one vector:

```text
∇f = [ ∂f/∂x , ∂f/∂y ]
```

For `f(x, y) = x² + 3y²`: `∇f = [2x, 6y]`. At the point `(1, 2)`: `∇f = [2, 12]`.

### What the gradient means

| Property | Meaning |
|---|---|
| Direction of `∇f` | The direction of **steepest increase** |
| Direction of `−∇f` | The direction of **steepest decrease** (downhill) |
| Length of `∇f` | How steep it is |
| `∇f = 0` | A flat point: minimum, maximum or saddle |

Picture a hill. The gradient points straight uphill. To go down fastest, walk the opposite way. That is gradient descent.

### In code

```python
def grad_f(p):
    x, y = p
    return np.array([2 * x, 6 * y])     # for f(x, y) = x² + 3y²

print(grad_f(np.array([1.0, 2.0])))     # [ 2. 12.]
```

Numerical gradient check for any function of a vector:

```python
def numerical_gradient(f, p, h=1e-5):
    p = np.asarray(p, dtype=float)
    g = np.zeros_like(p)
    for i in range(len(p)):
        step = np.zeros_like(p)
        step[i] = h
        g[i] = (f(p + step) - f(p - step)) / (2 * h)
    return g

f = lambda p: p[0] ** 2 + 3 * p[1] ** 2
print(numerical_gradient(f, [1.0, 2.0]))      # about [ 2. 12.]
```

### In machine learning

A model with a million weights has a loss `L(w1, ..., w1000000)`. Its gradient is a vector of a million numbers, one per weight. **Backpropagation** is just an efficient way to compute that vector.

---

## 7. The chain rule 🔴

### The idea

When functions are **nested**, rates of change **multiply**.

```text
y = f(g(x))     →     dy/dx = f'(g(x)) · g'(x)
```

Everyday example: a bike's wheel turns 3 times per pedal turn, and you pedal 2 turns per second. The wheel turns `3 × 2 = 6` times per second. Rates multiply.

### Worked example

`y = (3x + 1)²`.

- Inner: `u = 3x + 1`, so `du/dx = 3`.
- Outer: `y = u²`, so `dy/du = 2u`.
- Chain: `dy/dx = 2u · 3 = 2(3x + 1) · 3 = 18x + 6`.

At `x = 1`: `dy/dx = 24`. Check numerically:

```python
f = lambda x: (3 * x + 1) ** 2
print(numerical_derivative(f, 1.0))     # about 24.0
```

### Longer chains

```text
y = f(g(h(x)))   →   dy/dx = f'(g(h(x))) · g'(h(x)) · h'(x)
```

A deep neural network is a long chain of functions (layer after layer). The chain rule lets you compute the gradient through all of them.

### Chain rule with several paths

If a variable affects the output through more than one route, **add the contributions**:

```text
dL/dx = (dL/da)(da/dx) + (dL/db)(db/dx)
```

This is why gradients are summed when a weight is used in many places.

### Example you will meet again: sigmoid + squared error

```text
z = w·x + b
p = σ(z)
L = (p − y)²

dL/dw = dL/dp · dp/dz · dz/dw
      = 2(p − y) · σ(z)(1 − σ(z)) · x
```

```python
sigmoid = lambda z: 1 / (1 + np.exp(-z))

def loss(w, x=2.0, b=0.5, y=1.0):
    p = sigmoid(w * x + b)
    return (p - y) ** 2

w = 0.3
x, b, y = 2.0, 0.5, 1.0
z = w * x + b
p = sigmoid(z)
analytic = 2 * (p - y) * p * (1 - p) * x
print(analytic)
print(numerical_derivative(loss, w))       # matches
```

---

## 8. Computational graphs and backpropagation by hand 🔴

### Idea

Break a calculation into small steps (a **graph**). Then:

- **Forward pass:** compute values left to right.
- **Backward pass:** compute derivatives right to left, using the chain rule at each node.

### A tiny network by hand

```text
a = w * x
b = a + bias
L = (b − y)²
```

Take `w = 2`, `x = 3`, `bias = 1`, `y = 10`.

**Forward:**

```text
a = 2 * 3     = 6
b = 6 + 1     = 7
L = (7 − 10)² = 9
```

**Backward (from the end):**

```text
dL/dL    = 1
dL/db    = 2(b − y)         = 2(7 − 10)  = −6
dL/da    = dL/db · 1        = −6              (b = a + bias, so db/da = 1)
dL/dbias = dL/db · 1        = −6
dL/dw    = dL/da · x        = −6 · 3     = −18   (a = w·x, so da/dw = x)
dL/dx    = dL/da · w        = −6 · 2     = −12
```

Meaning: increasing `w` by a small amount lowers the loss by about 18 times that amount. So we should **increase `w`**.

### Same thing in code

```python
w, x, bias, y = 2.0, 3.0, 1.0, 10.0

# forward
a = w * x
b = a + bias
L = (b - y) ** 2

# backward
dL_db = 2 * (b - y)
dL_da = dL_db * 1
dL_dbias = dL_db * 1
dL_dw = dL_da * x
dL_dx = dL_da * w

print(L, dL_dw, dL_dbias, dL_dx)       # 9.0 -18.0 -6.0 -12.0

# verify with numerical derivatives
f = lambda w_: ((w_ * x + bias) - y) ** 2
print(numerical_derivative(f, w))      # about -18
```

### One learning step

```python
lr = 0.05
w_new = w - lr * dL_dw                 # 2 - 0.05 * (-18) = 2.9
bias_new = bias - lr * dL_dbias        # 1 - 0.05 * (-6)  = 1.3
L_new = ((w_new * x + bias_new) - y) ** 2
print(w_new, bias_new, L_new)          # 2.9 1.3 0.0   loss drops from 9 to 0 (a lucky exact hit with this step size)
```

### Why this matters

This is **backpropagation**: forward to compute the loss, backward to compute every gradient, update, repeat. In Month 5 you will build a tiny engine that does it automatically (micrograd).

---

## 9. Gradient descent 🔴

### The algorithm

```text
Start at some x.
Repeat:
    x = x − learning_rate × derivative(x)
```

The minus sign sends you downhill. The **learning rate** (`lr`, also `α` or `η`) sets the step size.

### 1D example: minimize `f(x) = (x − 3)²`

Derivative: `2(x − 3)`. Start at `x = 0`, `lr = 0.1`.

| Step | `x` | `f'(x)` | New `x = x − 0.1·f'(x)` |
|:-:|:-:|:-:|:-:|
| 0 | 0.00 | −6.00 | 0.60 |
| 1 | 0.60 | −4.80 | 1.08 |
| 2 | 1.08 | −3.84 | 1.464 |
| 3 | 1.464 | −3.07 | 1.771 |
| ... | | | → 3 |

```python
def gradient_descent_1d(df, x0, lr, steps):
    x = x0
    path = [x]
    for _ in range(steps):
        x = x - lr * df(x)
        path.append(x)
    return np.array(path)

df = lambda x: 2 * (x - 3)
path = gradient_descent_1d(df, x0=0.0, lr=0.1, steps=25)
print(path[:5])        # [0.    0.6   1.08  1.464 1.771]
print(path[-1])        # close to 3
```

Why it converges: each step multiplies the distance to 3 by `(1 − 2·lr) = 0.8`.

### The effect of the learning rate

| Learning rate | What happens |
|---|---|
| Too small (0.001) | Converges but very slowly |
| Good (0.1) | Smooth convergence |
| Large (0.9) | Bounces back and forth, still converges |
| Too large (1.1) | **Diverges**: each step overshoots further |

```python
fig, axes = plt.subplots(1, 4, figsize=(16, 3.5), sharey=True)
xs = np.linspace(-6, 10, 200)
for ax, lr in zip(axes, [0.01, 0.1, 0.9, 1.05]):
    p = gradient_descent_1d(df, x0=-4.0, lr=lr, steps=15)
    ax.plot(xs, (xs - 3) ** 2, "b-", alpha=0.4)
    ax.plot(p, (p - 3) ** 2, "ro-", ms=4)
    ax.set_title(f"lr = {lr}")
    ax.set_ylim(0, 150)
plt.tight_layout(); plt.show()
```

### Stopping rules

- Fixed number of steps.
- Gradient is almost zero (`abs(df(x)) < 1e-6`).
- Loss stops improving.

### Local minima, saddle points, plateaus

```text
     /\        /\
    /  \      /  \__      ← local minimum (a valley that is not the lowest)
___/    \____/      \___
```

| Problem | Meaning | Common fix |
|---|---|---|
| **Local minimum** | A valley that is not the lowest | In deep nets, usually OK. Use momentum, random restarts |
| **Saddle point** | Flat in one direction, down in another | Momentum, Adam |
| **Plateau** | Very flat area, tiny gradient | Better optimizers, good initialization |

Convex functions (a single bowl, like `x²` and linear regression's loss) have **one** minimum, so gradient descent always finds it.

---

## 10. Gradient descent in 2D 🔴

Minimize `f(x, y) = x² + 3y²` (an elongated bowl). `∇f = [2x, 6y]`.

```python
f = lambda p: p[0] ** 2 + 3 * p[1] ** 2
grad = lambda p: np.array([2 * p[0], 6 * p[1]])

def gd(grad, start, lr, steps):
    p = np.array(start, dtype=float)
    path = [p.copy()]
    for _ in range(steps):
        p = p - lr * grad(p)
        path.append(p.copy())
    return np.array(path)

path = gd(grad, start=[4.0, 3.0], lr=0.15, steps=30)

# contour plot with the path
xs = np.linspace(-5, 5, 200)
ys = np.linspace(-4, 4, 200)
X, Y = np.meshgrid(xs, ys)
Z = X ** 2 + 3 * Y ** 2

plt.figure(figsize=(6, 5))
plt.contour(X, Y, Z, levels=20, cmap="viridis")
plt.plot(path[:, 0], path[:, 1], "ro-", ms=4, label="gradient descent")
plt.plot(*path[0], "go", ms=10, label="start")
plt.plot(0, 0, "k*", ms=14, label="minimum")
plt.legend(); plt.axis("equal"); plt.title("Gradient descent on x² + 3y²")
plt.show()
```

### What you will notice

- The path **zigzags** because the bowl is steeper in `y` than in `x`.
- A bigger learning rate makes the zigzag worse. Past `lr = 1/3` here, it diverges (the `y` factor `1 − 6·lr` has absolute value above 1).
- This zigzag is why optimizers such as **momentum** and **Adam** exist (Month 5).

### Learning-rate experiment

```python
for lr in [0.05, 0.15, 0.30, 0.34]:
    p = gd(grad, [4.0, 3.0], lr, 40)[-1]
    print(f"lr={lr:<5} final point={p}  f={f(p):.2e}")
```

### Scale your features

If one feature ranges 0–1 and another 0–1,000,000, the loss bowl becomes extremely elongated and descent crawls. That is why you **standardize features** (Month 1 broadcasting example).

---

## 11. Jacobian and Hessian 🟡

### Jacobian

For a function with several inputs **and** several outputs, the **Jacobian** is the matrix of all partial derivatives.

For `f(x, y) = [x·y, x + y²]`:

```text
J = [ ∂f1/∂x  ∂f1/∂y ]  =  [ y    x  ]
    [ ∂f2/∂x  ∂f2/∂y ]     [ 1   2y  ]
```

A neural network layer maps a vector to a vector, so its derivative is a Jacobian. Backpropagation is a chain of Jacobian-vector products. You will not compute these by hand.

### Hessian

The **Hessian** is the matrix of **second derivatives**. It describes the **curvature** of the loss.

For `f(x, y) = x² + 3y²`:

```text
H = [ ∂²f/∂x²   ∂²f/∂x∂y ]  =  [ 2  0 ]
    [ ∂²f/∂y∂x  ∂²f/∂y²  ]     [ 0  6 ]
```

| Hessian eigenvalues | Shape at a flat point |
|---|---|
| All positive | **Minimum** (bowl) |
| All negative | **Maximum** (hill) |
| Mixed signs | **Saddle** |

The ratio of the largest to smallest eigenvalue (here `6 / 2 = 3`) tells you how elongated the bowl is. Large ratios make gradient descent slow.

**Newton's method** uses the Hessian to take smarter steps, but for big models the Hessian is far too large, so we use first-order methods (gradient descent and its variants).

---

## 12. Integrals (basics) 🟡

An **integral** adds up infinitely many tiny pieces. Geometrically: **area under a curve**.

| Idea | Example |
|---|---|
| Derivative undone | If `F'(x) = f(x)`, then `∫f dx = F(x) + C` |
| Area from `a` to `b` | `∫ₐᵇ f(x) dx = F(b) − F(a)` |
| `∫ x² dx` | `x³/3 + C` |
| `∫ 2x dx` | `x² + C` |

### Numerical integration (area by slices)

```python
f = lambda x: x ** 2
a, b, n = 0.0, 3.0, 100_000
xs = np.linspace(a, b, n)
area = np.trapz(f(xs), xs) if hasattr(np, "trapz") else np.trapezoid(f(xs), xs)
print(area)       # about 9.0   (exact: 3³/3 = 9)
```

### Why you need integrals in ML

- **Probability:** the area under a probability density curve is a probability (Week 7).
- **Expected value** of a continuous variable is an integral.
- **Normalizing** a distribution means making its total area equal to 1.

You will rarely integrate by hand. Know what it means.

---

## 13. Taylor series 🟢

Near a point, a smooth function looks like a polynomial:

```text
f(x + h) ≈ f(x) + f'(x)·h + ½·f''(x)·h² + ...
```

- First-order (the straight tangent line) is the idea behind gradient descent.
- Second-order (adding curvature) is the idea behind Newton's method.

```python
x0, h = 1.0, 0.1
exact = np.exp(x0 + h)
first = np.exp(x0) * (1 + h)
second = np.exp(x0) * (1 + h + h ** 2 / 2)
print(exact, first, second)       # 3.004, 2.990, 3.004 (more terms = closer)
```

---

## 14. Linear regression with gradient descent 🔴

Predict `y` from `x` with a line `ŷ = w·x + b`. Loss is **mean squared error**:

```text
L = (1/n) Σ (ŷᵢ − yᵢ)²
```

Gradients (chain rule):

```text
∂L/∂w = (2/n) Σ (ŷᵢ − yᵢ) · xᵢ
∂L/∂b = (2/n) Σ (ŷᵢ − yᵢ)
```

```python
rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 100)
y = 3.0 * x + 5.0 + rng.normal(0, 2, 100)      # true w = 3, b = 5

w, b = 0.0, 0.0
lr = 0.01
history = []

for step in range(2000):
    y_hat = w * x + b
    error = y_hat - y
    loss = np.mean(error ** 2)
    dw = 2 * np.mean(error * x)
    db = 2 * np.mean(error)
    w -= lr * dw
    b -= lr * db
    history.append(loss)

print(f"w = {w:.2f}, b = {b:.2f}, final loss = {history[-1]:.2f}")   # about w=3, b=5

plt.figure(figsize=(10, 3.5))
plt.subplot(1, 2, 1)
plt.plot(history); plt.title("Loss"); plt.xlabel("step"); plt.yscale("log")
plt.subplot(1, 2, 2)
plt.scatter(x, y, alpha=0.5); plt.plot(x, w * x + b, "r-"); plt.title("Fitted line")
plt.tight_layout(); plt.show()
```

Compare with the closed-form answer:

```python
A = np.column_stack([x, np.ones_like(x)])
print(np.linalg.lstsq(A, y, rcond=None)[0])      # nearly the same w, b
```

In Month 3 you will rebuild this properly as a class.

---

## 15. Deliverable: gradient descent visualized

**Notebook title:** *Gradient descent visualized.*

### Section 1: numerical differentiation

1. Write `numerical_derivative(f, x)` (central difference).
2. Test it on `x²`, `x³`, `sin x`, `eˣ`, sigmoid. Print a small table of numerical vs exact values.
3. Show how the error changes for `h = 1e-1 ... 1e-12` on a log-log plot. Explain the U shape: truncation error falls as `h` shrinks, then rounding error takes over.

```python
f, df = np.sin, np.cos
hs = 10.0 ** -np.arange(1, 13)
errors = [abs(numerical_derivative(f, 1.0, h) - df(1.0)) for h in hs]
plt.loglog(hs, errors, "o-"); plt.xlabel("h"); plt.ylabel("error"); plt.grid(True); plt.show()
```

### Section 2: 1D gradient descent

1. Minimize `f(x) = x² − 6x + 10`.
2. Plot the curve and the steps taken (red dots).
3. Show four learning rates side by side (too small, good, bouncing, diverging).
4. Add a table: learning rate, steps to converge, final `x`.

### Section 3: 2D gradient descent

1. Minimize `f(x, y) = x² + 3y²` with a contour plot and the path.
2. Try two or three starting points.
3. Show the zigzag effect and a learning rate that diverges.
4. Bonus: compare with **momentum**:

```python
def gd_momentum(grad, start, lr, beta, steps):
    p = np.array(start, dtype=float)
    v = np.zeros_like(p)
    path = [p.copy()]
    for _ in range(steps):
        v = beta * v - lr * grad(p)
        p = p + v
        path.append(p.copy())
    return np.array(path)
```

### Section 4: a non-convex function

Use `f(x) = x⁴ − 3x³ + 2` or `f(x) = sin(3x) + 0.5·x²` and show that different starting points reach different minima.

### Section 5: gradient descent for linear regression

Reuse the code from section 14 and plot the loss curve and fitted line.

### Section 6: backprop by hand

Reproduce the tiny graph from section 8 with code. Show your hand-derived gradients next to the numerical gradients.

### Section 7: conclusion

Write 5–8 sentences:

- What does a derivative tell you?
- How does the learning rate change behavior?
- Why does the chain rule matter for deep learning?
- Where did gradient descent struggle?

### Deliverable checklist

- [ ] Numerical derivative with an error plot.
- [ ] 1D and 2D descent with plots of the paths.
- [ ] Learning rate experiment (including divergence).
- [ ] Linear regression fitted by gradient descent.
- [ ] Hand-derived gradients checked against numerical ones.
- [ ] Written conclusion.
- [ ] Pushed to GitHub.

---

## 16. Exercises

1. Differentiate by hand: `f(x) = 4x³ − 2x² + 7`.
2. Differentiate `f(x) = (2x + 5)³` with the chain rule.
3. Find the minimum of `f(x) = x² − 8x + 20`.
4. Find `∂f/∂x` and `∂f/∂y` for `f(x, y) = x³y + 2y²`.
5. Compute the gradient of `f(x, y) = x² + y²` at `(3, 4)`. In which direction does `f` increase fastest?
6. Derive `σ'(x) = σ(x)(1 − σ(x))` from `σ(x) = 1 / (1 + e⁻ˣ)`.
7. Do two steps of gradient descent on `f(x) = x²` from `x = 5` with `lr = 0.3` by hand.
8. For `ŷ = w·x`, `L = (ŷ − y)²`, with `w = 1`, `x = 2`, `y = 6`, compute `∂L/∂w` and take one step with `lr = 0.1`.
9. Why does `lr = 1.2` diverge on `f(x) = x²`?
10. Write `numerical_gradient` and use it to check `f(x, y) = x²y + y³` at `(1, 2)`.
11. Build a computational graph for `L = (σ(w·x + b) − y)²` and compute all gradients for `w = 0.5, x = 2, b = 0, y = 1`.
12. Implement gradient descent with a stopping rule (`abs(grad) < 1e-6`) and report how many steps it took.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | `12x² − 4x` |
| 2 | `6(2x + 5)²` |
| 3 | `x = 4`, minimum value `4` |
| 4 | `∂f/∂x = 3x²y`, `∂f/∂y = x³ + 4y` |
| 5 | `[6, 8]`. Increases fastest in direction `[0.6, 0.8]` (away from the origin) |
| 7 | `5 → 2 → 0.8`. Each step multiplies `x` by `1 − 2·0.3 = 0.4` (`5 − 0.3·10 = 2`, then `2 − 0.3·4 = 0.8`) |
| 8 | `ŷ = 2`, `∂L/∂w = 2(2 − 6)·2 = −16`, new `w = 1 + 1.6 = 2.6` |
| 9 | Each step multiplies `x` by `1 − 2·1.2 = −1.4`, and `abs(−1.4) > 1`, so it grows |

---

## 17. Common mistakes

| Mistake | Fix |
|---|---|
| Updating with `+` instead of `−` | Gradient descent **subtracts** the gradient |
| Learning rate too large (loss increases or becomes `nan`) | Reduce it by 10× |
| Forgetting the chain rule factors | Write the computational graph first |
| Mixing up `∂` and `d` | `∂` is a partial derivative (others held fixed) |
| Not averaging the gradient over samples | Use `np.mean` or divide by `n` |
| Using unscaled features | Standardize them first |
| Trusting your hand gradient without a check | Compare with the numerical gradient |
| `h` too tiny in numerical differentiation | Use about `1e-5` |
| Confusing derivative (slope) with the value of the function | Slope is how fast it changes |

---

## 18. Self-check

- [ ] I can say what a derivative means in plain words.
- [ ] I know the power, product, quotient and chain rules.
- [ ] I can compute partial derivatives and assemble a gradient.
- [ ] I can explain why `−∇f` points downhill.
- [ ] I can do a forward and backward pass on a small graph by hand.
- [ ] I can implement gradient descent in 1D and 2D.
- [ ] I can predict what too-small and too-large learning rates do.
- [ ] I can check a gradient numerically.
- [ ] I know what Jacobian and Hessian are conceptually.
- [ ] My gradient descent notebook is on GitHub.

### Quick quiz

1. What is `d/dx (x⁵)`? **`5x⁴`**
2. What does `∇f = 0` mean? **A flat point: minimum, maximum or saddle.**
3. Why does gradient descent subtract the gradient? **The gradient points uphill, so the negative gradient points downhill.**
4. What goes wrong with a learning rate that is too large? **Steps overshoot and the loss can grow or diverge.**
5. What is backpropagation in one sentence? **Applying the chain rule backward through a computational graph to get every gradient efficiently.**

### 🎥 Parallel watching

3Blue1Brown, *Essence of Calculus* (episodes 1–6 and the chain rule) and *Neural Networks* chapters 2–4 (gradient descent and backpropagation).

[⬅ Week 5](week-05-linear-algebra.md) · [Month 2 index](README.md) · [Next: Week 7 ➡](week-07-probability.md)
