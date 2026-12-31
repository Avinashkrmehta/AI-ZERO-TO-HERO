# Week 10: Logistic Regression and Regularization

[⬅ Week 9](week-09-ml-workflow-and-linear-regression.md) · [Month 3 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 11 ➡](week-11-evaluation-metrics-and-decision-trees.md)

> **Goal of this week:** build a classifier from scratch, understand why it outputs probabilities, and learn regularization, the main tool against overfitting.
> **Time:** 10–14 hours · **Deliverable:** `logistic_regression.py` with L2 regularization, plus a notebook with decision-boundary plots.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [Classification problems](#1-classification-problems-)
2. [Why not linear regression for classification](#2-why-not-linear-regression-for-classification-)
3. [The sigmoid function](#3-the-sigmoid-function-)
4. [The logistic regression model](#4-the-logistic-regression-model-)
5. [Log-odds: reading the weights](#5-log-odds-reading-the-weights-)
6. [The loss: binary cross-entropy](#6-the-loss-binary-cross-entropy-)
7. [Gradient descent for logistic regression](#7-gradient-descent-for-logistic-regression-)
8. [The decision boundary](#8-the-decision-boundary-)
9. [Polynomial features for curved boundaries](#9-polynomial-features-for-curved-boundaries-)
10. [Regularization: why it exists](#10-regularization-why-it-exists-)
11. [L2 (ridge) regularization](#11-l2-ridge-regularization-)
12. [L1 (lasso) regularization](#12-l1-lasso-regularization-)
13. [Elastic net](#13-elastic-net-)
14. [Choosing the regularization strength](#14-choosing-the-regularization-strength-)
15. [Thresholds and probabilities](#15-thresholds-and-probabilities-)
16. [Multi-class: one-vs-rest and softmax](#16-multi-class-one-vs-rest-and-softmax-)
17. [Logistic regression in scikit-learn](#17-logistic-regression-in-scikit-learn-)
18. [Deliverable: `logistic_regression.py` and notebook](#18-deliverable-logistic_regressionpy-and-notebook)
19. [Exercises](#19-exercises)
20. [Common mistakes](#20-common-mistakes)
21. [Self-check](#21-self-check)

```python
import numpy as np
import matplotlib.pyplot as plt
```

---

## 1. Classification problems 🔴

The answer is a **category**, not a number.

| Type | Classes | Examples |
|---|---|---|
| **Binary** | 2 | Spam or not, disease or not, fraud or not, will the customer leave |
| **Multi-class** | 3 or more, exactly one is right | Digit 0–9, type of flower, news topic |
| **Multi-label** | Several can be right at once | Tags on a photo (beach, sunset, people) |

For binary problems we label the classes `1` (**positive**, the thing you're looking for) and `0` (**negative**). "Positive" does not mean "good". In a disease test, *having the disease* is the positive class.

---

## 2. Why not linear regression for classification 🔴

You could fit a line to labels 0 and 1 and say "predict 1 if the output is above 0.5". It breaks in three ways:

| Problem | What happens |
|---|---|
| Outputs are not probabilities | The line gives −0.4 or 1.7, which have no meaning |
| Sensitive to far-away points | One extreme but correctly labeled point tilts the line and moves the cut-off |
| Wrong loss | MSE punishes confident correct predictions that overshoot 1 |

We need a model whose output is always **between 0 and 1**. The sigmoid does exactly that.

---

## 3. The sigmoid function 🔴

```text
σ(z) = 1 / (1 + e^(−z))
```

| `z` | `σ(z)` |
|:-:|:-:|
| −∞ | → 0 |
| −4 | 0.018 |
| −2 | 0.119 |
| 0 | **0.5** |
| 2 | 0.881 |
| 4 | 0.982 |
| +∞ | → 1 |

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

z = np.linspace(-8, 8, 200)
plt.plot(z, sigmoid(z))
plt.axhline(0.5, color="gray", ls="--"); plt.axvline(0, color="gray", ls="--")
plt.title("Sigmoid"); plt.xlabel("z"); plt.ylabel("σ(z)"); plt.grid(True); plt.show()
```

Properties:

- Output is always in `(0, 1)`, so it can be read as a probability.
- `σ(−z) = 1 − σ(z)`.
- Derivative: `σ'(z) = σ(z)·(1 − σ(z))` (you derived it in Month 2).

### A numerically safe version

For large negative `z`, `np.exp(-z)` overflows. This version avoids that:

```python
def sigmoid(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))                       # always ≤ 1, never overflows
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))

print(sigmoid(np.array([-1000.0, 0.0, 1000.0])))   # [0.  0.5 1. ]
```

---

## 4. The logistic regression model 🔴

Two steps:

```text
1. linear score       z = w · x + b           (same as linear regression)
2. squash to (0, 1)   p = σ(z)                (probability of class 1)
3. decide             ŷ = 1 if p ≥ 0.5 else 0
```

```text
 x ──▶ [ w·x + b ] ──▶ z ──▶ [ sigmoid ] ──▶ p = P(y=1 | x) ──▶ threshold ──▶ class
```

**Example.** A spam model with one feature, the number of `$` signs, has `w = 0.8`, `b = −3`.

| `$` signs | `z = 0.8x − 3` | `p` | Prediction |
|:-:|:-:|:-:|:-:|
| 0 | −3.0 | 0.047 | not spam |
| 3 | −0.6 | 0.354 | not spam |
| 5 | 1.0 | 0.731 | spam |
| 10 | 5.0 | 0.993 | spam |

> Despite its name, logistic **regression** is a **classification** model. The name comes from the fact that it regresses the log-odds (next section).

This exact structure, a weighted sum followed by a non-linear squashing function, is **one neuron** of a neural network. You will meet it again in Month 5.

---

## 5. Log-odds: reading the weights 🟡

**Odds** compare the chance of yes to the chance of no:

```text
odds = p / (1 − p)          p = 0.8 → odds = 4  ("4 to 1")
```

Taking the log of the odds gives back the linear score:

```text
log( p / (1 − p) ) = w · x + b         ← this is called the logit
```

### Meaning of a weight

Increasing feature `xⱼ` by 1 adds `wⱼ` to the log-odds, which **multiplies the odds by `e^wⱼ`**.

| Weight | Odds multiplied by | Meaning |
|:-:|:-:|---|
| `0.7` | `e^0.7 ≈ 2.0` | Each unit doubles the odds |
| `0` | `1` | No effect |
| `−0.7` | `0.5` | Each unit halves the odds |

In the spam example, `w = 0.8` means each extra `$` multiplies the odds of spam by `e^0.8 ≈ 2.2`.

Same cautions as Week 9: these are associations, and compare weights only on standardized features.

---

## 6. The loss: binary cross-entropy 🔴

You derived this in Month 2 (Week 8) from maximum likelihood. Here it is in practice.

```text
loss for one example = −[ y · log(p) + (1 − y) · log(1 − p) ]
total loss           = average over all examples
```

Only one term is active for each example:

| True label | Active term | Loss when `p` is... |
|:-:|---|---|
| `y = 1` | `−log(p)` | small when `p` is near 1, huge when `p` is near 0 |
| `y = 0` | `−log(1 − p)` | small when `p` is near 0, huge when `p` is near 1 |

| True `y` | Predicted `p` | Loss |
|:-:|:-:|:-:|
| 1 | 0.95 | 0.05 |
| 1 | 0.6 | 0.51 |
| 1 | 0.1 | 2.30 |
| 0 | 0.1 | 0.11 |
| 0 | 0.9 | 2.30 |

Confident wrong answers are punished heavily. That is the behavior we want.

```python
def binary_cross_entropy(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)              # never take log(0)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

y = np.array([1, 0, 1, 1])
p = np.array([0.9, 0.2, 0.7, 0.4])
print(binary_cross_entropy(y, p))      # about 0.400
```

### Why not MSE?

With a sigmoid, MSE gives a non-convex loss (gradient descent can get stuck) and tiny gradients when the model is confidently wrong. Cross-entropy is **convex** for logistic regression, so there is one global minimum, and its gradient stays large when the error is large.

### A starting value worth knowing

With all weights at zero, every `p = 0.5` and the loss is `−log(0.5) = 0.693`. Your training loss should start there and go down.

---

## 7. Gradient descent for logistic regression 🔴

### The gradients (surprisingly simple)

```text
p           = σ(X @ w + b)
∂loss/∂w    = (1/n) · Xᵀ (p − y)
∂loss/∂b    = (1/n) · Σ (p − y)
```

This is the **same form** as linear regression's gradient (prediction minus target, times the input). The sigmoid's derivative cancels neatly with the cross-entropy, as you saw in Month 2.

### The loop

```python
def fit_logistic(X, y, lr=0.1, n_iter=2000):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(n_iter):
        p = sigmoid(X @ w + b)
        w -= lr * (X.T @ (p - y)) / n
        b -= lr * np.mean(p - y)
    return w, b
```

There is **no closed-form solution** (no normal equation) for logistic regression, so an iterative method is required. scikit-learn uses faster second-order solvers such as L-BFGS, but the idea is the same.

### Quick check on toy data

```python
rng = np.random.default_rng(0)
X0 = rng.normal([-2, -2], 1.0, size=(100, 2))
X1 = rng.normal([2, 2], 1.0, size=(100, 2))
X = np.vstack([X0, X1])
y = np.r_[np.zeros(100), np.ones(100)]

w, b = fit_logistic(X, y)
acc = ((sigmoid(X @ w + b) >= 0.5) == y).mean()
print(w, b, acc)           # accuracy close to 1.0
```

---

## 8. The decision boundary 🔴

The model predicts class 1 when `p ≥ 0.5`, which means `z ≥ 0`:

```text
decision boundary:   w · x + b = 0
```

With two features this is a **straight line**:

```text
w1·x1 + w2·x2 + b = 0     →     x2 = −(w1·x1 + b) / w2
```

Logistic regression is a **linear classifier**: its boundary is always a line (2D), a plane (3D), or a hyperplane.

### Plotting a boundary (reusable helper)

```python
def plot_decision_boundary(predict_proba, X, y, ax=None, title=""):
    ax = ax or plt.gca()
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    probs = predict_proba(grid).reshape(xx.shape)
    ax.contourf(xx, yy, probs, levels=20, cmap="RdBu_r", alpha=0.6)
    ax.contour(xx, yy, probs, levels=[0.5], colors="k", linewidths=2)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", edgecolors="k", s=25)
    ax.set_title(title)

plot_decision_boundary(lambda G: sigmoid(G @ w + b), X, y, title="Logistic regression boundary")
plt.show()
```

The colors show the predicted probability. The black line is where `p = 0.5`.

---

## 9. Polynomial features for curved boundaries 🟡

If the classes are not separable by a straight line (two interleaving moons, a circle inside a ring), add **polynomial features**: `x1², x1·x2, x2², ...`. The boundary is still linear in the new features, but it becomes a curve in the original space.

```python
from sklearn.datasets import make_moons
from sklearn.preprocessing import PolynomialFeatures

X_m, y_m = make_moons(400, noise=0.25, random_state=1)

poly = PolynomialFeatures(degree=5, include_bias=False)
X_poly = poly.fit_transform(X_m)
print(X_m.shape, "→", X_poly.shape)        # (400, 2) → (400, 20)
```

| Degree | Features from 2 inputs | Boundary |
|:-:|:-:|---|
| 1 | 2 | Straight line |
| 2 | 5 | Ellipse, parabola |
| 5 | 20 | Flexible curve |
| 10 | 65 | Very wiggly, overfitting risk |

More features = more flexibility = more risk of overfitting. That is where **regularization** comes in.

> On this moons dataset, a plain linear model already reaches about 88% test accuracy and degree 5 reaches about 89%. Polynomial features make the biggest difference on data that is clearly curved, such as a circle inside a ring (`make_circles`), where no straight line can separate the classes. Try it in the deliverable and compare.

---

## 10. Regularization: why it exists 🔴

A flexible model can fit training noise perfectly by using **huge weights**. Huge weights mean that tiny changes in input cause wild changes in output, which is overfitting.

**Regularization** adds a penalty for large weights to the loss:

```text
total loss = data loss  +  λ · penalty(w)
```

- `λ` (lambda) is a **hyperparameter** that sets how strong the penalty is.
- `λ = 0`: no regularization.
- Large `λ`: weights are pushed toward zero, so the model becomes simpler.

> The bias `b` is normally **not** regularized. It only shifts the output and does not cause overfitting.

### A special case: perfectly separable data

If one feature separates the classes perfectly, logistic regression without regularization keeps growing the weight forever, because a steeper sigmoid always lowers the loss a little more.

```python
x = np.array([-3, -2, -1, 1, 2, 3.0]).reshape(-1, 1)
y = np.array([0, 0, 0, 1, 1, 1])
# after 3,000 steps: without regularization w ≈ 6.2 and still growing
#                    with L2 (λ = 0.1)       w ≈ 1.3 and stable
```

Regularization keeps the weights finite and the probabilities sensible.

---

## 11. L2 (ridge) regularization 🔴

```text
loss = cross-entropy  +  (λ / 2) · Σ wⱼ²
gradient for w gains  +  λ · w
```

The update becomes:

```text
w ← w − lr · ( (1/n)·Xᵀ(p − y) + λ·w )
```

The extra `λ·w` term shrinks every weight a little on each step. That is why L2 is also called **weight decay** in deep learning.

| Property | L2 |
|---|---|
| Effect on weights | Shrinks all of them smoothly toward 0, rarely exactly 0 |
| Correlated features | Spreads weight across them |
| Bayesian view (Week 8) | Gaussian prior on weights (MAP) |
| Linear regression version | Called **ridge regression** |

### Effect of λ (breast cancer data, standardized)

| λ | Size of weights `‖w‖` | Test accuracy |
|:-:|:-:|:-:|
| 0 | 3.83 | 0.965 |
| 0.01 | 2.31 | 0.951 |
| 0.1 | 1.11 | 0.958 |
| 1.0 | 0.44 | 0.930 |

Larger λ means smaller weights. Too large and the model underfits (accuracy drops). The best λ is found on validation data, not guessed.

### Ridge regression has a closed form

For linear regression, L2 still allows an exact solution:

```text
θ = (XᵀX + λI)⁻¹ Xᵀ y
```

Adding `λI` also makes `XᵀX` invertible when features are duplicated (the multicollinearity problem from Week 9).

---

## 12. L1 (lasso) regularization 🔴

```text
loss = data loss  +  λ · Σ |wⱼ|
```

| Property | L1 |
|---|---|
| Effect on weights | Pushes many weights to **exactly zero** |
| Result | **Sparse** model, automatic **feature selection** |
| Correlated features | Tends to keep one and drop the others |
| Bayesian view | Laplace prior on weights |
| Linear regression version | Called **lasso** |

### Why L1 gives exact zeros

```text
L2 penalty w²   → its gradient 2w shrinks as w gets small, so w approaches 0 but slows down
L1 penalty |w|  → its gradient is a constant ±1, so it keeps pushing until w hits 0
```

Geometric picture: the L1 constraint region is a diamond with sharp corners on the axes. The best solution often lands on a corner, where some weights are exactly zero.

```text
      L2: circle               L1: diamond
        ___                       /\
      /     \                    /  \
     |   •   |                  <  •  >     ← corners on the axes
      \_____/                    \  /
                                  \/
```

### In practice

Plain gradient descent with L1 only gets weights *near* zero, because `|w|` has no derivative at 0. Proper solvers (coordinate descent, proximal methods) set them to exactly zero. On the breast cancer data, scikit-learn's L1 model with `C = 0.1` kept only 7 of 30 features, with accuracy similar to the full model.

```python
from sklearn.linear_model import LogisticRegression
lasso = LogisticRegression(penalty="l1", solver="liblinear", C=0.1)
# after fitting: np.sum(lasso.coef_ == 0)  → many exact zeros
```

---

## 13. Elastic net 🟡

A mix of both penalties:

```text
penalty = α · Σ|wⱼ|  +  (1 − α) · Σ wⱼ²       (α between 0 and 1)
```

| Use it when | Because |
|---|---|
| You want some feature selection **and** stability | L1 gives zeros, L2 handles correlated features |
| You have many correlated features | Pure L1 picks one at random |

```python
from sklearn.linear_model import LogisticRegression, ElasticNet
clf = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0, max_iter=5000)
```

### Summary of the three

| | L2 (ridge) | L1 (lasso) | Elastic net |
|---|---|---|---|
| Penalty | `Σw²` | `Σ\|w\|` | Both |
| Exact zeros | No | Yes | Some |
| Feature selection | No | Yes | Yes |
| Correlated features | Shares weight | Picks one | Shares and selects |
| Default choice | ✅ Start here | When you want a small model | When features are correlated |

---

## 14. Choosing the regularization strength 🔴

λ is a hyperparameter. Choose it with validation data:

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
scaler = StandardScaler().fit(X_tr)
X_tr_s, X_val_s = scaler.transform(X_tr), scaler.transform(X_val)

Cs = np.logspace(-3, 3, 13)            # scikit-learn uses C = 1/λ
train_acc, val_acc = [], []
for C in Cs:
    m = LogisticRegression(C=C, max_iter=5000).fit(X_tr_s, y_tr)
    train_acc.append(m.score(X_tr_s, y_tr))
    val_acc.append(m.score(X_val_s, y_val))

plt.semilogx(Cs, train_acc, "o-", label="train")
plt.semilogx(Cs, val_acc, "o-", label="validation")
plt.xlabel("C (larger = weaker regularization)"); plt.ylabel("accuracy"); plt.legend(); plt.grid(True)
plt.show()
```

> ⚠️ In scikit-learn, **`C` is the inverse of λ**. A **small `C` means strong regularization**. This trips up almost everyone once.

Reading the plot:

```text
small C (strong penalty)  → train and val both low   → underfitting
large C (weak penalty)    → train high, val drops    → overfitting
best C                    → highest validation score
```

Always **scale features** before regularizing. Otherwise the penalty hits features unevenly just because of their units.

---

## 15. Thresholds and probabilities 🟡

The 0.5 threshold is a default, not a law.

| Situation | Better threshold | Why |
|---|---|---|
| Missing a positive is very costly (cancer screening) | Lower, e.g. 0.2 | Catch more positives, accept more false alarms |
| False alarms are costly (blocking a real payment) | Higher, e.g. 0.8 | Only act when confident |

Effect on a breast cancer model (positive class = benign in this dataset):

| Threshold | Precision | Recall | False positives | False negatives |
|:-:|:-:|:-:|:-:|:-:|
| 0.2 | 0.947 | 1.000 | 6 | 0 |
| 0.5 | 0.972 | 0.963 | 3 | 4 |
| 0.8 | 0.980 | 0.935 | 2 | 7 |
| 0.95 | 1.000 | 0.832 | 0 | 18 |

Precision and recall are defined in Week 11. The idea here: **moving the threshold trades one kind of error for another.** Choose it with validation data, based on the real cost of each mistake.

### Are the probabilities trustworthy?

Logistic regression usually gives reasonably **calibrated** probabilities (when it says 70%, it is right about 70% of the time). Many other models do not. Calibration comes up again in Month 4.

---

## 16. Multi-class: one-vs-rest and softmax 🟡

### One-vs-rest (OvR)

Train one binary classifier per class ("is it class k or not?"), then pick the class with the highest score.

### Softmax (multinomial) regression

One model with a weight vector per class, and softmax (Month 2) turns the scores into probabilities that sum to 1:

```text
zₖ = wₖ · x + bₖ          for each class k
pₖ = softmax(z)ₖ
loss = cross-entropy = −log p(true class)
gradient for class k = (pₖ − yₖ) · x       (same p − y pattern)
```

```python
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
X = (X - X.mean(0)) / X.std(0)
K, n = 3, len(y)
W, b = np.zeros((4, K)), np.zeros(K)
Y = np.eye(K)[y]                             # one-hot labels

for _ in range(1000):
    Z = X @ W + b
    Z -= Z.max(axis=1, keepdims=True)        # numerical stability
    P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
    W -= 0.1 * X.T @ (P - Y) / n
    b -= 0.1 * (P - Y).mean(axis=0)

print("accuracy:", (np.argmax(X @ W + b, axis=1) == y).mean())    # about 0.97
```

This is exactly the **final layer of almost every neural network classifier**, including the vocabulary prediction in language models.

---

## 17. Logistic regression in scikit-learn 🔴

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

clf = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=1.0, max_iter=1000),     # L2 by default
)
clf.fit(X_tr, y_tr)

clf.predict(X_val)            # class labels
clf.predict_proba(X_val)      # probabilities, one column per class
clf.score(X_val, y_val)       # accuracy
```

| Parameter | Meaning |
|---|---|
| `penalty` | `"l2"` (default), `"l1"`, `"elasticnet"`, or `None` |
| `C` | Inverse regularization strength (small = strong) |
| `solver` | `"lbfgs"` (default), `"liblinear"` (supports L1), `"saga"` (all penalties, large data) |
| `max_iter` | Raise it if you see a convergence warning |
| `class_weight` | `"balanced"` for imbalanced classes |

`make_pipeline` fits the scaler on the training data only, so it also prevents the leakage from Week 9.

---

## 18. Deliverable: `logistic_regression.py` and notebook

### `logistic_regression.py`

```python
import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


class LogisticRegression:
    """Binary logistic regression trained with batch gradient descent.

    Parameters
    ----------
    lr : learning rate
    n_iter : number of gradient descent steps
    l2 : L2 penalty strength (lambda). 0 means no regularization
    l1 : L1 penalty strength (subgradient, gives near-zero weights)
    standardize : scale features using the training mean and std
    """

    def __init__(self, lr=0.1, n_iter=2000, l2=0.0, l1=0.0, standardize=True):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.l1 = l1
        self.standardize = standardize

    def _prep(self, X, fit=False):
        X = np.asarray(X, dtype=float)
        if self.standardize:
            if fit:
                self.mu_ = X.mean(axis=0)
                self.sigma_ = X.std(axis=0)
                self.sigma_[self.sigma_ == 0] = 1.0
            X = (X - self.mu_) / self.sigma_
        return X

    def _loss(self, p, y, w):
        eps = 1e-12
        data = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        return data + 0.5 * self.l2 * np.sum(w ** 2) + self.l1 * np.sum(np.abs(w))

    def fit(self, X, y):
        X = self._prep(X, fit=True)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        w, b = np.zeros(d), 0.0
        self.history_ = []
        for _ in range(self.n_iter):
            p = sigmoid(X @ w + b)
            self.history_.append(self._loss(p, y, w))
            grad_w = X.T @ (p - y) / n + self.l2 * w + self.l1 * np.sign(w)
            grad_b = np.mean(p - y)
            w -= self.lr * grad_w
            b -= self.lr * grad_b
        self.w_, self.b_ = w, b
        return self

    def predict_proba(self, X):
        return sigmoid(self._prep(X) @ self.w_ + self.b_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
```

### Notebook outline

**1. Toy 2D data.** Two Gaussian blobs. Train your model, plot the loss curve (it should start at 0.693) and the decision boundary.

**2. Real data: breast cancer.**

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from logistic_regression import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

mine = LogisticRegression(lr=0.1, n_iter=2000, l2=0.01).fit(X_tr, y_tr)
print("my accuracy:", mine.score(X_te, y_te))        # about 0.95
```

**3. Compare with scikit-learn.** Match the penalty: your `l2 = λ` corresponds to `C = 1 / (n_train · λ)` in scikit-learn.

```python
from sklearn.linear_model import LogisticRegression as SKLogReg
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler().fit(X_tr)
sk = SKLogReg(C=1 / (len(y_tr) * 0.01), max_iter=5000).fit(scaler.transform(X_tr), y_tr)
print("sklearn accuracy:", sk.score(scaler.transform(X_te), y_te))
print("largest weight difference:", np.max(np.abs(sk.coef_[0] - mine.w_)))   # small (about 0.01)
```

**4. Regularization path.** Train with `l2` in `[0, 0.001, 0.01, 0.1, 1, 10]`. Plot `‖w‖` and train/test accuracy against `l2`. Plot each weight's value against `l2` (a "coefficient path").

**5. L1 vs L2.** Use scikit-learn with `penalty="l1"` (`solver="liblinear"`) at several `C` values. Count how many weights are exactly zero. Show which features survive.

**6. Decision boundaries with polynomial features.** Use `make_circles(400, noise=0.1, factor=0.4)` and `make_moons`. Draw a grid of plots: rows are polynomial degree (1, 3, 8), columns are regularization strength (none, medium, strong). Write what you see about under- and overfitting.

**7. Thresholds.** Show predictions at thresholds 0.2, 0.5, 0.8. Count false positives and false negatives at each.

**8. Separable data.** Reproduce the "weights grow forever" effect without regularization and show that L2 fixes it.

**9. Conclusion.** Explain in your own words: why cross-entropy instead of MSE, what L2 and L1 do, what `C` means in scikit-learn, and when you would change the threshold.

### Deliverable checklist

- [ ] `logistic_regression.py` with L2 (and optional L1).
- [ ] Loss curve starting at 0.693 and decreasing.
- [ ] Accuracy close to scikit-learn on breast cancer data.
- [ ] Regularization path plots.
- [ ] L1 sparsity demo.
- [ ] Decision boundary grid (degree × regularization).
- [ ] Threshold experiment.
- [ ] Written conclusion.
- [ ] Pushed to GitHub.

---

## 19. Exercises

1. Compute `σ(0)`, `σ(2)` and `σ(−2)`. Check that `σ(2) + σ(−2) = 1`.
2. A model has `w = [1.5, −0.5]`, `b = −1`. Find `p` for `x = [2, 1]`. Which class is predicted?
3. For that model, write the decision boundary as `x2 = ...`.
4. Compute the binary cross-entropy for `y = [1, 0]`, `p = [0.8, 0.3]`.
5. A weight is `0.4` on a standardized feature. By what factor do the odds change when that feature increases by one standard deviation?
6. Why does the loss start at 0.693 when all weights are zero?
7. Write the gradient descent update for `w` with L2 regularization.
8. You have 1,000 features and only 200 examples. Would you choose L1 or L2? Why?
9. In scikit-learn, does `C = 0.01` mean strong or weak regularization?
10. Why shouldn't you regularize the bias?
11. A fraud model misses too many frauds. What simple change can you make without retraining?
12. Write softmax for `z = [1, 2, 3]` and the cross-entropy if the true class is index 0.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | `0.5`, `0.881`, `0.119`. Sum is 1 |
| 2 | `z = 3 − 0.5 − 1 = 1.5`, `p ≈ 0.818`, class 1 |
| 3 | `1.5x1 − 0.5x2 − 1 = 0` → `x2 = 3x1 − 2` |
| 4 | `−(ln 0.8 + ln 0.7)/2 ≈ (0.223 + 0.357)/2 = 0.290` |
| 5 | `e^0.4 ≈ 1.49` |
| 6 | Every `p = 0.5`, and `−log(0.5) = 0.693` |
| 7 | `w ← w − lr·( Xᵀ(p − y)/n + λ·w )` |
| 8 | L1. It selects a small subset of features |
| 9 | Strong (C is the inverse of λ) |
| 10 | It only shifts the output and does not cause overfitting |
| 11 | Lower the decision threshold |
| 12 | softmax ≈ `[0.090, 0.245, 0.665]`. Loss `= −ln 0.090 ≈ 2.41` |

---

## 20. Common mistakes

| Mistake | Fix |
|---|---|
| Using MSE as the loss | Use binary cross-entropy |
| `np.exp` overflow warnings | Use the stable sigmoid |
| `log(0)` gives `nan` | Clip probabilities with a small epsilon |
| Not scaling before regularizing | Standardize first |
| Thinking larger `C` means more regularization | `C = 1/λ`, small `C` is strong |
| Treating 0.5 as the only threshold | Choose the threshold from costs and validation data |
| Reading the probability as certainty | 0.6 means "uncertain", not "yes" |
| Ignoring a convergence warning | Increase `max_iter` or scale the data |
| Regularizing the bias | Leave `b` out of the penalty |
| Using accuracy alone on imbalanced data | Use precision, recall, F1 (Week 11) |

---

## 21. Self-check

- [ ] I can explain why linear regression is wrong for classification.
- [ ] I can write the sigmoid and its derivative, and a stable version.
- [ ] I can explain logistic regression as "linear score, then sigmoid".
- [ ] I can interpret a weight through the odds ratio `e^w`.
- [ ] I can compute binary cross-entropy by hand.
- [ ] I know the gradient is `Xᵀ(p − y)/n`.
- [ ] I can draw a decision boundary and explain why it is linear.
- [ ] I can use polynomial features to bend the boundary.
- [ ] I can explain L1, L2 and elastic net, and when each is used.
- [ ] I know `C = 1/λ` in scikit-learn.
- [ ] I can choose λ (or `C`) with validation data.
- [ ] I can explain how changing the threshold trades errors.
- [ ] My `logistic_regression.py` matches scikit-learn and is on GitHub.

### Quick quiz

1. What does the sigmoid output? **A number between 0 and 1, read as `P(y = 1 | x)`.**
2. What is the decision boundary of logistic regression? **The set where `w·x + b = 0`, a straight line or hyperplane.**
3. Which penalty creates exact zeros? **L1.**
4. What happens to unregularized logistic regression on perfectly separable data? **The weights grow without limit.**
5. What is the gradient of cross-entropy with respect to `z`? **`p − y`.**

### 🎥 Parallel learning

Andrew Ng, *Machine Learning Specialization*, Course 1, week 3 (classification, logistic regression, overfitting and regularization).

[⬅ Week 9](week-09-ml-workflow-and-linear-regression.md) · [Month 3 index](README.md) · [Next: Week 11 ➡](week-11-evaluation-metrics-and-decision-trees.md)
