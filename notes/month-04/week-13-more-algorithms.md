# Week 13: More Algorithms (k-NN, Naive Bayes, SVM) and Stacking

[⬅ Month 3 Week 12](../month-03/week-12-ensembles-and-titanic.md) · [Month 4 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 14 ➡](week-14-unsupervised-learning.md)

> **Goal of this week:** add three classic algorithms to your toolbox, understand when each one shines, and learn to compare many models fairly with one shared cross-validation setup.
> **Time:** 10–14 hours · **Deliverable:** a model comparison notebook with six or more algorithms on the same CV folds.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [Why learn more algorithms](#1-why-learn-more-algorithms)
2. [k-nearest neighbors (k-NN)](#2-k-nearest-neighbors-k-nn-)
3. [Distance and the curse of dimensionality](#3-distance-and-the-curse-of-dimensionality-)
4. [k-NN from scratch](#4-k-nn-from-scratch-)
5. [Naive Bayes](#5-naive-bayes-)
6. [Gaussian Naive Bayes from scratch](#6-gaussian-naive-bayes-from-scratch-)
7. [Naive Bayes for text](#7-naive-bayes-for-text-)
8. [Support vector machines: the maximum margin](#8-support-vector-machines-the-maximum-margin-)
9. [Soft margin and the C parameter](#9-soft-margin-and-the-c-parameter-)
10. [Kernels: curved boundaries](#10-kernels-curved-boundaries-)
11. [Tuning an RBF SVM: C and gamma](#11-tuning-an-rbf-svm-c-and-gamma-)
12. [Voting and stacking](#12-voting-and-stacking-)
13. [Choosing an algorithm](#13-choosing-an-algorithm-)
14. [Deliverable: model comparison notebook](#14-deliverable-model-comparison-notebook)
15. [Exercises](#15-exercises)
16. [Common mistakes](#16-common-mistakes)
17. [Self-check](#17-self-check)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
```

---

## 1. Why learn more algorithms

There is no single best model (this is called the **no free lunch** idea). Each algorithm makes different assumptions, so each wins on different data.

| Algorithm | Core idea | Assumption |
|---|---|---|
| Linear / logistic regression | Weighted sum of features | Classes are separable by a straight line (or plane) |
| Decision tree / forest / boosting | Yes/no questions | Patterns line up with feature thresholds |
| **k-NN** | "You are like your neighbors" | Similar inputs have similar outputs |
| **Naive Bayes** | Probabilities per feature, multiplied | Features are independent given the class |
| **SVM** | The widest possible gap between classes | A clear margin exists (possibly after a kernel transform) |

Knowing several algorithms gives you better baselines, better ensembles, and better intuition about your data.

---

## 2. k-nearest neighbors (k-NN) 🟡

### The idea

To classify a new point, look at the `k` closest training points and take a **majority vote**. For regression, take their **average**.

```text
        ○ ○                 ? = new point
      ○  ?  ●               k = 3 nearest: ○ ○ ●  → predict ○
        ● ●
```

### Properties

| Property | Detail |
|---|---|
| Training | None. It just **stores** the data ("lazy learning") |
| Prediction | Slow: compute the distance to every training point |
| Hyperparameters | `k`, the distance metric, `weights` (`"uniform"` or `"distance"`) |
| Decision boundary | Any shape, follows the data |
| Needs scaling? | **Yes, always** |

### The effect of `k`

| `k` | Behavior |
|---|---|
| 1 | Memorizes training data. Very wiggly boundary, high variance (overfits) |
| Medium (5–15) | Usually best |
| Very large | Smooth boundary, high bias (underfits). `k = n` predicts the majority class for everyone |

Results on breast cancer (scaled, 5-fold CV accuracy):

| k | 1 | 3 | 5 | 11 | 21 | 51 |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Accuracy | 0.958 | 0.965 | 0.965 | **0.967** | 0.958 | 0.947 |

Use an odd `k` for binary problems to avoid ties.

### Scaling matters a lot

k-NN uses distances, so a feature measured in thousands drowns out one measured in fractions. Same model, same data:

| k-NN (k = 5) | CV accuracy |
|---|:-:|
| Unscaled | 0.932 |
| **Scaled** | **0.965** |

```python
from sklearn.neighbors import KNeighborsClassifier
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
print(cross_val_score(knn, X, y, cv=skf).mean())
```

---

## 3. Distance and the curse of dimensionality 🟡

### Distance metrics

| Metric | Formula | Use |
|---|---|---|
| **Euclidean** (L2) | `sqrt(Σ (aᵢ − bᵢ)²)` | Default |
| **Manhattan** (L1) | `Σ \|aᵢ − bᵢ\|` | Grid-like data, more robust to outliers |
| **Cosine distance** | `1 − cos(angle)` | Text and embeddings (direction matters, length doesn't) |

### The curse of dimensionality

In many dimensions, almost all points are far from each other, and the nearest and farthest points end up at similar distances. "Nearest neighbor" stops meaning much.

```python
rng = np.random.default_rng(0)
for d in [2, 10, 100, 1000]:
    pts = rng.random((500, d))
    dist = np.linalg.norm(pts[1:] - pts[0], axis=1)
    print(f"d={d:<5} nearest/farthest = {dist.min() / dist.max():.2f}")
# the ratio climbs toward 1 as d grows: everything is about equally far away
```

Fixes: fewer, better features; dimensionality reduction (PCA, Week 14); or a different model.

### Speeding up k-NN 🟢

Exact search compares against every point. Tree structures (KD-tree, Ball tree) help in low dimensions. For millions of high-dimensional vectors, **approximate nearest neighbor** libraries (FAISS, HNSW) are used. These power vector databases in RAG systems (Month 8).

---

## 4. k-NN from scratch 🟡

```python
class KNNClassifier:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        # squared distances from every test point to every training point, vectorized:
        # ‖a − b‖² = ‖a‖² − 2·a·b + ‖b‖²
        d2 = (X ** 2).sum(1)[:, None] - 2 * X @ self.X_.T + (self.X_ ** 2).sum(1)[None, :]
        nearest = np.argsort(d2, axis=1)[:, :self.k]       # indices of the k closest
        votes = self.y_[nearest]
        return np.array([np.bincount(v).argmax() for v in votes])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
scaler = StandardScaler().fit(X_tr)
mine = KNNClassifier(5).fit(scaler.transform(X_tr), y_tr)
acc = (mine.predict(scaler.transform(X_te)) == y_te).mean()
print(acc)        # 0.947, identical to scikit-learn's KNeighborsClassifier(5)
```

The distance trick reuses the dot-product algebra from Month 2 and avoids a Python loop over pairs.

---

## 5. Naive Bayes 🟡

### The idea

Use **Bayes' theorem** (Month 2) to compute the probability of each class given the features, and pick the most likely class.

```text
P(class | features) ∝ P(class) · P(features | class)
```

`P(features | class)` is hard to estimate for many features at once. The "naive" trick: **assume features are independent given the class**, so it becomes a simple product:

```text
P(x₁, x₂, ..., x_d | class) ≈ P(x₁ | class) · P(x₂ | class) · ... · P(x_d | class)
```

The assumption is usually false (word counts in an email are correlated), yet the classifier still ranks classes well in practice.

### Work in log space

Multiplying many small probabilities underflows to 0. Add logs instead:

```text
score(class) = log P(class) + Σ log P(xⱼ | class)
```

### Variants

| Variant | Feature type | Typical use |
|---|---|---|
| **GaussianNB** | Continuous, each feature ~ Normal per class | Numeric data |
| **MultinomialNB** | Counts | Word counts in text |
| **BernoulliNB** | Binary (present / absent) | Short texts, yes/no features |
| **ComplementNB** | Counts, imbalanced classes | Text with uneven classes |

### Strengths and weaknesses

| ✅ | ❌ |
|---|---|
| Extremely fast to train and predict | Independence assumption |
| Works with tiny datasets | Probabilities are often over-confident (badly calibrated) |
| Strong baseline for text | Usually beaten by other models on numeric tabular data |
| Handles many features | |

On breast cancer, GaussianNB scored 0.939 in CV, lower than most other models here, because its features are strongly correlated.

---

## 6. Gaussian Naive Bayes from scratch 🟡

For each class, store each feature's mean and variance, plus the class prior.

```python
class GaussianNaiveBayes:
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.mean_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        self.var_ = np.array([X[y == c].var(axis=0) for c in self.classes_])
        self.var_ += 1e-9 * X.var(axis=0).max()          # small smoothing, as scikit-learn does
        self.log_prior_ = np.log([(y == c).mean() for c in self.classes_])
        return self

    def _log_likelihood(self, X):
        # log of the Gaussian density, summed over features, for every class
        return -0.5 * (np.log(2 * np.pi * self.var_)[None]
                       + (X[:, None, :] - self.mean_[None]) ** 2 / self.var_[None]).sum(axis=2)

    def predict(self, X):
        scores = self._log_likelihood(np.asarray(X, float)) + self.log_prior_[None]
        return self.classes_[np.argmax(scores, axis=1)]

from sklearn.naive_bayes import GaussianNB
print((GaussianNaiveBayes().fit(X_tr, y_tr).predict(X_te) == y_te).mean())   # 0.924
print(GaussianNB().fit(X_tr, y_tr).score(X_te, y_te))                        # 0.924
```

Training is just computing means and variances: one pass over the data.

---

## 7. Naive Bayes for text 🟡

Naive Bayes is a classic first model for spam filtering and document classification.

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

docs = ["win money now", "free money offer", "cheap pills offer now", "win a free prize now",
        "meeting at noon", "project update attached", "lunch tomorrow at noon", "please review the project"]
labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])        # 1 = spam

vec = CountVectorizer()
X_text = vec.fit_transform(docs)                     # word counts, a sparse matrix
nb = MultinomialNB().fit(X_text, labels)

print(nb.predict(vec.transform(["free money", "project meeting", "win lunch"])))   # [1 0 1]
print(nb.predict_proba(vec.transform(["free money"])).round(3))                   # [[0.1 0.9]]
```

### Laplace smoothing

A word never seen in spam during training would get `P(word | spam) = 0`, which zeroes out the whole product. **Smoothing** adds a small count (`alpha=1.0` by default) to every word:

```text
P(word | class) = (count(word, class) + α) / (total words in class + α · vocabulary size)
```

Upgrade from counts to **TF-IDF** (`TfidfVectorizer`), which down-weights words that appear everywhere ("the", "and"). Month 10 covers text features in depth.

---

## 8. Support vector machines: the maximum margin 🟡

### The idea

Many lines can separate two classes. An SVM chooses the one with the **widest margin**: the largest gap to the nearest points of each class.

```text
   ○  ○                         ○  ○
 ○   ○  ┆   ●                 ○   ○ ║     ●
   ○    ┆ ●   ●    →            ○  ║║║   ●   ●
        ┆   ●                      ║  ●
 any line                   widest street (margin)
```

- The points touching the margin are the **support vectors**. Only they decide the boundary. Moving other points (without crossing the margin) changes nothing.
- A wide margin generalizes better: small noise in a new point is less likely to flip its class.

### The math in one line

The boundary is `w · x + b = 0`, like logistic regression. The margin width is `2 / ‖w‖`, so maximizing the margin means **minimizing `‖w‖`** while keeping every training point on the correct side.

### SVM vs logistic regression

| | Logistic regression | Linear SVM |
|---|---|---|
| Loss | Cross-entropy (every point counts) | **Hinge loss**: points beyond the margin contribute 0 |
| Output | Probabilities | Distances (scores), not probabilities |
| Decided by | All points | The support vectors |
| Typical accuracy | Very similar | Very similar |

Hinge loss for one point: `max(0, 1 − y·(w·x + b))` with `y ∈ {−1, +1}`.

---

## 9. Soft margin and the C parameter 🟡

Real data overlaps, so a perfect separation is impossible or overfits. The **soft margin** allows some points inside the margin or on the wrong side, with a penalty.

```text
minimize   ½‖w‖²  +  C · Σ (margin violations)
```

| C | Effect |
|---|---|
| **Small** | Wide margin, tolerates many violations → simpler model, more regularization |
| **Large** | Narrow margin, tries to classify every training point → can overfit |

Like logistic regression in scikit-learn, **`C` is the inverse of regularization strength**.

Effect on noisy two-moons data (RBF kernel):

| C | Support vectors | CV accuracy |
|:-:|:-:|:-:|
| 0.01 | 300 (all points) | 0.837 |
| 1 | 92 | 0.930 |
| 100 | 60 | 0.930 |

Very small `C` makes every point a support vector and underfits.

---

## 10. Kernels: curved boundaries 🟡

### The problem

Some data can't be separated by a straight line, like a circle inside a ring:

```text
   ● ● ●
 ●  ○ ○  ●       ○ = inner class
 ●  ○ ○  ●       ● = outer ring
   ● ● ●
```

### The kernel trick

Map the data to a higher dimension where it **becomes** separable. For the circle, add the feature `x₁² + x₂²` (the distance from the center): inner points have small values, outer points large ones, and a flat plane now separates them.

The **kernel trick** gets the effect of that mapping without ever computing the new features. The SVM only needs dot products between points, and a **kernel function** returns the dot product in the mapped space directly.

| Kernel | Formula | Boundary |
|---|---|---|
| `linear` | `x · z` | Straight line |
| `poly` | `(γ·x·z + r)^d` | Polynomial curves |
| **`rbf`** (Gaussian, the default) | `exp(−γ ‖x − z‖²)` | Any smooth shape |
| `sigmoid` | `tanh(γ·x·z + r)` | Rarely used |

### On the circles data (5-fold CV accuracy)

| Model | Accuracy |
|---|:-:|
| Logistic regression | 0.443 |
| SVM, linear kernel | 0.548 |
| SVM, polynomial kernel (degree 2) | **1.000** |
| SVM, RBF kernel | **1.000** |

The linear models are no better than a coin flip. A degree-2 polynomial kernel adds exactly the squared terms the circle needs.

```python
from sklearn.datasets import make_circles
from sklearn.svm import SVC
Xc, yc = make_circles(400, noise=0.1, factor=0.4, random_state=0)
for kernel in ["linear", "poly", "rbf"]:
    model = SVC(kernel=kernel, degree=2) if kernel == "poly" else SVC(kernel=kernel)
    print(kernel, cross_val_score(model, Xc, yc, cv=5).mean().round(3))
```

---

## 11. Tuning an RBF SVM: C and gamma 🟡

`gamma` controls how far one training point's influence reaches.

| gamma | Influence of each point | Boundary | Risk |
|---|---|---|---|
| Small | Wide | Smooth | Underfitting |
| Large | Very local | Wraps tightly around single points | **Overfitting** |

On noisy moons:

| gamma | Train accuracy | CV accuracy |
|:-:|:-:|:-:|
| 0.1 | 0.837 | 0.827 |
| 1 | 0.937 | 0.927 |
| 10 | 0.937 | 0.933 |
| 100 | **0.987** | 0.880 |

At `gamma = 100` training accuracy keeps rising while CV accuracy falls: overfitting.

### Practical recipe

1. **Scale the features.** SVMs depend on distances. Unscaled, the RBF SVM on breast cancer scored 0.921 vs **0.977** scaled.
2. Grid search on a log scale:

```python
from sklearn.model_selection import GridSearchCV
svm = make_pipeline(StandardScaler(), SVC())
grid = GridSearchCV(svm, {"svc__C": [0.1, 1, 10, 100],
                          "svc__gamma": ["scale", 0.001, 0.01, 0.1]}, cv=skf)
grid.fit(X, y)
print(grid.best_params_, round(grid.best_score_, 4))
```

### Limits of SVMs

| Limit | Detail |
|---|---|
| Training cost | Grows roughly between `n²` and `n³`. Slow past ~50,000 rows. Use `LinearSVC` for large linear problems |
| No native probabilities | `SVC(probability=True)` adds a slow internal calibration |
| Hard to interpret | Except the linear kernel |
| Tabular data today | Gradient boosting usually wins; SVMs remain strong on small, clean, high-dimensional data |

---

## 12. Voting and stacking 🟡

### Voting

Combine different models by majority vote (`hard`) or by averaging probabilities (`soft`, usually better).

```python
from sklearn.ensemble import VotingClassifier, StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

base_models = [
    ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
    ("svm", make_pipeline(StandardScaler(), SVC(probability=True, random_state=0))),
    ("rf", RandomForestClassifier(n_estimators=300, random_state=0)),
]
vote = VotingClassifier(base_models, voting="soft")
```

### Stacking

Train a **meta-model** on the base models' predictions, so it learns how much to trust each one.

```text
        ┌─ logistic regression ─┐
data ───┼─ SVM ─────────────────┼──▶ predictions ──▶ meta-model (logistic regression) ──▶ final
        └─ random forest ───────┘    (out-of-fold)
```

The base predictions used to train the meta-model must be **out-of-fold** (made on data each base model didn't train on). Otherwise the meta-model learns from overfit predictions. `StackingClassifier` handles this with its `cv` argument.

```python
stack = StackingClassifier(base_models, final_estimator=LogisticRegression(max_iter=5000), cv=5)
print(cross_val_score(stack, X, y, cv=skf).mean())     # about 0.982
```

| Model | CV accuracy |
|---|:-:|
| Best single model (logistic regression) | 0.979 |
| Soft voting (LR + SVM + RF) | 0.981 |
| **Stacking (LR + SVM + RF → LR)** | **0.982** ± 0.012 |

The gain is small here and well inside one standard deviation. Ensembles help most when the base models are strong **and make different errors**. Stacking is a staple of Kaggle; in production, the extra complexity has to be worth it.

---

## 13. Choosing an algorithm 🟡

| Situation | Try first |
|---|---|
| Tabular data, any size | **Gradient boosting** (HistGradientBoosting, LightGBM, XGBoost), then random forest |
| Need a simple, explainable model | Logistic / linear regression, shallow tree |
| Text classification, quick baseline | **Naive Bayes** or logistic regression on TF-IDF |
| Small, clean, many features | **SVM** with RBF kernel, logistic regression |
| Similarity-based problems, recommenders, few features | **k-NN** |
| Very large data, need speed | Linear models (SGD), LightGBM |
| Images, audio, raw text at scale | Neural networks (Month 5 onward) |

### All seven on breast cancer (5-fold stratified CV, same folds)

| Model | Accuracy | Std |
|---|:-:|:-:|
| Logistic regression (scaled) | **0.979** | 0.014 |
| SVM, RBF (scaled) | 0.977 | 0.007 |
| HistGradientBoosting | 0.970 | 0.012 |
| k-NN, k = 5 (scaled) | 0.965 | 0.022 |
| Random forest (300 trees) | 0.958 | 0.017 |
| Gaussian Naive Bayes | 0.939 | 0.020 |
| Decision tree | 0.926 | 0.022 |

On this small, clean dataset, a scaled linear model wins. On a large, messy one, the order often flips. **Always compare on your own data.**

---

## 14. Deliverable: model comparison notebook

**Goal:** compare at least six algorithms on one dataset with the **same** cross-validation folds, then explain the results.

### Step 1: choose a dataset

Use breast cancer (built in), or the Titanic features from Week 12, or the `wine` dataset (`load_wine`). Bonus: run the comparison on two datasets and compare the rankings.

### Step 2: one shared setup

```python
from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)   # the same folds for everyone
models = {
    "baseline (majority)": DummyClassifier(),
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "naive Bayes": GaussianNB(),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
    "decision tree": DecisionTreeClassifier(random_state=0),
    "random forest": RandomForestClassifier(300, random_state=0),
    "hist gradient boosting": HistGradientBoostingClassifier(random_state=0),
}

rows = []
for name, model in models.items():
    cv = cross_validate(model, X, y, cv=skf, scoring=["accuracy", "f1", "roc_auc"])
    rows.append({
        "model": name,
        "accuracy": cv["test_accuracy"].mean(),
        "acc_std": cv["test_accuracy"].std(),
        "f1": cv["test_f1"].mean(),
        "roc_auc": cv["test_roc_auc"].mean(),
        "fit_seconds": cv["fit_time"].mean(),
    })
results = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
print(results.round(4))
```

### Step 3: visualize

- A bar chart of mean accuracy with error bars (the std).
- A box plot of the five fold scores per model (`cross_val_score` per model).
- Fit time vs accuracy, as a scatter plot.

### Step 4: experiments to include

1. **Scaling:** k-NN and SVM with and without `StandardScaler`.
2. **k-NN:** CV accuracy for `k` from 1 to 51.
3. **SVM:** a `C` × `gamma` heatmap of CV accuracy.
4. **Kernels:** linear vs RBF on `make_circles` and `make_moons`, with decision-boundary plots (reuse the helper from Week 10).
5. **Your from-scratch k-NN and Gaussian NB** match scikit-learn.
6. **Ensembles:** soft voting and stacking on your top three models.
7. **Significance check:** are the top two models really different? Compare their per-fold scores (paired), or repeat CV with 5 different seeds and look at the spread.

### Step 5: conclusion

Write 8–10 sentences: which model won, by how much, whether the gap is bigger than the noise, which models needed scaling, which were fastest, and what you would deploy and why.

### Deliverable checklist

- [ ] Seven or more models (including a dummy baseline) on the same folds.
- [ ] Accuracy, F1 and ROC-AUC with standard deviations.
- [ ] Bar or box plot of the results.
- [ ] Scaling experiment for k-NN and SVM.
- [ ] k sweep and C × gamma heatmap.
- [ ] Kernel decision-boundary plots.
- [ ] From-scratch k-NN and Gaussian NB match scikit-learn.
- [ ] Voting and stacking tried.
- [ ] Written conclusion.
- [ ] Pushed to GitHub.

---

## 15. Exercises

1. Why does k-NN need no training, and what is the cost of that?
2. What happens with `k = 1`? And with `k` equal to the number of training points?
3. Why must you scale features before k-NN and SVM, but not before a random forest?
4. In what sense is Naive Bayes "naive"? Why does it still work?
5. A word never appeared in spam during training. What goes wrong without smoothing?
6. What are support vectors?
7. What does a large `C` do to an SVM's margin? Is it more or less regularized?
8. Explain the kernel trick in two sentences.
9. Your RBF SVM has 99% training accuracy and 80% CV accuracy. Which parameter would you lower first?
10. Why must stacking use out-of-fold predictions?
11. Two models score 0.979 ± 0.014 and 0.977 ± 0.007. Is one clearly better?
12. Name a problem where you'd choose Naive Bayes, one for k-NN and one for an SVM.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | It just stores the data. Prediction is slow because every query scans the training set |
| 2 | `k = 1` overfits (memorizes). `k = n` always predicts the majority class |
| 3 | k-NN and SVM depend on distances. Trees compare one feature to a threshold, so scale doesn't matter |
| 4 | It assumes features are independent given the class. It still ranks classes well even when probabilities are off |
| 5 | That word's probability is 0, which makes the whole spam probability 0 for any email containing it |
| 6 | The training points on or inside the margin; they alone define the boundary |
| 7 | Narrower margin, fewer violations allowed. Less regularized |
| 8 | Many algorithms only need dot products between points. A kernel computes the dot product in a richer feature space directly, without building those features |
| 9 | `gamma` (or `C`) |
| 10 | Otherwise the meta-model trains on predictions the base models made on their own training data, which are overly optimistic |
| 11 | No. The difference is far smaller than the spread |
| 12 | NB: quick spam or topic baseline. k-NN: "similar items" with few features. SVM: small, clean, high-dimensional data |

---

## 16. Common mistakes

| Mistake | Fix |
|---|---|
| k-NN or SVM without scaling | Put `StandardScaler` in the pipeline |
| Comparing models on different splits | Use one `StratifiedKFold` object for all |
| Declaring a winner from tiny differences | Look at the std, repeat with other seeds |
| Even `k` in binary k-NN | Use an odd `k` |
| Trusting Naive Bayes probabilities | Treat them as scores, or calibrate (Week 15) |
| SVM on 500,000 rows | Use `LinearSVC`, `SGDClassifier`, or gradient boosting |
| `SVC().predict_proba` error | Use `SVC(probability=True)` or `decision_function` |
| Stacking with in-sample base predictions | Use out-of-fold predictions (`StackingClassifier(cv=5)`) |
| Tuning `C` and `gamma` on a linear scale | Search on a log scale |

---

## 17. Self-check

- [ ] I can explain k-NN and the effect of `k`.
- [ ] I can explain the curse of dimensionality.
- [ ] I implemented k-NN with vectorized distances.
- [ ] I can derive Naive Bayes from Bayes' theorem and the independence assumption.
- [ ] I implemented Gaussian Naive Bayes and matched scikit-learn.
- [ ] I can use MultinomialNB on word counts and explain smoothing.
- [ ] I can explain the maximum margin, support vectors and hinge loss.
- [ ] I can explain `C`, `gamma` and the kernel trick.
- [ ] I can build voting and stacking ensembles correctly.
- [ ] I can choose a sensible first algorithm for a new problem.
- [ ] My model comparison notebook is on GitHub.

### Quick quiz

1. What does k-NN predict for regression? **The average of the k nearest targets.**
2. Which Naive Bayes variant fits word counts? **MultinomialNB.**
3. What does the SVM maximize? **The margin between the classes.**
4. What does a large `gamma` cause in an RBF SVM? **Very local influence, wiggly boundaries, overfitting.**
5. What does the meta-model in stacking learn? **How to combine the base models' predictions.**

### 🎥 Parallel learning

StatQuest: *K-nearest neighbors*, *Naive Bayes*, *Gaussian Naive Bayes*, *Support Vector Machines* (parts 1–3). scikit-learn user guide: *Nearest Neighbors*, *Naive Bayes*, *Support Vector Machines*, *Ensemble methods: stacking*.

[⬅ Month 3 Week 12](../month-03/week-12-ensembles-and-titanic.md) · [Month 4 index](README.md) · [Next: Week 14 ➡](week-14-unsupervised-learning.md)
