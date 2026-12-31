# Week 11: Evaluation Metrics, Cross-Validation and Decision Trees

[⬅ Week 10](week-10-logistic-regression-and-regularization.md) · [Month 3 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 12 ➡](week-12-ensembles-and-titanic.md)

> **Goal of this week:** measure models honestly, and build your first non-linear model, a decision tree, from scratch.
> **Time:** 10–14 hours · **Deliverable:** `decision_tree.py`, a reusable `metrics.py`, and a metrics notebook.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

**Part A: Evaluation**

1. [Why accuracy is not enough](#1-why-accuracy-is-not-enough-)
2. [The confusion matrix](#2-the-confusion-matrix-)
3. [Precision, recall, specificity, F1](#3-precision-recall-specificity-f1-)
4. [Choosing the right metric](#4-choosing-the-right-metric-)
5. [Thresholds and the precision-recall tradeoff](#5-thresholds-and-the-precision-recall-tradeoff-)
6. [ROC curve and AUC](#6-roc-curve-and-auc-)
7. [Precision-recall curve](#7-precision-recall-curve-)
8. [Multi-class metrics](#8-multi-class-metrics-)
9. [Regression metrics, revisited](#9-regression-metrics-revisited-)
10. [Cross-validation](#10-cross-validation-)

**Part B: Decision trees**

11. [How a decision tree thinks](#11-how-a-decision-tree-thinks-)
12. [Impurity: Gini and entropy](#12-impurity-gini-and-entropy-)
13. [Finding the best split](#13-finding-the-best-split-)
14. [Growing the tree and stopping](#14-growing-the-tree-and-stopping-)
15. [Overfitting and pruning](#15-overfitting-and-pruning-)
16. [Feature importance](#16-feature-importance-)
17. [Regression trees](#17-regression-trees-)
18. [Strengths and weaknesses of trees](#18-strengths-and-weaknesses-of-trees-)

**Part C: Practice**

19. [Deliverable: `metrics.py`, `decision_tree.py` and notebook](#19-deliverable-metricspy-decision_treepy-and-notebook)
20. [Exercises](#20-exercises)
21. [Common mistakes](#21-common-mistakes)
22. [Self-check](#22-self-check)

```python
import numpy as np
import matplotlib.pyplot as plt
```

---

# Part A: Evaluation

## 1. Why accuracy is not enough 🔴

```text
accuracy = correct predictions / all predictions
```

Accuracy is fine when classes are balanced and every mistake costs the same. Neither is usually true.

**The trap.** Only 1% of transactions are fraud. A "model" that always says *not fraud* is **99% accurate** and catches **zero** frauds.

```python
y_true = np.r_[np.ones(10), np.zeros(990)].astype(int)    # 10 frauds in 1,000
y_pred = np.zeros(1000, dtype=int)                        # always "not fraud"
print((y_true == y_pred).mean())                          # 0.99
```

You need metrics that look at each kind of mistake separately.

---

## 2. The confusion matrix 🔴

A 2×2 table of every outcome:

```text
                       Predicted
                    Positive   Negative
Actual  Positive  │   TP     │   FN     │
        Negative  │   FP     │   TN     │
```

| Cell | Name | Meaning | Disease test example |
|---|---|---|---|
| **TP** | True positive | Predicted yes, actually yes | Sick, test says sick |
| **TN** | True negative | Predicted no, actually no | Healthy, test says healthy |
| **FP** | False positive (Type I error) | Predicted yes, actually no | Healthy, test says sick (false alarm) |
| **FN** | False negative (Type II error) | Predicted no, actually yes | Sick, test says healthy (missed case) |

> Memory trick: the second word is **what the model predicted**. The first word says whether that was **right**.

### Worked example

```python
y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
y_pred = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
```

| | Predicted 1 | Predicted 0 |
|---|:-:|:-:|
| **Actual 1** | TP = 3 | FN = 1 |
| **Actual 0** | FP = 1 | TN = 5 |

```python
def confusion_counts(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, fp, fn, tn

print(confusion_counts(y_true, y_pred))     # (3, 1, 1, 5)
```

With scikit-learn:

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
print(confusion_matrix(y_true, y_pred))     # [[TN FP]
                                            #  [FN TP]]  ← note the order
ConfusionMatrixDisplay.from_predictions(y_true, y_pred); plt.show()
```

⚠️ scikit-learn puts the negative class first, so its layout is `[[TN, FP], [FN, TP]]`.

---

## 3. Precision, recall, specificity, F1 🔴

| Metric | Formula | Question it answers |
|---|---|---|
| **Accuracy** | `(TP + TN) / all` | How often is the model right overall? |
| **Precision** | `TP / (TP + FP)` | When the model says **yes**, how often is it right? |
| **Recall** (sensitivity, true positive rate) | `TP / (TP + FN)` | Of all the real **yes** cases, how many did it find? |
| **Specificity** (true negative rate) | `TN / (TN + FP)` | Of all the real **no** cases, how many did it correctly reject? |
| **False positive rate** | `FP / (FP + TN)` = `1 − specificity` | How often does it raise a false alarm? |
| **F1** | `2 · P · R / (P + R)` | One number that balances precision and recall |

### Worked example (from above: TP 3, FP 1, FN 1, TN 5)

```text
accuracy    = (3 + 5) / 10 = 0.80
precision   = 3 / (3 + 1)  = 0.75
recall      = 3 / (3 + 1)  = 0.75
specificity = 5 / (5 + 1)  = 0.833
F1          = 2·0.75·0.75 / 1.5 = 0.75
```

### Plain-language picture

```text
Precision: "Of the emails I put in the spam folder, how many were really spam?"
Recall:    "Of all the spam that arrived, how much did I catch?"
```

### Why F1 uses the harmonic mean

The harmonic mean is dragged down by the smaller number, so you can't hide a terrible recall behind a great precision.

| Precision | Recall | Arithmetic mean | **F1** |
|:-:|:-:|:-:|:-:|
| 0.9 | 0.9 | 0.90 | 0.90 |
| 1.0 | 0.1 | 0.55 | **0.18** |

### The fraud trap, measured properly

The "always not fraud" model: accuracy 0.99, **recall 0.0**, precision undefined (no positive predictions). The problem is now obvious.

### Fβ score 🟡

`Fβ` weights recall `β` times as much as precision. `F2` favors recall (screening), `F0.5` favors precision.

```text
Fβ = (1 + β²) · P · R / (β² · P + R)
```

---

## 4. Choosing the right metric 🔴

Start from the **cost of each mistake** in the real problem.

| Problem | Worse mistake | Focus on |
|---|---|---|
| Cancer screening | Missing a sick patient (FN) | **Recall** |
| Spam filter | Hiding a real email (FP) | **Precision** |
| Fraud detection | Both cost money | **F1**, or a cost-weighted metric, plus PR-AUC |
| Search results | Showing junk at the top | **Precision@k** |
| Balanced classes, equal costs | Either | Accuracy is fine |
| Ranking quality, threshold not decided yet | n/a | **ROC-AUC** |
| Rare positive class | n/a | **PR-AUC** (average precision) |

### Business translation example

| | Cost |
|---|---|
| Missed fraud (FN) | $500 |
| Blocked good customer (FP) | $20 of support time and an annoyed customer |

Expected cost = `500·FN + 20·FP`. Pick the threshold that minimizes it on validation data. That beats any generic metric.

---

## 5. Thresholds and the precision-recall tradeoff 🔴

Most classifiers output a **score or probability**. The threshold turns it into a yes/no.

```text
lower threshold  → more "yes"  → recall ↑, precision ↓
higher threshold → fewer "yes" → precision ↑, recall ↓
```

Real numbers from a logistic regression on the breast cancer dataset (positive class = benign):

| Threshold | Precision | Recall | FP | FN |
|:-:|:-:|:-:|:-:|:-:|
| 0.2 | 0.947 | 1.000 | 6 | 0 |
| 0.5 | 0.972 | 0.963 | 3 | 4 |
| 0.8 | 0.980 | 0.935 | 2 | 7 |
| 0.95 | 1.000 | 0.832 | 0 | 18 |

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_tr, y_tr)
scores = clf.predict_proba(X_te)[:, 1]

for t in [0.2, 0.5, 0.8, 0.95]:
    tp, fp, fn, tn = confusion_counts(y_te, (scores >= t).astype(int))
    print(f"t={t:<4} precision={tp / (tp + fp):.3f} recall={tp / (tp + fn):.3f} FP={fp} FN={fn}")
```

> Choose the threshold on **validation** data, then report the final metrics on the test set.

---

## 6. ROC curve and AUC 🔴

### ROC curve

For **every possible threshold**, plot:

- x-axis: **false positive rate** (FPR) = `FP / (FP + TN)`
- y-axis: **true positive rate** (TPR, recall) = `TP / (TP + FN)`

```text
TPR
 1 │      ________●  perfect model hugs the top-left
   │    ╱
   │  ╱    ← good model
   │╱  ·  ·  ·  random guessing (diagonal)
 0 └──────────────── FPR
   0                1
```

| Point | Meaning |
|---|---|
| `(0, 0)` | Threshold so high nothing is predicted positive |
| `(1, 1)` | Threshold so low everything is predicted positive |
| `(0, 1)` | Perfect: all positives found, no false alarms |
| Diagonal | Random guessing |

### AUC (area under the ROC curve)

| AUC | Meaning |
|:-:|---|
| 1.0 | Perfect ranking |
| 0.9+ | Excellent |
| 0.7–0.9 | Useful |
| 0.5 | Random |
| < 0.5 | Worse than random (your labels may be flipped) |

**Plain meaning:** AUC is the probability that a randomly chosen positive gets a **higher score** than a randomly chosen negative. It measures **ranking quality** and does not depend on any single threshold.

### From scratch (two ways)

```python
def roc_curve_points(y_true, scores):
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    order = np.argsort(-scores, kind="mergesort")       # highest score first
    y_sorted, s_sorted = y_true[order], scores[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    cut = np.r_[np.where(np.diff(s_sorted))[0], len(y_sorted) - 1]   # one point per distinct score
    tpr = np.r_[0, tps[cut] / tps[-1]]
    fpr = np.r_[0, fps[cut] / fps[-1]]
    return fpr, tpr

def auc_trapezoid(x, y):
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))

def auc_by_ranking(y_true, scores):
    """Probability that a random positive outranks a random negative (ties count half)."""
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))

fpr, tpr = roc_curve_points(y_te, scores)
print(auc_trapezoid(fpr, tpr), auc_by_ranking(y_te, scores))     # both about 0.996

from sklearn.metrics import roc_auc_score
print(roc_auc_score(y_te, scores))                               # same

plt.plot(fpr, tpr, label=f"AUC = {auc_trapezoid(fpr, tpr):.3f}")
plt.plot([0, 1], [0, 1], "k--", label="random")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend(); plt.show()
```

### ROC-AUC weakness

With a very rare positive class, FPR stays tiny even when there are many false positives (the TN count is huge), so ROC-AUC can look great while precision is poor. Use the PR curve in that case.

---

## 7. Precision-recall curve 🟡

Plot **precision (y) vs recall (x)** across thresholds.

| | ROC curve | PR curve |
|---|---|---|
| Axes | FPR vs TPR | Recall vs precision |
| Random baseline | Diagonal, AUC 0.5 | Horizontal line at the **positive rate** |
| Best for | Balanced data, ranking | **Rare positive class** |
| Summary number | ROC-AUC | **Average precision** (PR-AUC) |

```python
from sklearn.metrics import precision_recall_curve, average_precision_score
prec, rec, thr = precision_recall_curve(y_te, scores)
print("average precision:", average_precision_score(y_te, scores))     # about 0.997 here

plt.plot(rec, prec); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR curve"); plt.show()
```

If only 1% of cases are positive, a random model has average precision about 0.01, not 0.5. That makes the PR curve an honest judge for rare events.

---

## 8. Multi-class metrics 🟡

Compute precision, recall and F1 **per class** (that class vs all others), then average:

| Average | How | Use when |
|---|---|---|
| **Macro** | Simple average over classes | Every class matters equally, even small ones |
| **Weighted** | Average weighted by class size | You care about overall performance |
| **Micro** | Pool all TP, FP, FN first | Equals accuracy for single-label problems |

```python
from sklearn.metrics import classification_report
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression as LR

Xi, yi = load_iris(return_X_y=True)
Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(Xi, yi, test_size=0.3, random_state=0, stratify=yi)
pred = LR(max_iter=1000).fit(Xi_tr, yi_tr).predict(Xi_te)
print(classification_report(yi_te, pred, target_names=["setosa", "versicolor", "virginica"]))
```

The multi-class confusion matrix is `K × K`. Off-diagonal cells show **which classes get confused with which**, which is often the most useful thing to look at.

---

## 9. Regression metrics, revisited 🔴

From Week 9:

| Metric | Strength | Weakness |
|---|---|---|
| **MSE** | Smooth, good for training | Squared units, outlier-sensitive |
| **RMSE** | Same units as the target | Outlier-sensitive |
| **MAE** | Robust, easy to explain | Not smooth at zero |
| **R²** | Unitless, compares to the mean baseline | Can mislead with few samples, can be negative |
| **MAPE** (mean absolute percentage error) | Percent, easy for business | Explodes when the true value is near 0 |

```python
y = np.array([3.0, 5.0, 2.0, 7.0]); p = np.array([2.5, 5.5, 2.0, 8.0])
mse = np.mean((y - p) ** 2)
print(mse, np.sqrt(mse), np.mean(np.abs(y - p)), 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
# 0.375 0.612 0.5 0.898
```

---

## 10. Cross-validation 🔴

### The problem with one split

A single train/validation split gives a noisy score: you might get lucky or unlucky with which rows landed in validation.

### k-fold cross-validation

Split the data into `k` folds. Train on `k − 1`, validate on the remaining one. Repeat `k` times so each fold is the validation set once. Report the **mean and standard deviation**.

```text
Fold 1: [VAL][trn][trn][trn][trn]
Fold 2: [trn][VAL][trn][trn][trn]
Fold 3: [trn][trn][VAL][trn][trn]
Fold 4: [trn][trn][trn][VAL][trn]
Fold 5: [trn][trn][trn][trn][VAL]
              → 5 scores → mean ± std
```

```python
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores_cv = cross_val_score(clf, X, y, cv=skf, scoring="accuracy")
print(scores_cv.round(3), f"mean = {scores_cv.mean():.3f} ± {scores_cv.std():.3f}")
# about [0.956 0.974 0.982 1.0 0.982], mean 0.979 ± 0.014
```

The pipeline matters: the scaler is refit inside each fold, so no validation data leaks into preprocessing.

### Kinds of cross-validation

| Type | Use for |
|---|---|
| **KFold** | Regression, balanced data |
| **StratifiedKFold** | Classification. Keeps the class ratio in every fold |
| **GroupKFold** | Several rows per patient or user. Keeps a group in one fold |
| **TimeSeriesSplit** | Time-ordered data. Always trains on the past, validates on the future |
| **Leave-one-out** | Tiny datasets (expensive) |
| **Repeated k-fold** | More stable estimates |

### Choosing `k`

`k = 5` or `k = 10` is standard. Larger `k` uses more training data per fold but takes longer.

### Where the test set fits

```text
all data ──▶ hold out a TEST set (never touched)
         └─▶ the rest: cross-validation for choosing models and hyperparameters
                       ──▶ pick the best ──▶ retrain on all of "the rest" ──▶ score once on TEST
```

### Other scoring options

```python
cross_val_score(clf, X, y, cv=skf, scoring="f1")
cross_val_score(clf, X, y, cv=skf, scoring="roc_auc")
cross_val_score(reg, X, y, cv=5, scoring="neg_root_mean_squared_error")   # scikit-learn maximizes, so errors are negated
```

---

# Part B: Decision trees

## 11. How a decision tree thinks 🔴

A decision tree is a flowchart of yes/no questions about features. It is how a person might decide:

```text
                 [ Is petal length ≤ 2.45 cm? ]
                    /yes                \no
              ( setosa )        [ Is petal width ≤ 1.75 cm? ]
                                   /yes              \no
                            ( versicolor )      ( virginica )
```

| Term | Meaning |
|---|---|
| **Root** | The first question |
| **Internal node** | A question (feature + threshold) |
| **Branch** | An answer (yes / no) |
| **Leaf** | A final prediction |
| **Depth** | The number of questions on the longest path |

### Why trees matter

- Easy to understand and explain.
- Handle **non-linear** patterns and **feature interactions** without polynomial features.
- No scaling needed.
- They are the building block of **random forests** and **gradient boosting**, the best methods for tabular data (Week 12).

### The decision boundary

Each split is on one feature, so the boundary is made of **axis-aligned rectangles**:

```text
x2 │ B B │ A A A
   │ B B │ A A A
   │─────┼───────     ← boxes, not diagonal lines
   │ A A │ B B
   └──────────── x1
```

---

## 12. Impurity: Gini and entropy 🔴

A good split produces groups that are as **pure** as possible (mostly one class). **Impurity** measures how mixed a group is.

### Gini impurity

```text
Gini = 1 − Σ pₖ²         pₖ = fraction of class k in the node
```

Meaning: the probability that two randomly picked items from the node have different labels.

### Entropy (from Month 2)

```text
Entropy = − Σ pₖ · log₂ pₖ
```

| Node contents | Gini | Entropy |
|---|:-:|:-:|
| 10 A, 0 B (pure) | 0.0 | 0.0 |
| 8 A, 2 B | 0.32 | 0.72 |
| 5 A, 5 B (most mixed) | **0.5** | **1.0** |

```python
def gini(y):
    if len(y) == 0:
        return 0.0
    p = np.bincount(y) / len(y)
    return 1.0 - np.sum(p ** 2)

def entropy(y):
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

print(gini(np.array([0] * 5 + [1] * 5)), entropy(np.array([0] * 5 + [1] * 5)))   # 0.5 1.0
```

Gini and entropy almost always pick the same splits. Gini is slightly faster (no log), so it is the scikit-learn default.

---

## 13. Finding the best split 🔴

### Information gain

```text
gain = impurity(parent) − weighted average impurity(children)
     = I(parent) − [ (n_left / n) · I(left) + (n_right / n) · I(right) ]
```

Pick the feature and threshold with the **largest gain**.

### Worked example

Parent: 6 "yes", 4 "no". A split sends `[4 yes, 1 no]` left and `[2 yes, 3 no]` right.

```text
Gini(parent) = 1 − (0.6² + 0.4²)   = 0.48
Gini(left)   = 1 − (0.8² + 0.2²)   = 0.32
Gini(right)  = 1 − (0.4² + 0.6²)   = 0.48
weighted     = 0.5·0.32 + 0.5·0.48 = 0.40
gain         = 0.48 − 0.40          = 0.08
```

### The search (greedy)

```text
for each feature:
    sort the samples by that feature
    for each threshold halfway between two consecutive different values:
        split, compute the gain
keep the (feature, threshold) with the highest gain
```

It is **greedy**: the tree picks the best split now, without looking ahead. That is fast but not always globally optimal.

### Cost

For `n` samples and `d` features, finding one split is about `d · n log n` (because of sorting). Trees are fast to train.

---

## 14. Growing the tree and stopping 🔴

The tree is built **recursively**: split the root, then split each child the same way, and so on.

Stop splitting a node when any of these is true:

| Stopping rule | scikit-learn parameter |
|---|---|
| The node is pure | (always) |
| Maximum depth reached | `max_depth` |
| Too few samples to split | `min_samples_split` |
| A child would be too small | `min_samples_leaf` |
| The gain is too small | `min_impurity_decrease` |
| Too many leaves | `max_leaf_nodes` |

A leaf predicts the **majority class** of its training samples. The fraction of each class in the leaf is the predicted probability.

---

## 15. Overfitting and pruning 🔴

A tree with no limits keeps splitting until every leaf is pure. It **memorizes** the training data.

Real results on the breast cancer data:

| `max_depth` | Train accuracy | Test accuracy |
|:-:|:-:|:-:|
| 1 | 0.932 | 0.889 |
| 2 | 0.942 | 0.906 |
| 3 | 0.980 | 0.901 |
| 5 | 0.997 | 0.912 |
| 8 | 1.000 | 0.906 |
| unlimited | **1.000** | 0.906 |

Training accuracy hits 100% while test accuracy stops improving. A single deep tree has **high variance**: a small change in the training data can produce a completely different tree.

### Fixes

| Method | How |
|---|---|
| **Pre-pruning** | Stop early with `max_depth`, `min_samples_leaf`, ... |
| **Post-pruning** | Grow a full tree, then cut back weak branches. scikit-learn: cost-complexity pruning with `ccp_alpha` |
| **Ensembles** | Average many trees (Week 12). The best fix |

Tune these with cross-validation, not by guessing.

---

## 16. Feature importance 🟡

A feature's importance is the **total impurity reduction** it produced across all its splits, weighted by the number of samples reaching each split, then normalized to sum to 1.

```python
from sklearn.tree import DecisionTreeClassifier
data = load_breast_cancer()
tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X_tr, y_tr)
top = np.argsort(-tree.feature_importances_)[:5]
for i in top:
    print(f"{data.feature_names[i]:<25} {tree.feature_importances_[i]:.3f}")
```

Cautions:

- Importances from one tree are **unstable**. In one run, a single feature ("worst perimeter") took over 80% of the importance.
- Impurity-based importance favors features with **many distinct values**.
- **Permutation importance** (shuffle a feature and measure how much the score drops) is more reliable. You will use it in Month 4.

---

## 17. Regression trees 🟡

The same algorithm predicts numbers:

| | Classification tree | Regression tree |
|---|---|---|
| Impurity | Gini or entropy | **Variance** (MSE) of the node |
| Leaf prediction | Majority class | **Mean** of the node's targets |

The prediction is a **step function**: flat within each region, jumping between regions. A regression tree cannot predict outside the range of its training targets (it can't **extrapolate**).

```python
from sklearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(0)
xr = np.sort(rng.uniform(0, 6, 80)).reshape(-1, 1)
yr = np.sin(xr).ravel() + rng.normal(0, 0.2, 80)

xs = np.linspace(0, 6, 500).reshape(-1, 1)
for d in [2, 5]:
    plt.plot(xs, DecisionTreeRegressor(max_depth=d).fit(xr, yr).predict(xs), label=f"depth {d}")
plt.scatter(xr, yr, c="k", s=10); plt.legend(); plt.title("Regression tree = step function"); plt.show()
```

---

## 18. Strengths and weaknesses of trees 🟡

| ✅ Strengths | ❌ Weaknesses |
|---|---|
| Easy to explain and draw | High variance, overfits easily |
| No feature scaling needed | Axis-aligned boundaries (diagonal patterns need many splits) |
| Captures non-linearity and interactions | Greedy, may miss the best tree |
| Works with mixed feature types | Can't extrapolate |
| Fast to train and predict | Unstable: small data changes, big tree changes |
| Robust to outliers in features | A single tree is rarely the most accurate model |

Ensembles keep the strengths and fix most weaknesses. That is next week.

---

# Part C: Practice

## 19. Deliverable: `metrics.py`, `decision_tree.py` and notebook

### `metrics.py` (reusable from now on)

```python
import numpy as np


# ---------- classification ----------
def confusion_counts(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, fp, fn, tn


def classification_report_binary(y_true, y_pred):
    tp, fp, fn, tn = confusion_counts(y_true, y_pred)
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }


def roc_curve_points(y_true, scores):
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    order = np.argsort(-scores, kind="mergesort")
    y_sorted, s_sorted = y_true[order], scores[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    cut = np.r_[np.where(np.diff(s_sorted))[0], len(y_sorted) - 1]
    tpr = np.r_[0, tps[cut] / tps[-1]]
    fpr = np.r_[0, fps[cut] / fps[-1]]
    thresholds = np.r_[np.inf, s_sorted[cut]]
    return fpr, tpr, thresholds


def auc(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


# ---------- regression ----------
def mse(y_true, y_pred):
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def rmse(y_true, y_pred):
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def r2(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))
```

### `decision_tree.py`

```python
import numpy as np


def gini(y):
    if len(y) == 0:
        return 0.0
    p = np.bincount(y) / len(y)
    return 1.0 - np.sum(p ** 2)


def entropy(y):
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


class Node:
    def __init__(self, *, feature=None, threshold=None, left=None, right=None, value=None, proba=None):
        self.feature = feature        # index of the feature to test (None for a leaf)
        self.threshold = threshold    # go left if x[feature] <= threshold
        self.left = left
        self.right = right
        self.value = value            # predicted class
        self.proba = proba            # class probabilities at this node


class DecisionTreeClassifier:
    def __init__(self, max_depth=5, min_samples_split=2, min_samples_leaf=1, criterion="gini"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.impurity = gini if criterion == "gini" else entropy

    # ---------- training ----------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.n_classes_ = int(y.max()) + 1
        self.n_features_ = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_)
        self.root_ = self._grow(X, y, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def _best_split(self, X, y):
        n, d = X.shape
        parent = self.impurity(y)
        best_feature, best_threshold, best_gain = None, None, 0.0
        for j in range(d):
            order = np.argsort(X[:, j])
            xs, ys = X[order, j], y[order]
            for i in range(1, n):
                if xs[i] == xs[i - 1]:
                    continue                                    # no threshold between equal values
                if i < self.min_samples_leaf or n - i < self.min_samples_leaf:
                    continue
                left, right = ys[:i], ys[i:]
                child = (len(left) * self.impurity(left) + len(right) * self.impurity(right)) / n
                gain = parent - child
                if gain > best_gain + 1e-12:
                    best_feature, best_threshold, best_gain = j, (xs[i] + xs[i - 1]) / 2, gain
        return best_feature, best_threshold, best_gain

    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=self.n_classes_)
        node = Node(value=int(np.argmax(counts)), proba=counts / counts.sum())

        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            return node

        j, threshold, gain = self._best_split(X, y)
        if j is None:
            return node

        self.feature_importances_[j] += gain * len(y)
        mask = X[:, j] <= threshold
        node.feature, node.threshold = j, threshold
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    # ---------- prediction ----------
    def _leaf(self, x):
        node = self.root_
        while node.feature is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node

    def predict(self, X):
        return np.array([self._leaf(x).value for x in np.asarray(X, dtype=float)])

    def predict_proba(self, X):
        return np.array([self._leaf(x).proba for x in np.asarray(X, dtype=float)])

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    # ---------- inspection ----------
    def depth(self, node=None):
        node = node or self.root_
        if node.feature is None:
            return 0
        return 1 + max(self.depth(node.left), self.depth(node.right))

    def print_tree(self, feature_names=None, node=None, indent=""):
        node = node or self.root_
        if node.feature is None:
            print(f"{indent}→ class {node.value}  (proba {np.round(node.proba, 2)})")
            return
        name = feature_names[node.feature] if feature_names is not None else f"x[{node.feature}]"
        print(f"{indent}if {name} <= {node.threshold:.3f}:")
        self.print_tree(feature_names, node.left, indent + "    ")
        print(f"{indent}else:")
        self.print_tree(feature_names, node.right, indent + "    ")
```

This version is clear rather than fast. It recomputes impurity for every threshold, so it is fine for a few thousand rows and slow beyond that. scikit-learn uses running counts and C code.

### Notebook outline

**1. Metrics by hand.** Use the 10-example worked case. Compute every metric with `metrics.py` and confirm with `sklearn.metrics`.

**2. The accuracy trap.** Create 1% positive data, show the "always negative" model's accuracy and recall.

**3. Threshold sweep.** On breast cancer with logistic regression, plot precision, recall and F1 against the threshold (0 to 1). Mark the threshold that maximizes F1.

**4. ROC and PR curves.** Your own `roc_curve_points` and `auc` versus scikit-learn's. Plot both curves. Add a random baseline.

**5. Cross-validation.** Compare a single 80/20 split repeated with 10 different seeds against 5-fold stratified CV. Show how much the single-split score varies.

**6. Your decision tree.**

```python
from decision_tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeClassifier as SKTree

mine = DecisionTreeClassifier(max_depth=4).fit(X_tr, y_tr)
sk = SKTree(max_depth=4, random_state=0).fit(X_tr, y_tr)
print("mine:", mine.score(X_te, y_te), "sklearn:", sk.score(X_te, y_te))   # both about 0.91
mine.print_tree(feature_names=data.feature_names)
```

Small differences from scikit-learn are expected (tie-breaking between equally good splits).

**7. Overfitting curve.** Train and test accuracy for `max_depth` from 1 to 15. Explain the gap.

**8. Decision boundaries.** On `make_moons`, plot boundaries for depth 1, 3, 6 and unlimited. Compare with logistic regression from Week 10.

**9. Feature importance.** Bar chart of the top 10 features. Retrain with 5 different `random_state` values on bootstrapped data and show that the ranking changes.

**10. Regression tree.** Fit `sin(x) + noise` with depths 2, 5 and 10. Show the step-function shape and the overfitting.

**11. Conclusion.** When would you report recall instead of accuracy? Why use cross-validation? Why do single trees overfit?

### Deliverable checklist

- [ ] `metrics.py` with classification and regression metrics, matching scikit-learn.
- [ ] Accuracy trap demonstrated.
- [ ] Threshold sweep, ROC curve and PR curve.
- [ ] Single-split vs cross-validation comparison.
- [ ] `decision_tree.py` working, with accuracy close to scikit-learn.
- [ ] Depth vs overfitting plot and decision boundary plots.
- [ ] Feature importance with a stability check.
- [ ] Written conclusion.
- [ ] Pushed to GitHub.

---

## 20. Exercises

1. A model has TP = 40, FP = 10, FN = 20, TN = 930. Compute accuracy, precision, recall, specificity and F1.
2. For the model in exercise 1, which number would worry you most for a cancer test? Why?
3. Give one problem where precision matters more than recall, and one where recall matters more.
4. What does an AUC of 0.5 mean? And 0.3?
5. Why can ROC-AUC look good on very imbalanced data even when precision is poor?
6. Compute the Gini impurity of a node with 3 A, 3 B and 4 C.
7. Parent `[5 A, 5 B]` splits into `[4 A, 1 B]` and `[1 A, 4 B]`. Compute the Gini gain.
8. Why do decision trees not need feature scaling?
9. A tree has train accuracy 100% and test accuracy 78%. Name three fixes.
10. Why use StratifiedKFold for classification?
11. You have sales data by day. Which cross-validation method should you use and why?
12. Why can a regression tree not predict a value higher than any value it saw in training?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | Accuracy `0.97`, precision `0.80`, recall `0.667`, specificity `≈ 0.989`, F1 `≈ 0.727` |
| 2 | Recall 0.667: a third of sick patients are missed |
| 3 | Precision: spam filter, ads you pay for per click. Recall: cancer screening, fraud alerts that a human reviews |
| 4 | 0.5 is random ranking. 0.3 is worse than random, probably flipped labels or scores |
| 5 | The huge number of true negatives keeps the false positive rate small |
| 6 | `1 − (0.09 + 0.09 + 0.16) = 0.66` |
| 7 | `0.5 − (0.5·0.32 + 0.5·0.32) = 0.18` |
| 8 | Splits compare one feature to a threshold, so the scale doesn't change which split is best |
| 9 | Limit `max_depth`, raise `min_samples_leaf`, prune with `ccp_alpha`, or use a random forest |
| 10 | It keeps the class ratio the same in every fold |
| 11 | `TimeSeriesSplit`, so you always validate on the future |
| 12 | Each leaf predicts the mean of its training targets |

---

## 21. Common mistakes

| Mistake | Fix |
|---|---|
| Reporting only accuracy on imbalanced data | Add precision, recall, F1, PR-AUC |
| Mixing up the scikit-learn confusion matrix layout | It is `[[TN, FP], [FN, TP]]` |
| Choosing the threshold on the test set | Use validation data or CV |
| Using plain KFold for imbalanced classification | Use StratifiedKFold |
| Shuffling time-series data in CV | Use TimeSeriesSplit |
| Preprocessing outside the CV loop | Put it in a pipeline |
| Reporting a CV mean without the standard deviation | Report both |
| Letting a tree grow without limits | Tune `max_depth`, `min_samples_leaf` |
| Trusting one tree's feature importances | Check stability or use permutation importance |
| Expecting a tree to extrapolate | Use a linear model, or engineer features |

---

## 22. Self-check

- [ ] I can draw a confusion matrix and name all four cells.
- [ ] I can compute precision, recall, specificity and F1 by hand.
- [ ] I can pick a metric from the cost of each mistake.
- [ ] I can explain how the threshold trades precision for recall.
- [ ] I can explain ROC-AUC as a ranking probability.
- [ ] I know when to prefer a PR curve over ROC.
- [ ] I can explain macro vs weighted averages.
- [ ] I can run stratified k-fold cross-validation with a pipeline.
- [ ] I know which CV method to use for groups and time series.
- [ ] I can compute Gini, entropy and information gain.
- [ ] I can describe how a tree is grown and when it stops.
- [ ] I can explain why trees overfit and how to stop it.
- [ ] My `decision_tree.py` and `metrics.py` work and are on GitHub.

### Quick quiz

1. Precision is `TP / (TP + ?)`. **FP**
2. Recall is `TP / (TP + ?)`. **FN**
3. What does AUC measure? **The probability a random positive is scored above a random negative.**
4. What is the Gini impurity of a 50/50 node? **0.5**
5. Why are random forests better than one tree? **Averaging many different trees reduces variance.** (Week 12.)

### 🎥 Parallel learning

Andrew Ng, *Machine Learning Specialization*, Course 2, week 4 (decision trees). StatQuest: *ROC and AUC*, *Decision Trees*, *Cross Validation*.

[⬅ Week 10](week-10-logistic-regression-and-regularization.md) · [Month 3 index](README.md) · [Next: Week 12 ➡](week-12-ensembles-and-titanic.md)
