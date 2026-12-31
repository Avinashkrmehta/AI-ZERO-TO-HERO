# Week 9: The ML Workflow and Linear Regression

[⬅ Month 2 Week 8](../month-02/week-08-statistics-mle-information-theory.md) · [Month 3 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 10 ➡](week-10-logistic-regression-and-regularization.md)

> **Goal of this week:** learn the workflow every ML project follows, then build your first real model, linear regression, two ways from scratch and check it against scikit-learn.
> **Time:** 10–14 hours · **Deliverable:** `linear_regression.py` plus a notebook that compares your model with scikit-learn.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [What machine learning is](#1-what-machine-learning-is)
2. [Types of machine learning](#2-types-of-machine-learning-)
3. [Vocabulary: features, labels, model, loss](#3-vocabulary-features-labels-model-loss-)
4. [The ML workflow, end to end](#4-the-ml-workflow-end-to-end-)
5. [Train, validation and test sets](#5-train-validation-and-test-sets-)
6. [Overfitting and underfitting](#6-overfitting-and-underfitting-)
7. [Data leakage](#7-data-leakage-)
8. [Baselines](#8-baselines-)
9. [Linear regression: the model](#9-linear-regression-the-model-)
10. [The loss: mean squared error](#10-the-loss-mean-squared-error-)
11. [Method 1: the normal equation](#11-method-1-the-normal-equation-)
12. [Method 2: gradient descent](#12-method-2-gradient-descent-)
13. [Feature scaling](#13-feature-scaling-)
14. [Interpreting the coefficients](#14-interpreting-the-coefficients-)
15. [Assumptions and when linear regression fails](#15-assumptions-and-when-linear-regression-fails-)
16. [scikit-learn basics](#16-scikit-learn-basics-)
17. [Deliverable: `linear_regression.py` and notebook](#17-deliverable-linear_regressionpy-and-notebook)
18. [Exercises](#18-exercises)
19. [Common mistakes](#19-common-mistakes)
20. [Self-check](#20-self-check)

```bat
pip install scikit-learn
```

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
```

---

## 1. What machine learning is

**Traditional programming:** you write the rules.

```text
rules + data  →  program  →  answers
```

**Machine learning:** you give examples and answers, and the computer finds the rules.

```text
data + answers  →  learning algorithm  →  model (the rules)
new data        →  model                →  predicted answers
```

**Example.** To flag spam, you could write rules ("if the email contains *free money*, mark it as spam"). Spammers change their wording, and your rules break. With ML, you show the computer 100,000 emails labeled spam or not spam, and it learns the patterns itself, including ones you would never have thought of.

### When to use ML

| Use ML when | Don't use ML when |
|---|---|
| Rules are too complex to write by hand | A simple rule works |
| Patterns change over time | You need a guaranteed exact answer |
| You have plenty of examples | You have almost no data |
| Approximate answers are acceptable | Mistakes are unacceptable and cannot be checked |

---

## 2. Types of machine learning 🔴

| Type | You have | Goal | Examples |
|---|---|---|---|
| **Supervised** | Inputs **and** correct answers (labels) | Predict the label for new inputs | House price, spam detection, diagnosis |
| **Unsupervised** | Inputs only | Find structure | Customer groups, anomaly detection |
| **Semi-supervised** | A few labels, many unlabeled | Use both | Labeling medical images is expensive |
| **Self-supervised** | Unlabeled data, labels made from the data itself | Learn general representations | Language models predict the next word |
| **Reinforcement** | An environment that gives rewards | Learn actions that maximize reward | Games, robots, RLHF for chatbots |

### Supervised learning has two main tasks

| Task | Output | Examples | Typical loss |
|---|---|---|---|
| **Regression** | A **number** | Price, temperature, sales | Mean squared error |
| **Classification** | A **category** | Spam / not spam, digit 0–9 | Cross-entropy |

This week is **regression**. Next week is **classification**.

---

## 3. Vocabulary: features, labels, model, loss 🔴

| Term | Meaning | House price example |
|---|---|---|
| **Sample / example / row** | One record | One house |
| **Feature** (`x`) | An input column | Size, bedrooms, age |
| **Label / target** (`y`) | The answer to predict | Sale price |
| **Feature matrix** `X` | All features, shape `(n_samples, n_features)` | 1000 × 3 |
| **Model** | A function from features to a prediction | `price = w1·size + w2·rooms + w3·age + b` |
| **Parameters / weights** | Numbers the model learns | `w1, w2, w3, b` |
| **Hyperparameters** | Settings **you** choose before training | Learning rate, number of iterations |
| **Prediction** (`ŷ`, "y-hat") | The model's output | Predicted price |
| **Loss** | A number measuring how wrong predictions are | Mean squared error |
| **Training** | Adjusting parameters to lower the loss | Gradient descent |
| **Inference** | Using a trained model on new data | Pricing a new listing |
| **Generalization** | Doing well on data the model never saw | The real goal |

> 🔑 **Parameters are learned. Hyperparameters are chosen.** This distinction comes up in every interview.

---

## 4. The ML workflow, end to end 🔴

```text
1. Define the problem   → what to predict, how success is measured, what a baseline is
2. Get the data         → collect, load, understand
3. Explore (EDA)        → shapes, types, missing values, distributions, relationships
4. Split the data       → train / validation / test   (do this EARLY)
5. Prepare features     → clean, encode, scale (fit on TRAIN only)
6. Build a baseline     → the simplest reasonable prediction
7. Train models         → start simple, then more complex
8. Evaluate             → on validation data; tune hyperparameters
9. Final test           → once, on the test set
10. Deploy and monitor  → serve predictions, watch for drift, retrain
```

### Step 1 in detail: define the problem

Answer these before touching code:

| Question | Example answer |
|---|---|
| What exactly do we predict? | Sale price in dollars |
| Regression or classification? | Regression |
| What metric? | RMSE (root mean squared error) in dollars |
| What is "good enough"? | Within $20,000 on average |
| What does a dumb baseline score? | Always predicting the average price gives RMSE $55,000 |
| What data is available **at prediction time**? | Size, rooms, location. **Not** the final sale price |

That last question prevents leakage (section 7).

---

## 5. Train, validation and test sets 🔴

You must measure how a model does on data it has **not** learned from. Otherwise you are grading a student on the exact exam questions they memorized.

| Set | Typical share | Used for |
|---|:-:|---|
| **Training** | 60–80% | Fit the parameters |
| **Validation** | 10–20% | Compare models, tune hyperparameters |
| **Test** | 10–20% | **One** final honest score, at the very end |

```text
┌──────────────────────── all data ────────────────────────┐
│        train (70%)              │ validation (15%)│test(15%)│
└──────────────────────────────────────────────────────────┘
```

### In code

```python
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 3))
y = X @ np.array([2.0, -1.0, 0.5]) + rng.normal(0, 0.5, 1000)

# first split off the test set, then split the rest into train and validation
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.15 / 0.85, random_state=42)

print(len(X_train), len(X_val), len(X_test))     # about 700, 150, 150
```

- `random_state` makes the split repeatable.
- For classification, add `stratify=y` so each split keeps the same class ratio.
- In Week 11 you will learn **cross-validation**, which replaces a single validation set with several rotating ones.

### Special cases

| Data | Split rule |
|---|---|
| **Time series** | Split by time: train on the past, test on the future. Never shuffle |
| **Groups** (several rows per patient or user) | Keep each group in one split only |
| **Very small datasets** | Use cross-validation instead of a fixed validation set |

> ⚠️ **Touch the test set once.** If you keep tuning until the test score looks good, the test set has become a validation set, and your final number is too optimistic.

---

## 6. Overfitting and underfitting 🔴

You met the **bias-variance tradeoff** in Week 8. Here it is in practical terms:

| | Underfitting | Good fit | Overfitting |
|---|---|---|---|
| Training error | High | Low | **Very low** |
| Validation error | High | Low | **High** |
| What happened | Model too simple | Captured the real pattern | Memorized noise |
| Analogy | Didn't study | Understood the material | Memorized past exam answers |

### How to tell

```text
train error high,  val error high   → underfitting  → more features, a more flexible model
train error low,   val error high   → overfitting   → more data, regularization, simpler model
train error low,   val error low    → good
```

### Learning curves

Plot training and validation error as the **training set grows**:

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

sizes = [10, 20, 50, 100, 200, 400, 700]
tr_err, va_err = [], []
for n in sizes:
    m = LinearRegression().fit(X_train[:n], y_train[:n])
    tr_err.append(mean_squared_error(y_train[:n], m.predict(X_train[:n])))
    va_err.append(mean_squared_error(y_val, m.predict(X_val)))

plt.plot(sizes, tr_err, "o-", label="train")
plt.plot(sizes, va_err, "o-", label="validation")
plt.xlabel("training examples"); plt.ylabel("MSE"); plt.legend(); plt.grid(True); plt.show()
```

| Curve shape | Meaning | Fix |
|---|---|---|
| Both high and close together | Underfitting | More features or a more complex model. More data will **not** help |
| Big gap, validation still falling | Overfitting | More data will help |
| Both low and close | Good | Done |

---

## 7. Data leakage 🔴

**Leakage** means information that would not be available at prediction time sneaks into training. The model looks great in testing and fails in real use.

### Common forms

| Type | Example | Fix |
|---|---|---|
| **Target leakage** | Predicting "will the customer cancel?" using a column "cancellation_fee_charged" | Drop features that are only known after the outcome |
| **Train-test contamination** | Scaling or filling missing values using the **whole** dataset before splitting | Fit preprocessing on training data only |
| **Duplicate rows** | The same row appears in train and test | Deduplicate before splitting |
| **Time leakage** | Using next month's data to predict this month | Split by time |
| **Group leakage** | The same patient in train and test | Group-aware splits |

### The scaling example (very common)

```python
# ❌ WRONG: the scaler sees the test data
mu, sd = X.mean(axis=0), X.std(axis=0)
X_scaled = (X - mu) / sd
# ...then split...

# ✅ RIGHT: learn the scaling from training data, apply it everywhere
mu, sd = X_train.mean(axis=0), X_train.std(axis=0)
X_train_s = (X_train - mu) / sd
X_val_s = (X_val - mu) / sd
X_test_s = (X_test - mu) / sd
```

scikit-learn **pipelines** (Week 12) do this correctly for you.

### A leakage smell test

> If a model's score looks too good to be true, look for leakage first.

Ask for each feature: *"Would I have this value at the moment I need to make the prediction?"*

---

## 8. Baselines 🔴

A **baseline** is the simplest possible prediction. Every model must beat it, otherwise it is useless.

| Task | Baseline |
|---|---|
| Regression | Always predict the **mean** (or median) of the training labels |
| Classification | Always predict the **most common class** |
| Time series | Predict **yesterday's value** |

```python
baseline_pred = np.full(len(y_test), y_train.mean())
baseline_rmse = np.sqrt(np.mean((y_test - baseline_pred) ** 2))
print("baseline RMSE:", baseline_rmse)
```

scikit-learn has these built in: `DummyRegressor` and `DummyClassifier`.

> A model with 95% accuracy sounds great until you learn that 95% of the emails are not spam. Always compare to the baseline.

---

## 9. Linear regression: the model 🔴

### One feature

A straight line:

```text
ŷ = w · x + b
```

- `w` (weight, slope): how much `ŷ` changes when `x` goes up by 1.
- `b` (bias, intercept): the prediction when `x = 0`.

**Example.** Price (in thousands) from size (in square meters): `ŷ = 2.5 · size + 15`. A 100 m² home is predicted at `2.5 · 100 + 15 = 265` thousand.

### Many features

```text
ŷ = w1·x1 + w2·x2 + ... + wd·xd + b  =  x · w + b
```

For all samples at once (Month 2 matrix multiplication):

```text
ŷ = X @ w + b          X: (n, d)   w: (d,)   ŷ: (n,)
```

### The bias trick

Add a column of ones to `X` so `b` becomes just another weight:

```python
X_b = np.column_stack([np.ones(len(X)), X])     # shape (n, d + 1)
# now ŷ = X_b @ theta, where theta = [b, w1, ..., wd]
```

### "Linear" means linear in the weights

You can still fit curves by adding transformed features:

```text
ŷ = w1·x + w2·x² + w3·x³ + b      ← still "linear regression"
```

This is **polynomial regression**. The model is a weighted sum of features, and the features happen to be powers of `x`.

---

## 10. The loss: mean squared error 🔴

How wrong is a line? Measure the vertical gap (the **residual**) between each point and the line:

```text
residual  eᵢ = ŷᵢ − yᵢ
MSE         = (1/n) Σ eᵢ²
```

```text
 y │        •  ← residual (gap to the line)
   │      ╱ |
   │    ╱   •
   │  ╱  •
   │╱  •
   └──────────── x
```

### Why squared?

| Reason | Detail |
|---|---|
| Positive and negative errors don't cancel | `−5` and `+5` both count |
| Big mistakes are punished more | An error of 10 costs 100, an error of 1 costs 1 |
| Smooth, so it has a nice gradient | Gradient descent works well |
| Maximum likelihood under Gaussian noise | Week 8 showed MSE comes from MLE |
| A single bowl-shaped minimum (convex) | Gradient descent always finds it |

Downside: one huge outlier dominates the loss. For outlier-heavy data, consider **MAE** or **Huber loss**.

### Related regression metrics

| Metric | Formula | Unit | Read it as |
|---|---|---|---|
| **MSE** | `mean(e²)` | squared units | Training loss |
| **RMSE** | `sqrt(MSE)` | same as `y` | "Typical error" in dollars |
| **MAE** | `mean(\|e\|)` | same as `y` | Average absolute error, robust to outliers |
| **R²** | `1 − SS_res / SS_tot` | none | Fraction of variance explained. 1 is perfect, 0 equals the mean baseline |

```python
def mse(y, p):  return np.mean((y - p) ** 2)
def rmse(y, p): return np.sqrt(mse(y, p))
def mae(y, p):  return np.mean(np.abs(y - p))
def r2(y, p):   return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)

y_true = np.array([3.0, 5.0, 2.0, 7.0])
y_pred = np.array([2.5, 5.5, 2.0, 8.0])
print(mse(y_true, y_pred), rmse(y_true, y_pred), mae(y_true, y_pred), r2(y_true, y_pred))
# 0.375 0.612 0.5 0.898
```

R² can be **negative** on test data. That means the model is worse than predicting the mean.

---

## 11. Method 1: the normal equation 🔴

For linear regression there is an exact formula for the best weights. No iteration needed.

### The formula

```text
θ = (Xᵀ X)⁻¹ Xᵀ y          X includes the column of ones
```

### Where it comes from (short derivation)

```text
Loss  L(θ) = (1/n) ‖Xθ − y‖²
Gradient   ∇L = (2/n) Xᵀ (Xθ − y)
Set to zero: XᵀXθ = Xᵀy   →   θ = (XᵀX)⁻¹ Xᵀ y
```

Geometrically (Month 2, projections): `Xθ` is the **projection** of `y` onto the space spanned by the feature columns.

### Worked example by hand

Data: `x = [1, 2, 3, 4, 5]`, `y = [2.1, 3.9, 6.2, 7.8, 10.1]`.

```python
x = np.array([1, 2, 3, 4, 5.0])
y = np.array([2.1, 3.9, 6.2, 7.8, 10.1])

X_b = np.column_stack([np.ones(5), x])
theta = np.linalg.solve(X_b.T @ X_b, X_b.T @ y)      # solve, don't invert
print(theta)                   # [b, w] ≈ [0.05, 1.99]
print(np.polyfit(x, y, 1))     # [w, b]  same answer, different order
```

So the line is about `ŷ = 1.99x + 0.05`.

### In practice

```python
theta, *_ = np.linalg.lstsq(X_b, y, rcond=None)      # most stable choice
```

| | Normal equation |
|---|---|
| ✅ | Exact answer, no learning rate, no iterations |
| ❌ | Cost grows like `d³` (number of features cubed), so it is slow for many features |
| ❌ | Fails or becomes unstable when features are duplicated (`XᵀX` is singular) |
| ❌ | Only works for linear regression |

> Prefer `np.linalg.lstsq` or `np.linalg.solve` over `np.linalg.inv`. They are faster and more accurate.

---

## 12. Method 2: gradient descent 🔴

You built gradient descent in Month 2. Now apply it to linear regression.

### The gradients

```text
error     e  = X @ w + b − y
∂MSE/∂w   = (2/n) · Xᵀ e
∂MSE/∂b   = (2/n) · Σ e
```

### The loop

```python
def fit_gd(X, y, lr=0.1, n_iter=500):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    history = []
    for _ in range(n_iter):
        error = X @ w + b - y
        history.append(np.mean(error ** 2))
        w -= lr * (2 / n) * (X.T @ error)
        b -= lr * 2 * error.mean()
    return w, b, history
```

### Watch it learn

```python
x = np.array([1, 2, 3, 4, 5.0]).reshape(-1, 1)
y = np.array([2.1, 3.9, 6.2, 7.8, 10.1])
w, b, hist = fit_gd(x, y, lr=0.05, n_iter=2000)
print(w, b)          # close to the normal-equation answer

plt.plot(hist); plt.yscale("log"); plt.xlabel("iteration"); plt.ylabel("MSE"); plt.show()
```

### Variants

| Variant | Each update uses | Pros | Cons |
|---|---|---|---|
| **Batch GD** | All samples | Smooth, exact gradient | Slow for big data |
| **Stochastic GD (SGD)** | One sample | Fast updates, works on streams | Noisy |
| **Mini-batch GD** | A small batch (32–512) | Best of both, used in deep learning | One more hyperparameter |

### Normal equation vs gradient descent

| | Normal equation | Gradient descent |
|---|---|---|
| Learning rate needed | No | Yes |
| Iterations | None | Many |
| Many features (100,000+) | Slow | Fine |
| Huge datasets | Needs all data in memory | Mini-batches work |
| Works for other models | No | **Yes, everything** |

Gradient descent is the method that scales to deep learning. That is why you learn both.

---

## 13. Feature scaling 🔴

Gradient descent struggles when features have very different ranges (Month 2: the stretched bowl that zigzags).

| Feature | Range |
|---|---|
| House size (m²) | 30 – 300 |
| Bedrooms | 1 – 6 |
| Age (years) | 0 – 100 |

### Standardization (z-score)

```text
x_scaled = (x − mean) / std        → mean 0, standard deviation 1
```

```python
mu = X_train.mean(axis=0)
sd = X_train.std(axis=0)
X_train_s = (X_train - mu) / sd
X_test_s = (X_test - mu) / sd          # use the TRAIN mean and std
```

### Min-max scaling

```text
x_scaled = (x − min) / (max − min)  → range 0 to 1
```

### Which models need scaling?

| Needs scaling | Doesn't care |
|---|---|
| Gradient descent, linear/logistic regression with regularization | Decision trees |
| k-NN, SVM, k-means, PCA | Random forests, gradient boosting |
| Neural networks | |

### Converting weights back to original units

If you trained on standardized features, the weight for feature `j` in original units is `wⱼ / sdⱼ`, and the bias is `b − Σ wⱼ·muⱼ / sdⱼ`. The deliverable code below includes this.

---

## 14. Interpreting the coefficients 🟡

For `price = 2.5·size + 10·bedrooms − 1.2·age + 15`:

| Coefficient | Meaning (holding other features fixed) |
|---|---|
| `2.5` on size | Each extra m² adds about 2.5 thousand |
| `10` on bedrooms | Each extra bedroom adds about 10 thousand |
| `−1.2` on age | Each year of age lowers the price by about 1.2 thousand |
| `15` intercept | The prediction when every feature is 0 (often not meaningful) |

### Cautions

- **Coefficients are not causes.** They describe associations in this data.
- **Compare importance only on standardized features.** A coefficient of 0.001 on income in dollars can matter more than 10 on bedrooms.
- **Correlated features** (size in m² and size in ft²) make coefficients unstable and hard to read. This is **multicollinearity**. Regularization (Week 10) helps.

---

## 15. Assumptions and when linear regression fails 🟡

| Assumption | Check | If broken |
|---|---|---|
| **Linear** relationship | Plot residuals vs predictions: no pattern | Add polynomial or log features, or use trees |
| **Independent** errors | Common sense about how data was collected | Time-series models |
| **Constant variance** of errors | Residual spread is even | Transform `y` (for example `log(price)`) |
| **Normally distributed** errors | Histogram of residuals | Matters mostly for confidence intervals |
| **No severe multicollinearity** | Correlation matrix of features | Drop or combine features, or regularize |

### Residual plot

```python
from sklearn.linear_model import LinearRegression
m = LinearRegression().fit(X_train, y_train)
pred = m.predict(X_test)
residuals = y_test - pred

plt.scatter(pred, residuals, alpha=0.5)
plt.axhline(0, color="r")
plt.xlabel("predicted"); plt.ylabel("residual"); plt.title("Residual plot"); plt.show()
```

A random cloud around zero is good. A curve or a funnel shape signals a broken assumption.

### Outliers

A single extreme point can tilt the whole line. Look at your data, and consider MAE, Huber loss or removing data errors.

---

## 16. scikit-learn basics 🔴

scikit-learn uses the same pattern for almost every model:

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()          # 1. create (set hyperparameters here)
model.fit(X_train, y_train)          # 2. learn from training data
pred = model.predict(X_test)         # 3. predict
score = model.score(X_test, y_test)  # 4. evaluate (R² for regressors)

print(model.coef_, model.intercept_)  # learned parameters end with "_"
```

| Method | Purpose |
|---|---|
| `fit(X, y)` | Train |
| `predict(X)` | Predict |
| `score(X, y)` | Default metric (R² for regression, accuracy for classification) |
| `transform(X)` | For preprocessors such as `StandardScaler` |
| `fit_transform(X)` | Fit then transform, **on training data only** |

Useful helpers:

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
```

> Convention: attributes learned during `fit` end with an underscore (`coef_`, `intercept_`). You will copy this convention in your own classes.

---

## 17. Deliverable: `linear_regression.py` and notebook

### Project layout

```text
week09-linear-regression/
├── linear_regression.py      ← your model
├── metrics.py                ← mse, rmse, mae, r2
├── linear_regression.ipynb   ← experiments and plots
└── README.md
```

### `metrics.py`

```python
import numpy as np


def mse(y_true, y_pred):
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def rmse(y_true, y_pred):
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def r2(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)
```

### `linear_regression.py`

```python
import numpy as np


class LinearRegression:
    """Linear regression trained with the normal equation or gradient descent.

    Parameters
    ----------
    method : "normal" or "gd"
    lr : learning rate (gradient descent only)
    n_iter : number of iterations (gradient descent only)
    standardize : scale features to mean 0, std 1 using the training data
    """

    def __init__(self, method="normal", lr=0.1, n_iter=1000, standardize=True):
        self.method = method
        self.lr = lr
        self.n_iter = n_iter
        self.standardize = standardize
        self.w_ = None
        self.b_ = 0.0
        self.history_ = []

    def _prep(self, X, fit=False):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self.standardize:
            if fit:
                self.mu_ = X.mean(axis=0)
                self.sigma_ = X.std(axis=0)
                self.sigma_[self.sigma_ == 0] = 1.0     # avoid dividing by zero
            X = (X - self.mu_) / self.sigma_
        return X

    def fit(self, X, y):
        X = self._prep(X, fit=True)
        y = np.asarray(y, dtype=float)
        n, d = X.shape

        if self.method == "normal":
            X_b = np.column_stack([np.ones(n), X])
            theta = np.linalg.lstsq(X_b, y, rcond=None)[0]
            self.b_, self.w_ = theta[0], theta[1:]

        elif self.method == "gd":
            w, b = np.zeros(d), 0.0
            self.history_ = []
            for _ in range(self.n_iter):
                error = X @ w + b - y
                self.history_.append(np.mean(error ** 2))
                w -= self.lr * (2 / n) * (X.T @ error)
                b -= self.lr * 2 * error.mean()
            self.w_, self.b_ = w, b

        else:
            raise ValueError("method must be 'normal' or 'gd'")
        return self

    def predict(self, X):
        return self._prep(X) @ self.w_ + self.b_

    def coef_original_scale(self):
        """Weights and bias in the original feature units."""
        if not self.standardize:
            return self.w_, self.b_
        w = self.w_ / self.sigma_
        b = self.b_ - np.sum(self.w_ * self.mu_ / self.sigma_)
        return w, b
```

### Notebook outline

**1. Synthetic data with known answers** (so you can check your code):

```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression as SKLinearRegression
from linear_regression import LinearRegression
from metrics import rmse, mae, r2

rng = np.random.default_rng(0)
n = 200
X = np.column_stack([
    rng.uniform(30, 200, n),     # size
    rng.integers(1, 6, n),       # bedrooms
    rng.uniform(0, 30, n),       # age
])
true_w = np.array([2.5, 10.0, -1.2])
true_b = 15.0
y = X @ true_w + true_b + rng.normal(0, 8, n)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

**2. Fit all three models:**

```python
normal = LinearRegression(method="normal").fit(X_train, y_train)
gd = LinearRegression(method="gd", lr=0.1, n_iter=500).fit(X_train, y_train)
sk = SKLinearRegression().fit(X_train, y_train)

print("normal :", normal.coef_original_scale())
print("gd     :", gd.coef_original_scale())
print("sklearn:", sk.coef_, sk.intercept_)
print("true   :", true_w, true_b)
```

All three give the same answer, close to the true values. With this seed you should see about `[2.50, 9.70, −1.32]` and a bias near 17.1 (noise moves them slightly away from `[2.5, 10, −1.2]` and 15). Test RMSE is about 9.8, against about 135 for the mean baseline.

**3. Compare test metrics in a table** (model, RMSE, MAE, R², plus the mean baseline).

```python
import pandas as pd
rows = []
for name, model in [("normal", normal), ("gd", gd), ("sklearn", sk)]:
    p = model.predict(X_test)
    rows.append([name, rmse(y_test, p), mae(y_test, p), r2(y_test, p)])
base = np.full_like(y_test, y_train.mean())
rows.append(["baseline (mean)", rmse(y_test, base), mae(y_test, base), r2(y_test, base)])
print(pd.DataFrame(rows, columns=["model", "RMSE", "MAE", "R2"]).round(3))
```

**4. Loss curve** for gradient descent (`gd.history_`), on a log scale.

**5. Learning rate experiment:** try `lr` in `[0.001, 0.01, 0.1, 0.5, 1.1]` and plot the curves. Show the one that diverges.

**6. Scaling experiment:** train gradient descent with `standardize=False`. Show that it needs a tiny learning rate and many more iterations.

**7. Residual plot** and a **predicted vs actual** plot with the diagonal line `y = x`.

**8. A real dataset:** the California housing data.

```python
from sklearn.datasets import fetch_california_housing
housing = fetch_california_housing(as_frame=True)   # downloads once
Xh, yh = housing.data.values, housing.target.values
```

Fit your model, report RMSE and R², and list the three largest standardized coefficients.

**9. Polynomial features:** fit `y = sin(x) + noise` with degree 1, 3 and 9 features. Plot them and connect the results to under- and overfitting.

**10. Conclusion:** 5–8 sentences on what worked, how the two methods compare, and what surprised you.

### Deliverable checklist

- [ ] `linear_regression.py` supports `"normal"` and `"gd"`.
- [ ] Both methods match scikit-learn on synthetic data.
- [ ] The model beats the mean baseline.
- [ ] Loss curve, learning-rate and scaling experiments.
- [ ] Residual and predicted-vs-actual plots.
- [ ] California housing results.
- [ ] Polynomial under/overfitting demo.
- [ ] README and written conclusion.
- [ ] Pushed to GitHub.

---

## 18. Exercises

1. Classify each as regression or classification: house price, email spam, tomorrow's temperature, handwritten digit, customer lifetime value.
2. Name two parameters and two hyperparameters of linear regression trained with gradient descent.
3. You scale features using the mean of the **whole** dataset before splitting. What is the problem?
4. A model gets train RMSE 2 and validation RMSE 15. Is it underfitting or overfitting? Give two fixes.
5. Fit `y = w·x + b` to `x = [0, 1, 2]`, `y = [1, 3, 5]` by hand with the normal equation.
6. Compute MSE, RMSE, MAE and R² for `y = [10, 20, 30]`, `ŷ = [12, 18, 33]`.
7. Write the gradient descent update for `w` and `b` for a single feature.
8. Why does gradient descent need feature scaling, but the normal equation does not?
9. Your test R² is −0.3. What does that mean?
10. Predict "will a loan default?" Which of these features leak: income, loan amount, `days_overdue_after_6_months`, credit score?
11. Add a squared feature `x²` to a model. Is it still linear regression? Why?
12. Implement `DummyRegressor`-style baselines for the mean and median, and compare their RMSE and MAE.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | Regression, classification, regression, classification, regression |
| 2 | Parameters: weights `w`, bias `b`. Hyperparameters: learning rate, number of iterations |
| 3 | Test-set information leaks into training (train-test contamination) |
| 4 | Overfitting. More data, regularization, or a simpler model |
| 5 | `w = 2`, `b = 1` (the points lie exactly on `y = 2x + 1`) |
| 6 | Errors `−2, 2, −3` → MSE `17/3 ≈ 5.67`, RMSE `≈ 2.38`, MAE `≈ 2.33`, R² `= 1 − 17/200 = 0.915` |
| 7 | `w ← w − lr·(2/n)·Σ(ŷ−y)·x`, `b ← b − lr·(2/n)·Σ(ŷ−y)` |
| 8 | Different ranges stretch the loss bowl so gradient steps zigzag. The normal equation solves directly |
| 9 | Worse than always predicting the mean |
| 10 | `days_overdue_after_6_months` leaks (only known after the outcome) |
| 11 | Yes. It is still linear in the weights |

---

## 19. Common mistakes

| Mistake | Fix |
|---|---|
| Evaluating on training data | Always use held-out data |
| Preprocessing before splitting | Split first, fit preprocessing on train only |
| Tuning on the test set | Use a validation set or cross-validation |
| Skipping the baseline | Always compare to the mean or majority-class baseline |
| Not scaling for gradient descent | Standardize features |
| Using `np.linalg.inv` | Use `lstsq` or `solve` |
| Reading coefficients as causes | They are associations |
| Comparing unscaled coefficients | Standardize first |
| Shuffling time-series data | Split by time |
| Reporting only R² | Also report RMSE in real units |
| Shape `(n,)` vs `(n, 1)` confusion for one feature | Use `reshape(-1, 1)` |

---

## 20. Self-check

- [ ] I can explain supervised, unsupervised and reinforcement learning with examples.
- [ ] I know the difference between regression and classification.
- [ ] I can define feature, label, parameter, hyperparameter and loss.
- [ ] I can list the 10 steps of the ML workflow.
- [ ] I can explain why we need train, validation and test sets.
- [ ] I can spot overfitting and underfitting from train and validation errors.
- [ ] I can give three examples of data leakage.
- [ ] I always build a baseline first.
- [ ] I can derive and apply the normal equation.
- [ ] I can implement linear regression with gradient descent.
- [ ] I know when to scale features.
- [ ] I can compute MSE, RMSE, MAE and R².
- [ ] My `linear_regression.py` matches scikit-learn and is on GitHub.

### Quick quiz

1. What is a hyperparameter? **A setting chosen before training, such as the learning rate.**
2. What is the normal equation? **`θ = (XᵀX)⁻¹Xᵀy`, the exact least-squares solution.**
3. Train error low, validation error high: what is it? **Overfitting.**
4. Why fit the scaler on training data only? **To avoid leaking test information.**
5. What does R² = 0 mean? **The model is no better than predicting the mean.**

### 🎥 Parallel learning

Andrew Ng, *Machine Learning Specialization*, Course 1, weeks 1–2 (linear regression, gradient descent, feature scaling).

[⬅ Month 2 Week 8](../month-02/week-08-statistics-mle-information-theory.md) · [Month 3 index](README.md) · [Next: Week 10 ➡](week-10-logistic-regression-and-regularization.md)
