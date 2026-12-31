# Week 15: Feature Engineering, Pipelines and Imbalanced Data

[⬅ Week 14](week-14-unsupervised-learning.md) · [Month 4 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 16 ➡](week-16-recommenders-time-series-sql.md)

> **Goal of this week:** turn messy real data into good features, wrap every step in a leak-proof pipeline, and handle problems where the interesting class is rare (fraud, disease, failures).
> **Time:** 10–14 hours · **Deliverable:** rebuild an earlier project as a clean pipeline, plus an imbalanced classification notebook.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

**Part A: Feature engineering**

1. [Why features matter more than algorithms](#1-why-features-matter-more-than-algorithms-)
2. [Missing values](#2-missing-values-)
3. [Outliers](#3-outliers-)
4. [Encoding categorical features](#4-encoding-categorical-features-)
5. [Scaling and transforming numeric features](#5-scaling-and-transforming-numeric-features-)
6. [Creating new features](#6-creating-new-features-)
7. [Feature selection](#7-feature-selection-)

**Part B: Pipelines**

8. [Pipeline and ColumnTransformer in depth](#8-pipeline-and-columntransformer-in-depth-)
9. [Custom transformers](#9-custom-transformers-)
10. [Saving and loading a pipeline](#10-saving-and-loading-a-pipeline-)

**Part C: Imbalanced data**

11. [The imbalanced problem](#11-the-imbalanced-problem-)
12. [Metrics for rare classes](#12-metrics-for-rare-classes-)
13. [Fix 1: class weights](#13-fix-1-class-weights-)
14. [Fix 2: resampling (and the leakage trap)](#14-fix-2-resampling-and-the-leakage-trap-)
15. [Fix 3: threshold tuning and costs](#15-fix-3-threshold-tuning-and-costs-)
16. [Probability calibration](#16-probability-calibration-)

**Part D: Explaining models**

17. [Permutation importance](#17-permutation-importance-)
18. [SHAP (awareness)](#18-shap-)

**Part E: Practice**

19. [Deliverable: pipeline rebuild and imbalanced classification](#19-deliverable-pipeline-rebuild-and-imbalanced-classification)
20. [Exercises](#20-exercises)
21. [Common mistakes](#21-common-mistakes)
22. [Self-check](#22-self-check)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
```

---

# Part A: Feature engineering

## 1. Why features matter more than algorithms 🔴

A model can only learn from what you give it. Good features often improve results more than switching algorithms or tuning.

**Example.** Predicting taxi trip duration from pickup and drop-off coordinates. Feed in four raw numbers and a linear model struggles. Add **distance between the two points**, **hour of day** and **is_weekend**, and the same model improves dramatically.

### The feature engineering loop

```text
look at the data → form an idea ("price per square meter matters")
→ build the feature → measure it with cross-validation → keep it or drop it
```

**Domain knowledge** is your best source of features. Talk to the people who know the data.

---

## 2. Missing values 🔴

### First, ask why it is missing

| Type | Meaning | Example | Implication |
|---|---|---|---|
| **MCAR** (missing completely at random) | Unrelated to anything | A sensor randomly dropped a reading | Simple filling is fine |
| **MAR** (missing at random) | Related to other observed columns | Older people skip the "income" question more | Fill using other columns |
| **MNAR** (missing not at random) | Related to the missing value itself | High earners hide their income | Missingness is **information**. Flag it |
| **Structural** | Missing because it doesn't apply | "Garage quality" when there is no garage | Fill with "None", not a statistic |

### Strategies

| Strategy | Code | Use when |
|---|---|---|
| Drop rows | `df.dropna()` | Very few rows affected |
| Drop column | `df.drop(columns=...)` | Mostly empty and not informative |
| Median / mean | `SimpleImputer(strategy="median")` | Numeric, MCAR. Median resists outliers |
| Most frequent | `SimpleImputer(strategy="most_frequent")` | Categorical |
| Constant | `SimpleImputer(strategy="constant", fill_value="missing")` | Make "missing" its own category |
| **Missing indicator** | `SimpleImputer(add_indicator=True)` | When missingness itself may predict the target |
| k-NN imputation | `KNNImputer(n_neighbors=5)` | Fill from similar rows |
| Iterative (model-based) | `IterativeImputer` | Fill each column by predicting it from the others |
| Native handling | `HistGradientBoosting`, XGBoost, LightGBM | They learn where missing values should go |

```python
from sklearn.impute import KNNImputer
X_small = np.array([[1, 2.0], [2, np.nan], [3, 6.0], [8, 8.0]])
print(KNNImputer(n_neighbors=2).fit_transform(X_small))
# the missing value becomes 4.0, the average of its two nearest rows (2.0 and 6.0)
```

> 🔑 **Fit imputers on training data only.** A median computed on the whole dataset leaks test information. Putting the imputer inside a pipeline handles this automatically.

---

## 3. Outliers 🔴

An **outlier** is a value far from the rest. It may be an error (age = 999), or a real but rare case (a billionaire's income).

### Detecting

| Method | Rule |
|---|---|
| **IQR rule** | Below `Q1 − 1.5·IQR` or above `Q3 + 1.5·IQR` |
| **z-score** | More than 3 standard deviations from the mean (assumes roughly normal data) |
| **Visual** | Box plots, scatter plots |
| **Multivariate** | Isolation Forest (Week 14): unusual combinations, not just extreme single values |

For incomes `[50, 70, 65, 1000]`: `Q1 = 61.25`, `Q3 = 302.5`, so the IQR fences are `−300.6` and `664.4`, and 1000 is flagged.

### Handling

| Action | When |
|---|---|
| **Fix or remove** | Clear data errors (negative age) |
| **Cap (winsorize)** | Clip to, say, the 1st and 99th percentiles |
| **Log transform** | Right-skewed values (income, prices, counts) |
| **Robust models** | Trees and gradient boosting barely care about extreme feature values |
| **Robust loss** | MAE or Huber loss instead of MSE, for outliers in the **target** |
| **Keep it** | When it's real and important (fraud **is** the outlier) |

```python
low, high = np.percentile(x_train, [1, 99])     # learn the caps on training data
x_capped = np.clip(x, low, high)
```

---

## 4. Encoding categorical features 🔴

Models need numbers. Categories like `"Pune"` must be converted.

| Encoder | Output | Best for | Watch out |
|---|---|---|---|
| **One-hot** | One 0/1 column per category | Nominal categories (no order), linear models, few categories | Many columns when there are many categories |
| **Ordinal** | Integers in a set order | Ordered categories (`S < M < L`, quality scales) | Don't use for unordered categories with linear models |
| **Target (mean) encoding** | Mean of the target per category | Many categories (zip codes, product IDs) | **Leaks** unless done inside CV with smoothing |
| **Frequency encoding** | How often the category appears | Many categories, tree models | Different categories can share a value |
| **Hashing** | A fixed number of columns via a hash | Huge or unbounded category sets | Collisions, not reversible |
| **Native** | No encoding | CatBoost, LightGBM, HistGradientBoosting (`categorical_features=`) | |

### One-hot

```python
from sklearn.preprocessing import OneHotEncoder
enc = OneHotEncoder(handle_unknown="ignore", min_frequency=10)
```

- `handle_unknown="ignore"`: a category seen only in test data becomes all zeros instead of crashing.
- `min_frequency=10`: rare categories are grouped into one "infrequent" column.
- `drop="first"` removes one column to avoid perfect collinearity in unregularized linear regression. With regularization or tree models, keep all columns.

### Ordinal with an explicit order

```python
OrdinalEncoder(categories=[["S", "M", "L"]])     # S → 0, M → 1, L → 2
```

Without `categories=`, scikit-learn sorts alphabetically (`L, M, S`), which breaks the meaning.

### Target encoding

```python
from sklearn.preprocessing import TargetEncoder   # scikit-learn 1.3+
enc = TargetEncoder(smooth="auto")                 # uses internal cross-fitting to limit leakage
```

**Smoothing** pulls rare categories toward the overall mean: a category seen twice with target 1 both times shouldn't get a "100%" value.

---

## 5. Scaling and transforming numeric features 🔴

### Scalers

| Scaler | Result | Use when |
|---|---|---|
| `StandardScaler` | Mean 0, std 1 | Default for linear models, SVM, k-NN, PCA, neural networks |
| `MinMaxScaler` | Range 0 to 1 | Bounded inputs (pixels), some neural networks |
| `RobustScaler` | Median 0, scaled by IQR | Data with outliers |
| None needed | | Tree-based models |

### Transformations for skewed data

Many real quantities (income, prices, counts, durations) have a long right tail.

| Transform | Code | Note |
|---|---|---|
| Log | `np.log1p(x)` | `log(1 + x)` works with zeros. The most common fix |
| Square root | `np.sqrt(x)` | Milder than log |
| Box-Cox | `PowerTransformer(method="box-cox")` | Positive values only |
| Yeo-Johnson | `PowerTransformer(method="yeo-johnson")` | Allows zero and negative values |
| Quantile | `QuantileTransformer(output_distribution="normal")` | Forces any shape into a bell curve |
| Binning | `KBinsDiscretizer` or `pd.cut` | Turns a number into ranges (age groups) |

```python
log_transformer = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
```

`feature_names_out="one-to-one"` keeps the column names available later through `get_feature_names_out()`. Without it, asking a pipeline for its feature names raises an error.

### Transforming the target

For a skewed regression target (house prices), train on `log1p(y)` and convert predictions back with `expm1`. scikit-learn can do this inside the model:

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
model = TransformedTargetRegressor(regressor=Ridge(), func=np.log1p, inverse_func=np.expm1)
```

---

## 6. Creating new features 🔴

| Type | Example |
|---|---|
| **Ratios** | price per m², debt / income, clicks / impressions |
| **Differences** | days since last purchase, `year_sold − year_built` |
| **Sums and counts** | total square footage, number of family members |
| **Dates** | year, month, day of week, hour, is_weekend, is_holiday, days until an event |
| **Text** | length, word count, has a URL, TF-IDF (Month 10) |
| **Group statistics** | a customer's average order value, a city's median price |
| **Interactions** | `age × income`, `area × quality` |
| **Polynomials** | `x²`, `x₁·x₂` (Week 10) |
| **Domain flags** | "is a child", "ordered at night", "first purchase" |

```python
df = pd.DataFrame({
    "signup": pd.to_datetime(["2024-01-05", "2024-03-20", "2024-06-11"]),
    "last_order": pd.to_datetime(["2024-06-01", "2024-06-15", "2024-06-20"]),
    "orders": [12, 3, 1],
    "spend": [2400, 450, 90],
})
df["tenure_days"] = (df["last_order"] - df["signup"]).dt.days
df["avg_order_value"] = df["spend"] / df["orders"]
df["orders_per_month"] = df["orders"] / (df["tenure_days"] / 30).clip(lower=1)
df["signup_dow"] = df["signup"].dt.dayofweek
```

### Group statistics without leakage

A feature such as "average target per city" is target encoding in disguise. Compute it **inside each training fold**, never on the full dataset. Statistics of **features** (a customer's average spend) don't involve the target and are safe as long as they only use information available at prediction time.

---

## 7. Feature selection 🟡

Fewer features can mean faster models, less overfitting and easier explanations.

| Family | Method | Code |
|---|---|---|
| **Filter** | Remove near-constant features | `VarianceThreshold` |
| | Remove one of each highly correlated pair | Correlation matrix |
| | Score each feature against the target | `SelectKBest(mutual_info_classif, k=20)` |
| **Wrapper** | Repeatedly drop the weakest feature | `RFECV` |
| | Add or remove features one at a time | `SequentialFeatureSelector` |
| **Embedded** | L1 regularization zeros out weights (Week 10) | `SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear"))` |
| | Tree importances | `SelectFromModel(RandomForestClassifier())` |

> Feature selection uses the target, so it must happen **inside** cross-validation (put it in the pipeline). Selecting features on all the data and then cross-validating gives optimistic scores. This is one of the most common hidden leaks.

---

# Part B: Pipelines

## 8. Pipeline and ColumnTransformer in depth 🔴

You used pipelines in Week 12. Here is a fuller example with different preparation per column type:

```python
df = pd.DataFrame({
    "city":   ["Pune", "Delhi", np.nan, "Pune", "Mumbai"],
    "size":   ["S", "M", "L", "M", np.nan],
    "income": [50, np.nan, 70, 65, 1000],
    "age":    [25, 32, np.nan, 41, 29],
})

numeric_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ("scale", StandardScaler()),
])
city_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
size_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("ordinal", OrdinalEncoder(categories=[["S", "M", "L"]])),
])

preprocess = ColumnTransformer([
    ("num", numeric_pipe, ["income", "age"]),
    ("city", city_pipe, ["city"]),
    ("size", size_pipe, ["size"]),
])

Z = preprocess.fit_transform(df)
print(Z.shape)                               # (5, 7)
print(list(preprocess.get_feature_names_out()))
# ['num__income', 'num__age', 'city__city_Delhi', 'city__city_Mumbai',
#  'city__city_Pune', 'city__city_missing', 'size__size']
```

### Useful ColumnTransformer options

| Option | Effect |
|---|---|
| `remainder="passthrough"` | Keep columns not listed (default `"drop"` removes them) |
| `make_column_selector(dtype_include="number")` | Pick columns by type instead of by name |
| `verbose_feature_names_out=False` | Shorter output names |
| `set_output(transform="pandas")` | Return a DataFrame instead of an array |

```python
preprocess.set_output(transform="pandas")
print(preprocess.fit_transform(df).head())
```

### The full model

```python
from sklearn.ensemble import HistGradientBoostingClassifier
model = Pipeline([("prep", preprocess), ("clf", HistGradientBoostingClassifier())])
# model.fit(X_train, y_train); model.predict(X_new)
```

### What a pipeline guarantees

```text
cross_val_score(model, X, y)   →   for each fold:
                                     fit imputer, encoder, scaler, model on the TRAIN part only
                                     transform + predict the VALIDATION part
```

No statistic from a validation fold ever reaches training.

---

## 9. Custom transformers 🟡

When you need your own feature logic inside a pipeline, write a small class with `fit` and `transform`:

```python
from sklearn.base import BaseEstimator, TransformerMixin

class RatioFeatures(BaseEstimator, TransformerMixin):
    """Adds numerator / denominator columns."""

    def __init__(self, pairs):
        self.pairs = pairs                      # list of (new_name, numerator, denominator)

    def fit(self, X, y=None):
        return self                             # nothing to learn

    def transform(self, X):
        X = X.copy()
        for name, num, den in self.pairs:
            X[name] = X[num] / X[den].replace(0, np.nan)
        return X

ratios = RatioFeatures([("avg_order_value", "spend", "orders")])
```

If a transformer **learns** something (a median, a cap, a mapping), compute it in `fit` and store it with a trailing underscore (`self.median_`), then use it in `transform`. That is what keeps it leak-free.

For simple stateless functions, `FunctionTransformer(my_function)` is enough.

---

## 10. Saving and loading a pipeline 🟡

```python
import joblib
joblib.dump(model, "model.joblib")              # after fitting

loaded = joblib.load("model.joblib")
loaded.predict(new_data_df)                     # same preprocessing, same model
```

- Save the **whole pipeline**, not just the model. Otherwise you must rebuild the preprocessing exactly.
- Load with the **same scikit-learn version** you saved with.
- Only load `.joblib` or pickle files from sources you trust: loading them can run code.

You will serve a saved pipeline behind an API in Month 11.

---

# Part C: Imbalanced data

## 11. The imbalanced problem 🔴

In many important problems the positive class is rare:

| Problem | Typical positive rate |
|---|---|
| Credit card fraud | 0.1–1% |
| Rare disease screening | under 1% |
| Machine failure | 1–5% |
| Customer churn | 5–20% |
| Ad click | 1–3% |

### A realistic example used in this week

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=20_000, n_features=12, n_informative=6, n_redundant=2,
                           weights=[0.99, 0.01], flip_y=0.002, class_sep=1.0, random_state=7)
print(y.mean(), y.sum())        # about 1.1% positive, 223 positives

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
```

### What goes wrong

- A model that **always says "no"** gets about **98.9%** accuracy.
- Models trained with default settings focus on the majority and rarely predict the rare class.
- Real results on this data, at the default 0.5 threshold:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Always "no" | 0.989 | – | 0.000 | 0.000 | 0.50 | 0.011 |
| Logistic regression | 0.989 | 0.000 | 0.000 | 0.000 | 0.62 | 0.115 |
| Random forest | 0.990 | 1.000 | 0.075 | 0.139 | 0.92 | 0.508 |
| HistGradientBoosting | 0.991 | 0.941 | 0.239 | 0.381 | 0.91 | 0.426 |

Every model has about 99% accuracy, and logistic regression catches **zero** positives. Accuracy tells you nothing here. (Logistic regression also does poorly because this synthetic data has non-linear clusters; tree models handle that shape.)

---

## 12. Metrics for rare classes 🔴

From Week 11, chosen for imbalance:

| Use | Metric |
|---|---|
| Ranking quality, rare positives | **Average precision (PR-AUC)**. A random model scores the positive rate (0.011 here) |
| Ranking quality, general | ROC-AUC (can look good even when precision is poor) |
| A fixed decision | Precision, recall, F1 (or Fβ) at your chosen threshold |
| Real money | **Expected cost** using your own cost of a false positive and a false negative |
| Probability quality | Brier score, calibration curve (section 16) |

Always split with `stratify=y` and use `StratifiedKFold`, so every fold has some positives.

---

## 13. Fix 1: class weights 🔴

Tell the model that mistakes on the rare class cost more. With `class_weight="balanced"`, each class gets weight `n_samples / (n_classes · n_in_class)`. Here a positive gets a weight of about 45 and a negative about 0.5, so one positive counts about 90 times as much as one negative.

```python
from sklearn.linear_model import LogisticRegression
balanced = make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced")).fit(X_tr, y_tr)
```

| Logistic regression | Recall | Precision | Accuracy |
|---|:-:|:-:|:-:|
| Default | 0.000 | – | 0.989 |
| `class_weight="balanced"` | **0.582** | 0.017 | 0.617 |

Recall jumps from 0 to 58%, but precision is tiny: the model now flags thousands of normal cases. Weighting moves the trade-off; it doesn't make a weak model strong.

Most scikit-learn classifiers accept `class_weight`. Gradient boosting libraries use `scale_pos_weight` (XGBoost) or `class_weight` / `is_unbalance` (LightGBM).

---

## 14. Fix 2: resampling (and the leakage trap) 🔴

| Method | Idea | Risk |
|---|---|---|
| **Random undersampling** | Drop majority rows | Throws away information |
| **Random oversampling** | Duplicate minority rows | Overfitting to the duplicates |
| **SMOTE** | Create synthetic minority points between existing ones | Can create unrealistic points |
| Combinations (SMOTE + Tomek, SMOTEENN) | Oversample, then clean borders | More complexity |

On this data, random oversampling of logistic regression gave recall 0.597, almost the same as class weights (0.582). Class weights are simpler and usually just as effective.

### ⚠️ The leakage trap

Resample **only the training data**, and in cross-validation, **only the training part of each fold**. If you oversample before splitting, copies of the same positive row land in both train and test, and the model gets graded on rows it memorized.

A demonstration with a random forest:

| Procedure | Test recall |
|---|:-:|
| ❌ Oversample, **then** split | **1.000** (fake) |
| ✅ Split, **then** oversample the training part | 0.485 (honest) |

```python
# pip install imbalanced-learn
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

smote_model = ImbPipeline([
    ("scale", StandardScaler()),
    ("smote", SMOTE(random_state=0)),            # runs inside each training fold only
    ("clf", LogisticRegression(max_iter=2000)),
])
```

Use `imblearn`'s own `Pipeline`, which applies samplers during `fit` only and never during `predict`. (`imbalanced-learn` was not installed when these notes were checked, so this snippet is untested.)

---

## 15. Fix 3: threshold tuning and costs 🔴

Often the simplest and strongest fix: **keep the model, move the threshold** (Week 11).

HistGradientBoosting already ranks well (ROC-AUC 0.91) but the 0.5 threshold is far too strict for a 1% class.

### Tune the threshold on out-of-fold predictions

```python
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_recall_curve
from sklearn.ensemble import HistGradientBoostingClassifier

skf = StratifiedKFold(5, shuffle=True, random_state=0)
oof = cross_val_predict(HistGradientBoostingClassifier(random_state=0), X_tr, y_tr,
                        cv=skf, method="predict_proba")[:, 1]      # honest scores for TRAIN rows

prec, rec, thr = precision_recall_curve(y_tr, oof)
f1 = 2 * prec * rec / (prec + rec + 1e-12)
best_threshold = thr[np.argmax(f1[:-1])]
print(best_threshold)             # about 0.09 instead of 0.5
```

Then fit on all the training data and apply that threshold to the test set:

| HistGradientBoosting | Threshold | Precision | Recall | F1 |
|---|:-:|:-:|:-:|:-:|
| Default | 0.50 | 0.941 | 0.239 | 0.381 |
| **F1-tuned (from OOF)** | 0.087 | 0.438 | 0.418 | **0.427** |
| Cost-tuned (FN = $500, FP = $20) | 0.01 | 0.122 | 0.642 | 0.205 |

### Cost-based threshold

When a missed fraud costs $500 and a false alarm costs $20, find the threshold that minimizes total cost:

```python
costs = []
for t in np.linspace(0.01, 0.9, 90):
    pred = (oof >= t).astype(int)
    fn = ((pred == 0) & (y_tr == 1)).sum()
    fp = ((pred == 1) & (y_tr == 0)).sum()
    costs.append((500 * fn + 20 * fp, t))
best_cost, cost_threshold = min(costs)
```

Because a miss costs 25× a false alarm, the best threshold is very low and recall rises to 64%. The cost search hit the lowest value tried (0.01), so extend the grid lower to check whether an even smaller threshold is cheaper. F1 is lower, but **F1 isn't the business goal**: cost is.

> Tune thresholds on **training data via out-of-fold predictions** (or on a validation set), never on the test set.

### Which fix to try first

```text
1. Use the right metric (PR-AUC, recall at a precision, cost).
2. Use a strong model (gradient boosting).
3. Tune the threshold from validation predictions and real costs.
4. Try class weights.
5. Only then try resampling such as SMOTE.
6. Collect more positive examples if you can. Nothing beats more real data.
```

---

## 16. Probability calibration 🟢

A model is **calibrated** when its probabilities match reality: among cases it scores 0.2, about 20% are positive. You need calibrated probabilities for expected-cost decisions, risk scores and combining models.

**Brier score** = mean squared error between predicted probability and the 0/1 outcome. Lower is better.

| Model | Brier score | Mean predicted probability | True positive rate |
|---|:-:|:-:|:-:|
| Logistic regression | 0.0108 | 0.0112 | 0.0112 |
| **Logistic regression, `class_weight="balanced"`** | **0.2229** | **0.4546** | 0.0112 |
| Same, after isotonic calibration | 0.0109 | 0.0113 | 0.0112 |
| HistGradientBoosting | 0.0080 | 0.0070 | 0.0112 |

Class weighting **distorts probabilities**: the balanced model's average prediction is 45%, for a class that occurs 1.1% of the time. Its rankings are fine, but its probabilities can't be read as real risks. Calibration repairs them.

```python
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

calibrated = CalibratedClassifierCV(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    method="isotonic", cv=5,                # "sigmoid" (Platt scaling) for small datasets
).fit(X_tr, y_tr)

prob = calibrated.predict_proba(X_te)[:, 1]
frac_pos, mean_pred = calibration_curve(y_te, prob, n_bins=10, strategy="quantile")
plt.plot(mean_pred, frac_pos, "o-", label="model")
plt.plot([0, 1], [0, 1], "k--", label="perfect")
plt.xlabel("predicted probability"); plt.ylabel("observed fraction"); plt.legend(); plt.show()
```

| Model | Usual calibration |
|---|---|
| Logistic regression (no class weights) | Good |
| Naive Bayes | Over-confident |
| SVM | No probabilities without calibration |
| Random forest | Pulled toward the middle |
| Gradient boosting | Often reasonable |
| Anything trained with class weights or resampling | Distorted. Calibrate |

---

# Part D: Explaining models

## 17. Permutation importance 🟡

**Idea:** shuffle one feature's values in the **test** set and see how much the score drops. A big drop means the model relies on that feature.

```python
from sklearn.inspection import permutation_importance

hgb = HistGradientBoostingClassifier(random_state=0).fit(X_tr, y_tr)
result = permutation_importance(hgb, X_te, y_te, scoring="average_precision",
                                n_repeats=5, random_state=0)
order = np.argsort(-result.importances_mean)
for i in order[:4]:
    print(f"feature {i}: {result.importances_mean[i]:.3f} ± {result.importances_std[i]:.3f}")
# top features here: 10, 6, 2, 4
```

| ✅ | ❌ |
|---|---|
| Works for any model | Correlated features share credit (shuffling one, the model uses its twin) |
| Measured on held-out data, so it reflects real generalization | Slower (many re-scorings) |
| Uses the metric you care about | Says which features matter, not **how** |

Prefer it over impurity-based importances (Week 11), which are biased toward features with many distinct values.

### Partial dependence 🟢

Shows **how** predictions change as one feature changes, averaged over the data:

```python
from sklearn.inspection import PartialDependenceDisplay
PartialDependenceDisplay.from_estimator(hgb, X_te, features=[10, 6]); plt.show()
```

---

## 18. SHAP 🟢

**SHAP** (SHapley Additive exPlanations) splits **each individual prediction** into contributions from each feature, using a fair-sharing idea from game theory.

```text
prediction for this customer = average prediction
                               + 0.12 (because tenure is short)
                               + 0.05 (because of 3 support calls)
                               − 0.03 (because of the premium plan)
```

| Plot | Shows |
|---|---|
| Waterfall / force plot | Why **one** prediction is what it is |
| Beeswarm / summary plot | Which features matter overall, and in which direction |
| Dependence plot | How one feature's value changes its effect |

```python
# pip install shap
import shap
explainer = shap.TreeExplainer(hgb)           # fast for tree models
shap_values = explainer(X_te[:500])
shap.plots.beeswarm(shap_values)
shap.plots.waterfall(shap_values[0])
```

`shap` was not installed when these notes were checked, so this snippet is untested.

> Explanations describe **the model**, not the real world. A feature with a big SHAP value is what the model relies on; it isn't proof that the feature causes the outcome.

---

# Part E: Practice

## 19. Deliverable: pipeline rebuild and imbalanced classification

### Part 1: rebuild an earlier project as a clean pipeline

Take your Titanic project (Week 12) and refactor it:

1. **One function or custom transformer** for feature creation (title, family size, deck).
2. **One `ColumnTransformer`** for imputation, encoding and scaling, with `get_feature_names_out()` printed.
3. **One `Pipeline`** from raw DataFrame to prediction.
4. Run `cross_val_score` on the whole pipeline. Confirm the score matches your Week 12 result.
5. Save it with `joblib`, load it in a fresh cell, and predict on `test.csv`.
6. Add a **missing-indicator** for `Age` (`SimpleImputer(add_indicator=True)`) and check whether it helps.
7. Try `TargetEncoder` for `Title` vs one-hot. Compare CV scores.

### Part 2: imbalanced classification notebook

**Data.** Use the Kaggle **Credit Card Fraud Detection** dataset (284,807 transactions, 0.17% fraud; features `V1`–`V28` are already PCA-transformed, plus `Time` and `Amount`). If you can't download it, use the `make_classification` setup from section 11.

**Steps:**

1. **Explore.** Positive rate, `Amount` distribution for fraud vs normal (log scale).
2. **Split** with `stratify=y`, keep a test set aside.
3. **Baselines.** Dummy classifier. Show accuracy vs recall vs average precision.
4. **Models** (5-fold stratified CV, `scoring="average_precision"`): logistic regression, logistic regression with `class_weight="balanced"`, random forest, HistGradientBoosting.
5. **Resampling.** Oversampling or SMOTE inside an `imblearn` pipeline. Then show the leakage trap: oversample before splitting and watch the fake score.
6. **Threshold.** Pick a threshold from out-of-fold predictions (best F1, then minimum cost with your own costs). Report precision, recall and cost on the test set at each threshold.
7. **Precision-recall curve** of the best model, with your chosen thresholds marked.
8. **Calibration.** Brier score and calibration curve before and after `CalibratedClassifierCV`.
9. **Explain.** Permutation importance (and SHAP if installed) for the final model.
10. **Report.** A table of every approach, then a recommendation: model, threshold, expected frauds caught per 10,000 transactions, and expected false alarms.

### Deliverable checklist

- [ ] Titanic rebuilt as a single saved pipeline that runs on raw data.
- [ ] Missing-indicator and target-encoding experiments.
- [ ] Imbalanced notebook with a dummy baseline and the right metrics.
- [ ] Class weights, resampling and threshold tuning compared.
- [ ] Leakage trap demonstrated.
- [ ] Cost-based threshold chosen from out-of-fold predictions.
- [ ] Calibration before and after.
- [ ] Permutation importance.
- [ ] Final recommendation written in business terms.
- [ ] Pushed to GitHub.

---

## 20. Exercises

1. "Income" is missing mostly for high earners. Which type of missingness is this, and what would you add as a feature?
2. A "pool quality" column is empty for houses without a pool. How should you fill it?
3. Why must the median for imputation be computed on training data only?
4. Which encoder would you use for: (a) T-shirt size S/M/L, (b) city with 8 values, (c) zip code with 9,000 values?
5. Why does `OrdinalEncoder` without `categories=` break the order of `["S", "M", "L"]`?
6. A feature is heavily right-skewed. Name two transformations.
7. Why must feature selection happen inside cross-validation?
8. A model on 1%-positive data has 99% accuracy. What else must you check?
9. Why does oversampling before the train/test split produce a fake score?
10. A missed fraud costs $500 and a false alarm $20. Should the threshold be above or below 0.5? Why?
11. Why can a model trained with `class_weight="balanced"` have bad probabilities, and how do you fix them?
12. Two features are almost identical. What happens to their permutation importances?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | Missing not at random (MNAR). Add an "income_missing" indicator |
| 2 | With "None" (no pool), not with the most common quality |
| 3 | Otherwise test-set information leaks into training |
| 4 | (a) Ordinal with an explicit order. (b) One-hot. (c) Target encoding (inside CV), frequency encoding, or native categorical support |
| 5 | It sorts alphabetically: L=0, M=1, S=2 |
| 6 | `log1p`, square root, Yeo-Johnson / Box-Cox, quantile transform |
| 7 | Selection uses the target, so doing it on all data leaks validation information into the choice of features |
| 8 | Recall, precision, PR-AUC, the confusion matrix, and the dummy baseline |
| 9 | Copies of the same minority rows end up in both train and test |
| 10 | Below. Misses are far more expensive, so flag more cases |
| 11 | Weighting shifts predictions toward the rare class. Use `CalibratedClassifierCV` |
| 12 | Both look less important than they are: shuffling one, the model still uses the other |

---

## 21. Common mistakes

| Mistake | Fix |
|---|---|
| Imputing or scaling before the split | Everything inside a pipeline |
| Filling structural "none" values with a median | Fill with "None" or 0 and read the data dictionary |
| One-hot encoding thousands of categories | Target, frequency or hashing encoding |
| Ordinal encoding unordered categories for a linear model | One-hot |
| Feature selection on the full dataset | Put the selector in the pipeline |
| Judging an imbalanced model by accuracy | PR-AUC, recall, precision, cost |
| Resampling before splitting | Resample only inside training folds (`imblearn` pipeline) |
| Tuning the threshold on the test set | Use out-of-fold or validation predictions |
| Reading balanced-model outputs as real probabilities | Calibrate |
| Saving only the model | Save the whole pipeline |
| Explaining correlated features one by one | Group them, or drop duplicates first |

---

## 22. Self-check

- [ ] I can classify missing data as MCAR, MAR, MNAR or structural, and pick a strategy.
- [ ] I can detect outliers (IQR, z-score) and choose to fix, cap, transform or keep them.
- [ ] I can choose between one-hot, ordinal, target and frequency encoding.
- [ ] I can pick a scaler and fix skewed features.
- [ ] I can create ratio, date, group and interaction features.
- [ ] I can run feature selection inside a pipeline.
- [ ] I can build a `ColumnTransformer` pipeline and read its feature names.
- [ ] I can write a custom transformer and save a pipeline with `joblib`.
- [ ] I can explain why accuracy fails on imbalanced data.
- [ ] I can use class weights, resampling and threshold tuning, and avoid the resampling leak.
- [ ] I can pick a threshold from costs.
- [ ] I can check and fix calibration.
- [ ] I can compute permutation importance and explain what SHAP shows.
- [ ] Both deliverables are on GitHub.

### Quick quiz

1. What does `handle_unknown="ignore"` do? **Turns a category unseen in training into all zeros instead of an error.**
2. Best first metric for a 0.5% positive class? **Average precision (PR-AUC).**
3. What is the simplest fix for low recall from a good-ranking model? **Lower the threshold.**
4. What does the Brier score measure? **The mean squared error of predicted probabilities.**
5. What does permutation importance shuffle? **One feature's values in held-out data.**

### 🎥 Parallel learning

Kaggle Learn: *Feature Engineering* and *Intermediate Machine Learning* (pipelines, leakage). scikit-learn user guide: *Preprocessing data*, *Imputation of missing values*, *Pipelines and composite estimators*, *Probability calibration*, *Permutation feature importance*. *Interpretable Machine Learning* by Christoph Molnar (free online) for SHAP and partial dependence.

[⬅ Week 14](week-14-unsupervised-learning.md) · [Month 4 index](README.md) · [Next: Week 16 ➡](week-16-recommenders-time-series-sql.md)
