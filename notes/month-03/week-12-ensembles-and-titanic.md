# Week 12: Ensembles, Gradient Boosting and the Titanic Project

[⬅ Week 11](week-11-evaluation-metrics-and-decision-trees.md) · [Month 3 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Month 4 ➡](../month-04/README.md)

> **Goal of this week:** learn the models that win most real-world problems on tables of data (random forests and gradient boosting), tune them properly, and ship your first complete Kaggle project.
> **Time:** 10–14 hours · **Deliverable:** a Kaggle Titanic submission with a clean pipeline, cross-validation, tuning and a written report.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [The idea of an ensemble](#1-the-idea-of-an-ensemble-)
2. [Bootstrap sampling](#2-bootstrap-sampling-)
3. [Bagging](#3-bagging-)
4. [Random forests](#4-random-forests-)
5. [Out-of-bag evaluation](#5-out-of-bag-evaluation-)
6. [Boosting: learning from mistakes](#6-boosting-learning-from-mistakes-)
7. [AdaBoost (awareness)](#7-adaboost-)
8. [Gradient boosting](#8-gradient-boosting-)
9. [Gradient boosting from scratch](#9-gradient-boosting-from-scratch-)
10. [XGBoost, LightGBM and CatBoost](#10-xgboost-lightgbm-and-catboost-)
11. [Bagging vs boosting](#11-bagging-vs-boosting-)
12. [Hyperparameter tuning](#12-hyperparameter-tuning-)
13. [Pipelines and ColumnTransformer](#13-pipelines-and-columntransformer-)
14. [The Kaggle workflow](#14-the-kaggle-workflow-)
15. [Deliverable: Titanic end to end](#15-deliverable-titanic-end-to-end)
16. [Exercises](#16-exercises)
17. [Common mistakes](#17-common-mistakes)
18. [Self-check](#18-self-check)
19. [Month 3 checkpoint](#19-month-3-checkpoint)

```bat
pip install scikit-learn xgboost lightgbm catboost
```

`xgboost`, `lightgbm` and `catboost` are optional this week. Everything except section 10 runs on scikit-learn alone.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
```

---

## 1. The idea of an ensemble 🔴

An **ensemble** combines many models into one. The group is usually better than any single member.

**Wisdom of the crowd.** Ask 500 people to guess the number of sweets in a jar. Individual guesses are far off, but the average is often very close. Errors in different directions cancel out.

For this to work, the members must be:

| Requirement | Why |
|---|---|
| **Better than random** | Averaging bad models gives a bad model |
| **Different from each other** | If they all make the same mistakes, averaging fixes nothing |

### How to make models different

| Method | Idea | Family |
|---|---|---|
| Train each on a different random sample of rows | Bagging | Parallel |
| Also use a random subset of features | Random forest | Parallel |
| Train each new model to fix the previous ones' errors | Boosting | Sequential |
| Train different algorithms and combine them | Stacking / voting | Mixed (Month 4) |

### Combining predictions

| Task | Combine by |
|---|---|
| Regression | Average |
| Classification | Majority vote ("hard") or average probability ("soft", usually better) |

---

## 2. Bootstrap sampling 🔴

A **bootstrap sample** draws `n` rows **with replacement** from a dataset of `n` rows. Some rows appear several times, others not at all.

```python
rng = np.random.default_rng(0)
n = 10
print(np.sort(rng.integers(0, n, n)))      # e.g. [0 1 1 3 4 4 4 6 8 9]
```

### A useful fact

Each bootstrap sample contains about **63.2%** of the distinct rows. The other ~36.8% are **out-of-bag** (OOB).

```text
P(a given row is never picked) = (1 − 1/n)ⁿ → e⁻¹ ≈ 0.368
```

```python
n = 1000
idx = rng.integers(0, n, n)
print(len(np.unique(idx)) / n)            # about 0.63
```

You met the bootstrap in Month 2 for confidence intervals. Here it creates variety between models.

---

## 3. Bagging 🔴

**Bagging** = **B**ootstrap **agg**regat**ing**.

```text
1. Make B bootstrap samples of the training data.
2. Train one model (usually a deep tree) on each.
3. Average their predictions (or vote).
```

```text
      data
   ┌───┼───────┬────────┐
 boot1 boot2  boot3 ... bootB
   │     │      │         │
 tree1 tree2  tree3 ... treeB
   └─────┴──────┴─────────┘
         average / vote
```

### Why it works

Deep trees have **low bias but high variance** (Week 11). Averaging `B` models with variance `σ²` that are not perfectly correlated reduces the variance:

```text
variance of the average = ρ·σ² + (1 − ρ)·σ² / B
                          ↑ correlation between trees limits the gain
```

More trees always reduce the second term. The first term only shrinks if the trees are **less correlated**. That is what random forests add.

```python
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=0)
```

---

## 4. Random forests 🔴

A **random forest** is bagging of decision trees plus one extra trick:

> At **every split**, each tree may only choose from a **random subset of features**.

This stops every tree from splitting on the same strong feature first, so the trees become **less correlated**, and the average improves.

### Key hyperparameters

| Parameter | Meaning | Typical values |
|---|---|---|
| `n_estimators` | Number of trees | 200–1000. More is better but slower (no overfitting from more trees) |
| `max_features` | Features considered per split | `"sqrt"` (classification default), `1.0` or a fraction for regression |
| `max_depth` | Tree depth limit | `None` (full trees) often works. Limit it for smaller, faster models |
| `min_samples_leaf` | Smallest leaf | 1–5. Raise it for smoother predictions |
| `class_weight` | Weights for imbalanced classes | `"balanced"` |
| `n_jobs` | CPU cores to use | `-1` for all |

### Results on the breast cancer data (5-fold stratified CV accuracy)

| Model | Mean | Std |
|---|:-:|:-:|
| Single decision tree | 0.926 | 0.022 |
| Bagging (100 trees) | 0.960 | 0.017 |
| **Random forest (200 trees)** | **0.967** | 0.019 |

Averaging alone took accuracy from 0.926 to 0.960. Feature randomness added a little more.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

data = load_breast_cancer()
X, y = data.data, data.target
skf = StratifiedKFold(5, shuffle=True, random_state=0)

rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)
scores = cross_val_score(rf, X, y, cv=skf)
print(f"{scores.mean():.3f} ± {scores.std():.3f}")
```

### Why random forests are a great default

- Strong accuracy with almost no tuning.
- No scaling needed, robust to outliers in features.
- Hard to overfit by adding trees.
- Give feature importances and OOB scores for free.

Weaknesses: slower and bigger than one tree, less interpretable, and they can't extrapolate (same as trees).

---

## 5. Out-of-bag evaluation 🟡

Each tree never saw ~37% of the rows. Predict each row using **only the trees that didn't train on it**. That gives a free validation score without a separate validation set.

```python
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0).fit(X_tr, y_tr)
print("OOB:", rf.oob_score_, "test:", rf.score(X_te, y_te))     # about 0.967 and 0.953
```

The OOB score is close to the test score. It is handy for quick checks on large data.

### Feature importance in forests

Averaged over hundreds of trees, impurity importances are much more stable than a single tree's. On the breast cancer data, the top three were spread evenly (about 0.13, 0.13 and 0.12), unlike the single tree in Week 11, where one feature took over 80%. For reliable explanations use **permutation importance** (Month 4).

---

## 6. Boosting: learning from mistakes 🔴

Bagging trains models **independently**, in parallel. **Boosting** trains them **in sequence**: each new model focuses on what the previous ones got wrong.

```text
model 1 → errors → model 2 fixes some → errors → model 3 fixes more → ...
final prediction = weighted sum of all models
```

| | Bagging | Boosting |
|---|---|---|
| Base models | Deep trees (low bias, high variance) | **Shallow** trees, often depth 2–6 (high bias, low variance) |
| Main effect | Reduces **variance** | Reduces **bias** |
| Training | Parallel | Sequential |
| Overfitting risk with more models | Low | **Yes**, needs early stopping or a small learning rate |

---

## 7. AdaBoost 🟢

The original boosting method (1995):

1. Give every training example the same weight.
2. Train a weak model (often a one-split "stump").
3. **Increase the weights** of misclassified examples.
4. Train the next model on the reweighted data.
5. Final prediction: a weighted vote, where more accurate models get bigger votes.

```python
from sklearn.ensemble import AdaBoostClassifier
ada = AdaBoostClassifier(n_estimators=100, random_state=0)
```

On the breast cancer data AdaBoost scored 0.972 ± 0.007 in 5-fold CV. Today gradient boosting has mostly replaced it, but the "focus on mistakes" idea is the same.

---

## 8. Gradient boosting 🔴

### The idea in plain words

```text
1. Start with a simple guess (the average of y).
2. Look at the errors (residuals) of the current model.
3. Fit a small tree that predicts those residuals.
4. Add a small fraction of that tree to the model.
5. Repeat.
```

Each tree nudges the predictions toward the truth.

### Tiny worked example

Targets `y = [3, 5, 8, 10]`.

```text
Step 0: F₀ = mean = 6.5
        residuals = y − F₀ = [−3.5, −1.5, 1.5, 3.5]
Step 1: fit tree h₁ to the residuals; suppose it predicts [−2.5, −2.5, 2.5, 2.5]
        with learning rate 0.1:  F₁ = 6.5 + 0.1·h₁ = [6.25, 6.25, 6.75, 6.75]
        new residuals = [−3.25, −1.25, 1.25, 3.25]  ← smaller
Step 2: fit h₂ to the new residuals, and so on
```

### Why "gradient"?

For squared error `L = ½(y − F)²`, the negative gradient with respect to the prediction is `y − F`, exactly the residual. So fitting a tree to the residuals is **gradient descent in function space**. For other losses (log-loss for classification, absolute error), you fit trees to the **negative gradient** of that loss instead. This one idea covers regression, classification and ranking.

```text
F_m(x) = F_{m−1}(x) + η · h_m(x)
         h_m fitted to  −∂L/∂F  evaluated at the current predictions
```

### Key hyperparameters

| Parameter | Effect | Typical start |
|---|---|---|
| `n_estimators` | Number of trees | 100–2000 with early stopping |
| `learning_rate` (η) | Size of each step | 0.05–0.1. Smaller needs more trees but generalizes better |
| `max_depth` | Depth of each tree | 3–6 |
| `subsample` | Fraction of rows per tree | 0.7–1.0 (adds randomness, reduces overfitting) |
| `min_samples_leaf` / `min_child_weight` | Leaf size | Raise to smooth |
| Regularization (`reg_lambda`, `reg_alpha` in XGBoost) | Penalize leaf values | Tune last |

**Learning rate and trees trade off:** halving the learning rate needs roughly double the trees.

### Early stopping

Keep adding trees while the **validation** score improves, stop when it stops improving:

```python
from sklearn.ensemble import HistGradientBoostingClassifier
hgb = HistGradientBoostingClassifier(
    max_iter=1000, learning_rate=0.05,
    early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
    random_state=0,
)
```

### scikit-learn's options

| Class | Notes |
|---|---|
| `GradientBoostingClassifier/Regressor` | Classic, simple, slow on big data |
| **`HistGradientBoostingClassifier/Regressor`** | Fast (bins features like LightGBM), handles missing values natively. **Use this one** |

---

## 9. Gradient boosting from scratch 🔴

Building it yourself makes the idea concrete. It takes about 20 lines, using scikit-learn regression trees as the weak learners.

```python
from sklearn.tree import DecisionTreeRegressor


class GradientBoostingRegressorScratch:
    """Gradient boosting for regression with squared error."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=2):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def fit(self, X, y):
        self.f0_ = float(np.mean(y))                       # step 0: the average
        self.trees_ = []
        pred = np.full(len(y), self.f0_)
        for _ in range(self.n_estimators):
            residuals = y - pred                            # negative gradient of squared error
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=0)
            tree.fit(X, residuals)
            pred += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        pred = np.full(len(X), self.f0_)
        for tree in self.trees_:
            pred += self.learning_rate * tree.predict(X)
        return pred
```

Test it against scikit-learn:

```python
from sklearn.ensemble import GradientBoostingRegressor

rng = np.random.default_rng(0)
Xr = rng.uniform(-3, 3, (500, 2))
yr = 3 * np.sin(Xr[:, 0]) + Xr[:, 1] ** 2 + rng.normal(0, 0.3, 500)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.3, random_state=0)

mine = GradientBoostingRegressorScratch(100, 0.1, 2).fit(Xr_tr, yr_tr)
sk = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=2, random_state=0).fit(Xr_tr, yr_tr)

rmse = lambda a, b: np.sqrt(np.mean((a - b) ** 2))
print("mine:", rmse(yr_te, mine.predict(Xr_te)))           # about 0.55
print("sklearn:", rmse(yr_te, sk.predict(Xr_te)))          # about 0.55
print("mean baseline:", rmse(yr_te, np.full_like(yr_te, yr_tr.mean())))   # about 3.7
```

Your 20-line version matches scikit-learn almost exactly.

### Watch it learn

Record the test RMSE after each tree and plot it for learning rates 0.01, 0.1 and 1.0. You will see small rates learn slowly but steadily, and large rates drop fast and then start to overfit.

---

## 10. XGBoost, LightGBM and CatBoost 🔴

These are fast, battle-tested gradient boosting libraries. They dominate Kaggle competitions on tabular data.

| Library | Strengths | Notes |
|---|---|---|
| **XGBoost** | Regularized objective, very mature, widely used | `XGBClassifier`, `XGBRegressor` |
| **LightGBM** | Very fast on large data (histogram bins, leaf-wise growth) | Can overfit small data. Tune `num_leaves` |
| **CatBoost** | Handles **categorical features** natively and well, good defaults | Slower to train, often best with little tuning |
| scikit-learn `HistGradientBoosting` | No extra install, similar ideas to LightGBM | A great default |

All three follow the scikit-learn API:

```python
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

xgb = XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=4,
                    subsample=0.8, colsample_bytree=0.8, eval_metric="logloss")
lgbm = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8)
cat = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6, verbose=0)
```

### Early stopping with XGBoost

```python
X_tr2, X_val2, y_tr2, y_val2 = train_test_split(X_tr, y_tr, test_size=0.2, random_state=0, stratify=y_tr)
xgb = XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=4,
                    early_stopping_rounds=50, eval_metric="logloss")
xgb.fit(X_tr2, y_tr2, eval_set=[(X_val2, y_val2)], verbose=False)
print("best number of trees:", xgb.best_iteration)
```

### A tuning recipe that works

1. Fix `learning_rate = 0.05` to `0.1`, and use early stopping to find `n_estimators`.
2. Tune tree shape: `max_depth` (XGBoost) or `num_leaves` (LightGBM), and `min_child_weight` / `min_child_samples`.
3. Tune randomness: `subsample`, `colsample_bytree` (0.6–1.0).
4. Tune regularization: `reg_lambda`, `reg_alpha`.
5. Lower the learning rate (e.g. 0.01) and raise the tree count for the final model.

> On small, clean datasets, a random forest and gradient boosting often score within 1% of each other. Boosting tends to win on large, messy tabular data after tuning.

---

## 11. Bagging vs boosting 🔴

| | Bagging / random forest | Boosting |
|---|---|---|
| Trees trained | Independently, in parallel | One after another |
| Each tree | Deep | Shallow |
| Reduces | Variance | Bias (and variance with subsampling) |
| More trees | Never hurts accuracy | Can overfit without early stopping |
| Tuning needed | Little | More |
| Sensitive to noisy labels | Less | More (keeps chasing hard examples) |
| Typical accuracy on tabular data | Very good | Often the best |
| Good first choice when | You want a strong baseline quickly | You will tune and want the last bit of accuracy |

### All models on breast cancer (5-fold stratified CV)

| Model | Accuracy |
|---|:-:|
| Decision tree | 0.926 ± 0.022 |
| Bagging | 0.960 ± 0.017 |
| Gradient boosting (sklearn) | 0.965 ± 0.018 |
| Random forest | 0.967 ± 0.019 |
| HistGradientBoosting | 0.970 ± 0.012 |
| AdaBoost | 0.972 ± 0.007 |

On a small, clean dataset like this the ensembles are within about 1% of each other, and the standard deviations overlap. The big jump is from a single tree to any ensemble.

---

## 12. Hyperparameter tuning 🔴

### Three search strategies

| Method | How | Good for |
|---|---|---|
| **Grid search** | Try every combination | 2–3 parameters with few values |
| **Random search** | Try random combinations | More parameters. Usually finds good settings faster than grid |
| **Bayesian optimization** (Optuna) 🟡 | Uses past results to choose the next try | Expensive models, many parameters |

Why random search often beats grid search: usually only one or two parameters really matter. A grid wastes time repeating the unimportant ones, while random search tries more distinct values of each.

### Grid search

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    "n_estimators": [100, 300],
    "max_depth": [3, None],
    "min_samples_leaf": [1, 3],
}
grid = GridSearchCV(RandomForestClassifier(random_state=0), param_grid, cv=skf, n_jobs=-1)
grid.fit(X_tr, y_tr)
print(grid.best_params_, round(grid.best_score_, 4))
print("test:", grid.score(X_te, y_te))
```

### Random search

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

param_dist = {
    "n_estimators": randint(100, 600),
    "max_depth": [3, 5, 8, None],
    "min_samples_leaf": randint(1, 6),
    "max_features": ["sqrt", "log2", 0.5],
}
search = RandomizedSearchCV(RandomForestClassifier(random_state=0), param_dist,
                            n_iter=30, cv=skf, random_state=0, n_jobs=-1)
search.fit(X_tr, y_tr)
print(search.best_params_, round(search.best_score_, 4))
```

### Optuna (awareness) 🟡

```python
# pip install optuna
import optuna
from sklearn.ensemble import HistGradientBoostingClassifier

def objective(trial):
    model = HistGradientBoostingClassifier(
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 8),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 50),
        random_state=0,
    )
    return cross_val_score(model, X_tr, y_tr, cv=skf).mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=40)
print(study.best_params)
```

### Rules that keep tuning honest

| Rule | Why |
|---|---|
| Tune with **cross-validation on the training data** | The test set must stay untouched |
| Put preprocessing **inside the pipeline** being tuned | Prevents leakage during CV |
| Watch the CV **standard deviation** | A 0.2% gain inside a 2% std is noise |
| Don't over-tune | With enough tries you will overfit the validation folds |
| Use the **same CV splits** to compare models | Fair comparison |

### Nested cross-validation 🟢

Tuning inside CV and reporting that same CV score is slightly optimistic. **Nested CV** wraps the whole search in an outer CV loop to get an unbiased estimate. Use it when you must report a trustworthy number from a small dataset.

---

## 13. Pipelines and ColumnTransformer 🔴

Real data has numbers and categories, missing values, and needs different preparation per column. A **pipeline** chains every step so it behaves like one model.

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric_features = ["age", "fare"]
categorical_features = ["sex", "embarked", "pclass"]

numeric_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categorical_pipe = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocess = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features),
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", RandomForestClassifier(n_estimators=300, random_state=0)),
])
# model.fit(X_train_df, y_train); model.predict(X_test_df)
```

### Why pipelines matter

| Benefit | Detail |
|---|---|
| **No leakage** | Imputers and scalers are fit on each training fold only |
| **One object** | `fit`, `predict`, `cross_val_score`, `GridSearchCV` all work on the whole thing |
| **Reproducible** | The same steps run on new data |
| **Deployable** | Save it with `joblib.dump(model, "model.joblib")` and load it later |

### Tuning a parameter inside a pipeline

Use `step__parameter`:

```python
param_grid = {
    "clf__n_estimators": [200, 500],
    "clf__min_samples_leaf": [1, 3],
    "prep__num__impute__strategy": ["median", "mean"],
}
```

### Encoding categories

| Encoder | Output | Use for |
|---|---|---|
| `OneHotEncoder` | One 0/1 column per category | Most models, few categories |
| `OrdinalEncoder` | Integers 0, 1, 2 | Tree models, or truly ordered categories (small/medium/large) |
| Target encoding 🟡 | Mean target per category | Many categories (zip codes). Must be done inside CV to avoid leakage |

---

## 14. The Kaggle workflow 🟡

**Kaggle** hosts data science competitions with public datasets and leaderboards.

### Setup

1. Create an account at <https://www.kaggle.com>.
2. Open the **Titanic: Machine Learning from Disaster** competition and click **Join**.
3. Download `train.csv` (891 rows, includes `Survived`) and `test.csv` (418 rows, no labels).
4. `gender_submission.csv` shows the required submission format.

### The files

| Column | Meaning |
|---|---|
| `PassengerId` | Row ID |
| `Survived` | Target: 1 = survived, 0 = died (train only) |
| `Pclass` | Ticket class 1, 2, 3 |
| `Name` | Full name (contains a title such as Mr, Mrs, Miss, Master) |
| `Sex`, `Age` | |
| `SibSp` | Siblings or spouses aboard |
| `Parch` | Parents or children aboard |
| `Ticket`, `Fare`, `Cabin` | Ticket number, price, cabin (mostly missing) |
| `Embarked` | Port: C, Q, S |

### Public vs private leaderboard

The public leaderboard scores part of the test set. The final ranking uses the rest. **Trust your cross-validation more than the public leaderboard**: chasing the public score overfits it.

### Submission format

```text
PassengerId,Survived
892,0
893,1
...
```

---

## 15. Deliverable: Titanic end to end

Build a full project: explore, engineer features, compare models with cross-validation, tune, submit, and write up.

### Project layout

```text
week12-titanic/
├── data/
│   ├── train.csv
│   └── test.csv
├── titanic.ipynb
├── submission.csv
└── README.md
```

### Step 1: load and explore

You did the exploration in Month 1 (Week 4). Reuse it. Key facts: about 38% survived, `Age` is missing for 177 rows, `Cabin` for 687, and `Embarked` for 2.

```python
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
print(train.shape, test.shape)          # (891, 12) (418, 11)
print(train.isna().sum())
```

### Step 2: feature engineering

```python
def add_features(df):
    df = df.copy()
    # title from the name, e.g. "Braund, Mr. Owen Harris" → "Mr"
    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    df["Title"] = df["Title"].replace({
        "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
        "Lady": "Rare", "Countess": "Rare", "the Countess": "Rare", "Capt": "Rare", "Col": "Rare",
        "Don": "Rare", "Dr": "Rare", "Major": "Rare", "Rev": "Rare", "Sir": "Rare",
        "Jonkheer": "Rare", "Dona": "Rare",
    })
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["Deck"] = df["Cabin"].str[0].fillna("U")          # U = unknown
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
    df["Pclass"] = df["Pclass"].astype(str)              # treat as a category
    return df

train_fe = add_features(train)
test_fe = add_features(test)
print(train_fe.groupby("Title")["Survived"].agg(["mean", "count"]))
```

| Feature | Why it helps |
|---|---|
| `Title` | Captures sex, age and social status in one column ("Master" = young boy) |
| `FamilySize`, `IsAlone` | Medium families survived more than people alone or in huge families |
| `HasCabin`, `Deck` | Cabin information correlates with class and location on the ship |
| `FarePerPerson` | Fare is often for a whole group |

> All features are computed from columns available for every passenger, and the same function runs on train and test. Fill values (medians) are learned inside the pipeline, so nothing leaks from the test set.

### Step 3: the pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score

numeric = ["Age", "Fare", "SibSp", "Parch", "FamilySize", "FarePerPerson"]
categorical = ["Pclass", "Sex", "Embarked", "Title", "IsAlone", "HasCabin", "Deck"]

preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])

X = train_fe[numeric + categorical]
y = train_fe["Survived"]
X_test = test_fe[numeric + categorical]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

### Step 4: baseline and model comparison

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

models = {
    "baseline (majority)": DummyClassifier(strategy="most_frequent"),
    "logistic regression": LogisticRegression(max_iter=1000),
    "decision tree (depth 4)": DecisionTreeClassifier(max_depth=4, random_state=42),
    "random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=42),
    "hist gradient boosting": HistGradientBoostingClassifier(random_state=42),
}

results = []
for name, clf in models.items():
    pipe = Pipeline([("prep", preprocess), ("clf", clf)])
    s = cross_val_score(pipe, X, y, cv=skf, scoring="accuracy")
    results.append((name, s.mean(), s.std()))

print(pd.DataFrame(results, columns=["model", "cv_mean", "cv_std"]).sort_values("cv_mean", ascending=False))
```

**What to expect.** The majority baseline scores about **0.62**. With only basic features (no `Title`, `Deck` or `FarePerPerson`), a test on the same 891 passengers gave about **0.80** for logistic regression, **0.84** for a random forest and **0.83** for HistGradientBoosting. The extra features usually add 1–2 points. Kaggle test scores are typically 0.76–0.80. Don't expect the CV number on Kaggle: the test passengers differ, and the public leaderboard uses only part of them.

### Step 5: tune the best model

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

rf_pipe = Pipeline([("prep", preprocess), ("clf", RandomForestClassifier(random_state=42))])
param_dist = {
    "clf__n_estimators": randint(200, 800),
    "clf__max_depth": [4, 6, 8, 10, None],
    "clf__min_samples_leaf": randint(1, 8),
    "clf__max_features": ["sqrt", "log2", 0.5],
}
search = RandomizedSearchCV(rf_pipe, param_dist, n_iter=40, cv=skf,
                            scoring="accuracy", random_state=42, n_jobs=-1)
search.fit(X, y)
print(search.best_params_)
print(f"best CV accuracy: {search.best_score_:.4f}")
```

Repeat for `HistGradientBoostingClassifier` (tune `learning_rate`, `max_depth`, `min_samples_leaf`, `l2_regularization`). If you installed them, also try XGBoost or CatBoost.

### Step 6: error analysis

```python
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, classification_report

best = search.best_estimator_
oof_pred = cross_val_predict(best, X, y, cv=skf)      # out-of-fold predictions
print(confusion_matrix(y, oof_pred))
print(classification_report(y, oof_pred))

errors = train_fe[oof_pred != y]
print(errors.groupby(["Sex", "Pclass"])["Survived"].agg(["count", "mean"]))
```

Look at which groups the model gets wrong (for example, third-class women or first-class men). Can a feature help with them?

### Step 7: feature importance

```python
from sklearn.inspection import permutation_importance
best.fit(X, y)
perm = permutation_importance(best, X, y, n_repeats=10, random_state=42, scoring="accuracy")
imp = pd.Series(perm.importances_mean, index=X.columns).sort_values()
imp.plot.barh(); plt.title("Permutation importance"); plt.show()
```

Permutation importance on the training data is optimistic. It is fine for a first look. Month 4 covers better options.

### Step 8: train on all data and submit

```python
best.fit(X, y)                                          # refit on all 891 rows
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": best.predict(X_test).astype(int),
})
submission.to_csv("submission.csv", index=False)
print(submission.head(), submission.shape)              # (418, 2)
```

Upload `submission.csv` on the competition page (**Submit Prediction**). Record your public score.

### Step 9: optional extras

- **Soft voting ensemble** of logistic regression, random forest and gradient boosting:

```python
from sklearn.ensemble import VotingClassifier
vote = Pipeline([("prep", preprocess), ("clf", VotingClassifier([
    ("lr", LogisticRegression(max_iter=1000)),
    ("rf", RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=42)),
    ("hgb", HistGradientBoostingClassifier(random_state=42)),
], voting="soft"))])
print(cross_val_score(vote, X, y, cv=skf).mean())
```

- Fill `Age` by the median **per title** (a custom transformer inside the pipeline).
- Try CatBoost with the raw categorical columns.

### Step 10: write-up (README.md)

```markdown
# Titanic survival prediction

## Problem
Predict whether a passenger survived. Metric: accuracy.

## Data
891 training passengers, 418 test passengers. Missing: Age (177), Cabin (687), Embarked (2).

## Features
Title, FamilySize, IsAlone, HasCabin, Deck, FarePerPerson, plus the original columns.

## Models (5-fold stratified CV accuracy)
| Model | CV accuracy |
|---|---|
| Majority baseline | 0.616 |
| Logistic regression | ... |
| Random forest (tuned) | ... |
| Gradient boosting (tuned) | ... |

## Kaggle result
Public leaderboard: ...

## What worked / what didn't
...

## Next steps
...
```

### Deliverable checklist

- [ ] Features built by one function applied to train and test.
- [ ] Preprocessing inside a pipeline (no leakage).
- [ ] Majority baseline, plus at least four models, compared with stratified 5-fold CV (mean ± std).
- [ ] At least one model tuned with random or grid search.
- [ ] Error analysis with out-of-fold predictions.
- [ ] Permutation importance plot.
- [ ] `submission.csv` uploaded to Kaggle, score recorded.
- [ ] README with the table of results and lessons learned.
- [ ] Pushed to GitHub.

---

## 16. Exercises

1. Explain in two sentences why averaging many trees beats one tree.
2. What fraction of rows does a bootstrap sample contain on average? Where does that number come from?
3. What extra trick turns bagging into a random forest, and why does it help?
4. Does adding more trees to a random forest cause overfitting? And to gradient boosting?
5. Targets `y = [2, 4, 9]`. What is `F₀` in gradient boosting, and what are the first residuals?
6. You halve the learning rate of a gradient boosting model. What should you do with the number of trees?
7. You have 4 hyperparameters with 5 values each. How many fits does a 5-fold grid search need?
8. Why is random search often better than grid search?
9. Why must the scaler and imputer be inside the pipeline during cross-validation?
10. Your public Kaggle score went up but your CV score went down. Which do you trust? Why?
11. What does `clf__max_depth` mean in a parameter grid?
12. Name one situation where you would choose a random forest over gradient boosting.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | Different trees make different errors that partly cancel when averaged, which reduces variance |
| 2 | About 63.2%, because `1 − (1 − 1/n)ⁿ → 1 − 1/e` |
| 3 | A random subset of features at each split. It makes trees less correlated, so averaging reduces variance more |
| 4 | Forest: no (it only gets slower). Boosting: yes, use early stopping |
| 5 | `F₀ = 5`, residuals `[−3, −1, 4]` |
| 6 | Roughly double it (or use early stopping) |
| 7 | `5⁴ × 5 = 3,125` fits |
| 8 | Only a few parameters usually matter, and random search tries more distinct values of each |
| 9 | Otherwise statistics from the validation fold leak into training |
| 10 | CV. The public leaderboard is small and noisy, and chasing it overfits |
| 11 | The `max_depth` parameter of the pipeline step named `clf` |
| 12 | Little time to tune, noisy labels, or you want a robust baseline fast |

---

## 17. Common mistakes

| Mistake | Fix |
|---|---|
| Preprocessing the full dataset before CV | Put every step in a pipeline |
| Tuning on the test set or the public leaderboard | Tune with CV on training data |
| Gradient boosting with a high learning rate and many trees | Lower the rate and use early stopping |
| Ignoring the CV standard deviation | Small gains inside the noise are not real |
| One-hot encoding a column with thousands of categories | Use target encoding (inside CV) or CatBoost |
| Different feature code for train and test | Use one function for both |
| Forgetting to refit on all data before submitting | `fit(X, y)` on the full training set |
| Submission with wrong columns or float labels | `PassengerId`, `Survived` as integers |
| Reading impurity importances as the truth | Use permutation importance |
| Expecting the CV score on Kaggle | The test set differs. Expect a few points lower |

---

## 18. Self-check

- [ ] I can explain why ensembles work and what makes members "different".
- [ ] I can explain bootstrap sampling and the 63.2% fact.
- [ ] I can describe bagging and random forests, and what `max_features` does.
- [ ] I can use the out-of-bag score.
- [ ] I can explain boosting as "learning from mistakes".
- [ ] I can explain gradient boosting as fitting trees to residuals (negative gradients).
- [ ] I can write gradient boosting from scratch.
- [ ] I know the main hyperparameters of XGBoost / LightGBM / CatBoost and a tuning order.
- [ ] I can compare bagging and boosting.
- [ ] I can run grid, random and (optionally) Optuna search inside a pipeline.
- [ ] I can build a `ColumnTransformer` pipeline for mixed data.
- [ ] I submitted to Kaggle and wrote a README with results.

### Quick quiz

1. What does bagging mainly reduce? **Variance.**
2. What does boosting mainly reduce? **Bias.**
3. In gradient boosting with squared error, what does each new tree predict? **The residuals of the current model.**
4. Small `learning_rate` means you need...? **More trees.**
5. Why put preprocessing inside the pipeline? **So it is refit on each training fold, preventing leakage.**

### 🎥 Parallel learning

Andrew Ng, *Machine Learning Specialization*, Course 2, week 4 (tree ensembles, XGBoost). StatQuest: *Random Forests*, *AdaBoost*, *Gradient Boost* (parts 1–4), *XGBoost*. Kaggle Learn: *Intermediate Machine Learning* (pipelines, cross-validation, XGBoost).

---

## 19. Month 3 checkpoint

You are ready for Month 4 when you can do these without notes:

- [ ] Explain the ML workflow, train/validation/test splits, and data leakage with examples.
- [ ] Implement linear regression (normal equation and gradient descent) from scratch.
- [ ] Implement logistic regression with L2 regularization from scratch.
- [ ] Implement a decision tree classifier from scratch.
- [ ] Compute precision, recall, F1 and ROC-AUC, and pick a metric for a real problem.
- [ ] Run stratified cross-validation with a pipeline.
- [ ] Explain random forests and gradient boosting, and tune one.
- [ ] Show a Kaggle Titanic submission with a README.

[⬅ Week 11](week-11-evaluation-metrics-and-decision-trees.md) · [Month 3 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Month 4 ➡](../month-04/README.md)
