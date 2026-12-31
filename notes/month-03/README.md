# 📊 Month 3: Classical Machine Learning I

[📅 Back to the 14-month plan](../../AI-Learning-Plan-14-Months.md) · [🗺️ Roadmap](../../AI-Learning-Roadmap.md) · [⬅ Month 2 notes](../month-02/README.md)

> Deep study notes for Weeks 9–12. You build the classic models from scratch (linear regression, logistic regression, a decision tree, gradient boosting), check every one against scikit-learn, learn to evaluate models honestly, and finish with a complete Kaggle project.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📚 Weekly notes

| Week | Notes | Main topics | Deliverable |
|:---:|---|---|---|
| **9** | [The ML Workflow and Linear Regression](week-09-ml-workflow-and-linear-regression.md) | Types of ML, vocabulary, workflow, train/val/test, overfitting, leakage, baselines, MSE, normal equation, gradient descent, scaling, scikit-learn API | `linear_regression.py` + comparison notebook |
| **10** | [Logistic Regression and Regularization](week-10-logistic-regression-and-regularization.md) | Sigmoid, log-odds, binary cross-entropy, gradients, decision boundaries, polynomial features, L1, L2, elastic net, `C = 1/λ`, thresholds, softmax | `logistic_regression.py` + boundary notebook |
| **11** | [Evaluation Metrics, Cross-Validation and Decision Trees](week-11-evaluation-metrics-and-decision-trees.md) | Confusion matrix, precision, recall, F1, ROC-AUC, PR curves, multi-class averages, k-fold and stratified CV, Gini, entropy, splits, pruning, feature importance | `metrics.py` + `decision_tree.py` + notebook |
| **12** | [Ensembles, Gradient Boosting and Titanic](week-12-ensembles-and-titanic.md) | Bootstrap, bagging, random forests, OOB, AdaBoost, gradient boosting from scratch, XGBoost/LightGBM/CatBoost, tuning, pipelines, Kaggle | Kaggle Titanic submission + README |

---

## 🗓️ Suggested weekly schedule

| Day | What to do |
|---|---|
| Mon – Thu | Read one section at a time. Run every snippet and change a number to see what happens. |
| Fri – Sat | Build the deliverable from an empty file. Use the note only to check yourself. |
| Sun | Self-check and quiz. Write a short summary. Push to GitHub. |

## 🔗 How the weeks connect

```text
Week 9   linear regression      the workflow + your first model (numbers)
   ↓
Week 10  logistic regression    same idea for categories + regularization
   ↓
Week 11  metrics + trees        judge models honestly + your first non-linear model
   ↓
Week 12  ensembles              combine many trees → the strongest tabular models
   ↓
Month 4: more algorithms, unsupervised learning, feature engineering, a second Kaggle project
```

## 🧩 What you will have built by the end

| File | Contains |
|---|---|
| `linear_regression.py` | Normal equation and gradient descent, with feature scaling |
| `logistic_regression.py` | Stable sigmoid, cross-entropy, L1/L2, thresholds |
| `metrics.py` | Confusion counts, precision, recall, F1, ROC curve, AUC, MSE, RMSE, MAE, R² |
| `decision_tree.py` | Gini/entropy splits, depth limits, feature importance, printable tree |
| Gradient boosting (in the Week 12 notebook) | Trees fitted to residuals |
| Titanic project | Pipeline, CV, tuning, submission, README |

## ✅ Verified on

The numbers quoted in these notes (accuracies, AUCs, CV scores, coefficients) come from running the code with Python 3.13, NumPy 2.4, pandas 3.0 and scikit-learn 1.9. Your numbers may differ slightly with other versions or seeds. `xgboost`, `lightgbm` and `catboost` were not installed when the notes were checked, so the code in Week 12 section 10 is untested. Install them with `pip install xgboost lightgbm catboost`.

## 🎥 Parallel learning

- Andrew Ng, *Machine Learning Specialization* (Coursera): Course 1 and Course 2, week 4.
- StatQuest: linear regression, logistic regression, regularization, ROC/AUC, decision trees, random forests, gradient boosting.
- Kaggle Learn: *Intro to Machine Learning* and *Intermediate Machine Learning*.
- scikit-learn user guide: supervised learning and model evaluation chapters.

## 🏁 Month 3 checkpoint

From-scratch linear regression, logistic regression and a decision tree, all matching scikit-learn; a reusable metrics module; and a Kaggle Titanic submission with a pipeline, cross-validation and a README. The full checklist is at the end of [Week 12](week-12-ensembles-and-titanic.md#19-month-3-checkpoint).

[Start Week 9 ➡](week-09-ml-workflow-and-linear-regression.md)
