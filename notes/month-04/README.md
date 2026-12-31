# 📊 Month 4: Classical Machine Learning II

[📅 Back to the 14-month plan](../../AI-Learning-Plan-14-Months.md) · [🗺️ Roadmap](../../AI-Learning-Roadmap.md) · [⬅ Month 3 notes](../month-03/README.md)

> Deep study notes for Weeks 13–16. You add k-NN, Naive Bayes and SVMs to your toolbox, learn unsupervised learning (clustering, PCA, anomaly detection), master feature engineering and imbalanced data, and finish with recommenders, forecasting, SQL and a second Kaggle project.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📚 Weekly notes

| Week | Notes | Main topics | Deliverable |
|:---:|---|---|---|
| **13** | [More Algorithms: k-NN, Naive Bayes, SVM, Stacking](week-13-more-algorithms.md) | k-NN and distance, curse of dimensionality, Naive Bayes (Gaussian and text), SVM margin, `C`, kernels, `gamma`, voting, stacking, choosing an algorithm | Model comparison notebook (6+ algorithms, same CV) |
| **14** | [Unsupervised Learning](week-14-unsupervised-learning.md) | k-means (from scratch), elbow and silhouette, hierarchical, DBSCAN, GMM and EM, cluster evaluation, PCA (from scratch via SVD), t-SNE, UMAP, Isolation Forest | `kmeans.py`, `pca.py` + clustering notebook |
| **15** | [Feature Engineering, Pipelines and Imbalanced Data](week-15-feature-engineering-and-pipelines.md) | Missing data types, outliers, encoders, scaling, transforms, new features, feature selection, ColumnTransformer, custom transformers, class weights, resampling, threshold tuning, calibration, permutation importance, SHAP | Pipeline rebuild + imbalanced classification notebook |
| **16** | [Recommenders, Time Series, SQL and House Prices](week-16-recommenders-time-series-sql.md) | Popularity, content-based, collaborative filtering, matrix factorization, trend and seasonality, forecast baselines, lag features, `TimeSeriesSplit`, SQL joins, aggregation, CTEs, window functions | Kaggle House Prices submission + 30 SQL queries |

---

## 🗓️ Suggested weekly schedule

| Day | What to do |
|---|---|
| Mon – Thu | Read one section at a time. Run every snippet and change a parameter to see what happens. |
| Fri – Sat | Build the deliverable from an empty notebook. Use the note only to check yourself. |
| Sun | Self-check and quiz. Write a short summary. Push to GitHub. |

## 🔗 How the weeks connect

```text
Week 13  more algorithms        different assumptions → different strengths
   ↓
Week 14  unsupervised           structure without labels (clusters, PCA, anomalies)
   ↓
Week 15  features + pipelines   the real work: clean data, no leakage, rare classes
   ↓
Week 16  applied areas          recommenders, forecasting, SQL, House Prices
   ↓
Month 5: deep learning, where networks learn features for you
```

## 🧩 What you will have built by the end

| Item | Contains |
|---|---|
| `knn.py`, `naive_bayes.py` (Week 13) | Vectorized k-NN and Gaussian NB, matching scikit-learn |
| `kmeans.py`, `pca.py` (Week 14) | k-means with restarts, PCA via SVD, matching scikit-learn |
| Titanic pipeline (Week 15) | One saved pipeline from raw data to prediction |
| Imbalanced notebook (Week 15) | Class weights, resampling, cost-based thresholds, calibration |
| House Prices project (Week 16) | Log target, engineered features, blended models, README |
| `sql_practice.sql` (Week 16) | 30 queries from basics to window functions |

## ✅ Verified on

The numbers quoted in these notes come from running the code with Python 3.13, NumPy 2.4, pandas 3.0 and scikit-learn 1.9. Your numbers may differ slightly with other versions.

These parts are **untested**, because the packages or files weren't available when the notes were checked:

- `imbalanced-learn` (SMOTE), `shap`, `umap-learn`, `statsmodels` (ARIMA), `prophet`, `optuna`. Install with `pip install imbalanced-learn shap umap-learn statsmodels`.
- The Kaggle House Prices and Credit Card Fraud files. The pipeline patterns are the same ones verified on Titanic and on synthetic data.

## 🎥 Parallel learning

- Andrew Ng, *Machine Learning Specialization*, Course 3 (unsupervised learning, recommenders, anomaly detection).
- StatQuest: k-NN, Naive Bayes, SVM, k-means, hierarchical clustering, PCA, t-SNE.
- Kaggle Learn: *Feature Engineering*, *Intermediate Machine Learning*, *Intro to SQL*, *Advanced SQL*, *Time Series*.
- *Forecasting: Principles and Practice* (free at otexts.com/fpp3).

## 🏁 Month 4 checkpoint

Two Kaggle tabular projects (Titanic and House Prices) with pipelines and READMEs, plus from-scratch linear regression, logistic regression, a decision tree, k-means and PCA. The full checklist is at the end of [Week 16](week-16-recommenders-time-series-sql.md#28-month-4-checkpoint).

[Start Week 13 ➡](week-13-more-algorithms.md)
