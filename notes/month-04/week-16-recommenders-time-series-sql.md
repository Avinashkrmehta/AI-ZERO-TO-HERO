# Week 16: Recommenders, Time Series, SQL and the House Prices Project

[⬅ Week 15](week-15-feature-engineering-and-pipelines.md) · [Month 4 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Month 5 ➡](../month-05/README.md)

> **Goal of this week:** learn three practical areas that show up in almost every data job (recommendations, forecasting, and SQL), then finish your second Kaggle project end to end.
> **Time:** 10–14 hours · **Deliverables:** a Kaggle House Prices submission with a README, and a file of 30 SQL practice queries.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

**Part A: Recommender systems** 🟡

1. [What a recommender does](#1-what-a-recommender-does)
2. [The ratings matrix](#2-the-ratings-matrix)
3. [Baselines: popularity](#3-baselines-popularity)
4. [Content-based filtering](#4-content-based-filtering)
5. [Collaborative filtering: user-user and item-item](#5-collaborative-filtering-user-user-and-item-item)
6. [Matrix factorization](#6-matrix-factorization)
7. [Evaluating recommenders and common problems](#7-evaluating-recommenders-and-common-problems)

**Part B: Time series forecasting** 🟡

8. [What makes time series different](#8-what-makes-time-series-different)
9. [Trend, seasonality, noise](#9-trend-seasonality-noise)
10. [Forecasting baselines](#10-forecasting-baselines)
11. [Lag features: turning forecasting into regression](#11-lag-features-turning-forecasting-into-regression)
12. [Validating forecasts](#12-validating-forecasts)
13. [ARIMA and Prophet (awareness)](#13-arima-and-prophet)

**Part C: SQL** 🔴

14. [Why SQL](#14-why-sql)
15. [Setting up a practice database](#15-setting-up-a-practice-database)
16. [SELECT, WHERE, ORDER BY, LIMIT](#16-select-where-order-by-limit)
17. [Aggregation: GROUP BY and HAVING](#17-aggregation-group-by-and-having)
18. [JOINs](#18-joins)
19. [Subqueries and CTEs](#19-subqueries-and-ctes)
20. [CASE, dates and NULL](#20-case-dates-and-null)
21. [Window functions](#21-window-functions)
22. [SQL and pandas side by side](#22-sql-and-pandas-side-by-side)

**Part D: Practice**

23. [Deliverable 1: House Prices end to end](#23-deliverable-1-house-prices-end-to-end)
24. [Deliverable 2: 30 SQL practice queries](#24-deliverable-2-30-sql-practice-queries)
25. [Exercises](#25-exercises)
26. [Common mistakes](#26-common-mistakes)
27. [Self-check](#27-self-check)
28. [Month 4 checkpoint](#28-month-4-checkpoint)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
```

---

# Part A: Recommender systems 🟡

## 1. What a recommender does

A recommender predicts **which items a user will like** and shows the best ones first. Netflix ("because you watched…"), Amazon ("customers also bought…"), Spotify playlists, YouTube feeds and job sites all use them.

| Approach | Idea | Needs |
|---|---|---|
| **Popularity** | Show what is popular overall | Nothing about the user |
| **Content-based** | Recommend items similar to what the user liked, using item features | Item descriptions (genre, tags, text) |
| **Collaborative filtering** | People who liked similar things will like similar things in future | A history of user–item interactions |
| **Hybrid** | Combine the above | Both |

---

## 2. The ratings matrix

Rows are users, columns are items, cells are ratings. Most cells are **empty** (unknown), not zero.

```text
           Item A  Item B  Item C  Item D
User 1       5       3       ?       1
User 2       4       ?       ?       1
User 3       1       1       ?       5
User 4       1       ?       ?       4
User 5       ?       1       5       4
```

```python
R = np.array([
    [5, 3, 0, 1],
    [4, 0, 0, 1],
    [1, 1, 0, 5],
    [1, 0, 0, 4],
    [0, 1, 5, 4],
], dtype=float)          # 0 means "not rated" here
mask = R > 0
print(f"filled: {mask.mean():.0%}")     # 70% here; real systems are often under 1%
```

| Feedback type | Examples | Note |
|---|---|---|
| **Explicit** | Star ratings, likes | Clear but rare |
| **Implicit** | Clicks, views, purchases, watch time | Plentiful but noisy. A missing click doesn't mean dislike |

Most real systems run on **implicit** feedback.

---

## 3. Baselines: popularity

Recommend the items with the highest average rating or the most interactions.

```python
item_means = [R[mask[:, j], j].mean() for j in range(R.shape[1])]
print(np.round(item_means, 2))      # [2.75 1.67 5.   3.  ]
```

Item C has the highest mean (5.0) but **only one rating**. Small samples mislead, so use a **damped mean** that pulls items with few ratings toward the global average:

```text
damped mean = (sum of ratings + m · global_mean) / (count + m)        m ≈ 5–50
```

Popularity is a strong baseline, especially for new users, but it gives everyone the same list.

---

## 4. Content-based filtering

Describe each item with features, build a **user profile** from the items they liked, and recommend items similar to that profile.

```python
# item features: [action, comedy, romance]
items = np.array([[1, 0, 0],    # A: action
                  [1, 1, 0],    # B: action comedy
                  [0, 0, 1],    # C: romance
                  [0, 1, 1]])   # D: romantic comedy
liked = items[[0, 1]]                     # the user liked A and B
profile = liked.mean(axis=0)              # [1.  0.5 0. ]

def cosine(u, v):
    return u @ v / (np.linalg.norm(u) * np.linalg.norm(v))

print([round(cosine(profile, it), 2) for it in items])     # A and B high, C zero
```

| ✅ | ❌ |
|---|---|
| Works for brand-new items (they have features) | Needs good item features |
| Explainable ("because it's action") | Recommends more of the same, little discovery |

---

## 5. Collaborative filtering: user-user and item-item

**User-user:** find users similar to you, recommend what they liked.
**Item-item:** find items similar to the ones you liked, based on **who rated them**.

Item-item similarity from the matrix columns (cosine):

```python
def item_cosine(R):
    norms = np.linalg.norm(R, axis=0, keepdims=True)
    norms[norms == 0] = 1
    Rn = R / norms
    return Rn.T @ Rn

print(item_cosine(R).round(2))
# [[1.   0.74 0.   0.36]
#  [0.74 1.   0.3  0.47]
#  [0.   0.3  1.   0.52]
#  [0.36 0.47 0.52 1.  ]]
```

Items A and B have similarity 0.74: the same users rated them similarly. Item-item is what powers "customers who bought this also bought…". Item similarities change slowly, so they can be computed offline and cached.

> Before computing similarity, subtract each user's average rating (**mean-centering**). Some people rate everything 4–5, others 1–3.

---

## 6. Matrix factorization

### The idea

Approximate the ratings matrix `R` (users × items) by the product of two thin matrices:

```text
R ≈ U · Vᵀ        U: users × k     V: items × k     (k is small, e.g. 2–200)
predicted rating = Uᵢ · Vⱼ        (a dot product)
```

Each user and each item gets a short vector of **latent factors**. They are learned, not given. In a movie dataset one factor might end up meaning "how much action", another "how serious".

This is the low-rank idea from Month 2 (SVD). The difference: **most entries are missing**, so we fit only the known ratings.

### Training by stochastic gradient descent

```text
loss = Σ over known (i, j) of (Rᵢⱼ − Uᵢ·Vⱼ)²  +  λ(‖Uᵢ‖² + ‖Vⱼ‖²)
```

```python
rng = np.random.default_rng(0)
k = 2
U = rng.normal(0, 0.1, (R.shape[0], k))
V = rng.normal(0, 0.1, (R.shape[1], k))
lr, lam = 0.01, 0.02
known = np.argwhere(mask)

for epoch in range(5000):
    rng.shuffle(known)
    for i, j in known:
        err = R[i, j] - U[i] @ V[j]
        u_old = U[i].copy()
        U[i] += lr * (err * V[j] - lam * U[i])
        V[j] += lr * (err * u_old - lam * V[j])

pred = U @ V.T
print(pred.round(2))
```

Result (your values may differ slightly):

```text
[[4.96 2.97 2.17 1.  ]
 [3.97 2.39 1.97 1.  ]
 [1.   0.99 6.08 4.94]
 [1.   0.91 4.92 3.97]
 [1.15 1.   4.97 3.99]]
```

The known ratings are reproduced closely (RMSE about 0.03), and the blanks are filled with guesses. Users 3 and 4, who disliked A and liked D, are predicted to like C. Note that one prediction (6.08) goes above the 1–5 scale. Clip predictions to the valid range.

### In practice

| Tool | Notes |
|---|---|
| `surprise` library | Classic explicit-rating algorithms (SVD, KNN) |
| `implicit` library | ALS for implicit feedback |
| Two-tower neural networks | Large-scale industry systems (Month 5 onward) |

Add **user and item bias terms** (`rating ≈ μ + bᵢ + bⱼ + Uᵢ·Vⱼ`). They capture "this user rates high" and "this item is loved by everyone" and usually improve accuracy a lot.

---

## 7. Evaluating recommenders and common problems

| Metric | Meaning |
|---|---|
| RMSE on held-out ratings | Accuracy of predicted ratings (explicit feedback) |
| **Precision@k / Recall@k** | Of the top `k` shown, how many were relevant |
| **NDCG@k** | Rewards putting relevant items near the **top** |
| Hit rate | Did the held-out item appear in the top `k`? |
| Coverage, diversity, novelty | Are you recommending more than the same 10 hits? |

Split by **time** when you can: train on the past, test on later interactions.

| Problem | Meaning | Fix |
|---|---|---|
| **Cold start** | A new user or item has no history | Popularity, content features, onboarding questions |
| **Sparsity** | Most entries are missing | Matrix factorization, implicit feedback |
| **Popularity bias** | The rich get richer | Diversity re-ranking, exploration |
| **Feedback loop** | Users only see (and click) what you show | Randomized exploration, careful offline evaluation |

---

# Part B: Time series forecasting 🟡

## 8. What makes time series different

Data points are **ordered in time** and usually **depend on the recent past**. Tomorrow's sales look like today's.

| Normal ML assumption | Time series reality |
|---|---|
| Rows are independent | Neighboring rows are correlated |
| Random train/test split is fine | Random splits **leak the future**. Split by time |
| Features describe the row | The most useful features are **past values** |

Examples: daily sales, server traffic, energy demand, stock prices, sensor readings.

---

## 9. Trend, seasonality, noise

```text
series = trend + seasonality + noise
```

| Part | Meaning | Example |
|---|---|---|
| **Trend** | Long-term direction | Sales growing 5% a year |
| **Seasonality** | A repeating pattern with a fixed period | Weekend peaks (period 7), summer peaks (period 365) |
| **Cycles** | Rises and falls without a fixed period | Business cycles |
| **Noise** | Random leftover | Daily randomness |

A synthetic series that contains all three, used for the rest of Part B:

```python
rng = np.random.default_rng(1)
t = np.arange(730)                                     # two years of days
dates = pd.date_range("2024-01-01", periods=len(t), freq="D")
sales = (100 + 0.05 * t                                # trend
         + 10 * np.sin(2 * np.pi * t / 7)              # weekly season
         + 15 * np.sin(2 * np.pi * t / 365.25)         # yearly season
         + rng.normal(0, 3, len(t)))                   # noise
s = pd.Series(sales, index=dates, name="sales")

s.plot(figsize=(12, 3), title="Daily sales")
s.rolling(30).mean().plot(label="30-day mean")
plt.legend(); plt.show()
```

### Stationarity (awareness) 🟢

A series is **stationary** if its mean and spread don't change over time. Classical models like ARIMA assume it. **Differencing** (`s.diff()`) removes a trend, and seasonal differencing (`s.diff(7)`) removes weekly seasonality.

---

## 10. Forecasting baselines

Always compare to these. They are surprisingly hard to beat.

| Baseline | Forecast | Good when |
|---|---|---|
| **Mean** | The historical average | Rarely good |
| **Naive** | The last observed value | Random-walk series (prices) |
| **Seasonal naive** | The value one season ago (same weekday last week) | Strong seasonality |
| **Moving average** | The mean of the last `w` values | Smooth series |

Results on the synthetic series, forecasting the last 90 days one day ahead (RMSE):

| Method | RMSE |
|---|:-:|
| Mean of the training period | 11.41 |
| Naive (yesterday) | 7.33 |
| **Seasonal naive (same day last week)** | 5.27 |

Seasonal naive wins easily because the weekly pattern is strong.

---

## 11. Lag features: turning forecasting into regression

Turn the series into a table where each row has **past values** as features, then use any regression model from Months 3–4.

```python
df = s.to_frame()
for lag in [1, 7, 14]:
    df[f"lag_{lag}"] = df["sales"].shift(lag)               # value 1, 7, 14 days ago
df["roll_mean_7"] = df["sales"].shift(1).rolling(7).mean()  # shift first: no peeking at today
df["dow"] = df.index.dayofweek
df["month"] = df.index.month
df["dayofyear"] = df.index.dayofyear
df = df.dropna()

cutoff = df.index[-90]
train, test = df[df.index < cutoff], df[df.index >= cutoff]
features = [c for c in df.columns if c != "sales"]
```

```python
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

for name, model in [("linear regression", LinearRegression()),
                    ("hist gradient boosting", HistGradientBoostingRegressor(random_state=0))]:
    model.fit(train[features], train["sales"])
    print(name, round(rmse(test["sales"], model.predict(test[features])), 2))
```

| Model with lag features | RMSE |
|---|:-:|
| Linear regression | 4.70 |
| HistGradientBoosting | 5.06 |

Both beat seasonal naive (5.27). The linear model does better here because the synthetic series is built from smooth linear-plus-sine parts. On messy real data, tree models often win. Also, trees **can't extrapolate** (Week 11): on a series with a strong upward trend, a tree model will plateau at the highest value it saw. Predicting the **change** (`y.diff()`) instead of the level fixes this.

### Useful time features

| Feature | Example |
|---|---|
| Lags | `y` 1, 7, 28 days ago |
| Rolling stats | Mean or std of the last 7 days (shifted by 1) |
| Calendar | Day of week, month, holiday flag, payday |
| External | Weather, promotions, price |

> ⚠️ Every feature must be **known at prediction time**. A rolling mean that includes today, or a "promotion" column filled in afterwards, is leakage.

### Forecasting further ahead

The table above predicts **one step** ahead (tomorrow). To forecast 30 days ahead, either:

- **Recursive:** predict tomorrow, feed it back as a lag, predict the next day (errors compound), or
- **Direct:** train a separate model for each horizon, using only lags of at least that many days.

---

## 12. Validating forecasts

Never shuffle. Use **expanding-window** validation: train on the past, validate on the next block, then grow the training window.

```text
fold 1: [train      ][val]
fold 2: [train           ][val]
fold 3: [train                ][val]
```

```python
from sklearn.model_selection import TimeSeriesSplit
tss = TimeSeriesSplit(n_splits=5)
print([(len(a), len(b)) for a, b in tss.split(train)])
# [(106, 104), (210, 104), (314, 104), (418, 104), (522, 104)]
```

Pass `cv=TimeSeriesSplit(5)` to `cross_val_score` or `GridSearchCV`.

| Metric | Note |
|---|---|
| RMSE, MAE | Same as regression |
| MAPE | Percent error. Breaks when actual values are near 0 |
| MASE | Error relative to the naive forecast. Below 1 means you beat naive |

---

## 13. ARIMA and Prophet 🟢

| Model | Idea | Library |
|---|---|---|
| **ARIMA(p, d, q)** | Regress on past values (AR, `p`), difference `d` times to remove trend (I), and model past errors (MA, `q`) | `statsmodels` |
| **SARIMA** | ARIMA plus a seasonal part, e.g. weekly | `statsmodels` |
| **Exponential smoothing (ETS, Holt-Winters)** | Weighted averages that favor recent values, with trend and season | `statsmodels` |
| **Prophet** | Trend + seasonality + holiday effects, easy to use | `prophet` |

```python
# pip install statsmodels
from statsmodels.tsa.arima.model import ARIMA
model = ARIMA(s[s.index < cutoff], order=(2, 1, 2), seasonal_order=(1, 0, 1, 7)).fit()
forecast = model.forecast(steps=90)
```

These were not installed when these notes were checked, so this snippet is untested. In practice, a gradient boosting model with good lag and calendar features is a strong choice when you have many related series (thousands of products). Classical models shine on single series with clear structure.

---

# Part C: SQL 🔴

## 14. Why SQL

Most company data lives in **relational databases** and **data warehouses** (PostgreSQL, MySQL, BigQuery, Snowflake, Redshift). SQL is how you get it out. It is in nearly every data and ML job description, and it is tested in interviews.

SQL is **declarative**: you describe **what** you want, and the database works out **how**.

### Order of a query

```text
Written order:                 Logical (execution) order:
SELECT    columns              1. FROM / JOIN    which tables
FROM      table                2. WHERE          filter rows
JOIN      other table          3. GROUP BY       form groups
WHERE     row filter           4. HAVING         filter groups
GROUP BY  grouping             5. SELECT         compute columns
HAVING    group filter         6. ORDER BY       sort
ORDER BY  sorting              7. LIMIT          cut
LIMIT     row cap
```

This explains common errors: you can't use a `SELECT` alias in `WHERE` (it doesn't exist yet), and you filter aggregates with `HAVING`, not `WHERE`.

---

## 15. Setting up a practice database

Python's built-in `sqlite3` needs no installation. Create a small shop database:

```python
import sqlite3

con = sqlite3.connect("shop.db")        # or ":memory:" for a throwaway database
cur = con.cursor()
cur.executescript("""
DROP TABLE IF EXISTS order_items;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, city TEXT, signup_date TEXT);
CREATE TABLE products  (product_id  INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL);
CREATE TABLE orders    (order_id    INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT, status TEXT);
CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, quantity INTEGER);

INSERT INTO customers VALUES
 (1,'Asha','Pune','2024-01-05'), (2,'Ravi','Delhi','2024-01-20'), (3,'Meera','Pune','2024-02-11'),
 (4,'Karan','Mumbai','2024-03-02'), (5,'Zoya','Delhi','2024-03-15'), (6,'Dev','Chennai','2024-04-01');

INSERT INTO products VALUES
 (1,'Notebook','Stationery',50), (2,'Pen','Stationery',10), (3,'Headphones','Electronics',1500),
 (4,'Mouse','Electronics',600), (5,'Mug','Kitchen',250), (6,'Bottle','Kitchen',300);

INSERT INTO orders VALUES
 (101,1,'2024-02-01','delivered'), (102,1,'2024-03-10','delivered'), (103,2,'2024-03-12','cancelled'),
 (104,3,'2024-03-20','delivered'), (105,2,'2024-04-02','delivered'), (106,4,'2024-04-05','delivered'),
 (107,5,'2024-04-18','shipped'),   (108,1,'2024-04-25','delivered'), (109,3,'2024-05-03','delivered');

INSERT INTO order_items VALUES
 (101,1,3), (101,2,5), (102,3,1), (103,4,1), (104,5,2), (104,2,10), (105,3,1), (105,4,1),
 (106,6,2), (107,1,4), (108,4,1), (108,5,1), (109,3,1);
""")
con.commit()

def q(sql):
    return pd.read_sql_query(sql, con)
```

```text
customers ──< orders ──< order_items >── products
   (one customer has many orders; one order has many items; each item is one product)
```

All query outputs below come from running them on this database.

---

## 16. SELECT, WHERE, ORDER BY, LIMIT

```sql
SELECT name, price
FROM products
WHERE category = 'Electronics' AND price > 500
ORDER BY price DESC
LIMIT 5;
```

| Operator | Example |
|---|---|
| Comparison | `price >= 100`, `status <> 'cancelled'` |
| Logic | `AND`, `OR`, `NOT` |
| Range | `price BETWEEN 100 AND 500` |
| List | `city IN ('Pune', 'Delhi')` |
| Pattern | `name LIKE 'M%'` (starts with M), `'%ook%'` (contains "ook") |
| Missing | `IS NULL`, `IS NOT NULL` |

```sql
SELECT DISTINCT city FROM customers;                         -- unique values
SELECT name, price * 1.18 AS price_with_tax FROM products;   -- computed column with an alias
```

---

## 17. Aggregation: GROUP BY and HAVING

| Function | Meaning |
|---|---|
| `COUNT(*)` | Number of rows |
| `COUNT(col)` | Number of non-NULL values |
| `COUNT(DISTINCT col)` | Number of distinct values |
| `SUM`, `AVG`, `MIN`, `MAX` | As named |

```sql
-- customers with 2 or more orders
SELECT customer_id, COUNT(*) AS n_orders
FROM orders
GROUP BY customer_id
HAVING COUNT(*) >= 2
ORDER BY n_orders DESC;
```

Result: customer 1 has 3 orders, customers 3 and 2 have 2 each.

**Rule:** every column in `SELECT` must be either in `GROUP BY` or inside an aggregate function.

| `WHERE` | `HAVING` |
|---|---|
| Filters **rows** before grouping | Filters **groups** after grouping |
| Can't use aggregates | Uses aggregates (`HAVING SUM(x) > 100`) |

---

## 18. JOINs

| Join | Keeps |
|---|---|
| `INNER JOIN` | Only rows with a match in both tables |
| `LEFT JOIN` | All rows from the left table; NULLs where there's no match |
| `RIGHT JOIN` | All rows from the right table |
| `FULL OUTER JOIN` | All rows from both |
| `CROSS JOIN` | Every combination |
| Self join | A table joined to itself |

```text
INNER:  A ∩ B         LEFT: all of A, plus matches from B
```

### Revenue per order (three-table join)

```sql
SELECT o.order_id, SUM(oi.quantity * p.price) AS revenue
FROM orders o
JOIN order_items oi ON oi.order_id = o.order_id
JOIN products p     ON p.product_id = oi.product_id
WHERE o.status <> 'cancelled'
GROUP BY o.order_id
ORDER BY revenue DESC
LIMIT 3;
```

| order_id | revenue |
|:-:|:-:|
| 105 | 2100 |
| 109 | 1500 |
| 102 | 1500 |

### Customers who never ordered (LEFT JOIN + IS NULL, a classic)

```sql
SELECT c.name
FROM customers c
LEFT JOIN orders o ON o.customer_id = c.customer_id
WHERE o.order_id IS NULL;
```

Result: `Dev`.

### Revenue by city

```sql
SELECT c.city,
       COUNT(DISTINCT o.order_id)  AS orders,
       SUM(oi.quantity * p.price)  AS revenue
FROM customers c
JOIN orders o       ON o.customer_id = c.customer_id
JOIN order_items oi ON oi.order_id = o.order_id
JOIN products p     ON p.product_id = oi.product_id
WHERE o.status <> 'cancelled'
GROUP BY c.city
ORDER BY revenue DESC;
```

| city | orders | revenue |
|---|:-:|:-:|
| Pune | 5 | 4650 |
| Delhi | 2 | 2300 |
| Mumbai | 1 | 600 |

⚠️ Joining to `order_items` creates **one row per item**, so `COUNT(*)` would count items, not orders. That is why the query uses `COUNT(DISTINCT o.order_id)`. Row multiplication after joins is the most common SQL bug.

---

## 19. Subqueries and CTEs

### Subquery

```sql
-- products more expensive than the average product
SELECT name, price
FROM products
WHERE price > (SELECT AVG(price) FROM products);
```

Result: Headphones (1500), Mouse (600).

### CTE (common table expression) with `WITH`

A CTE names a temporary result so a complex query reads top to bottom.

```sql
WITH order_revenue AS (
    SELECT o.order_id, SUM(oi.quantity * p.price) AS revenue
    FROM orders o
    JOIN order_items oi ON oi.order_id = o.order_id
    JOIN products p     ON p.product_id = oi.product_id
    WHERE o.status <> 'cancelled'
    GROUP BY o.order_id
)
SELECT ROUND(AVG(revenue), 2) AS avg_order_value
FROM order_revenue;
```

Result: `943.75`.

Other forms: `WHERE x IN (SELECT ...)`, `WHERE EXISTS (SELECT ...)`, and correlated subqueries that refer to the outer row.

---

## 20. CASE, dates and NULL

### CASE: if/else inside SQL

```sql
SELECT name, price,
       CASE WHEN price >= 1000 THEN 'high'
            WHEN price >= 200  THEN 'mid'
            ELSE 'low' END AS price_band
FROM products
ORDER BY price;
```

### Dates (SQLite syntax)

```sql
SELECT strftime('%Y-%m', order_date) AS month, COUNT(*) AS n_orders
FROM orders
GROUP BY month
ORDER BY month;
```

| month | n_orders |
|---|:-:|
| 2024-02 | 1 |
| 2024-03 | 3 |
| 2024-04 | 4 |
| 2024-05 | 1 |

Date functions differ between databases: PostgreSQL uses `DATE_TRUNC('month', order_date)`, MySQL uses `DATE_FORMAT`.

### NULL rules

| Rule | Example |
|---|---|
| `NULL` means "unknown" | Not 0, not an empty string |
| Comparisons with NULL are unknown | `x = NULL` is never true. Use `x IS NULL` |
| Aggregates skip NULLs | `AVG(col)` ignores NULLs, `COUNT(col)` doesn't count them |
| Replace NULLs | `COALESCE(col, 0)` |

---

## 21. Window functions

A **window function** computes across related rows **without collapsing them** like `GROUP BY` does.

```text
function() OVER (PARTITION BY group_column ORDER BY sort_column)
```

| Function | Purpose |
|---|---|
| `ROW_NUMBER()` | 1, 2, 3, ... (ties get different numbers) |
| `RANK()` | Ties share a rank and leave a gap: 1, 2, 2, 4 |
| `DENSE_RANK()` | Ties share a rank, no gap: 1, 2, 2, 3 |
| `LAG(col)` / `LEAD(col)` | Value from the previous / next row |
| `SUM(col) OVER (ORDER BY ...)` | Running total |
| `AVG(col) OVER (... ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)` | Moving average |
| `NTILE(4)` | Quartiles |

### Rank customers by spend

```sql
SELECT c.name,
       SUM(oi.quantity * p.price) AS spend,
       RANK() OVER (ORDER BY SUM(oi.quantity * p.price) DESC) AS rnk
FROM customers c
JOIN orders o       ON o.customer_id = c.customer_id
JOIN order_items oi ON oi.order_id = o.order_id
JOIN products p     ON p.product_id = oi.product_id
WHERE o.status <> 'cancelled'
GROUP BY c.customer_id;
```

| name | spend | rnk |
|---|:-:|:-:|
| Asha | 2550 | 1 |
| Meera | 2100 | 2 |
| Ravi | 2100 | 2 |
| Karan | 600 | 4 |
| Zoya | 200 | 5 |

Meera and Ravi tie, so both get rank 2 and the next rank is 4.

### Running total of revenue

```sql
WITH daily AS (
    SELECT o.order_date AS d, SUM(oi.quantity * p.price) AS rev
    FROM orders o
    JOIN order_items oi ON oi.order_id = o.order_id
    JOIN products p     ON p.product_id = oi.product_id
    WHERE o.status <> 'cancelled'
    GROUP BY o.order_date
)
SELECT d, rev, SUM(rev) OVER (ORDER BY d) AS running_total
FROM daily
ORDER BY d;
```

The running total ends at 7550 on 2024-05-03.

### Previous order date per customer (LAG)

```sql
SELECT customer_id, order_date,
       LAG(order_date) OVER (PARTITION BY customer_id ORDER BY order_date) AS previous_order
FROM orders
WHERE customer_id = 1;
```

| customer_id | order_date | previous_order |
|:-:|---|---|
| 1 | 2024-02-01 | NULL |
| 1 | 2024-03-10 | 2024-02-01 |
| 1 | 2024-04-25 | 2024-03-10 |

### Top product per category (the "top N per group" pattern)

```sql
SELECT category, name, units
FROM (
    SELECT p.category, p.name, SUM(oi.quantity) AS units,
           ROW_NUMBER() OVER (PARTITION BY p.category
                              ORDER BY SUM(oi.quantity) DESC, p.name) AS rn
    FROM order_items oi
    JOIN products p ON p.product_id = oi.product_id
    JOIN orders o   ON o.order_id = oi.order_id
    WHERE o.status <> 'cancelled'
    GROUP BY p.product_id
)
WHERE rn = 1
ORDER BY category;
```

Always add a **tie-breaker** (here `p.name`) to `ORDER BY` inside `ROW_NUMBER`, otherwise the database may pick a different row each time.

---

## 22. SQL and pandas side by side

| Task | SQL | pandas |
|---|---|---|
| Choose columns | `SELECT a, b` | `df[["a", "b"]]` |
| Filter | `WHERE a > 5` | `df[df["a"] > 5]` |
| Sort | `ORDER BY a DESC` | `df.sort_values("a", ascending=False)` |
| Group | `GROUP BY k` + `SUM(v)` | `df.groupby("k")["v"].sum()` |
| Group filter | `HAVING SUM(v) > 10` | `.loc[lambda s: s > 10]` after groupby |
| Join | `JOIN t ON ...` | `df.merge(t, on=..., how=...)` |
| Distinct | `SELECT DISTINCT a` | `df["a"].unique()` |
| Limit | `LIMIT 5` | `df.head(5)` |
| Rank in group | `RANK() OVER (PARTITION BY k ORDER BY v)` | `df.groupby("k")["v"].rank(method="min", ascending=False)` |
| Lag | `LAG(v) OVER (PARTITION BY k ORDER BY t)` | `df.sort_values("t").groupby("k")["v"].shift(1)` |
| Running total | `SUM(v) OVER (ORDER BY t)` | `df.sort_values("t")["v"].cumsum()` |

Read SQL results straight into pandas:

```python
city_counts = pd.read_sql_query("SELECT city, COUNT(*) AS n FROM customers GROUP BY city", con)
```

A good habit: do heavy filtering and joining in SQL (close to the data), then modeling in pandas.

---

# Part D: Practice

## 23. Deliverable 1: House Prices end to end

**Competition:** Kaggle *House Prices: Advanced Regression Techniques*. Predict the sale price of homes in Ames, Iowa from 79 features.

### Setup

1. Join the competition on Kaggle and download `train.csv` (1,460 rows), `test.csv` (1,459 rows) and `data_description.txt`.
2. The metric is **RMSE between the log of the predicted price and the log of the true price**. So train on `log1p(SalePrice)` and convert back with `expm1`.

### Project layout

```text
week16-house-prices/
├── data/  (train.csv, test.csv, data_description.txt)
├── house_prices.ipynb
├── submission.csv
└── README.md
```

### Step 1: understand the target

```python
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
print(train.shape, test.shape)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
train["SalePrice"].hist(bins=50, ax=ax[0]); ax[0].set_title("SalePrice (right-skewed)")
np.log1p(train["SalePrice"]).hist(bins=50, ax=ax[1]); ax[1].set_title("log1p(SalePrice)")
plt.show()
```

Prices are right-skewed. The log makes them roughly symmetric and matches the metric.

### Step 2: explore

- Correlations with `SalePrice` (`OverallQual`, `GrLivArea`, `GarageCars`, `TotalBsmtSF` are usually the strongest).
- Scatter `GrLivArea` against `SalePrice`. A few very large houses with low prices are well-known **outliers**. Many solutions drop training rows with `GrLivArea > 4000` and `SalePrice < 300000`. Write down any rows you drop and why.
- Missing values: many are **meaningful**. Read `data_description.txt`: `NA` in `PoolQC`, `Alley`, `Fence`, `FireplaceQu` or `GarageType` means "none", not "unknown".

### Step 3: features

```python
def add_features(df):
    df = df.copy()
    none_cols = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
                 "GarageType", "GarageFinish", "GarageQual", "GarageCond",
                 "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2", "MasVnrType"]
    for c in none_cols:
        df[c] = df[c].fillna("None")                     # "no pool", "no garage", ...
    df["TotalSF"] = df["TotalBsmtSF"].fillna(0) + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalBath"] = (df["FullBath"] + 0.5 * df["HalfBath"]
                       + df["BsmtFullBath"].fillna(0) + 0.5 * df["BsmtHalfBath"].fillna(0))
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["HasGarage"] = (df["GarageArea"].fillna(0) > 0).astype(int)
    df["MSSubClass"] = df["MSSubClass"].astype(str)      # a code, not a quantity
    return df

quality_map = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}   # ordered quality scale
```

Map quality columns (`ExterQual`, `KitchenQual`, `BsmtQual`, `HeatingQC`, `FireplaceQu`, `GarageQual`) with `quality_map`, since their order matters.

### Step 4: pipeline and models

```python
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import RidgeCV, LassoCV
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score

tr = add_features(train)
X = tr.drop(columns=["Id", "SalePrice"])
y = np.log1p(tr["SalePrice"])
X_test = add_features(test).drop(columns=["Id"])

preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]),
     make_column_selector(dtype_include="number")),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]),
     make_column_selector(dtype_include=object)),
])

kf = KFold(5, shuffle=True, random_state=42)
models = {
    "ridge": RidgeCV(alphas=np.logspace(-1, 3, 30)),
    "lasso": LassoCV(alphas=np.logspace(-4, -1, 30), max_iter=50000),
    "random forest": RandomForestRegressor(500, min_samples_leaf=2, random_state=42, n_jobs=-1),
    "hist gradient boosting": HistGradientBoostingRegressor(learning_rate=0.05, max_iter=800,
                                                            l2_regularization=1.0, random_state=42),
}
for name, m in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", m)])
    rmse_log = -cross_val_score(pipe, X, y, cv=kf, scoring="neg_root_mean_squared_error")
    print(f"{name:<24} {rmse_log.mean():.4f} ± {rmse_log.std():.4f}")
```

Also compute a **baseline**: predict the mean of `log1p(SalePrice)` for every house. Its CV RMSE is about 0.40. A good model reaches roughly 0.11–0.14.

> These snippets need the Kaggle files, which were not on the machine when the notes were checked, so the exact scores are untested. The pipeline pattern is the same one verified on Titanic in Week 12.

### Step 5: improve

- Log-transform skewed numeric features (`GrLivArea`, `LotArea`) for the linear models.
- Tune HistGradientBoosting (`learning_rate`, `max_leaf_nodes`, `min_samples_leaf`).
- **Blend** ridge (or lasso) with gradient boosting. Linear and tree models make different errors, so a simple average often beats both:

```python
from sklearn.model_selection import cross_val_predict
p_ridge = cross_val_predict(Pipeline([("prep", preprocess), ("m", models["ridge"])]), X, y, cv=kf)
p_hgb = cross_val_predict(Pipeline([("prep", preprocess), ("m", models["hist gradient boosting"])]), X, y, cv=kf)
for w in [0.0, 0.3, 0.5, 0.7, 1.0]:
    blend = w * p_ridge + (1 - w) * p_hgb
    print(w, round(float(np.sqrt(np.mean((y - blend) ** 2))), 4))
```

- Error analysis: which neighborhoods or price ranges have the biggest residuals?

### Step 6: submit

```python
final_ridge = Pipeline([("prep", preprocess), ("m", models["ridge"])]).fit(X, y)
final_hgb = Pipeline([("prep", preprocess), ("m", models["hist gradient boosting"])]).fit(X, y)
pred_log = 0.5 * final_ridge.predict(X_test) + 0.5 * final_hgb.predict(X_test)   # use your best weight

submission = pd.DataFrame({"Id": test["Id"], "SalePrice": np.expm1(pred_log)})
submission.to_csv("submission.csv", index=False)
print(submission.shape, submission["SalePrice"].describe())
```

### Step 7: README

Same structure as the Titanic README (Week 12): problem, data, features, a table of CV scores, blend weights, Kaggle score, lessons, next steps.

### Deliverable checklist

- [ ] Target log-transformed, matching the competition metric.
- [ ] Meaningful missing values filled as "None", with reasons.
- [ ] Engineered features (`TotalSF`, `TotalBath`, ages, quality maps).
- [ ] Everything else inside a pipeline.
- [ ] Mean baseline plus at least three models, compared with 5-fold CV.
- [ ] A blend tested with out-of-fold predictions.
- [ ] Submission uploaded and the score recorded.
- [ ] README with results.
- [ ] Pushed to GitHub.

---

## 24. Deliverable 2: 30 SQL practice queries

Create `sql_practice.sql` (or a notebook) using the shop database from section 15. Write each query, run it, and paste the result as a comment underneath.

### Level 1: basics (1–8)

1. List all products sorted by price, cheapest first.
2. Show customers from Pune.
3. Show products whose name starts with "M".
4. Count all orders.
5. Show distinct order statuses.
6. Show products priced between 100 and 1000.
7. Show the three most expensive products.
8. Show each product's price including 18% tax, as `price_with_tax`.

### Level 2: aggregation (9–15)

9. Count orders per status.
10. Count customers per city, largest first.
11. Average product price per category.
12. Total units sold per product.
13. Customers with two or more orders (`HAVING`).
14. Number of orders per month.
15. The category with the highest average price.

### Level 3: joins (16–22)

16. Every order with its customer's name.
17. Revenue per order, excluding cancelled orders.
18. Customers who never placed an order.
19. Revenue per city.
20. Total spend per customer, highest first.
21. Products that were never ordered.
22. For each order, the number of distinct products in it.

### Level 4: subqueries and CTEs (23–26)

23. Products priced above the average price.
24. The average order value (CTE).
25. Customers whose total spend is above the average customer's spend.
26. Each customer's first order date.

### Level 5: window functions (27–30)

27. Rank customers by total spend (`RANK`, then try `DENSE_RANK`).
28. Running total of daily revenue.
29. Days between each customer's consecutive orders (`LAG` and `julianday`).
30. The top-selling product in each category (`ROW_NUMBER` with a tie-breaker).

### Answers to check a few

| # | Expected result |
|:-:|---|
| 13 | Customer 1 (3 orders), customers 2 and 3 (2 each) |
| 17 | Top three: order 105 = 2100, 109 = 1500, 102 = 1500 |
| 18 | Dev |
| 19 | Pune 4650, Delhi 2300, Mumbai 600 |
| 23 | Headphones, Mouse |
| 24 | 943.75 |
| 27 | Asha 1, Meera 2, Ravi 2, Karan 4, Zoya 5 |

Then practice on real interview-style problems: LeetCode *SQL 50*, HackerRank SQL, or StrataScratch.

---

## 25. Exercises

1. Item C has one rating of 5. Why shouldn't it top a "best rated" list? What is the fix?
2. What is the cold-start problem, and how would you recommend items to a brand-new user?
3. In matrix factorization with `k = 20`, how many numbers describe each user?
4. Why is a random train/test split wrong for time series?
5. Your forecast RMSE is 6.1 and seasonal naive's is 5.3. What do you conclude?
6. Why is `rolling(7).mean()` without `.shift(1)` a leak when predicting today?
7. A tree model forecasts flat values on a series with a strong upward trend. Why, and what can you do?
8. Write the logical execution order of a SQL query.
9. Why does `WHERE COUNT(*) > 2` fail?
10. A join between `orders` and `order_items` makes `COUNT(*)` too large. What should you use?
11. What is the difference between `RANK` and `DENSE_RANK` on the values 100, 90, 90, 80?
12. For House Prices, why train on `log1p(SalePrice)`?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | One rating is not reliable. Use a damped mean or require a minimum number of ratings |
| 2 | No history for a new user or item. Use popularity, content features, or ask preferences at signup |
| 3 | 20 |
| 4 | It lets the model learn from the future |
| 5 | Your model is worse than the simple baseline. Improve it or use the baseline |
| 6 | The window includes today's value, the thing you're predicting |
| 7 | Trees can't extrapolate beyond training targets. Predict the differences, or add a linear trend model |
| 8 | FROM/JOIN → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT |
| 9 | `WHERE` runs before grouping. Use `HAVING COUNT(*) > 2` |
| 10 | `COUNT(DISTINCT o.order_id)` |
| 11 | RANK: 1, 2, 2, 4. DENSE_RANK: 1, 2, 2, 3 |
| 12 | Prices are skewed and the metric is RMSE on log prices |

---

## 26. Common mistakes

| Mistake | Fix |
|---|---|
| Treating missing ratings as zero ratings | Train only on observed entries |
| Ranking items by mean rating with tiny counts | Damped mean or a minimum count |
| Shuffling time series | Split and validate by time |
| Features that use the current value | Shift before rolling |
| Skipping the naive forecast baseline | Always compare to naive and seasonal naive |
| `= NULL` in SQL | `IS NULL` |
| Counting rows after a fan-out join | `COUNT(DISTINCT ...)` |
| `ROW_NUMBER` without a tie-breaker | Add a second `ORDER BY` column |
| Using a `SELECT` alias in `WHERE` | Repeat the expression or use a CTE |
| House Prices: training on raw prices | Train on `log1p`, submit `expm1` |
| House Prices: filling "no garage" with the median | Read the data description, fill "None" |

---

## 27. Self-check

- [ ] I can explain popularity, content-based and collaborative filtering.
- [ ] I can compute item-item cosine similarity.
- [ ] I can explain and implement matrix factorization with SGD.
- [ ] I know cold start, sparsity and popularity bias.
- [ ] I can describe trend, seasonality and noise.
- [ ] I can build naive and seasonal-naive baselines.
- [ ] I can build lag and calendar features without leakage.
- [ ] I can validate forecasts with `TimeSeriesSplit`.
- [ ] I can write SELECT, WHERE, GROUP BY, HAVING, JOIN queries.
- [ ] I can use CTEs and subqueries.
- [ ] I can use RANK, ROW_NUMBER, LAG and running totals.
- [ ] I can translate between SQL and pandas.
- [ ] I submitted House Prices and finished 30 SQL queries.

### Quick quiz

1. What does matrix factorization learn for each user and item? **A short vector of latent factors.**
2. Which forecast baseline uses last week's value? **Seasonal naive (period 7).**
3. What does `HAVING` filter? **Groups, after aggregation.**
4. Which join keeps all rows from the left table? **LEFT JOIN.**
5. What does `LAG(x)` return? **The value of `x` in the previous row of the window.**

### 🎥 Parallel learning

- Google *Recommendation Systems* course (developers.google.com/machine-learning/recommendation).
- *Forecasting: Principles and Practice* by Hyndman and Athanasopoulos (free online at otexts.com/fpp3).
- SQL: Mode SQL tutorial, SQLBolt, LeetCode *SQL 50*.

---

## 28. Month 4 checkpoint

You are ready for Month 5 when you can do these without notes:

- [ ] Compare six algorithms on one dataset with the same cross-validation, and explain the results.
- [ ] Implement k-means and PCA from scratch and match scikit-learn.
- [ ] Build a `ColumnTransformer` pipeline for messy, mixed data.
- [ ] Handle an imbalanced problem with class weights, threshold tuning and the right metrics.
- [ ] Forecast a time series and beat the seasonal naive baseline.
- [ ] Write SQL joins, aggregations and window functions.
- [ ] Show **two** Kaggle tabular projects (Titanic and House Prices) with pipelines and READMEs.
- [ ] Show from-scratch linear regression, logistic regression, a decision tree, k-means and PCA.

[⬅ Week 15](week-15-feature-engineering-and-pipelines.md) · [Month 4 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Month 5 ➡](../month-05/README.md)
