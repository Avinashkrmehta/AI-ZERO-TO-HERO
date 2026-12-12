# Week 4: pandas, Plotting, and Big-O

[⬅ Week 3](week-03-numpy.md) · [Month 1 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)

> **Goal of this week:** load, clean, explore, and visualize real data. About 60–80% of a real AI job is data work, and pandas is the main tool.
> **Time:** 10–14 hours · **Deliverable:** a data analysis report notebook with 4+ plots.

---

## 📑 Contents

1. [What pandas is](#1-what-pandas-is)
2. [Series and DataFrame](#2-series-and-dataframe-)
3. [Reading and writing files](#3-reading-and-writing-files-)
4. [First look at a dataset](#4-first-look-at-a-dataset-)
5. [Selecting data](#5-selecting-data-)
6. [Filtering rows](#6-filtering-rows-)
7. [Creating and changing columns](#7-creating-and-changing-columns-)
8. [Missing values](#8-missing-values-)
9. [Sorting, duplicates, apply](#9-sorting-duplicates-and-apply-)
10. [groupby](#10-groupby-)
11. [Merge and join](#11-merge-and-join-)
12. [Pivot tables](#12-pivot-tables-)
13. [Dates and time series](#13-dates-and-time-series-)
14. [Plotting with Matplotlib and Seaborn](#14-plotting-with-matplotlib-and-seaborn-)
15. [Big-O basics](#15-big-o-basics-)
16. [Deliverable: Titanic analysis walkthrough](#16-deliverable-titanic-analysis-walkthrough)
17. [Common mistakes](#17-common-mistakes)
18. [Self-check](#18-self-check)

Setup:

```bat
pip install pandas matplotlib seaborn
```

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
```

---

## 1. What pandas is

pandas gives you the **DataFrame**: a table with named columns, like an Excel sheet inside Python. It is built on NumPy.

```text
        name   age   city
0      Asha    21   Pune        ← each row is one record
1      Ravi    23   Delhi
2     Meera    22   Pune
          ↑
       each column is one feature
```

---

## 2. Series and DataFrame 🔴

### Series: one column

```python
s = pd.Series([10, 20, 30], index=["a", "b", "c"])
print(s["b"])        # 20
print(s * 2)
```

### DataFrame: a table

```python
df = pd.DataFrame({
    "name": ["Asha", "Ravi", "Meera", "Karan"],
    "age": [21, 23, 22, 25],
    "city": ["Pune", "Delhi", "Pune", "Mumbai"],
    "marks": [82, 91, 75, 68],
})
print(df)
```

```text
    name  age    city  marks
0   Asha   21    Pune     82
1   Ravi   23   Delhi     91
2  Meera   22    Pune     75
3  Karan   25  Mumbai     68
```

Basic properties:

```python
df.shape         # (4, 4)
df.columns       # Index(['name', 'age', 'city', 'marks'])
df.index         # RangeIndex(start=0, stop=4, step=1)
df.dtypes        # type of each column
df["age"]        # one column → Series
df[["name", "age"]]   # several columns → DataFrame
```

---

## 3. Reading and writing files 🔴

```python
df = pd.read_csv("data.csv")                 # CSV
df = pd.read_csv("data.csv", sep=";")        # different separator
df = pd.read_csv("data.csv", usecols=["a", "b"], nrows=1000)
df = pd.read_excel("data.xlsx")              # needs: pip install openpyxl
df = pd.read_json("data.json")
```

Writing:

```python
df.to_csv("clean.csv", index=False)      # index=False avoids an extra column
df.to_excel("clean.xlsx", index=False)
df.to_json("clean.json", orient="records", indent=2)
```

Read from a URL:

```python
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
titanic = pd.read_csv(url)
```

Or use seaborn's built-in copy:

```python
titanic = sns.load_dataset("titanic")
```

---

## 4. First look at a dataset 🔴

Always run these first. It is the "look before you act" habit.

```python
df = sns.load_dataset("titanic")

df.head()            # first 5 rows
df.tail(3)           # last 3 rows
df.sample(5)         # 5 random rows
df.shape             # (891, 15)
df.info()            # columns, types, non-null counts, memory
df.describe()        # count, mean, std, min, quartiles, max (numbers only)
df.describe(include="object")    # for text columns
df.isna().sum()      # missing values per column
df.nunique()         # distinct values per column
df["sex"].value_counts()          # counts of each category
df["sex"].value_counts(normalize=True)   # as proportions
df.columns.tolist()
```

### What to look for

| Question | Tool |
|---|---|
| How big is it? | `shape` |
| Are types right (numbers stored as text)? | `info`, `dtypes` |
| Any missing data? | `isna().sum()` |
| Strange values (age = -5)? | `describe` |
| How many categories? | `value_counts`, `nunique` |
| Duplicate rows? | `df.duplicated().sum()` |

---

## 5. Selecting data 🔴

Two ways. Remember the difference.

| | Selects by | Example |
|---|---|---|
| `.loc` | **labels** (names) | `df.loc[0, "name"]` |
| `.iloc` | **integer positions** | `df.iloc[0, 0]` |

```python
df = pd.DataFrame({
    "name": ["Asha", "Ravi", "Meera", "Karan"],
    "age": [21, 23, 22, 25],
    "city": ["Pune", "Delhi", "Pune", "Mumbai"],
    "marks": [82, 91, 75, 68],
})

df.loc[0, "name"]                    # 'Asha'
df.loc[1:2, ["name", "marks"]]       # rows labeled 1 to 2 (end INCLUDED)
df.loc[:, "age":"city"]              # a range of columns

df.iloc[0, 0]                        # 'Asha'
df.iloc[0:2, 0:2]                    # rows 0-1, columns 0-1 (end EXCLUDED)
df.iloc[-1]                          # last row
```

Set a meaningful index:

```python
df2 = df.set_index("name")
df2.loc["Ravi", "marks"]             # 91
df2.reset_index()                    # back to numbers
```

---

## 6. Filtering rows 🔴

A condition gives True/False per row. Use it to keep matching rows (like the NumPy mask).

```python
df[df["marks"] > 70]
df[df["city"] == "Pune"]
df[(df["city"] == "Pune") & (df["marks"] > 80)]      # and
df[(df["city"] == "Delhi") | (df["age"] > 24)]       # or
df[~(df["city"] == "Pune")]                          # not
df[df["city"].isin(["Pune", "Delhi"])]
df[df["name"].str.startswith("A")]
df[df["marks"].between(70, 90)]
```

Using `query` (readable alternative):

```python
df.query("marks > 70 and city == 'Pune'")
```

> ⚠️ Use `&`, `|`, `~` and wrap each condition in parentheses. Python's `and` / `or` do not work here.

---

## 7. Creating and changing columns 🔴

```python
df["marks_pct"] = df["marks"] / 100 * 100                  # new column
df["passed"] = df["marks"] >= 70
df["grade"] = np.where(df["marks"] >= 80, "A", "B")

df["city"] = df["city"].str.upper()                         # change text
df["name_len"] = df["name"].str.len()

df = df.rename(columns={"marks": "score"})
df = df.drop(columns=["name_len"])                          # remove column
df = df.drop(index=[0])                                     # remove row
df["age"] = df["age"].astype(float)                         # change type
```

Multiple categories with `pd.cut`:

```python
df["age_group"] = pd.cut(df["age"], bins=[0, 21, 24, 100],
                         labels=["young", "mid", "senior"])
```

---

## 8. Missing values 🔴

Real data is messy. Missing values appear as `NaN` (not a number).

```python
df = pd.DataFrame({
    "name": ["A", "B", "C", "D"],
    "age": [25, np.nan, 31, np.nan],
    "city": ["Pune", "Delhi", None, "Pune"],
})

df.isna()                  # True where missing
df.isna().sum()            # count per column
df.isna().mean() * 100     # percent missing per column
```

### Three strategies

| Strategy | Code | Use when |
|---|---|---|
| Drop rows | `df.dropna()` | few rows are missing |
| Drop columns | `df.drop(columns=["col"])` | column is mostly empty |
| Fill in | `df.fillna(value)` | you can make a sensible guess |

```python
df.dropna()                               # drop any row with a missing value
df.dropna(subset=["age"])                 # only look at age

df["age"] = df["age"].fillna(df["age"].median())     # numbers: median is robust
df["city"] = df["city"].fillna("Unknown")            # categories: a label or the mode
df["city"] = df["city"].fillna(df["city"].mode()[0])
```

> 💡 **Median vs mean:** the median ignores extreme values (a billionaire in salary data). Prefer it when data is skewed.

### Outliers (a quick check)

```python
q1, q3 = df["age"].quantile([0.25, 0.75])
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
outliers = df[(df["age"] < low) | (df["age"] > high)]
```

---

## 9. Sorting, duplicates, and apply 🔴

```python
df.sort_values("marks", ascending=False)
df.sort_values(["city", "marks"], ascending=[True, False])
df.nlargest(3, "marks")

df.duplicated().sum()
df.drop_duplicates(subset=["name"])
```

### apply: run your own function

```python
def level(m):
    if m >= 85:
        return "high"
    if m >= 70:
        return "medium"
    return "low"

df["level"] = df["marks"].apply(level)
df["initial"] = df["name"].apply(lambda s: s[0])
df["total"] = df.apply(lambda row: row["marks"] + row["age"], axis=1)   # across columns
```

> ⚠️ `apply` is slower than vectorized operations. Use built-in column math (`df["a"] + df["b"]`) when you can.

### String and categorical tools

```python
df["name"].str.lower()
df["name"].str.contains("a", case=False)
df["name"].str.replace("A", "Z")
df["city"].astype("category")
```

---

## 10. groupby 🔴

`groupby` follows **split → apply → combine**:

```text
split the rows by a key → compute something per group → combine into a table
```

```python
df = pd.DataFrame({
    "city": ["Pune", "Delhi", "Pune", "Mumbai", "Delhi", "Pune"],
    "marks": [82, 91, 75, 68, 88, 90],
    "age": [21, 23, 22, 25, 24, 20],
})

df.groupby("city")["marks"].mean()
```

```text
city
Delhi     89.5
Mumbai    68.0
Pune      82.3
```

Several summaries at once:

```python
df.groupby("city")["marks"].agg(["count", "mean", "max", "min"])

df.groupby("city").agg(
    avg_marks=("marks", "mean"),
    max_age=("age", "max"),
    students=("marks", "size"),
)
```

Group by two columns:

```python
df.groupby(["city", "age"])["marks"].mean()
```

`reset_index()` turns the result into a regular table:

```python
summary = df.groupby("city")["marks"].mean().reset_index()
```

---

## 11. Merge and join 🔴

Combine two tables that share a key column (like SQL JOIN).

```python
students = pd.DataFrame({
    "student_id": [1, 2, 3, 4],
    "name": ["Asha", "Ravi", "Meera", "Karan"],
})
scores = pd.DataFrame({
    "student_id": [1, 2, 2, 5],
    "subject": ["Math", "Math", "Science", "Math"],
    "score": [90, 80, 85, 70],
})
```

| `how=` | Keeps | Result here |
|---|---|---|
| `inner` | only keys in **both** | students 1 and 2 |
| `left` | all of the left table | students 1–4 (missing scores become NaN) |
| `right` | all of the right table | student 5 included |
| `outer` | everything | all |

```python
pd.merge(students, scores, on="student_id", how="inner")
pd.merge(students, scores, on="student_id", how="left")
```

When key names differ:

```python
pd.merge(a, b, left_on="id", right_on="student_id")
```

Stack tables with the same columns:

```python
pd.concat([df_jan, df_feb], ignore_index=True)
```

Check the result size after a merge. A surprise row count usually means duplicate keys.

---

## 12. Pivot tables 🔴

A pivot table reshapes data into a summary grid (like an Excel pivot).

```python
sales = pd.DataFrame({
    "region": ["N", "N", "S", "S", "N", "S"],
    "product": ["pen", "book", "pen", "book", "pen", "pen"],
    "amount": [100, 250, 80, 300, 120, 90],
})

pd.pivot_table(sales, values="amount", index="region",
               columns="product", aggfunc="sum", fill_value=0)
```

```text
product  book  pen
region
N         250  220
S         300  170
```

Related tools:

```python
pd.crosstab(sales["region"], sales["product"])      # counts
sales.melt(id_vars="region")                        # wide → long
```

---

## 13. Dates and time series 🟡

```python
df = pd.DataFrame({
    "date": ["2024-01-15", "2024-01-20", "2024-02-03", "2024-02-18"],
    "sales": [100, 150, 130, 170],
})

df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["weekday"] = df["date"].dt.day_name()

df = df.set_index("date")
df.resample("ME")["sales"].sum()        # total per month ("M" in older pandas)
df.loc["2024-02"]                       # all rows in February 2024
df["sales"].rolling(2).mean()           # moving average
df["sales"].shift(1)                    # previous row's value (lag)
df["sales"].pct_change()                # change from the previous row
```

Create a date range:

```python
pd.date_range("2024-01-01", periods=5, freq="D")
```

---

## 14. Plotting with Matplotlib and Seaborn 🟡

### Matplotlib basics

Two styles exist. Use the **object-oriented** one for anything beyond a quick plot.

```python
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot([1, 2, 3], [1, 4, 9], marker="o", label="squares")
ax.set_title("Example")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
ax.grid(True)
plt.show()
```

### Which chart for which question

| Question | Chart | Code |
|---|---|---|
| How does a value change over time? | Line | `ax.plot` |
| How are two numbers related? | Scatter | `ax.scatter` |
| What is the distribution of one number? | Histogram | `ax.hist` |
| Compare categories | Bar | `ax.bar` |
| Spread and outliers by group | Box plot | `sns.boxplot` |
| Relations between many numbers | Heatmap | `sns.heatmap` |

### Examples

```python
rng = np.random.default_rng(0)
x = rng.normal(0, 1, 200)
y = 2 * x + rng.normal(0, 1, 200)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].hist(x, bins=20, color="steelblue")
axes[0].set_title("Histogram")

axes[1].scatter(x, y, alpha=0.6)
axes[1].set_title("Scatter")

axes[2].bar(["A", "B", "C"], [5, 7, 3], color=["#4c72b0", "#dd8452", "#55a868"])
axes[2].set_title("Bar")

plt.tight_layout()
plt.show()
```

Save a figure:

```python
fig.savefig("plots.png", dpi=150, bbox_inches="tight")
```

### Seaborn: statistical plots in one line

```python
tips = sns.load_dataset("tips")

sns.histplot(tips["total_bill"], kde=True)
sns.scatterplot(data=tips, x="total_bill", y="tip", hue="sex")
sns.boxplot(data=tips, x="day", y="total_bill")
sns.countplot(data=tips, x="day")
sns.barplot(data=tips, x="day", y="tip")
sns.heatmap(tips.corr(numeric_only=True), annot=True, cmap="coolwarm")
sns.pairplot(tips[["total_bill", "tip", "size"]])
plt.show()
```

### Good plot habits

- Always add a **title** and **axis labels**.
- Use readable sizes and colors.
- One message per chart.
- Do not use a pie chart with more than 4 slices.

### Plotly (🟢 aware)

Makes interactive charts: `pip install plotly`, then `import plotly.express as px`.

---

## 15. Big-O basics 🟡

**Big-O** describes how the running time grows as the input gets bigger. It does not give exact seconds. It tells you whether an approach will still work on 10 million rows.

| Notation | Name | Example | 1,000 items → 1,000,000 items |
|---|---|---|---|
| `O(1)` | constant | dict lookup, list index | same time |
| `O(log n)` | logarithmic | binary search | barely grows |
| `O(n)` | linear | loop once, `sum(list)` | 1000× slower |
| `O(n log n)` | | sorting | about 2000× slower |
| `O(n²)` | quadratic | loop inside a loop | 1,000,000× slower |

### Live examples

```python
# O(1): jump straight to the item
d = {"a": 1}
d["a"]

# O(n): look at every item
def contains(lst, target):
    for x in lst:
        if x == target:
            return True
    return False

# O(n²): compare every pair
def has_duplicate_slow(lst):
    for i in range(len(lst)):
        for j in range(i + 1, len(lst)):
            if lst[i] == lst[j]:
                return True
    return False

# O(n): a set remembers what it has seen
def has_duplicate_fast(lst):
    seen = set()
    for x in lst:
        if x in seen:
            return True
        seen.add(x)
    return False
```

Measure it:

```python
import time
data = list(range(5000))

t = time.perf_counter(); has_duplicate_slow(data); slow = time.perf_counter() - t
t = time.perf_counter(); has_duplicate_fast(data); fast = time.perf_counter() - t
print(f"slow {slow:.3f}s  fast {fast:.5f}s")
```

### Why it matters in AI

| Situation | Takeaway |
|---|---|
| Python loop over 1M rows | O(n) but slow constant. Vectorize. |
| Compare every pair of items (e.g. similarity) | O(n²). Use matrix math or approximate search. |
| Looking up in a list vs a set or dict | Use set/dict for repeated lookups. |
| Sorting large data | Built-in `sort` is O(n log n), fine. |

### Quick rules

- A single loop is usually O(n).
- A loop inside a loop is usually O(n²).
- Dict and set lookups are O(1) on average.
- `x in list` is O(n). `x in set` is O(1).

---

## 16. Deliverable: Titanic analysis walkthrough

**Goal:** a notebook, `week4_titanic_analysis.ipynb`, that cleans the data, answers questions, and shows 4+ plots, with a written conclusion.

### Step 0: load

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
df = sns.load_dataset("titanic")
df.head()
```

### Step 1: understand

```python
print(df.shape)
df.info()
df.describe()
df.isna().sum()
```

What you should notice: 891 passengers; `age` has about 177 missing; `deck` is mostly missing; `embarked` has 2 missing.

### Step 2: clean

```python
clean = df.copy()

# deck is mostly empty → drop it
clean = clean.drop(columns=["deck"])

# fill age with the median per passenger class and sex
clean["age"] = clean.groupby(["pclass", "sex"])["age"].transform(
    lambda s: s.fillna(s.median())
)

# 2 missing embarked → most common value
clean["embarked"] = clean["embarked"].fillna(clean["embarked"].mode()[0])
clean["embark_town"] = clean["embark_town"].fillna(clean["embark_town"].mode()[0])

print(clean.isna().sum().sum())     # should be 0
```

Add useful columns:

```python
clean["family_size"] = clean["sibsp"] + clean["parch"] + 1
clean["age_group"] = pd.cut(clean["age"], bins=[0, 12, 18, 40, 60, 100],
                            labels=["child", "teen", "adult", "middle", "senior"])
```

### Step 3: ask questions with numbers

```python
# Q1: overall survival rate
print(clean["survived"].mean())

# Q2: survival by sex
print(clean.groupby("sex")["survived"].mean())

# Q3: survival by class
print(clean.groupby("pclass")["survived"].mean())

# Q4: class and sex together
print(clean.pivot_table(values="survived", index="sex",
                        columns="pclass", aggfunc="mean").round(2))

# Q5: survival by age group
print(clean.groupby("age_group", observed=True)["survived"].agg(["mean", "count"]))

# Q6: did travelling alone matter?
print(clean.groupby("alone")["survived"].mean())

# Q7: average fare by class
print(clean.groupby("pclass")["fare"].mean().round(2))
```

### Step 4: four or more plots

```python
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# 1. survival by sex
sns.barplot(data=clean, x="sex", y="survived", ax=axes[0, 0])
axes[0, 0].set_title("Survival rate by sex")
axes[0, 0].set_ylabel("survival rate")

# 2. survival by class and sex
sns.barplot(data=clean, x="pclass", y="survived", hue="sex", ax=axes[0, 1])
axes[0, 1].set_title("Survival rate by class and sex")

# 3. age distribution, split by outcome
sns.histplot(data=clean, x="age", hue="survived", bins=25, kde=True, ax=axes[1, 0])
axes[1, 0].set_title("Age distribution by survival")

# 4. fare by class (box plot)
sns.boxplot(data=clean, x="pclass", y="fare", ax=axes[1, 1])
axes[1, 1].set_yscale("log")
axes[1, 1].set_title("Fare by class (log scale)")

plt.tight_layout()
plt.show()
```

Extra plots:

```python
# 5. correlation heatmap
num = clean[["survived", "pclass", "age", "sibsp", "parch", "fare", "family_size"]]
plt.figure(figsize=(7, 5))
sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation between numeric columns")
plt.show()

# 6. survival by family size
sns.barplot(data=clean, x="family_size", y="survived")
plt.title("Survival rate by family size")
plt.show()
```

### Step 5: write the conclusion (markdown cell)

Template (replace with your actual numbers):

```markdown
## Findings
1. Overall, about 38% of passengers survived.
2. Women survived at a much higher rate than men (about 74% vs 19%).
3. First-class passengers survived more often than third-class passengers.
4. Children had better survival rates than other age groups.
5. Small families did better than those travelling alone or in very large families.

## Data quality notes
- `age` was missing for 177 rows; I filled it using the median per class and sex.
- `deck` was dropped because most values were missing.

## Limitations
- Correlation is not causation. Class, sex, and age are linked to each other.
- Filling age with medians reduces the real variation.

## Next steps
- Build a model to predict survival (Month 3).
```

### Step 6: ship it

```bat
git add .
git commit -m "Week 4: Titanic analysis notebook"
git push
```

### Deliverable checklist

- [ ] Data loaded and inspected (`info`, `describe`, missing values).
- [ ] Missing values handled, with a short reason for each choice.
- [ ] At least 4 plots with titles and axis labels.
- [ ] At least 5 numeric answers using `groupby` or `pivot_table`.
- [ ] A conclusion written in your own words.
- [ ] Notebook runs from top to bottom with no errors.
- [ ] Pushed to GitHub.

---

## 17. Common mistakes

| Mistake | Fix |
|---|---|
| `SettingWithCopyWarning` after filtering | Work on `df.copy()` or use `.loc[row_mask, "col"] = value` |
| Using `and` / `or` in filters | Use `&`, `|` with parentheses |
| `df["col"].fillna(..., inplace=True)` on a column | Assign back: `df["col"] = df["col"].fillna(...)` |
| Forgetting `index=False` in `to_csv` | Add it to avoid an extra index column |
| Merge produces too many rows | Check for duplicate keys in either table |
| Numbers stored as text | `pd.to_numeric(df["col"], errors="coerce")` |
| Filling missing values before the train/test split | Fit fill values on training data only (Month 3 topic: data leakage) |
| Chart with no labels | Always set title and axis labels |
| Looping over rows with `iterrows` | Use column operations or `apply` |
| Dropping missing rows without checking how many | Print the count first |

---

## 18. Self-check

- [ ] I can load a CSV and describe it in 6 commands.
- [ ] I can select with `.loc` and `.iloc` and explain the difference.
- [ ] I can filter with several conditions.
- [ ] I can create and modify columns.
- [ ] I can find and handle missing values, and explain my choice.
- [ ] I can use `groupby` with several summaries.
- [ ] I can merge two tables and choose between inner and left.
- [ ] I can build a pivot table.
- [ ] I can convert text to dates and extract month and weekday.
- [ ] I can pick a chart type for a question.
- [ ] I can say whether code is O(1), O(n), or O(n²).
- [ ] My Titanic analysis notebook is on GitHub.

### Month 1 final checkpoint

> Clean a messy CSV, compute statistics, plot results, and write the report without looking up basic syntax.

Pick a **new** dataset you have not used (for example `sns.load_dataset("penguins")` or a CSV from Kaggle), and complete the full analysis in under 3 hours. If you can, Month 1 is done and you are ready for Month 2.

### Quick quiz

1. What does `df.loc[1:2]` return versus `df.iloc[1:2]`? **`loc` includes both ends (2 rows); `iloc` excludes the end (1 row).**
2. Which join keeps all rows from the left table? **`how="left"`**
3. What does `groupby("city")["marks"].mean()` do? **Splits by city and averages marks per city.**
4. When is the median better than the mean for filling? **When data has outliers or is skewed.**
5. Is `x in my_set` O(1) or O(n)? **O(1) on average.**

[⬅ Week 3](week-03-numpy.md) · [Month 1 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)
