# Week 3: NumPy

[⬅ Week 2](week-02-core-python-and-oop.md) · [Month 1 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 4 ➡](week-04-pandas-and-plotting.md)

> **Goal of this week:** think in arrays. NumPy is the base of almost every AI library. Images, text embeddings, and model weights are all NumPy-style arrays.
> **Time:** 10–14 hours · **Deliverable:** a notebook comparing loops with vectorized NumPy code.

---

## 📑 Contents

1. [Why NumPy](#1-why-numpy)
2. [Creating arrays](#2-creating-arrays-)
3. [Shape, dimensions, dtype](#3-shape-dimensions-dtype-)
4. [Indexing and slicing](#4-indexing-and-slicing-)
5. [Boolean masks and fancy indexing](#5-boolean-masks-and-fancy-indexing-)
6. [Vectorization](#6-vectorization-)
7. [Broadcasting](#7-broadcasting-)
8. [Reshape, transpose, stack](#8-reshape-transpose-stack-)
9. [Axis operations](#9-axis-operations-)
10. [Random numbers](#10-random-numbers-)
11. [Linear algebra with `np.linalg`](#11-linear-algebra-with-nplinalg-)
12. [Generators and decorators](#12-generators-and-decorators-)
13. [Deliverable walkthrough](#13-deliverable-walkthrough)
14. [Real examples](#14-real-examples)
15. [Common mistakes](#15-common-mistakes)
16. [Self-check](#16-self-check)

Setup:

```bat
pip install numpy
```

```python
import numpy as np
```

---

## 1. Why NumPy

A Python list can hold anything, so it is flexible but slow for math. A NumPy **array** holds numbers of **one type** in a tight block of memory. Math on it runs in fast compiled code.

| | Python list | NumPy array |
|---|---|---|
| Holds | mixed types | one type |
| Math on whole collection | needs a loop | one expression |
| Speed on big data | slow | 10–100× faster |
| Memory | large | compact |

```python
a = [1, 2, 3]
print(a * 2)         # [1, 2, 3, 1, 2, 3]   (repeats the list!)

b = np.array([1, 2, 3])
print(b * 2)         # [2 4 6]              (math on each number)
```

Where you will see arrays in AI:

| Thing | As an array |
|---|---|
| Grayscale image 28×28 | shape `(28, 28)` |
| Color image 224×224 | shape `(224, 224, 3)` |
| Table of 1000 rows, 5 features | shape `(1000, 5)` |
| Word vector | shape `(300,)` |
| Neural network weights | matrices |

---

## 2. Creating arrays 🔴

```python
np.array([1, 2, 3])                 # from a list
np.array([[1, 2, 3], [4, 5, 6]])    # 2D, from nested lists

np.zeros(5)                         # [0. 0. 0. 0. 0.]
np.zeros((2, 3))                    # 2 rows, 3 columns of 0
np.ones((2, 2))                     # all ones
np.full((2, 2), 7)                  # all sevens
np.eye(3)                           # 3x3 identity matrix

np.arange(0, 10, 2)                 # [0 2 4 6 8]       like range
np.linspace(0, 1, 5)                # [0. 0.25 0.5 0.75 1.]  5 points evenly spaced
```

`arange` uses a **step**. `linspace` uses a **count of points** and includes the end value.

Terminology:

```text
1D array  → vector     [1, 2, 3]
2D array  → matrix     [[1, 2], [3, 4]]
3D+ array → tensor
```

---

## 3. Shape, dimensions, dtype 🔴

```python
m = np.array([[1, 2, 3],
              [4, 5, 6]])

print(m.shape)    # (2, 3)  → 2 rows, 3 columns
print(m.ndim)     # 2       → number of dimensions
print(m.size)     # 6       → total elements
print(m.dtype)    # int64   → type of each element
print(len(m))     # 2       → length of first axis
```

**Shape is the single most important thing in AI code.** Most bugs are shape mismatches. Print `.shape` often.

### dtype

| dtype | Meaning | Notes |
|---|---|---|
| `int32`, `int64` | integers | |
| `float32`, `float64` | decimals | `float32` is common for deep learning (half the memory) |
| `bool` | True/False | |
| `uint8` | 0–255 | images |

```python
x = np.array([1, 2, 3], dtype=np.float32)
print(x.dtype)                 # float32

y = np.array([1, 2, 3])
print(y.astype(float))         # [1. 2. 3.]

print(np.array([1, 2, 3.5]))   # [1.  2.  3.5]  (upcast to float)
```

⚠️ Integer overflow with small types:

```python
img = np.array([250], dtype=np.uint8)
print(img + 10)     # [4]   wraps around past 255
```

---

## 4. Indexing and slicing 🔴

### 1D

```python
a = np.array([10, 20, 30, 40, 50])

a[0]        # 10
a[-1]       # 50
a[1:4]      # [20 30 40]    (start inclusive, stop exclusive)
a[:3]       # [10 20 30]
a[::2]      # [10 30 50]    every second item
a[::-1]     # [50 40 30 20 10]
```

### 2D: `[row, column]`

```python
m = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

m[0, 0]       # 1
m[1, 2]       # 6
m[0]          # [1 2 3]       whole first row
m[:, 0]       # [1 4 7]       whole first column
m[0:2, 1:3]   # [[2 3]
              #  [5 6]]      sub-block
m[-1, :]      # [7 8 9]       last row
```

Read `m[rows, cols]` as: "which rows, which columns". `:` means all.

### Slices are views, not copies ⚠️

```python
a = np.array([1, 2, 3, 4])
s = a[1:3]
s[0] = 99
print(a)         # [ 1 99  3  4]   original changed!

c = a[1:3].copy()   # safe independent copy
```

### Live example: crop an image

```python
img = np.arange(36).reshape(6, 6)     # a pretend 6x6 image
center = img[2:4, 2:4]                # 2x2 center crop
print(center)
# [[14 15]
#  [20 21]]
```

---

## 5. Boolean masks and fancy indexing 🔴

A **mask** is an array of True/False used to pick items.

```python
scores = np.array([45, 82, 67, 91, 30, 78])

mask = scores >= 70
print(mask)             # [False  True False  True False  True]
print(scores[mask])     # [82 91 78]
print(scores[scores < 50])   # [45 30]
```

Combine conditions with `&` (and), `|` (or), `~` (not). **Use parentheses.**

```python
print(scores[(scores > 40) & (scores < 80)])   # [45 67 78]
```

Count and replace:

```python
print((scores >= 70).sum())      # 3   (True counts as 1)
scores[scores < 50] = 50         # set a minimum
print(scores)                    # [50 82 67 91 50 78]
```

Choose between two values with `np.where`:

```python
scores = np.array([45, 82, 67])
print(np.where(scores >= 60, "pass", "fail"))   # ['fail' 'pass' 'pass']
```

Fancy indexing (pick by a list of positions):

```python
a = np.array([10, 20, 30, 40, 50])
print(a[[0, 2, 4]])     # [10 30 50]
print(np.argmax(a))     # 4   index of the largest
print(np.argsort(np.array([30, 10, 20])))   # [1 2 0]  order that would sort it
```

---

## 6. Vectorization 🔴

**Vectorization** means doing an operation on a whole array at once, without writing a loop.

```python
a = np.array([1, 2, 3, 4])
b = np.array([10, 20, 30, 40])

print(a + b)     # [11 22 33 44]
print(a * b)     # [10 40 90 160]    element by element
print(a ** 2)    # [ 1  4  9 16]
print(b / a)     # [10. 10. 10. 10.]
print(a > 2)     # [False False  True  True]
```

Built-in math functions work on the whole array:

```python
x = np.array([0, 1, 4, 9])
np.sqrt(x)       # [0. 1. 2. 3.]
np.exp(x)
np.log(x + 1)
np.sin(x)
np.abs(np.array([-3, 2]))   # [3 2]
```

Summaries:

```python
a = np.array([4, 8, 6, 2])
a.sum()      # 20
a.mean()     # 5.0
a.std()      # standard deviation
a.var()      # variance
a.min(); a.max()
np.median(a)
np.cumsum(a) # [ 4 12 18 20]
```

### Live example: loop vs vectorized

```python
import time

n = 5_000_000
data = list(range(n))
arr = np.arange(n)

# 1) Python loop
t0 = time.perf_counter()
result_loop = [x * 2 + 1 for x in data]
t1 = time.perf_counter()

# 2) NumPy
t2 = time.perf_counter()
result_np = arr * 2 + 1
t3 = time.perf_counter()

print(f"loop:  {t1 - t0:.3f} s")
print(f"numpy: {t3 - t2:.3f} s")
print(f"speed-up: {(t1 - t0) / (t3 - t2):.0f}x")
```

Typical result: NumPy is 20–100× faster. Your numbers will differ by computer.

> **Rule:** if you write a `for` loop over numbers in AI code, stop and ask whether NumPy can do it in one line.

---

## 7. Broadcasting 🔴

**Broadcasting** lets NumPy combine arrays of **different shapes** by stretching the smaller one.

### Simple case: array + number

```python
a = np.array([1, 2, 3])
print(a + 10)     # [11 12 13]
```

The `10` is stretched to `[10, 10, 10]` behind the scenes (no memory copied).

### Matrix + row

```python
m = np.array([[1, 2, 3],
              [4, 5, 6]])       # shape (2, 3)
row = np.array([10, 20, 30])    # shape (3,)

print(m + row)
# [[11 22 33]
#  [14 25 36]]
```

The row is applied to each row of the matrix.

### Matrix + column

```python
col = np.array([[100],
                [200]])         # shape (2, 1)
print(m + col)
# [[101 102 103]
#  [204 205 206]]
```

### The rule

Compare shapes **from the right**. Two dimensions are compatible when they are **equal** or **one of them is 1**. A missing dimension counts as 1.

```text
(2, 3) + (3,)    → compare 3 vs 3 ✔, then 2 vs (missing) ✔   → result (2, 3)
(2, 3) + (2, 1)  → 3 vs 1 ✔, 2 vs 2 ✔                        → result (2, 3)
(2, 3) + (2,)    → 3 vs 2 ✘                                  → error
```

```python
try:
    m + np.array([1, 2])
except ValueError as e:
    print(e)    # operands could not be broadcast together ...
```

Fix with `np.newaxis` (or `reshape`):

```python
v = np.array([1, 2])
print(m + v[:, np.newaxis])    # v becomes shape (2, 1)
# [[2 3 4]
#  [6 7 8]]
```

### Live example: normalize every column

Each column (feature) gets mean 0 and standard deviation 1. This is called **standardization** and you will use it in machine learning.

```python
data = np.array([[170, 65],
                 [160, 50],
                 [180, 80],
                 [175, 70]], dtype=float)     # height, weight

mean = data.mean(axis=0)     # shape (2,)
std = data.std(axis=0)       # shape (2,)
normalized = (data - mean) / std     # broadcasting: (4,2) - (2,)

print(normalized.mean(axis=0).round(6))   # about [0. 0.] (may show -0., which is the same value)
print(normalized.std(axis=0))             # [1. 1.]
```

### Live example: distance from every point to a center

```python
points = np.array([[1, 2], [3, 4], [5, 6]])
center = np.array([2, 3])
dist = np.sqrt(((points - center) ** 2).sum(axis=1))
print(dist.round(2))    # [1.41 1.41 4.24]
```

---

## 8. Reshape, transpose, stack 🔴

### reshape

Changes the shape, not the data. The total count must stay the same.

```python
a = np.arange(12)              # shape (12,)
print(a.reshape(3, 4))
# [[ 0  1  2  3]
#  [ 4  5  6  7]
#  [ 8  9 10 11]]

print(a.reshape(2, -1).shape)  # (2, 6)   -1 means "work it out for me"
print(a.reshape(-1, 1).shape)  # (12, 1)  column vector
```

Flatten back to 1D:

```python
a.reshape(3, 4).flatten()      # copy
a.reshape(3, 4).ravel()        # view when possible
```

### transpose: swap rows and columns

```python
m = np.array([[1, 2, 3],
              [4, 5, 6]])
print(m.T)
# [[1 4]
#  [2 5]
#  [3 6]]
print(m.shape, m.T.shape)    # (2, 3) (3, 2)
```

### Add or remove dimensions

```python
v = np.array([1, 2, 3])
print(v[np.newaxis, :].shape)   # (1, 3)
print(v[:, np.newaxis].shape)   # (3, 1)
print(np.expand_dims(v, 0).shape)   # (1, 3)
print(np.squeeze(np.zeros((1, 3, 1))).shape)   # (3,)
```

### Join arrays

```python
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])

np.concatenate([a, b], axis=0)   # stack rows → shape (4, 2)
np.concatenate([a, b], axis=1)   # side by side → shape (2, 4)
np.vstack([a, b])                # same as axis=0
np.hstack([a, b])                # same as axis=1
np.stack([a, b])                 # new axis → shape (2, 2, 2)
```

Split:

```python
np.split(np.arange(6), 3)        # [array([0, 1]), array([2, 3]), array([4, 5])]
```

---

## 9. Axis operations 🔴

`axis` says **which dimension to collapse** when summarizing.

```python
m = np.array([[1, 2, 3],
              [4, 5, 6]])    # shape (2, 3)

m.sum()           # 21     all elements
m.sum(axis=0)     # [5 7 9]   collapse rows → one number per column
m.sum(axis=1)     # [ 6 15]   collapse columns → one number per row
```

Memory trick:

```text
axis=0 → move DOWN the rows    (result has one value per column)
axis=1 → move ACROSS the columns (result has one value per row)
```

Works with any summary:

```python
m.mean(axis=0)     # column averages
m.max(axis=1)      # row maximums
m.argmax(axis=1)   # position of the max in each row
```

`keepdims=True` keeps the dimension so broadcasting still works:

```python
row_sums = m.sum(axis=1, keepdims=True)    # shape (2, 1)
print(m / row_sums)     # each row now sums to 1
```

### Live example: softmax (used in every classifier)

```python
logits = np.array([[2.0, 1.0, 0.1],
                   [1.0, 3.0, 0.2]])
exp = np.exp(logits - logits.max(axis=1, keepdims=True))   # subtract max for stability
probs = exp / exp.sum(axis=1, keepdims=True)
print(probs.round(3))
print(probs.sum(axis=1))      # [1. 1.]
```

### Live example: class predictions

```python
predicted_class = probs.argmax(axis=1)
print(predicted_class)    # [0 1]
```

---

## 10. Random numbers 🔴

Use the modern generator and set a **seed** so results repeat.

```python
rng = np.random.default_rng(42)

rng.random(3)                   # 3 floats in [0, 1)
rng.integers(1, 7, size=5)      # 5 dice rolls (1 to 6)
rng.normal(0, 1, size=4)        # 4 numbers from a bell curve (mean 0, std 1)
rng.choice([10, 20, 30], size=2, replace=False)

arr = np.arange(10)
rng.shuffle(arr)                # shuffles in place
rng.permutation(10)             # shuffled 0..9
```

Why seeds matter: experiments must be repeatable. With `default_rng(42)` you get the same numbers every run.

### Live example: simulate coin flips

```python
rng = np.random.default_rng(0)
flips = rng.integers(0, 2, size=100_000)      # 0 = tails, 1 = heads
print(flips.mean())    # close to 0.5
```

### Live example: simulate a fake dataset

```python
rng = np.random.default_rng(1)
heights = rng.normal(170, 8, size=1000)
print(heights.mean().round(1), heights.std().round(1))   # about 170 and 8
```

---

## 11. Linear algebra with `np.linalg` 🔴

You will go deeper in Month 2. For now know these exist.

```python
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[5, 6],
              [7, 8]])
v = np.array([1, 1])
```

| Task | Code | Result |
|---|---|---|
| Element-wise multiply | `A * B` | `[[5 12] [21 32]]` |
| Matrix multiplication | `A @ B` | `[[19 22] [43 50]]` |
| Dot product | `np.dot(v, v)` | `2` |
| Transpose | `A.T` | |
| Inverse | `np.linalg.inv(A)` | |
| Determinant | `np.linalg.det(A)` | `-2.0` |
| Solve `Ax = b` | `np.linalg.solve(A, [5, 6])` | |
| Length of a vector (norm) | `np.linalg.norm(v)` | `1.414...` |
| Eigenvalues | `np.linalg.eig(A)` | |
| Identity | `np.eye(2)` | |

```python
print(A @ B)
# [[19 22]
#  [43 50]]
```

**`*` is not `@`.** `*` multiplies matching positions. `@` is real matrix multiplication.

Matrix multiplication rule: `(m, n) @ (n, p) → (m, p)`. The inner sizes must match.

### Live example: predict house prices with a weight vector

```python
features = np.array([[1200, 3],     # sq ft, bedrooms
                     [1500, 4],
                     [800, 2]])
weights = np.array([100, 5000])     # price per sq ft, per bedroom
print(features @ weights)           # [135000 170000  90000]
```

This is exactly what one layer of a neural network does.

### Live example: solve equations

```text
2x + y = 5
x + 3y = 10
```

```python
A = np.array([[2, 1], [1, 3]])
b = np.array([5, 10])
print(np.linalg.solve(A, b))    # [1. 3.]  → x = 1, y = 3
```

---

## 12. Generators and decorators 🟡

These two Python features show up in data pipelines and PyTorch code.

### Generators

A **generator** produces values **one at a time** instead of building the whole list in memory. It uses `yield`.

```python
def countdown(n):
    while n > 0:
        yield n
        n -= 1

for x in countdown(3):
    print(x)      # 3, 2, 1
```

Generator expression (like a list comprehension with parentheses):

```python
total = sum(x * x for x in range(1_000_000))   # no big list is created
```

Why it matters for AI: datasets can be larger than memory. A `DataLoader` hands you one batch at a time, the same idea.

```python
def batches(arr, size):
    for i in range(0, len(arr), size):
        yield arr[i:i + size]

for b in batches(np.arange(10), 4):
    print(b)
# [0 1 2 3]
# [4 5 6 7]
# [8 9]
```

### Decorators

A **decorator** wraps a function to add behavior without changing its code.

```python
import time
from functools import wraps

def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {time.perf_counter() - start:.4f}s")
        return result
    return wrapper

@timer
def slow_sum(n):
    return sum(range(n))

slow_sum(10_000_000)     # slow_sum took 0.xxxxs
```

`@timer` above `slow_sum` is shorthand for `slow_sum = timer(slow_sum)`. You will reuse `timer` in the deliverable.

---

## 13. Deliverable walkthrough

**Notebook title:** *NumPy vectorization vs loops.*

Goal: re-implement four operations with plain Python loops and with NumPy, then compare speed.

### Step 1: setup

```python
import numpy as np
import time
from functools import wraps
import matplotlib.pyplot as plt

def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        wrapper.last_time = time.perf_counter() - start
        return result
    return wrapper
```

### Step 2: implement with loops

```python
@timer
def mean_loop(values):
    total = 0.0
    for v in values:
        total += v
    return total / len(values)

@timer
def std_loop(values):
    m = sum(values) / len(values)
    s = 0.0
    for v in values:
        s += (v - m) ** 2
    return (s / len(values)) ** 0.5

@timer
def dot_loop(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

@timer
def matmul_loop(A, B):
    n, k, m = len(A), len(B), len(B[0])
    C = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            for p in range(k):
                C[i][j] += A[i][p] * B[p][j]
    return C
```

### Step 3: implement with NumPy

```python
@timer
def mean_np(x):
    return x.mean()

@timer
def std_np(x):
    return x.std()

@timer
def dot_np(a, b):
    return a @ b

@timer
def matmul_np(A, B):
    return A @ B
```

### Step 4: compare

```python
rng = np.random.default_rng(0)
x = rng.random(1_000_000)
y = rng.random(1_000_000)
xl, yl = x.tolist(), y.tolist()

mean_loop(xl); mean_np(x)
std_loop(xl);  std_np(x)
dot_loop(xl, yl); dot_np(x, y)

A = rng.random((120, 120)); B = rng.random((120, 120))
matmul_loop(A.tolist(), B.tolist()); matmul_np(A, B)

results = {
    "mean":   (mean_loop.last_time,   mean_np.last_time),
    "std":    (std_loop.last_time,    std_np.last_time),
    "dot":    (dot_loop.last_time,    dot_np.last_time),
    "matmul": (matmul_loop.last_time, matmul_np.last_time),
}

for name, (t_loop, t_np) in results.items():
    print(f"{name:7} loop={t_loop:.4f}s  numpy={t_np:.6f}s  speed-up={t_loop / t_np:,.0f}x")
```

### Step 5: check correctness

Speed means nothing if the answers differ.

```python
assert np.isclose(mean_loop(xl), mean_np(x))
assert np.isclose(std_loop(xl), std_np(x))
assert np.isclose(dot_loop(xl, yl), dot_np(x, y))
assert np.allclose(np.array(matmul_loop(A.tolist(), B.tolist())), matmul_np(A, B))
print("All results match.")
```

### Step 6: plot

```python
names = list(results)
loop_times = [results[n][0] for n in names]
np_times = [results[n][1] for n in names]

pos = np.arange(len(names))
plt.bar(pos - 0.2, loop_times, width=0.4, label="Python loop")
plt.bar(pos + 0.2, np_times, width=0.4, label="NumPy")
plt.xticks(pos, names)
plt.yscale("log")
plt.ylabel("seconds (log scale)")
plt.title("Loops vs NumPy")
plt.legend()
plt.show()
```

### Step 7: write a short conclusion cell

Explain in 3–4 sentences: which operation gained the most, why (compiled code, contiguous memory, no Python overhead), and what you learned.

---

## 14. Real examples

### 14.1 Image as an array

```python
import matplotlib.pyplot as plt

img = np.zeros((8, 8))
img[2:6, 2:6] = 1               # white square
plt.imshow(img, cmap="gray")
plt.show()

flipped = img[:, ::-1]          # flip left-right
inverted = 1 - img              # invert colors
```

### 14.2 Cosine similarity of two vectors

Used to compare text embeddings in Month 8.

```python
a = np.array([1, 2, 3])
b = np.array([2, 4, 6])
c = np.array([-1, 0, 1])

def cosine(u, v):
    return (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))

print(cosine(a, b))    # 1.0   same direction
print(cosine(a, c))    # about 0.38
```

### 14.3 Mean squared error

```python
y_true = np.array([3.0, 5.0, 2.0])
y_pred = np.array([2.5, 5.5, 2.0])
mse = ((y_true - y_pred) ** 2).mean()
print(mse)     # 0.1666...
```

### 14.4 One step of gradient descent (preview of Month 2)

```python
x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([2.0, 4.0, 6.0, 8.0])   # true relation y = 2x

w = 0.0
lr = 0.01
for step in range(200):
    pred = w * x
    grad = (2 * (pred - y) * x).mean()
    w -= lr * grad
print(round(w, 3))      # about 2.0
```

---

## 15. Common mistakes

| Mistake | Fix |
|---|---|
| Using `*` when you mean matrix multiply | Use `@` |
| Shape `(3,)` vs `(3, 1)` confusion | Print `.shape`; use `reshape` or `np.newaxis` |
| Slice changes the original | Use `.copy()` |
| Python `and` / `or` on arrays | Use `&` / `|` with parentheses |
| Writing loops for math | Use vectorized operations |
| Wrong `axis` | Remember: axis=0 down rows, axis=1 across columns |
| Integer division surprises | Use `dtype=float` or `/` |
| Forgetting a seed | Use `default_rng(seed)` |
| `==` to compare floats | Use `np.isclose` / `np.allclose` |

### Debugging shape errors

1. Print the shape of every array involved.
2. Write the shapes next to each operation on paper.
3. Check the broadcasting or matmul rule.

---

## 16. Self-check

- [ ] I can create arrays with `array`, `zeros`, `ones`, `arange`, `linspace`.
- [ ] I can read `shape`, `ndim`, `dtype`.
- [ ] I can slice rows and columns of a 2D array.
- [ ] I can filter with a boolean mask.
- [ ] I can explain broadcasting using the "compare from the right" rule.
- [ ] I can reshape, transpose, and concatenate.
- [ ] I know what `axis=0` and `axis=1` do.
- [ ] I can generate reproducible random data.
- [ ] I know `*` versus `@`.
- [ ] My notebook compares loops and NumPy with correct results and a plot.

### Quick quiz

1. What is the shape of `np.zeros((3, 4)).T`? **(4, 3)**
2. What does `m.sum(axis=0)` return for a `(2, 3)` matrix? **A length-3 array (column sums).**
3. Can shapes `(4, 3)` and `(3,)` broadcast? **Yes, the result is (4, 3).**
4. Can shapes `(4, 3)` and `(4,)` broadcast? **No (3 vs 4).**
5. Why is NumPy faster than a loop? **Compiled code on contiguous, same-type memory.**

[⬅ Week 2](week-02-core-python-and-oop.md) · [Month 1 index](README.md) · [Next: Week 4 ➡](week-04-pandas-and-plotting.md)
