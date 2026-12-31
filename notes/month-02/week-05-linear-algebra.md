# Week 5: Linear Algebra

[⬅ Month 1 Week 4](../month-01/week-04-pandas-and-plotting.md) · [Month 2 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 6 ➡](week-06-calculus.md)

> **Goal of this week:** understand vectors and matrices well enough that a neural network layer, PCA, and image compression stop looking like magic.
> **Time:** 10–14 hours · **Deliverable:** a notebook that compresses an image with truncated SVD.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [Why linear algebra matters in AI](#1-why-linear-algebra-matters-in-ai)
2. [Scalars, vectors, matrices, tensors](#2-scalars-vectors-matrices-tensors-)
3. [Vector operations and the dot product](#3-vector-operations-and-the-dot-product-)
4. [Norms: measuring length](#4-norms-measuring-length-)
5. [Matrices and matrix multiplication](#5-matrices-and-matrix-multiplication-)
6. [Transpose, identity, inverse](#6-transpose-identity-inverse-)
7. [Linear transformations (the geometric view)](#7-linear-transformations-the-geometric-view-)
8. [Systems of linear equations](#8-systems-of-linear-equations-)
9. [Rank, independence, span, basis](#9-rank-independence-span-basis-)
10. [Determinant](#10-determinant-)
11. [Orthogonality and projections](#11-orthogonality-and-projections-)
12. [Eigenvalues and eigenvectors](#12-eigenvalues-and-eigenvectors-)
13. [Singular Value Decomposition (SVD)](#13-singular-value-decomposition-svd-)
14. [Other decompositions (awareness)](#14-other-decompositions-)
15. [Deliverable: image compression with SVD](#15-deliverable-image-compression-with-svd)
16. [Exercises](#16-exercises)
17. [Common mistakes](#17-common-mistakes)
18. [Self-check](#18-self-check)

Setup (you already have NumPy):

```python
import numpy as np
import matplotlib.pyplot as plt
np.set_printoptions(precision=3, suppress=True)
```

---

## 1. Why linear algebra matters in AI

Almost every piece of data in AI is a list of numbers, and almost every model step is arithmetic on lists of numbers.

| In AI | Linear algebra object |
|---|---|
| One house described by size, rooms, age | A **vector** `[1200, 3, 15]` |
| A table of 1000 houses | A **matrix** of shape `(1000, 3)` |
| A color photo | A **tensor** of shape `(height, width, 3)` |
| A word meaning (embedding) | A vector of 300 to 4096 numbers |
| One neural network layer | A **matrix multiplication** `W @ x + b` |
| Reducing 100 features to 2 for a plot | **PCA**, built on eigenvectors / SVD |
| Recommending movies | **Matrix factorization** |
| Comparing two sentences | Angle between two vectors (**cosine similarity**) |

If you can read `y = W @ x + b` and picture what it does, you understand the core of deep learning.

---

## 2. Scalars, vectors, matrices, tensors 🔴

| Name | What it is | Shape | Example |
|---|---|---|---|
| **Scalar** | One number | `()` | `5` |
| **Vector** | A list of numbers | `(n,)` | `[2, 7, 1]` |
| **Matrix** | A grid (rows × columns) | `(m, n)` | `[[1, 2], [3, 4]]` |
| **Tensor** | A grid with 3 or more axes | `(a, b, c, ...)` | a batch of images |

```python
s = 5
v = np.array([2, 7, 1])               # shape (3,)
M = np.array([[1, 2, 3],
              [4, 5, 6]])             # shape (2, 3): 2 rows, 3 columns
T = np.zeros((10, 28, 28))            # 10 images of 28x28

print(v.shape, M.shape, T.shape)      # (3,) (2, 3) (10, 28, 28)
```

### Two ways to picture a vector

1. **As a list:** `[170, 65]` is a person with height 170 cm and weight 65 kg.
2. **As an arrow or a point:** from the origin to the point `(170, 65)` on a plane.

Both views matter. The arrow view gives you length, direction and angle.

### Row vs column vectors

A vector `(3,)` in NumPy is neither a row nor a column. When you need to be explicit:

```python
col = v.reshape(-1, 1)   # shape (3, 1) column vector
row = v.reshape(1, -1)   # shape (1, 3) row vector
```

---

## 3. Vector operations and the dot product 🔴

### Add and scale

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print(a + b)      # [5 7 9]       add matching positions
print(a - b)      # [-3 -3 -3]
print(2 * a)      # [2 4 6]       scaling stretches the arrow
```

Geometrically: adding vectors = placing arrows tip to tail. Scaling by 2 doubles the length, by −1 flips direction.

### Linear combination

A **linear combination** is "scale some vectors and add them":

```python
w1, w2 = 3, -1
print(w1 * a + w2 * b)    # [-1  1  3]
```

A neural network neuron output is a linear combination of its inputs plus a bias. Everything in this week builds on this idea.

### Dot product

Multiply matching positions, then add:

```text
a · b = a1*b1 + a2*b2 + a3*b3
[1, 2, 3] · [4, 5, 6] = 1*4 + 2*5 + 3*6 = 32
```

```python
print(a @ b)            # 32
print(np.dot(a, b))     # 32
print((a * b).sum())    # 32  same thing, spelled out
```

### What the dot product means

```text
a · b = |a| * |b| * cos(θ)        θ = angle between the vectors
```

| Dot product | Meaning |
|---|---|
| Large positive | Vectors point the **same way** (similar) |
| Zero | Vectors are at **90°** (orthogonal, unrelated) |
| Large negative | Vectors point **opposite** ways |

### Live example: a "taste score"

```python
movie = np.array([5, 1, 4])        # action, romance, sci-fi level
user_likes = np.array([0.9, 0.1, 0.8])
print(movie @ user_likes)          # 7.8  → higher means a better match
```

A recommender is, at its heart, thousands of dot products.

### Cosine similarity: compare direction, ignore size

```python
def cosine(u, v):
    return (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))

print(cosine(np.array([1, 2, 3]), np.array([2, 4, 6])))    # 1.0   same direction
print(cosine(np.array([1, 0]),    np.array([0, 1])))       # 0.0   perpendicular
print(cosine(np.array([1, 0]),    np.array([-1, 0])))      # -1.0  opposite
```

Used to compare text embeddings in Month 8 (RAG).

---

## 4. Norms: measuring length 🔴

A **norm** is a way to measure how "big" a vector is.

| Norm | Formula | Name | Picture |
|---|---|---|---|
| **L2** | `sqrt(x1² + x2² + ...)` | Euclidean length | Straight-line distance |
| **L1** | `\|x1\| + \|x2\| + ...` | Manhattan length | Walking along city blocks |
| **L∞** | `max(\|xi\|)` | Max norm | Largest single entry |

```python
x = np.array([3, 4])

print(np.linalg.norm(x))              # 5.0   L2:  sqrt(9 + 16)
print(np.linalg.norm(x, ord=1))       # 7.0   L1:  3 + 4
print(np.linalg.norm(x, ord=np.inf))  # 4.0   L∞
```

### Where norms show up in AI

| Use | Detail |
|---|---|
| **Distance** between points | `np.linalg.norm(a - b)` |
| **Regularization** | L2 (ridge) penalizes `sum(w²)`. L1 (lasso) penalizes `sum(\|w\|)` and pushes weights to exactly 0 |
| **Normalizing** a vector | Divide by its norm to get length 1 |
| **Gradient clipping** | Limit the norm of the gradient |

```python
def normalize(v):
    return v / np.linalg.norm(v)

u = normalize(np.array([3, 4]))
print(u, np.linalg.norm(u))    # [0.6 0.8] 1.0   a "unit vector"
```

### Distance between two points

```python
p = np.array([1, 2])
q = np.array([4, 6])
print(np.linalg.norm(p - q))   # 5.0
```

---

## 5. Matrices and matrix multiplication 🔴

A matrix is a grid of numbers. Shape `(m, n)` means `m` rows and `n` columns.

### Matrix times vector

```text
┌ 1 2 3 ┐   ┌ 1 ┐   ┌ 1*1 + 2*0 + 3*(-1) ┐   ┌ -2 ┐
│       │ @ │ 0 │ = │                    │ = │    │
└ 4 5 6 ┘   └-1 ┘   └ 4*1 + 5*0 + 6*(-1) ┘   └ -2 ┘
```

Each output number is the **dot product of one row with the vector**.

```python
A = np.array([[1, 2, 3],
              [4, 5, 6]])
x = np.array([1, 0, -1])
print(A @ x)       # [-2 -2]
```

### Matrix times matrix

```text
(m × n) @ (n × p)  →  (m × p)
          ↑ ↑
   these two must match
```

Entry `(i, j)` of the result = row `i` of the first matrix · column `j` of the second.

```python
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[5, 6],
              [7, 8]])

print(A @ B)
# [[19 22]
#  [43 50]]
```

Check one entry by hand: `19 = 1*5 + 2*7`.

### Important facts

| Fact | Detail |
|---|---|
| **Not commutative** | `A @ B` is usually **not** equal to `B @ A` |
| **Associative** | `(A @ B) @ C = A @ (B @ C)` |
| **Distributive** | `A @ (B + C) = A @ B + A @ C` |
| `*` vs `@` | `*` multiplies matching entries. `@` is real matrix multiplication |

```python
print(A @ B)
print(B @ A)       # different result
print(A * B)       # element-wise, not matrix multiplication
```

### Live example: a neural network layer

A layer turns 3 inputs into 2 outputs:

```python
x = np.array([0.5, -1.0, 2.0])         # 3 input features
W = np.array([[0.2, 0.8, -0.5],        # 2 neurons, each with 3 weights
              [1.5, -0.3, 0.1]])
b = np.array([0.1, -0.2])

z = W @ x + b
print(z)                      # [-1.6   1.05]
print(np.maximum(0, z))       # ReLU activation: [0.   1.05]
```

That is one layer of a neural network: a matrix multiply, a bias, and an activation.

### Batches: many inputs at once

```python
X = np.random.default_rng(0).normal(size=(5, 3))   # 5 samples, 3 features each
out = X @ W.T + b                                  # shape (5, 2)
print(out.shape)                                   # (5, 2)
```

---

## 6. Transpose, identity, inverse 🔴

### Transpose

Swaps rows and columns.

```python
A = np.array([[1, 2, 3],
              [4, 5, 6]])
print(A.shape, A.T.shape)    # (2, 3) (3, 2)
print(A.T)
# [[1 4]
#  [2 5]
#  [3 6]]
```

Rule: `(A @ B).T = B.T @ A.T` (order flips).

### Identity matrix

The matrix that changes nothing, like the number 1.

```python
I = np.eye(3)
v = np.array([7, 8, 9])
print(I @ v)      # [7. 8. 9.]
```

### Inverse

`A⁻¹` undoes `A`: `A @ A⁻¹ = I`. Like dividing for matrices.

```python
A = np.array([[4, 7],
              [2, 6]])
A_inv = np.linalg.inv(A)
print(A_inv)             # [[ 0.6 -0.7]
                         #  [-0.2  0.4]]
print(A @ A_inv)         # identity, up to tiny rounding
```

By hand for a 2×2 `[[a, b], [c, d]]`:

```text
inverse = 1/(ad - bc) * [[ d, -b],
                         [-c,  a]]
```

For `[[4, 7], [2, 6]]`: `ad - bc = 24 - 14 = 10`, so the inverse is `0.1 * [[6, -7], [-2, 4]]`.

### When there is no inverse

A matrix is **singular** (no inverse) if its rows are not independent, or its determinant is 0.

```python
S = np.array([[1, 2],
              [2, 4]])        # second row = 2 * first row
print(np.linalg.det(S))       # 0.0
try:
    np.linalg.inv(S)
except np.linalg.LinAlgError as e:
    print("Error:", e)        # Singular matrix
```

> ⚠️ In practice, prefer `np.linalg.solve(A, b)` to computing the inverse and multiplying. It is faster and more accurate.

---

## 7. Linear transformations (the geometric view) 🔴

**Big idea:** a matrix is a machine that **moves and reshapes space**. Multiplying a vector by a matrix transforms that vector.

| Matrix | What it does |
|---|---|
| `[[2, 0], [0, 2]]` | Scales everything by 2 |
| `[[1, 0], [0, -1]]` | Flips over the x-axis |
| `[[cos θ, -sin θ], [sin θ, cos θ]]` | Rotates by θ |
| `[[1, 1], [0, 1]]` | Shears (slants) |
| `[[1, 0], [0, 0]]` | Squashes onto the x-axis (loses information) |

### Where the columns go

The columns of a matrix tell you where the basis vectors `(1,0)` and `(0,1)` land. Once you know that, you know what happens to every vector.

```python
M = np.array([[2, 0],
              [0, 3]])
print(M @ np.array([1, 0]))   # [2 0]   first column
print(M @ np.array([0, 1]))   # [0 3]   second column
```

### Live example: rotate and scale a square

```python
square = np.array([[0, 1, 1, 0, 0],
                   [0, 0, 1, 1, 0]])        # 2 x 5: x row, y row

theta = np.pi / 6                            # 30 degrees
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
S = np.array([[1.5, 0],
              [0,   1.0]])
H = np.array([[1, 0.5],
              [0, 1]])

fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
for ax, (name, M) in zip(axes, [("original", np.eye(2)), ("rotate 30°", R),
                                 ("stretch x1.5", S), ("shear", H)]):
    pts = M @ square
    ax.plot(pts[0], pts[1], "o-")
    ax.set_title(name)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_xlim(-1, 2.5)
    ax.set_ylim(-1, 2.5)
plt.tight_layout()
plt.show()
```

### Composing transformations

Doing rotation then stretch is one combined matrix: `S @ R`. The order matters (rightmost acts first).

```python
combined = S @ R
print(combined @ np.array([1, 0]))   # same as S @ (R @ [1, 0])
```

Stacking neural network layers is composing transformations (with non-linear activations in between).

---

## 8. Systems of linear equations 🟡

```text
2x +  y = 5
 x + 3y = 10
```

Write it as `A @ x = b`:

```python
A = np.array([[2, 1],
              [1, 3]])
b = np.array([5, 10])

solution = np.linalg.solve(A, b)
print(solution)              # [1. 3.]   → x = 1, y = 3
print(A @ solution)          # [ 5. 10.] check
```

### Three possible outcomes

| Case | Meaning | Picture (2 equations) |
|---|---|---|
| **One solution** | Rows are independent | Two lines cross at a point |
| **No solution** | Equations contradict | Parallel lines |
| **Infinite solutions** | Equations repeat each other | The same line |

### Why this matters in ML

Linear regression solves `X @ w ≈ y`. When it has no exact solution (more data than unknowns), you find the best approximate one, the **least squares** solution:

```python
rng = np.random.default_rng(0)
X = np.column_stack([np.ones(50), rng.uniform(0, 10, 50)])   # bias column + one feature
true_w = np.array([2.0, 3.0])
y = X @ true_w + rng.normal(0, 1, 50)

w_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
print(w_hat)          # close to [2, 3]
```

You will derive the formula `w = (XᵀX)⁻¹ Xᵀ y` in Month 3.

---

## 9. Rank, independence, span, basis 🟡

### Linear independence

A set of vectors is **independent** if none of them can be built from the others.

- `[1, 0]` and `[0, 1]` are independent.
- `[1, 2]` and `[2, 4]` are **dependent** (the second is 2× the first).

### Span

The **span** of some vectors is everything you can reach with linear combinations of them.

- Span of `[1, 0]` and `[0, 1]` = the whole plane.
- Span of `[1, 2]` alone = just the line through `(1, 2)`.

### Basis

A **basis** is a minimal set of independent vectors that spans a space. The standard basis for 2D is `[1,0]` and `[0,1]`. Any vector is a unique combination of basis vectors.

### Rank

**Rank** = the number of independent rows (or columns) in a matrix = how many dimensions of information it really holds.

```python
A = np.array([[1, 2, 3],
              [2, 4, 6],      # 2 * row 1
              [1, 0, 1]])
print(np.linalg.matrix_rank(A))    # 2   (only 2 independent rows)
```

| Rank vs size | Meaning |
|---|---|
| **Full rank** | Rank equals the smaller dimension. Nothing is redundant |
| **Rank-deficient** | Some rows/columns are redundant, so no inverse |

### Why this matters in ML

- **Redundant features** (height in cm and in inches) make `XᵀX` singular, so linear regression becomes unstable.
- **Low-rank structure** means data can be compressed. That is the idea behind SVD, PCA and LoRA (Month 9).

---

## 10. Determinant 🟡

The **determinant** is one number that says how much a matrix **scales area (or volume)**.

| Determinant | Meaning |
|---|---|
| `\|det\| = 2` | Areas double |
| `\|det\| = 0.5` | Areas halve |
| `det = 0` | Space is flattened, **no inverse** |
| `det < 0` | Orientation flips (a mirror) |

```python
print(np.linalg.det(np.array([[2, 0], [0, 3]])))    # 6.0   area x6
print(np.linalg.det(np.array([[1, 2], [2, 4]])))    # 0.0   squashed to a line
```

2×2 formula: `det([[a, b], [c, d]]) = ad − bc`.

You mostly need to know: **zero determinant means not invertible.**

---

## 11. Orthogonality and projections 🟡

### Orthogonal

Two vectors are **orthogonal** (perpendicular) when their dot product is 0.

```python
print(np.array([1, 2]) @ np.array([2, -1]))   # 0 → orthogonal
```

An **orthonormal** set: all vectors have length 1 and are mutually orthogonal. Orthonormal bases are easy to work with, and PCA components are orthogonal.

### Projection

Projecting `b` onto `a` finds the part of `b` that lies along `a`.

```text
proj_a(b) = ( (a · b) / (a · a) ) * a
```

```python
a = np.array([1, 0])
b = np.array([3, 4])
proj = (a @ b) / (a @ a) * a
print(proj)            # [3. 0.]    the "shadow" of b on the x-axis
print(b - proj)        # [0. 4.]    the leftover, orthogonal to a
```

### Why it matters

- **Least squares** finds the projection of `y` onto the space spanned by your features.
- **PCA** projects data onto a few important directions.
- **Orthogonal weights** can stabilize deep network training.

---

## 12. Eigenvalues and eigenvectors 🔴

### The idea in one sentence

For most vectors, a matrix changes **both length and direction**. For special vectors (**eigenvectors**), the matrix only **stretches or shrinks** them. The stretch factor is the **eigenvalue**.

```text
A @ v = λ * v
        ↑
   v keeps its direction, scaled by λ (lambda)
```

### Tiny example

`A = [[2, 0], [0, 3]]` stretches x by 2 and y by 3.

- `v = [1, 0]` → `A @ v = [2, 0] = 2 * v`. Eigenvalue **2**.
- `v = [0, 1]` → `A @ v = [0, 3] = 3 * v`. Eigenvalue **3**.

### A less obvious example

```python
A = np.array([[2, 1],
              [1, 2]])
values, vectors = np.linalg.eig(A)
print(values)      # [3. 1.]
print(vectors)     # columns are eigenvectors, about [0.707, 0.707] and [-0.707, 0.707]
```

Check the first one: `A @ [1, 1] = [3, 3] = 3 * [1, 1]`. So `[1, 1]` is an eigenvector with eigenvalue 3.

```python
v = vectors[:, 0]
print(A @ v)          # equals values[0] * v
print(values[0] * v)
```

By hand: solve `det(A − λI) = 0`. For this `A`, `(2 − λ)² − 1 = 0`, so `λ = 3` or `λ = 1`.

### Symmetric matrices are friendly

If `A = Aᵀ` (like a **covariance matrix**), then:

- eigenvalues are real numbers,
- eigenvectors are orthogonal,
- use `np.linalg.eigh` (faster and more accurate for this case).

```python
vals, vecs = np.linalg.eigh(A)
print(vals)     # [1. 3.]   sorted ascending
```

### What eigenvalues tell you

| Eigenvalue | Meaning |
|---|---|
| Large | The matrix stretches strongly along that direction |
| Between −1 and 1 | Shrinks along that direction |
| Zero | Collapses that direction (no inverse) |
| Negative | Flips the direction |

Useful facts: `sum of eigenvalues = trace`, `product of eigenvalues = determinant`.

### Live example: the main direction of a cloud of points (PCA preview)

```python
rng = np.random.default_rng(1)
x = rng.normal(0, 3, 300)
y = 0.8 * x + rng.normal(0, 1, 300)          # y mostly follows x
data = np.column_stack([x, y])
data = data - data.mean(axis=0)              # center it

cov = np.cov(data.T)                         # 2x2 covariance matrix
vals, vecs = np.linalg.eigh(cov)
print("eigenvalues:", vals)                  # small and large variance
main_dir = vecs[:, -1]                       # eigenvector of the largest eigenvalue
print("main direction:", main_dir)           # about [0.74, 0.67]; the signs may be flipped, which is the same line

plt.scatter(data[:, 0], data[:, 1], alpha=0.4)
plt.plot([-main_dir[0] * 10, main_dir[0] * 10],
         [-main_dir[1] * 10, main_dir[1] * 10], "r-", lw=2, label="main direction")
plt.axis("equal"); plt.legend(); plt.grid(True); plt.show()
```

The **eigenvector with the largest eigenvalue of the covariance matrix** points along the direction where the data varies most. That is **PCA**, and you will build it in Month 4.

### Other places eigenvectors appear

- Google's original **PageRank** (eigenvector of the web link matrix).
- Stability of training dynamics.
- Spectral clustering and graph methods.

---

## 13. Singular Value Decomposition (SVD) 🔴

### The idea

**Any** matrix (even a non-square one) can be written as three simple pieces:

```text
A  =  U  @  Σ  @  Vᵀ
      │     │     └ rotation / reflection (input side)
      │     └────── stretching along axes (singular values, biggest first)
      └──────────── rotation / reflection (output side)
```

- `Σ` (sigma) is diagonal with **singular values** `σ1 ≥ σ2 ≥ ... ≥ 0`.
- Big singular values = important structure. Tiny ones = fine detail or noise.

### In NumPy

```python
A = np.array([[3, 1, 1],
              [-1, 3, 1]])

U, s, Vt = np.linalg.svd(A, full_matrices=False)
print(U.shape, s.shape, Vt.shape)    # (2, 2) (2,) (2, 3)
print(s)                             # about [3.464 3.162]

A_rebuilt = U @ np.diag(s) @ Vt
print(np.allclose(A, A_rebuilt))     # True
```

### The key use: low-rank approximation

Keep only the top `k` singular values to get the **best rank-`k` approximation** of `A`:

```text
A ≈ U[:, :k] @ diag(s[:k]) @ Vt[:k, :]
```

This needs far fewer numbers than the full matrix when `k` is small.

| Matrix size | Full storage | Rank-k storage |
|---|---|---|
| 1000 × 1000 | 1,000,000 | `k × (1000 + 1000 + 1)` = about 2,000·k |
| with k = 20 | 1,000,000 | about 40,000 (25× smaller) |

### Link to other topics

| Topic | Connection |
|---|---|
| **PCA** | PCA is SVD of the centered data matrix |
| **Recommenders** | Factor the user-item matrix into low-rank pieces |
| **Noise removal** | Drop small singular values |
| **LoRA fine-tuning (Month 9)** | Update a big weight matrix with a low-rank change |
| **Latent semantic analysis** | SVD on a word-document matrix |

### SVD vs eigendecomposition

| | Eigendecomposition | SVD |
|---|---|---|
| Works on | Square matrices (with conditions) | **Any** matrix |
| Pieces | `A = Q Λ Q⁻¹` | `A = U Σ Vᵀ` |
| Values | May be negative or complex | Always real and ≥ 0 |

Relation: the singular values of `A` are the square roots of the eigenvalues of `AᵀA`.

```python
vals = np.linalg.eigvalsh(A.T @ A)
print(np.sqrt(np.sort(vals)[::-1][:2]))   # same as s
```

---

## 14. Other decompositions 🟢

Awareness only.

| Name | Form | Used for |
|---|---|---|
| **LU** | `A = L @ U` | Solving equations fast |
| **QR** | `A = Q @ R` (Q orthonormal) | Least squares, stable algorithms |
| **Cholesky** | `A = L @ Lᵀ` | Symmetric positive-definite matrices (covariance), sampling from Gaussians |

---

## 15. Deliverable: image compression with SVD

**Notebook title:** *Image compression with SVD.*

Goal: compress an image by keeping only its top singular values, then measure how much space you save and how much quality you lose.

### Step 1: get an image

Option A, use a synthetic image so no download is needed:

```python
import numpy as np
import matplotlib.pyplot as plt

h, w = 200, 300
y, x = np.mgrid[0:h, 0:w]

img = (
    0.5 + 0.3 * np.sin(x / 25) * np.cos(y / 30)          # smooth waves
    + 0.2 * ((x - 150) ** 2 + (y - 100) ** 2 < 50 ** 2)   # a bright disc
)
img[:, 220:230] = 1.0                                     # a vertical stripe
img = np.clip(img, 0, 1)

plt.imshow(img, cmap="gray"); plt.title("Original"); plt.axis("off"); plt.show()
```

Option B, use your own photo (better for the report):

```python
import matplotlib.image as mpimg
raw = mpimg.imread("my_photo.jpg")           # shape (H, W, 3), values 0-255 or 0-1
img = raw.mean(axis=2)                       # make it grayscale
img = img / img.max()
```

### Step 2: compute the SVD

```python
U, s, Vt = np.linalg.svd(img, full_matrices=False)
print(U.shape, s.shape, Vt.shape)
```

### Step 3: look at the singular values

```python
plt.figure(figsize=(10, 3.5))
plt.subplot(1, 2, 1)
plt.plot(s)
plt.title("Singular values"); plt.xlabel("index"); plt.ylabel("value")
plt.subplot(1, 2, 2)
plt.plot(np.cumsum(s**2) / np.sum(s**2))
plt.title("Cumulative energy"); plt.xlabel("k"); plt.ylabel("fraction kept")
plt.grid(True)
plt.tight_layout(); plt.show()
```

The curve drops fast, so a small `k` already keeps most of the picture.

### Step 4: reconstruct with different `k`

```python
def reconstruct(U, s, Vt, k):
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

ks = [1, 5, 20, 50, 100]
fig, axes = plt.subplots(1, len(ks) + 1, figsize=(16, 3.2))
axes[0].imshow(img, cmap="gray"); axes[0].set_title("original"); axes[0].axis("off")
for ax, k in zip(axes[1:], ks):
    ax.imshow(np.clip(reconstruct(U, s, Vt, k), 0, 1), cmap="gray")
    ax.set_title(f"k = {k}"); ax.axis("off")
plt.tight_layout(); plt.show()
```

### Step 5: measure size and error

```python
h, w = img.shape
full = h * w

print(f"{'k':>4} {'numbers stored':>15} {'compression':>12} {'error (RMSE)':>13} {'energy kept':>12}")
for k in [1, 5, 10, 20, 50, 100]:
    approx = reconstruct(U, s, Vt, k)
    stored = k * (h + w + 1)
    rmse = np.sqrt(np.mean((img - approx) ** 2))
    energy = np.sum(s[:k] ** 2) / np.sum(s ** 2)
    print(f"{k:>4} {stored:>15,} {full / stored:>11.1f}x {rmse:>13.4f} {energy:>11.1%}")
```

### Step 6: check against theory

The reconstruction error for rank `k` equals the energy in the dropped singular values (this is the Eckart–Young theorem):

```python
k = 20
approx = reconstruct(U, s, Vt, k)
err_direct = np.linalg.norm(img - approx)                 # Frobenius norm
err_theory = np.sqrt(np.sum(s[k:] ** 2))
print(err_direct, err_theory)                              # equal
assert np.isclose(err_direct, err_theory)
```

### Step 7: color images (optional extension)

Apply the same compression to each of the red, green and blue channels, then stack them.

```python
def compress_channel(ch, k):
    U, s, Vt = np.linalg.svd(ch, full_matrices=False)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

# rgb = mpimg.imread("my_photo.jpg") / 255.0
# out = np.stack([compress_channel(rgb[:, :, c], 30) for c in range(3)], axis=2)
# plt.imshow(np.clip(out, 0, 1)); plt.show()
```

### Step 8: conclusion cell (write in your own words)

Answer these:

1. What `k` gave a picture that looks "good enough"? What compression ratio is that?
2. Why do the singular values drop so quickly?
3. Which images compress well (smooth, simple) and which do not (noise, fine texture)?
4. How does this connect to PCA and LoRA?

### Deliverable checklist

- [ ] Original image shown, grayscale.
- [ ] Singular value plot and cumulative energy plot.
- [ ] Reconstructions for at least 5 values of `k`.
- [ ] A table of size, compression, and error.
- [ ] Theory check passes with `assert`.
- [ ] Short written conclusion.
- [ ] Pushed to GitHub.

---

## 16. Exercises

1. Compute `[2, -1, 4] · [3, 0, 1]` by hand and with NumPy.
2. Find the L1, L2 and L∞ norms of `[1, -2, 2]`.
3. Find the cosine similarity of `[1, 1]` and `[1, 0]`. What angle is that?
4. Multiply `[[1, 2], [0, 1]] @ [[3, 0], [1, 2]]` by hand. Check with NumPy.
5. Find the inverse of `[[2, 1], [5, 3]]` by hand using the 2×2 formula.
6. Is `[[1, 2], [3, 6]]` invertible? Explain with the determinant.
7. Solve `x + 2y = 4` and `3x − y = 5` with `np.linalg.solve`.
8. What is the rank of `[[1, 2], [2, 4], [3, 6]]`?
9. Project `[2, 3]` onto `[1, 1]`.
10. Find the eigenvalues of `[[4, 1], [2, 3]]` by solving `det(A − λI) = 0`. Verify with NumPy.
11. Show with code that `A @ B ≠ B @ A` for two random 3×3 matrices.
12. Write a function `top_k_approx(A, k)` that returns the rank-`k` SVD approximation.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | `2*3 + (-1)*0 + 4*1 = 10` |
| 2 | L1 = 5, L2 = 3, L∞ = 2 |
| 3 | `1 / sqrt(2) ≈ 0.707` → 45° |
| 4 | `[[5, 4], [1, 2]]` |
| 5 | `det = 1`, inverse `[[3, -1], [-5, 2]]` |
| 6 | No. `det = 6 − 6 = 0` |
| 7 | `x = 2, y = 1` |
| 8 | 1 |
| 9 | `[2.5, 2.5]` |
| 10 | `λ = 5` and `λ = 2` |

---

## 17. Common mistakes

| Mistake | Fix |
|---|---|
| Using `*` instead of `@` | `*` is element-wise. `@` is matrix multiplication |
| Shape mismatch `(2,3) @ (2,3)` | Inner sizes must match. Transpose one of them |
| Computing `np.linalg.inv(A) @ b` | Use `np.linalg.solve(A, b)` |
| Using `eig` on a symmetric matrix | Use `eigh` (real, sorted, stable) |
| Expecting `eig` vectors as rows | They are the **columns** of the returned matrix |
| Comparing floats with `==` | Use `np.allclose` |
| Forgetting to center data before PCA/SVD | Subtract the column mean first |
| Forgetting that `A @ B ≠ B @ A` | Order matters |
| Treating shape `(n,)` as a column vector | Use `reshape(-1, 1)` when you need one |

---

## 18. Self-check

- [ ] I can explain scalar, vector, matrix and tensor and give an AI example of each.
- [ ] I can compute and interpret a dot product and cosine similarity.
- [ ] I know L1 and L2 norms and where regularization uses them.
- [ ] I can multiply matrices by hand and check shapes.
- [ ] I can describe a matrix as a transformation of space.
- [ ] I can solve `Ax = b` with NumPy.
- [ ] I can explain rank, independence, span and basis in plain words.
- [ ] I know that determinant 0 means no inverse.
- [ ] I can explain what an eigenvector and eigenvalue are.
- [ ] I can write `A = U Σ Vᵀ` and explain truncated SVD.
- [ ] My image compression notebook is on GitHub.

### Quick quiz

1. What is the shape of `(5, 3) @ (3, 2)`? **(5, 2)**
2. What does a dot product of 0 mean? **The vectors are perpendicular.**
3. Why can a matrix with determinant 0 not be inverted? **It flattens space, so information is lost.**
4. What does the largest eigenvalue of a covariance matrix tell you? **How much variance lies along its eigenvector direction.**
5. Why does truncated SVD compress an image? **Small singular values carry little detail, so dropping them keeps most of the image with far fewer numbers.**

### 🎥 Parallel watching

3Blue1Brown, *Essence of Linear Algebra*, episodes 7–16 (determinant, inverse, eigenvectors).

[⬅ Month 1 Week 4](../month-01/week-04-pandas-and-plotting.md) · [Month 2 index](README.md) · [Next: Week 6 ➡](week-06-calculus.md)
