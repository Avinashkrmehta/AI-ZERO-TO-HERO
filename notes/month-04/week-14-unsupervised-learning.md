# Week 14: Unsupervised Learning (Clustering, PCA, Anomaly Detection)

[⬅ Week 13](week-13-more-algorithms.md) · [Month 4 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 15 ➡](week-15-feature-engineering-and-pipelines.md)

> **Goal of this week:** find structure in data that has no labels: groups (clustering), the main directions of variation (PCA), and unusual points (anomaly detection). You build k-means and PCA from scratch.
> **Time:** 10–14 hours · **Deliverable:** `kmeans.py`, `pca.py` and a notebook that clusters a real dataset.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [What unsupervised learning is for](#1-what-unsupervised-learning-is-for)
2. [k-means clustering](#2-k-means-clustering-)
3. [k-means from scratch](#3-k-means-from-scratch-)
4. [Choosing k: elbow and silhouette](#4-choosing-k-elbow-and-silhouette-)
5. [Limits of k-means](#5-limits-of-k-means-)
6. [Hierarchical clustering](#6-hierarchical-clustering-)
7. [DBSCAN: clusters of any shape](#7-dbscan-clusters-of-any-shape-)
8. [Gaussian mixture models and EM](#8-gaussian-mixture-models-and-em-)
9. [Evaluating clusters](#9-evaluating-clusters-)
10. [PCA: the idea](#10-pca-the-idea-)
11. [PCA from scratch (via SVD)](#11-pca-from-scratch-via-svd-)
12. [How many components?](#12-how-many-components-)
13. [Uses and pitfalls of PCA](#13-uses-and-pitfalls-of-pca-)
14. [t-SNE and UMAP for visualization](#14-t-sne-and-umap-for-visualization-)
15. [Anomaly detection: Isolation Forest](#15-anomaly-detection-isolation-forest-)
16. [Association rules (awareness)](#16-association-rules-)
17. [Deliverable: `kmeans.py`, `pca.py` and a clustering notebook](#17-deliverable-kmeanspy-pcapy-and-a-clustering-notebook)
18. [Exercises](#18-exercises)
19. [Common mistakes](#19-common-mistakes)
20. [Self-check](#20-self-check)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
```

---

## 1. What unsupervised learning is for

There is **no target column**. The goal is to discover structure.

| Task | Question | Examples |
|---|---|---|
| **Clustering** | Which items belong together? | Customer segments, grouping news articles, image color palettes |
| **Dimensionality reduction** | Can I describe the data with fewer numbers? | Visualizing 64-dimensional data in 2D, compressing features, removing noise |
| **Anomaly detection** | Which items are unusual? | Fraud, faulty sensors, network intrusion |
| **Association rules** | Which items occur together? | "People who buy bread also buy butter" |
| **Density estimation** | How likely is this point? | Generating data, spotting outliers |

### The catch

There is no "correct answer" to score against, so evaluation is harder. You judge results with internal metrics, with domain knowledge, and by whether they help a downstream task.

---

## 2. k-means clustering 🔴

### The idea

Split the data into `k` groups so each point is close to the **center (centroid)** of its group.

### The algorithm (Lloyd's algorithm)

```text
1. Pick k starting centroids (random points from the data).
2. Assign:  put each point in the cluster of its nearest centroid.
3. Update:  move each centroid to the mean of its assigned points.
4. Repeat 2–3 until the assignments stop changing.
```

```text
 step 1            step 2 (assign)       step 3 (update)
  ×   ○ ○          ×   ●●              ●●  ×
 ○ ○     ○ ○      ●●     ▲▲           ●●      ▲▲
       ×              ×  ▲ ▲                 ▲×▲
```

### What it minimizes

**Inertia** (within-cluster sum of squares):

```text
inertia = Σ over all points of ‖point − its centroid‖²
```

Each assign step and each update step can only lower inertia, so the algorithm always converges, though possibly to a **local** minimum that depends on the starting centroids.

### Fixes for bad starts

| Fix | Detail |
|---|---|
| **k-means++** initialization | Spread the starting centroids apart. scikit-learn's default |
| **Several restarts** (`n_init`) | Run several times and keep the lowest inertia |

### In scikit-learn

```python
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

Xb, yb = make_blobs(n_samples=500, centers=4, cluster_std=1.0, random_state=42)
km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(Xb)
print(km.inertia_)              # about 948.9
print(km.cluster_centers_)
labels = km.labels_             # cluster id for every point
```

> **Scale features first.** k-means uses distances, so a feature in thousands dominates one in fractions (same lesson as k-NN in Week 13).

---

## 3. k-means from scratch 🔴

```python
class KMeansScratch:
    def __init__(self, k=3, n_iter=100, n_init=10, seed=0):
        self.k, self.n_iter, self.n_init, self.seed = k, n_iter, n_init, seed

    def _run_once(self, X, rng):
        centers = X[rng.choice(len(X), self.k, replace=False)]          # random start
        for _ in range(self.n_iter):
            dist = ((X[:, None, :] - centers[None]) ** 2).sum(axis=2)  # (n, k) squared distances
            labels = dist.argmin(axis=1)                                # assign
            new_centers = np.array([
                X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]   # keep empty clusters in place
                for j in range(self.k)
            ])                                                          # update
            if np.allclose(new_centers, centers):
                break
            centers = new_centers
        inertia = ((X - centers[labels]) ** 2).sum()
        return centers, labels, inertia

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.seed)
        runs = [self._run_once(X, rng) for _ in range(self.n_init)]
        self.cluster_centers_, self.labels_, self.inertia_ = min(runs, key=lambda r: r[2])
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return ((X[:, None, :] - self.cluster_centers_[None]) ** 2).sum(axis=2).argmin(axis=1)
```

Check it:

```python
from sklearn.metrics import adjusted_rand_score
mine = KMeansScratch(k=4).fit(Xb)
print(round(mine.inertia_, 2))                    # 948.89, same as scikit-learn
print(adjusted_rand_score(yb, mine.labels_))      # 1.0: it recovered the true groups perfectly
```

Cluster numbers are arbitrary (your "cluster 0" might be scikit-learn's "cluster 2"), so compare clusterings with the **adjusted Rand index** (ARI), which ignores label names.

---

## 4. Choosing k: elbow and silhouette 🔴

k-means needs `k` in advance. Two common tools:

### Elbow method

Plot inertia against `k`. Inertia always drops as `k` grows (with `k = n` it is 0). Look for the **elbow**, where the drop suddenly slows.

### Silhouette score

For each point:

```text
a = mean distance to the other points in its own cluster
b = mean distance to the points in the nearest other cluster
silhouette = (b − a) / max(a, b)         ranges from −1 to 1
```

| Silhouette | Meaning |
|---|---|
| Near 1 | Well inside its cluster, far from others |
| Near 0 | On the border between clusters |
| Negative | Probably in the wrong cluster |

Average over all points and pick the `k` with the highest value.

### On the 4-blob data

| k | Inertia | Silhouette |
|:-:|:-:|:-:|
| 2 | 15737 | 0.596 |
| 3 | 3426 | 0.761 |
| **4** | **949** | **0.791** |
| 5 | 856 | 0.665 |
| 6 | 769 | 0.561 |
| 7 | 681 | 0.442 |

Inertia drops sharply up to `k = 4` and then flattens (the elbow), and silhouette peaks at 4. Both agree with the true number of blobs.

```python
from sklearn.metrics import silhouette_score
ks = range(2, 8)
inertias, sils = [], []
for k in ks:
    km = KMeans(k, n_init=10, random_state=0).fit(Xb)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(Xb, km.labels_))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(ks, inertias, "o-"); ax[0].set_title("Elbow"); ax[0].set_xlabel("k")
ax[1].plot(ks, sils, "o-"); ax[1].set_title("Silhouette"); ax[1].set_xlabel("k")
plt.show()
```

On real data the elbow is often unclear. Combine these numbers with what the clusters **mean** for the business.

---

## 5. Limits of k-means 🔴

k-means assumes clusters are **round blobs of similar size**, because every point goes to the nearest center.

| Data | k-means result |
|---|---|
| Round, similar-size blobs | ✅ Great |
| Elongated or curved clusters (moons, rings) | ❌ Cuts them in the wrong place |
| Very different cluster sizes or densities | ❌ Splits big clusters, merges small ones |
| Outliers | ❌ Pull centroids away (means are sensitive) |
| Categorical data | ❌ Means don't make sense. Use k-modes |

Two interleaving moons, clustered with `k = 2`: ARI **0.23**. k-means slices them with a straight line.

The next three methods handle these cases.

---

## 6. Hierarchical clustering 🟡

### Agglomerative (bottom up)

```text
1. Start with every point as its own cluster.
2. Merge the two closest clusters.
3. Repeat until one cluster remains.
```

The merge history forms a tree called a **dendrogram**. Cut it at any height to get any number of clusters.

```text
height
  │        ┌──────┴──────┐
  │     ┌──┴──┐        ┌─┴─┐
  │    ┌┴┐   ┌┴┐      ┌┴┐  │
  └── A B   C D      E F  G
```

### Linkage: how "distance between clusters" is defined

| Linkage | Distance between two clusters | Behavior |
|---|---|---|
| **Single** | Closest pair of points | Follows chains, finds curved shapes, sensitive to noise |
| **Complete** | Farthest pair | Compact clusters |
| **Average** | Average over all pairs | In between |
| **Ward** | Increase in within-cluster variance | Round clusters, similar to k-means. The default |

On the moons data:

| Method | ARI |
|---|:-:|
| Agglomerative, Ward linkage | 0.40 |
| **Agglomerative, single linkage** | **1.00** |

```python
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_moons
Xm, ym = make_moons(300, noise=0.07, random_state=0)
labels = AgglomerativeClustering(n_clusters=2, linkage="single").fit_predict(Xm)
```

Draw a dendrogram with SciPy:

```python
from scipy.cluster.hierarchy import linkage, dendrogram
Z = linkage(Xb[:50], method="ward")
dendrogram(Z); plt.title("Dendrogram (first 50 points)"); plt.show()
```

Cost: at least `n²` memory, so it suits thousands of points, not millions.

---

## 7. DBSCAN: clusters of any shape 🟡

**DBSCAN** (Density-Based Spatial Clustering of Applications with Noise) finds **dense regions** separated by sparse ones.

| Parameter | Meaning |
|---|---|
| `eps` | Radius of a point's neighborhood |
| `min_samples` | Minimum neighbors to count as a dense "core" point |

```text
core point   : has ≥ min_samples points within eps
border point : within eps of a core point, but not core itself
noise        : neither → label −1
```

Clusters grow by connecting core points that are within `eps` of each other.

| ✅ Strengths | ❌ Weaknesses |
|---|---|
| No need to choose `k` | Must choose `eps` and `min_samples` |
| Finds any shape | Struggles when clusters have very different densities |
| Labels outliers as noise (−1) | Distances get less useful in high dimensions |

On the moons data, DBSCAN with `eps = 0.2`, `min_samples = 5` found exactly **2 clusters, 0 noise points, ARI 1.00**.

```python
from sklearn.cluster import DBSCAN
db = DBSCAN(eps=0.2, min_samples=5).fit(Xm)
print(set(db.labels_))          # {0, 1}  (−1 would mean noise)
```

### Choosing `eps`

Plot each point's distance to its `min_samples`-th nearest neighbor, sorted. Pick `eps` near the "knee" where the curve bends upward.

```python
from sklearn.neighbors import NearestNeighbors
dist, _ = NearestNeighbors(n_neighbors=5).fit(Xm).kneighbors(Xm)
plt.plot(np.sort(dist[:, -1])); plt.ylabel("distance to 5th neighbor"); plt.show()
```

**HDBSCAN** (`sklearn.cluster.HDBSCAN`) is a newer variant that handles varying densities and needs only `min_cluster_size`.

---

## 8. Gaussian mixture models and EM 🟡

### The idea

Assume the data was generated by a **mix of several Gaussian (bell-shaped) distributions** (Month 2). Each cluster is one Gaussian with its own mean, covariance (shape) and weight.

| | k-means | Gaussian mixture (GMM) |
|---|---|---|
| Assignment | **Hard**: each point in exactly one cluster | **Soft**: a probability for each cluster |
| Cluster shape | Round | Ellipses of any orientation and size |
| Output | Labels | Labels **and** probabilities |
| Training | Lloyd's algorithm | **EM** algorithm |

### The EM algorithm (Expectation–Maximization)

```text
E-step: given the current Gaussians, compute each point's probability of belonging to each one
M-step: given those probabilities, re-estimate each Gaussian's mean, covariance and weight
repeat until the log-likelihood stops improving
```

k-means is a special case of EM with hard assignments and round, equal clusters.

```python
from sklearn.mixture import GaussianMixture
gm = GaussianMixture(n_components=4, random_state=0).fit(Xb)
print(gm.predict(Xb[:3]))                   # hard labels
print(gm.predict_proba(Xb[:1]).round(3))    # [[0. 0. 0. 1.]]  very confident for this point
```

### Choosing the number of components: BIC

BIC (Bayesian Information Criterion) rewards fit and penalizes complexity. **Lower is better.**

| Components | 2 | 3 | **4** | 5 | 6 |
|---|:-:|:-:|:-:|:-:|:-:|
| BIC | 5350 | 4567 | **4305** | 4335 | 4363 |

BIC picks 4, the true number.

GMMs are also **density estimators**: `gm.score_samples(X)` gives each point's log-likelihood, and very low values flag outliers.

---

## 9. Evaluating clusters 🟡

| Situation | Metric | Notes |
|---|---|---|
| No labels (the normal case) | **Silhouette**, Davies–Bouldin (lower is better), Calinski–Harabasz (higher is better) | Favor round, well-separated clusters |
| You have true labels for checking | **Adjusted Rand Index** (ARI), normalized mutual information (NMI) | 1 = perfect, ~0 = random. Label names don't matter |
| Business use | Are the segments **useful and stable**? | The most important test |

### Interpreting clusters

After clustering, describe each cluster in plain words:

```python
df = pd.DataFrame(Xb, columns=["f1", "f2"])
df["cluster"] = km.labels_
print(df.groupby("cluster").agg(["mean", "count"]).round(2))
```

For customer data that might read: *"Cluster 2: young, frequent, low spend per visit."*

**Stability check:** rerun with different seeds or on a bootstrap sample. If the clusters change a lot, don't build decisions on them.

> Clustering **always** returns clusters, even on random noise. Check that the structure is real.

---

## 10. PCA: the idea 🔴

**Principal Component Analysis** finds new axes (directions) that capture as much of the data's spread (variance) as possible.

```text
          ╱ PC1 (most variance)
     • • ╱•
   •  •╱ •  •
  •  ╱• •  •         PC2 is at 90° to PC1 and captures what is left
   ╱ •  •
```

- **PC1:** the direction of greatest variance.
- **PC2:** the direction of greatest remaining variance, perpendicular to PC1.
- And so on, one component per original feature.

Keep only the first few components to get a compressed version of the data that preserves most of the information.

### Connection to Month 2

- The principal components are the **eigenvectors of the covariance matrix**, and their eigenvalues are the variances along them (Week 5, section 12).
- Equivalently, they are the right singular vectors from the **SVD of the centered data** (Week 5, section 13). SVD is the numerically stable way to compute PCA.

### The steps

```text
1. Center the data (subtract each column's mean). Usually also scale it.
2. Compute the SVD:  X_centered = U · S · Vᵀ
3. Components = rows of Vᵀ.  Variance of component i = Sᵢ² / (n − 1)
4. Project:  X_reduced = X_centered · Vᵀ[:k].T
```

---

## 11. PCA from scratch (via SVD) 🔴

```python
class PCAScratch:
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vt[:self.n_components]
        variance = S ** 2 / (len(X) - 1)
        self.explained_variance_ = variance[:self.n_components]
        self.explained_variance_ratio_ = (variance / variance.sum())[:self.n_components]
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_          # back to the original space (approximately)

    def fit_transform(self, X):
        return self.fit(X).transform(X)
```

Check on the iris data (scaled):

```python
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

X_iris, y_iris = load_iris(return_X_y=True)
Xs = StandardScaler().fit_transform(X_iris)

mine = PCAScratch(4).fit(Xs)
sk = PCA(4).fit(Xs)
print(mine.explained_variance_ratio_.round(4))     # [0.7296 0.2285 0.0367 0.0052]
print(sk.explained_variance_ratio_.round(4))       # identical
```

The first two components hold **95.8%** of iris's variance, so a 2D plot shows almost everything:

```python
Z = mine.transform(Xs)[:, :2]
plt.scatter(Z[:, 0], Z[:, 1], c=y_iris, cmap="viridis")
plt.xlabel("PC1 (73%)"); plt.ylabel("PC2 (23%)"); plt.title("Iris in 2D"); plt.show()
```

Component **signs are arbitrary**: `v` and `−v` describe the same direction. Your components may be flipped compared with scikit-learn's, and that is fine.

---

## 12. How many components? 🟡

| Rule | How |
|---|---|
| **Explained variance threshold** | Keep enough components for 90–95% of the variance |
| **Scree plot elbow** | Plot the variance of each component; keep those before the curve flattens |
| **Downstream performance** | Pick `k` by cross-validating the model that uses the components |
| Visualization | 2 or 3 |

On the handwritten digits dataset (64 pixel features):

| Components | Variance kept |
|:-:|:-:|
| 2 | 28.5% |
| 21 | 90% |
| 29 | 95% |

```python
from sklearn.datasets import load_digits
X_dig, y_dig = load_digits(return_X_y=True)
cum = np.cumsum(PCA().fit(X_dig).explained_variance_ratio_)
plt.plot(range(1, 65), cum); plt.axhline(0.95, color="r", ls="--")
plt.xlabel("components"); plt.ylabel("cumulative variance"); plt.show()

pca95 = PCA(n_components=0.95).fit(X_dig)   # a float asks for "enough components for 95%"
print(pca95.n_components_)                    # 29
```

29 numbers instead of 64 keep 95% of the variance.

---

## 13. Uses and pitfalls of PCA 🟡

### Uses

| Use | Detail |
|---|---|
| **Visualization** | Plot high-dimensional data in 2D |
| **Compression** | Fewer features, less memory |
| **Speed** | Faster training for distance-based models (k-NN, SVM) |
| **Noise removal** | Drop low-variance components, then `inverse_transform` |
| **Fixing multicollinearity** | Components are uncorrelated |

### Pitfall 1: forgetting to scale

PCA chases variance, so features with big numbers dominate. On the `wine` dataset:

| PCA on | PC1's share of variance |
|---|:-:|
| Raw features | **99.8%** (one feature, proline, in the hundreds, swamps everything) |
| Standardized features | 36.2% (all features contribute) |

Scale first unless all features share the same unit (like pixels).

### Pitfall 2: leakage

Fit PCA on **training data only**, inside a pipeline:

```python
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
model = make_pipeline(StandardScaler(), PCA(n_components=0.95), LogisticRegression(max_iter=2000))
```

### Pitfall 3: PCA ignores the target

The direction of most variance isn't always the most useful one for prediction. A small-variance direction can carry the signal. Check model accuracy with and without PCA.

### Pitfall 4: interpretability

Each component mixes all the original features. `pca.components_` shows each feature's weight (loading), which can help you name a component ("overall size", "contrast").

### Linear only

PCA finds **flat** subspaces. For curved structure, use kernel PCA, t-SNE or UMAP for visualization, or autoencoders (Month 10).

---

## 14. t-SNE and UMAP for visualization 🟡

| Method | Keeps | Good for | Cautions |
|---|---|---|---|
| **PCA** | Global variance, linear | Fast first look, preprocessing | Misses curved structure |
| **t-SNE** | **Local neighborhoods** | Beautiful 2D cluster plots | Slow on big data; distances between clusters and cluster sizes are **not meaningful**; results change with `perplexity` and seed |
| **UMAP** | Local and some global structure | Faster, scales to big data | Same caution about distances; needs `pip install umap-learn` |

```python
from sklearn.manifold import TSNE
emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X_dig[:1000])
plt.scatter(emb[:, 0], emb[:, 1], c=y_dig[:1000], cmap="tab10", s=8)
plt.colorbar(label="digit"); plt.title("t-SNE of handwritten digits"); plt.show()
```

The ten digits appear as separate islands, even though t-SNE never saw the labels.

> Use t-SNE and UMAP **only for looking at data**. Don't feed t-SNE output into a model: it can't transform new points, and the coordinates have no stable meaning.

---

## 15. Anomaly detection: Isolation Forest 🟡

### The idea

Anomalies are **few and different**, so they are **easy to isolate**. Build random trees that split on random features at random thresholds. A normal point, deep inside a crowd, needs many splits to be isolated. An outlier needs only a few.

```text
average path length short  → anomaly
average path length long   → normal
```

```python
from sklearn.ensemble import IsolationForest
rng = np.random.default_rng(0)
normal = rng.normal(0, 1, (300, 2))
outliers = rng.uniform(-6, 6, (15, 2))
X_out = np.vstack([normal, outliers])

iso = IsolationForest(contamination=0.05, random_state=0).fit(X_out)
flags = iso.predict(X_out) == -1         # −1 = anomaly, 1 = normal
print(flags.sum(), flags[300:].sum())    # 16 flagged, 12 of the 15 real outliers caught
```

Some random "outliers" landed near the normal cloud, so they really aren't unusual. That's why 3 were missed.

### Anomaly detection methods

| Method | Idea |
|---|---|
| **z-score / IQR rules** | Single features: more than 3 std or beyond 1.5·IQR (Month 2) |
| **Isolation Forest** | Random splits isolate outliers quickly. Fast, a good default |
| **Local Outlier Factor** | Density much lower than the neighbors' |
| **One-class SVM** | Learns a boundary around normal data |
| **GMM / density** | Low likelihood = unusual |
| **Autoencoder reconstruction error** | Neural networks (Month 10) |

`contamination` is your guess of the anomaly fraction. It only sets the threshold. Use `iso.score_samples()` to rank points and choose your own cutoff.

If you have **some labeled frauds**, supervised learning (Week 15) usually beats unsupervised detection. Unsupervised methods shine when labels are rare or new kinds of anomalies keep appearing.

---

## 16. Association rules 🟢

**Market basket analysis** finds rules such as `{bread, butter} → {jam}`.

| Measure | Meaning |
|---|---|
| **Support** | How often the itemset appears in all baskets |
| **Confidence** | `P(jam \| bread and butter)` |
| **Lift** | Confidence divided by how common jam is overall. Above 1 means a real association |

Algorithms: **Apriori**, **FP-Growth** (`pip install mlxtend`). Used for product placement, bundles and simple recommendations.

---

## 17. Deliverable: `kmeans.py`, `pca.py` and a clustering notebook

### Files

```text
week14-unsupervised/
├── kmeans.py         ← KMeansScratch (section 3)
├── pca.py            ← PCAScratch (section 11)
├── clustering.ipynb
└── README.md
```

### Notebook outline

**1. Verify your code.**
- k-means on `make_blobs`: same inertia as scikit-learn, ARI 1.0.
- PCA on iris: same explained variance ratios as scikit-learn.

**2. Choose k.** Elbow and silhouette plots on blobs with 3, 4 and 6 centers. Do the methods agree?

**3. Where k-means fails.** On `make_moons` and `make_circles`, compare k-means, agglomerative (single and Ward), DBSCAN and GMM. Plot each result and report ARI in a table.

**4. PCA in depth.**
- Iris in 2D with PC1 and PC2 labeled by explained variance.
- Wine: PCA with and without scaling (show the 99.8% vs 36.2% effect).
- Digits: cumulative variance plot; reconstruct some digit images from 5, 10, 20 and 40 components and display them next to the originals.

```python
pca = PCA(n_components=20).fit(X_dig)
recon = pca.inverse_transform(pca.transform(X_dig[:8]))
fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for i in range(8):
    axes[0, i].imshow(X_dig[i].reshape(8, 8), cmap="gray"); axes[0, i].axis("off")
    axes[1, i].imshow(recon[i].reshape(8, 8), cmap="gray"); axes[1, i].axis("off")
plt.suptitle("Top: original · Bottom: 20 components"); plt.show()
```

**5. PCA as preprocessing.** Logistic regression on digits with and without `PCA(0.95)` in the pipeline. Compare accuracy and training time.

**6. t-SNE of digits.** Color by the true digit. Write what you notice.

**7. Real dataset clustering project.** Pick one:
- **Mall customers** (Kaggle "Mall Customer Segmentation": age, income, spending score), or
- **Wholesale customers** (UCI: spending per product category), or
- The **wine** dataset without labels.

Steps: scale → choose `k` (elbow + silhouette) → cluster with k-means **and** one other method → visualize with PCA → describe each cluster in plain words (a table of feature means) → give each segment a name and a business suggestion.

**8. Anomaly detection.** Run Isolation Forest on your chosen dataset or on synthetic data. Show the top 10 most anomalous rows and explain why they stand out.

**9. Conclusion.** Which method fit which data shape? How did you pick `k`? How much variance did your PCA keep? What are your segments?

### Deliverable checklist

- [ ] `kmeans.py` matches scikit-learn's inertia.
- [ ] `pca.py` matches scikit-learn's explained variance.
- [ ] Elbow and silhouette plots.
- [ ] A comparison table of clustering methods on moons and circles (ARI).
- [ ] PCA scaling demo, cumulative variance plot, digit reconstructions.
- [ ] t-SNE plot.
- [ ] A real-data segmentation with named, described clusters.
- [ ] Isolation Forest example.
- [ ] Written conclusion.
- [ ] Pushed to GitHub.

---

## 18. Exercises

1. Run one k-means iteration by hand: points `[1, 2, 10, 11]` (1D), starting centroids `2` and `10`. What are the new centroids?
2. Why can k-means give different results on different runs? Name two fixes.
3. Inertia always decreases as `k` grows. Why can't you choose `k` by minimizing inertia?
4. A point has `a = 2` and `b = 8`. What is its silhouette value?
5. Which method would you use for clusters shaped like two crescents? Why?
6. What does DBSCAN label as `−1`?
7. What is the difference between hard and soft clustering?
8. What two things does PCA need before the SVD, and why?
9. PC1 explains 60% of the variance and PC2 explains 25%. How much do the first two keep together?
10. Why shouldn't you train a classifier on t-SNE coordinates?
11. Why does Isolation Forest isolate anomalies with fewer splits?
12. Your k-means segments look completely different each time you rerun on a new month of data. What does that tell you?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | Assign: `{1, 2}` → centroid 2, `{10, 11}` → centroid 10. Update: `1.5` and `10.5` |
| 2 | Random starting centroids. Use k-means++ and several restarts (`n_init`) |
| 3 | `k = n` gives inertia 0 but means nothing. You need the elbow or silhouette |
| 4 | `(8 − 2) / 8 = 0.75` |
| 5 | DBSCAN or single-linkage agglomerative. They follow shape and density, not distance to a center |
| 6 | Noise points that don't belong to any dense region |
| 7 | Hard: one cluster per point. Soft: a probability for each cluster (GMM) |
| 8 | Centering (PCA measures variance around the mean) and usually scaling (so units don't dominate) |
| 9 | 85% |
| 10 | t-SNE can't transform new points, and its coordinates and distances have no stable meaning |
| 11 | Outliers sit in sparse regions, so a random cut separates them quickly |
| 12 | The clusters are unstable and probably not real structure. Don't base decisions on them |

---

## 19. Common mistakes

| Mistake | Fix |
|---|---|
| Clustering unscaled features | Standardize first |
| Using k-means on curved or uneven clusters | Try DBSCAN, GMM or agglomerative |
| Comparing cluster IDs directly | Use ARI, or match clusters by their contents |
| Picking `k` only from a vague elbow | Add silhouette, BIC and business meaning |
| PCA without scaling on mixed units | Standardize first |
| Fitting PCA on all data before CV | Put it in a pipeline |
| Reading t-SNE cluster distances or sizes as meaningful | Only local neighborhoods are meaningful |
| Treating `contamination` as the truth | It is your guess. Rank with `score_samples` |
| Assuming clusters exist because the algorithm found them | Check stability and meaning |

---

## 20. Self-check

- [ ] I can explain k-means step by step and what inertia measures.
- [ ] I implemented k-means and matched scikit-learn.
- [ ] I can choose `k` with the elbow and silhouette methods.
- [ ] I know where k-means fails and what to use instead.
- [ ] I can explain hierarchical clustering, linkage and dendrograms.
- [ ] I can explain DBSCAN's `eps` and `min_samples`.
- [ ] I can explain GMMs, soft assignments, EM and BIC.
- [ ] I can evaluate clusters with and without labels.
- [ ] I can explain PCA via variance, eigenvectors and SVD.
- [ ] I implemented PCA and matched scikit-learn.
- [ ] I can choose the number of components.
- [ ] I know when to use t-SNE/UMAP and their limits.
- [ ] I can detect anomalies with Isolation Forest.
- [ ] My clustering notebook is on GitHub.

### Quick quiz

1. What does k-means minimize? **Inertia, the sum of squared distances to the nearest centroid.**
2. Which clustering method needs no `k` and finds noise? **DBSCAN.**
3. PCA components are eigenvectors of which matrix? **The covariance matrix of the (centered) data.**
4. What does an ARI of 1.0 mean? **The clustering matches the reference labels exactly.**
5. Short isolation path in an Isolation Forest means...? **Likely an anomaly.**

### 🎥 Parallel learning

Andrew Ng, *Machine Learning Specialization*, Course 3, weeks 1 (clustering, anomaly detection). StatQuest: *K-means*, *Hierarchical clustering*, *DBSCAN*, *PCA (step by step)*, *t-SNE*. scikit-learn user guide: *Clustering* and *Decomposing signals in components*.

[⬅ Week 13](week-13-more-algorithms.md) · [Month 4 index](README.md) · [Next: Week 15 ➡](week-15-feature-engineering-and-pipelines.md)
