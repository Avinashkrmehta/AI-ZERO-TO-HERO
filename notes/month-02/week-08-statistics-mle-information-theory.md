# Week 8: Statistics, Maximum Likelihood and Information Theory

[⬅ Week 7](week-07-probability.md) · [Month 2 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Month 3 ➡](../month-03/README.md)

> **Goal of this week:** learn to draw honest conclusions from data, and see where the loss functions in machine learning (mean squared error and cross-entropy) come from.
> **Time:** 10–14 hours · **Deliverable:** a notebook of MLE and cross-entropy from scratch.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [Why statistics matters in AI](#1-why-statistics-matters-in-ai)
2. [Descriptive statistics](#2-descriptive-statistics-)
3. [Sampling and bias](#3-sampling-and-bias-)
4. [Bias and variance of an estimator](#4-bias-and-variance-of-an-estimator-)
5. [The bias-variance tradeoff in models](#5-the-bias-variance-tradeoff-in-models-)
6. [Confidence intervals](#6-confidence-intervals-)
7. [Hypothesis testing and p-values](#7-hypothesis-testing-and-p-values-)
8. [A/B testing](#8-ab-testing-)
9. [Maximum likelihood estimation (MLE)](#9-maximum-likelihood-estimation-mle-)
10. [MAP and Bayesian thinking](#10-map-and-bayesian-thinking-)
11. [Entropy](#11-entropy-)
12. [Cross-entropy](#12-cross-entropy-)
13. [KL divergence](#13-kl-divergence-)
14. [Softmax and the classification loss](#14-softmax-and-the-classification-loss-)
15. [Deliverable: MLE and cross-entropy from scratch](#15-deliverable-mle-and-cross-entropy-from-scratch)
16. [Exercises](#16-exercises)
17. [Common mistakes](#17-common-mistakes)
18. [Self-check](#18-self-check)
19. [Month 2 final checkpoint](#19-month-2-final-checkpoint)

```python
import numpy as np
import matplotlib.pyplot as plt
from math import erf, sqrt, log
rng = np.random.default_rng(7)
```

---

## 1. Why statistics matters in AI

| Question | Statistics idea |
|---|---|
| Is the model really better, or was it luck? | Hypothesis tests, confidence intervals |
| How much test data do I need? | Standard error, sample size |
| Why does the model do well on training data but poorly on new data? | Bias-variance tradeoff |
| Where do loss functions come from? | **Maximum likelihood** |
| Why cross-entropy for classification? | Likelihood of labels, information theory |
| Did the new feature increase clicks? | A/B testing |
| How surprised is the model? | Entropy, KL divergence |

---

## 2. Descriptive statistics 🔴

Summaries of a dataset. Always compute them before any modeling.

### Center

| Measure | Meaning | Sensitive to outliers? |
|---|---|:-:|
| **Mean** | Average | Yes |
| **Median** | Middle value | No |
| **Mode** | Most common value | No |

### Spread

| Measure | Meaning |
|---|---|
| **Range** | max − min |
| **Variance** `s²` | Average squared distance from the mean |
| **Standard deviation** `s` | Square root of the variance, same units as data |
| **IQR** | `Q3 − Q1`, the range of the middle 50% |
| **Percentiles / quantiles** | The value below which `p%` of data falls |

```python
salaries = np.array([30, 32, 35, 36, 38, 40, 41, 45, 500])    # one huge outlier (in thousands)

print("mean  :", salaries.mean())                 # about 88.6 (pulled up by the outlier)
print("median:", np.median(salaries))             # 38
print("std   :", salaries.std(ddof=1))
q1, q3 = np.percentile(salaries, [25, 75])
print("IQR   :", q3 - q1)
```

**Lesson:** for skewed data or data with outliers, report the **median** and the IQR.

### Shape

| Measure | Meaning |
|---|---|
| **Skewness** | Which side has the long tail (right-skew: mean > median) |
| **Kurtosis** | How heavy the tails are |

### Outliers: the 1.5 × IQR rule

```python
low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
print(salaries[(salaries < low) | (salaries > high)])      # [500]
```

### z-scores

```python
z = (salaries - salaries.mean()) / salaries.std(ddof=1)
print(z.round(2))
```

### Correlation vs causation

`np.corrcoef` measures **linear** association only. It does not show that one thing **causes** the other. Look for confounders (hidden factors).

### Visual checks

```python
data = rng.normal(50, 10, 1000)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].hist(data, bins=30); ax[0].set_title("Histogram")
ax[1].boxplot(data, vert=False); ax[1].set_title("Box plot")
plt.tight_layout(); plt.show()
```

---

## 3. Sampling and bias 🔴

- **Population:** everyone or everything you care about.
- **Sample:** the part you actually observe.
- **Statistic:** a number computed from a sample (sample mean).
- **Parameter:** the true number for the population (population mean).

You use statistics to **estimate** parameters.

### Good sampling

| Method | Idea |
|---|---|
| **Simple random** | Every item has an equal chance |
| **Stratified** | Sample within groups (keep the same group proportions) |
| **Cluster** | Randomly pick whole groups |

### Common biases

| Bias | Example |
|---|---|
| **Selection bias** | Surveying only people who answer an online poll |
| **Survivorship bias** | Studying only companies that survived |
| **Sampling bias** | Training a face model mostly on one demographic |
| **Label bias** | Annotators with systematic opinions |
| **Leakage** | Test information slipping into training (Month 3) |
| **Concept drift** | Real-world data changes after deployment |

> In ML, **biased data produces a biased model**, no matter how clever the algorithm.

### Train/test split is a sample too

A random split keeps the test set representative. For classification with rare classes, use **stratified** splits so each split has the same class ratio.

---

## 4. Bias and variance of an estimator 🔴

An **estimator** is a rule that turns data into a guess (sample mean estimates population mean).

| Property | Meaning |
|---|---|
| **Bias** | On average, how far the estimate is from the truth |
| **Variance** | How much the estimate changes from sample to sample |
| **Standard error (SE)** | The standard deviation of an estimator, e.g. `SE(mean) = σ / sqrt(n)` |

Picture a dartboard:

```text
Low bias, low variance     High bias, low variance    Low bias, high variance
   ◎ (tight at center)        ◎ (tight, off-center)      ◎ (spread around center)
```

### Why divide by `n − 1`

The sample variance using `n` underestimates the true variance. Dividing by `n − 1` fixes the bias. Check by simulation:

```python
true_var = 4.0                          # sigma = 2
n = 5
est_n, est_n1 = [], []
for _ in range(50_000):
    s = rng.normal(0, 2, n)
    est_n.append(np.var(s, ddof=0))
    est_n1.append(np.var(s, ddof=1))
print(np.mean(est_n), np.mean(est_n1))      # about 3.2 (biased low) vs about 4.0 (unbiased)
```

### Standard error shrinks with more data

```python
for n in [10, 100, 1000, 10_000]:
    means = rng.normal(0, 1, size=(5000, n)).mean(axis=1)
    print(n, means.std().round(4), (1 / np.sqrt(n)).round(4))
```

To cut the error in half you need **4×** the data.

---

## 5. The bias-variance tradeoff in models 🔴

This is the most important idea in practical ML.

| | **Underfitting** | **Good fit** | **Overfitting** |
|---|---|---|---|
| Model | Too simple | Right complexity | Too complex |
| Bias | High | Low | Low |
| Variance | Low | Low-ish | **High** |
| Training error | High | Low | Very low |
| Test error | High | Low | **High** |

```text
Error
  │\                                 ╱ test error
  │ \                              ╱
  │  \         ______╱───────────╱
  │   \_______╱  ← best complexity
  │    training error ╲___________
  └──────────────────────────────────▶ model complexity
        underfit                overfit
```

Total expected error = **bias² + variance + irreducible noise**.

### Demo: polynomial fits

```python
rng = np.random.default_rng(0)
x_train = np.sort(rng.uniform(0, 1, 15))
y_train = np.sin(2 * np.pi * x_train) + rng.normal(0, 0.25, 15)
x_test = np.sort(rng.uniform(0, 1, 200))
y_test = np.sin(2 * np.pi * x_test) + rng.normal(0, 0.25, 200)

def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))

xs = np.linspace(0, 1, 300)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for ax, deg in zip(axes, [1, 4, 12]):
    coef = np.polyfit(x_train, y_train, deg)
    tr = rmse(np.polyval(coef, x_train), y_train)
    te = rmse(np.polyval(coef, x_test), y_test)
    ax.scatter(x_train, y_train, c="k")
    ax.plot(xs, np.polyval(coef, xs), "r-")
    ax.plot(xs, np.sin(2 * np.pi * xs), "g--", alpha=0.6)
    ax.set_ylim(-2, 2)
    ax.set_title(f"degree {deg}\ntrain RMSE {tr:.2f} | test RMSE {te:.2f}")
plt.tight_layout(); plt.show()
```

You should see: degree 1 is too stiff (underfit), degree 4 is about right, degree 12 wiggles through every point (overfit, a huge test error).

### Error vs complexity curve

```python
degrees = range(1, 13)
train_err, test_err = [], []
for d in degrees:
    c = np.polyfit(x_train, y_train, d)
    train_err.append(rmse(np.polyval(c, x_train), y_train))
    test_err.append(rmse(np.polyval(c, x_test), y_test))
plt.plot(degrees, train_err, "o-", label="train")
plt.plot(degrees, test_err, "o-", label="test")
plt.yscale("log"); plt.xlabel("polynomial degree"); plt.ylabel("RMSE"); plt.legend(); plt.show()
```

### Ways to fight overfitting

| Method | Idea |
|---|---|
| **More data** | Variance falls |
| **Simpler model** | Less flexibility |
| **Regularization** (L1, L2, dropout) | Penalize complexity |
| **Early stopping** | Stop training when validation error rises |
| **Cross-validation** | Honest estimate of generalization |
| **Ensembling** | Average many models (random forest) |

### Ways to fight underfitting

More features, a more flexible model, less regularization, train longer.

---

## 6. Confidence intervals 🟡

A point estimate (sample mean = 72) hides uncertainty. A **confidence interval (CI)** gives a range.

### Meaning of a 95% CI

If you repeated the study many times, about **95% of the intervals** built this way would contain the true value. It does **not** mean "95% probability the true value is in this one interval" (a common misreading).

### Formula for a mean (large samples)

```text
CI = sample mean ± z × SE            with SE = s / sqrt(n)
z = 1.96 for 95%,  1.645 for 90%,  2.576 for 99%
```

```python
sample = rng.normal(100, 15, 40)
mean = sample.mean()
se = sample.std(ddof=1) / np.sqrt(len(sample))
print(f"mean = {mean:.1f}, 95% CI = [{mean - 1.96 * se:.1f}, {mean + 1.96 * se:.1f}]")
```

(For small samples use the t distribution, which has slightly wider intervals.)

### Verify the "95%" claim

```python
hits, trials = 0, 5000
for _ in range(trials):
    s = rng.normal(100, 15, 40)
    m, e = s.mean(), s.std(ddof=1) / np.sqrt(40)
    hits += (m - 1.96 * e <= 100 <= m + 1.96 * e)
print(hits / trials)      # about 0.94 to 0.95
```

### Bootstrap: a CI without formulas

Resample your data **with replacement** many times, compute the statistic each time, and take percentiles.

```python
data = rng.exponential(2.0, 100)
boots = [rng.choice(data, size=len(data), replace=True).mean() for _ in range(5000)]
print(np.percentile(boots, [2.5, 97.5]))
```

Works for medians, accuracy, F1, or any metric.

### Model evaluation example

A classifier gets 86 of 100 test cases right. For a proportion `p̂ = 0.86`, `SE = sqrt(p̂(1 − p̂)/n) = 0.0347`, so 95% CI is about `[0.79, 0.93]`. The "86%" is quite uncertain with only 100 test samples.

```python
p_hat, n = 0.86, 100
se = np.sqrt(p_hat * (1 - p_hat) / n)
print(p_hat - 1.96 * se, p_hat + 1.96 * se)     # about 0.792 to 0.928
```

---

## 7. Hypothesis testing and p-values 🟡

### The idea

You want to know whether an effect is real or just random noise.

1. **Null hypothesis `H0`:** nothing is going on (no difference).
2. **Alternative `H1`:** there is an effect.
3. Collect data and compute a **test statistic**.
4. **p-value:** the probability of seeing a result **at least this extreme if `H0` were true**.
5. If `p < α` (usually `α = 0.05`), reject `H0`.

### What a p-value is **not**

- It is **not** the probability that `H0` is true.
- It is **not** the size or importance of the effect.
- A small p can come from a tiny effect with huge data. A large p can hide a real effect in tiny data.

### Types of errors

| | `H0` true | `H0` false |
|---|---|---|
| **Reject `H0`** | **Type I error** (false positive), probability `α` | Correct (power `1 − β`) |
| **Keep `H0`** | Correct | **Type II error** (false negative), probability `β` |

**Power** = the chance of detecting a real effect. Larger samples give more power.

### Example: is the coin fair?

You flip a coin 100 times and get 62 heads.

```python
n, heads = 100, 62
p0 = 0.5
z = (heads / n - p0) / np.sqrt(p0 * (1 - p0) / n)

def normal_cdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))

p_value = 2 * (1 - normal_cdf(abs(z)))      # two-sided
print(f"z = {z:.2f}, p = {p_value:.4f}")     # z = 2.40, p about 0.016
```

`p ≈ 0.016 < 0.05`, so we have evidence the coin is not fair.

### Permutation test (no formulas)

```python
a = rng.normal(10.0, 2, 30)         # method A scores
b = rng.normal(11.2, 2, 30)         # method B scores
observed = b.mean() - a.mean()

pooled = np.concatenate([a, b])
diffs = []
for _ in range(10_000):
    rng.shuffle(pooled)
    diffs.append(pooled[30:].mean() - pooled[:30].mean())
p_perm = (np.abs(diffs) >= abs(observed)).mean()
print(observed, p_perm)
```

If group labels did not matter, shuffling would produce differences as large as the observed one often. If not, the effect is real.

### Common tests

| Test | Use |
|---|---|
| **t-test** (one or two sample) | Compare means |
| **Paired t-test** | Before/after on the same subjects |
| **z-test for proportions** | Compare conversion rates |
| **Chi-square test** | Are two categorical variables related? |
| **ANOVA** | Compare means across 3 or more groups |

With SciPy: `from scipy import stats; stats.ttest_ind(a, b)`.

### Multiple comparisons ⚠️

Test 20 things at `α = 0.05` and you expect one false positive by chance. Use a correction (Bonferroni: use `α / m`) when testing many hypotheses. This also applies when comparing many models on one test set.

---

## 8. A/B testing 🟡

Compare version **A** (control) against version **B** (new) by randomly assigning users.

### Example

| | Visitors | Conversions | Rate |
|---|:-:|:-:|:-:|
| A (old page) | 2,000 | 100 | 5.0% |
| B (new page) | 2,000 | 130 | 6.5% |

Is B really better?

```python
def two_proportion_z(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    p = (x1 + x2) / (n1 + n2)                       # pooled rate under H0
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / se
    p_value = 2 * (1 - normal_cdf(abs(z)))
    return p2 - p1, z, p_value

diff, z, p = two_proportion_z(100, 2000, 130, 2000)
print(f"lift = {diff:.3%}, z = {z:.2f}, p = {p:.4f}")      # lift = 1.500%, z = 2.04, p = 0.0416
```

With `p ≈ 0.042`, the result is just significant. A confidence interval for the lift gives more information:

```python
p1, p2 = 100 / 2000, 130 / 2000
se = np.sqrt(p1 * (1 - p1) / 2000 + p2 * (1 - p2) / 2000)
print((p2 - p1) - 1.96 * se, (p2 - p1) + 1.96 * se)      # about 0.0006 to 0.0294
```

The true lift may be anywhere from almost zero to 3 points.

### How many users do you need?

Before the test, estimate the sample size per group from the effect you want to detect:

```text
n ≈ 16 · p(1 − p) / δ²      (rough rule: α = 0.05, power 80%, δ = difference to detect)
```

```python
p, delta = 0.05, 0.01
print(int(16 * p * (1 - p) / delta ** 2))      # about 7,600 per group
```

### A/B testing pitfalls

| Pitfall | Fix |
|---|---|
| **Peeking** (stopping when p looks good) | Decide the sample size in advance |
| Testing many variants and metrics | Correct for multiple comparisons |
| Not randomizing properly | Use random assignment by user ID |
| Short test (misses weekly cycles) | Run for full weeks |
| Novelty effect | Wait for behavior to stabilize |
| Looking only at p | Report effect size and confidence interval |

### The same logic evaluates models

"Model B has 0.5% higher accuracy than model A": is that real? Use paired tests, bootstrap on the same test set, or repeated cross-validation.

---

## 9. Maximum likelihood estimation (MLE) 🔴

### The idea in plain words

You have data. You have a model with adjustable parameters. **Pick the parameters that make the observed data most probable.**

### Likelihood

`L(θ) = P(data | θ)`, viewed as a function of the parameter `θ`.

For independent samples:

```text
L(θ) = P(x1 | θ) · P(x2 | θ) · ... · P(xn | θ)
```

Products of tiny numbers underflow, and sums are easier to differentiate, so we use the **log-likelihood**:

```text
log L(θ) = Σ log P(xi | θ)
```

Maximizing the log-likelihood is the same as maximizing the likelihood (log keeps order). Equivalent: **minimize the negative log-likelihood (NLL)**. This is the loss in ML.

### Example 1: a biased coin

Flip a coin 10 times: 7 heads, 3 tails. What is `p = P(heads)`?

```text
L(p) = p⁷ · (1 − p)³
log L = 7 log p + 3 log(1 − p)
d/dp = 7/p − 3/(1 − p) = 0   →   p = 7/10 = 0.7
```

MLE for a Bernoulli parameter is simply `heads / flips`.

```python
heads, n = 7, 10
ps = np.linspace(0.01, 0.99, 200)
log_lik = heads * np.log(ps) + (n - heads) * np.log(1 - ps)

plt.plot(ps, log_lik)
plt.axvline(heads / n, color="r", ls="--", label="MLE p = 0.7")
plt.xlabel("p"); plt.ylabel("log-likelihood"); plt.legend(); plt.show()
print(ps[np.argmax(log_lik)])       # about 0.7
```

### Example 2: Gaussian mean and variance

Data `x1..xn` from `Normal(μ, σ²)`. Log-likelihood:

```text
log L = −(n/2) log(2πσ²) − Σ (xi − μ)² / (2σ²)
```

Set derivatives to zero:

```text
μ̂  = (1/n) Σ xi                  (the sample mean)
σ̂² = (1/n) Σ (xi − μ̂)²           (the variance with 1/n)
```

```python
data = rng.normal(5.0, 2.0, 500)

def gaussian_log_lik(mu, sigma, x):
    return np.sum(-0.5 * np.log(2 * np.pi * sigma ** 2) - (x - mu) ** 2 / (2 * sigma ** 2))

mu_hat = data.mean()
sigma_hat = data.std(ddof=0)                  # MLE uses 1/n
print(mu_hat, sigma_hat)                      # about 5 and 2
print(gaussian_log_lik(mu_hat, sigma_hat, data))
print(gaussian_log_lik(4.0, sigma_hat, data))     # lower
print(gaussian_log_lik(mu_hat, 3.0, data))        # lower
```

Visualize the likelihood surface:

```python
mus = np.linspace(4, 6, 80)
sigmas = np.linspace(1.5, 2.6, 80)
LL = np.array([[gaussian_log_lik(m, s, data) for m in mus] for s in sigmas])
plt.contourf(mus, sigmas, LL, levels=30, cmap="viridis")
plt.plot(mu_hat, sigma_hat, "r*", ms=14)
plt.xlabel("μ"); plt.ylabel("σ"); plt.colorbar(label="log-likelihood"); plt.show()
```

### Finding the MLE numerically

When there is no closed form, use gradient descent (Week 6) on the **negative** log-likelihood:

```python
x = rng.normal(3.0, 1.5, 300)
mu = 0.0                       # start at a poor guess; σ fixed at 1.5 for simplicity
lr = 0.1
for _ in range(100):
    grad = -np.mean(x - mu) / 1.5 ** 2        # d(NLL/n)/dμ
    mu -= lr * grad * 1.5 ** 2
print(mu, x.mean())            # both close to 3
```

### Example 3: MLE gives you familiar loss functions

| Model assumption | Negative log-likelihood becomes... | Used for |
|---|---|---|
| `y = f(x) + Gaussian noise` | **Mean squared error** (up to constants) | Regression |
| `y` is Bernoulli with `p = σ(f(x))` | **Binary cross-entropy** | Binary classification |
| `y` is categorical with `p = softmax(f(x))` | **Cross-entropy** | Multi-class classification, language models |
| `y = f(x) + Laplace noise` | **Mean absolute error** | Robust regression |

**This is why those losses are not arbitrary.** Minimizing MSE is the maximum likelihood fit under Gaussian noise.

Quick derivation for MSE: with noise `N(0, σ²)`, `−log p(y | x) = (y − f(x))² / (2σ²) + const`. Minimizing the sum over data means minimizing the squared errors.

### Properties of MLE

| Property | Meaning |
|---|---|
| **Consistent** | With more data it converges to the truth |
| **Efficient** | Lowest variance among unbiased estimators (large samples) |
| **Can overfit** | With little data, can give extreme answers (3 heads in 3 flips gives `p = 1`) |
| **Can be biased** | MLE of variance with `1/n` is biased low |

That last overfitting issue is what MAP and regularization fix.

---

## 10. MAP and Bayesian thinking 🟡

### The idea

MLE uses only the data. **MAP** (maximum a posteriori) also uses a **prior belief** about the parameter.

```text
posterior ∝ likelihood × prior            (Bayes' theorem, Week 7)
MAP estimate = argmax [ log likelihood + log prior ]
```

### Coin example with a Beta prior

Prior: the coin is probably close to fair. Beta(5, 5) has mean 0.5. After `h` heads and `t` tails, the posterior is Beta(5 + h, 5 + t).

```text
MAP of Beta(a + h, b + t) = (a + h − 1) / (a + b + h + t − 2)
```

3 flips, all heads (h = 3, t = 0):

| Method | Estimate |
|---|---|
| MLE | `3/3 = 1.0` (absurd) |
| MAP with Beta(5, 5) | `(5 + 3 − 1) / (10 + 3 − 2) = 7/11 ≈ 0.636` |

```python
a, b = 5, 5
h, t = 3, 0
print(h / (h + t))                              # 1.0   MLE
print((a + h - 1) / (a + b + h + t - 2))        # 0.636 MAP

# See the posterior
ps = np.linspace(0, 1, 400)
from math import gamma
def beta_pdf(p, a, b):
    return gamma(a + b) / (gamma(a) * gamma(b)) * p ** (a - 1) * (1 - p) ** (b - 1)

plt.plot(ps, beta_pdf(ps, a, b), label="prior Beta(5,5)")
plt.plot(ps, beta_pdf(ps, a + h, b + t), label="posterior Beta(8,5)")
plt.legend(); plt.xlabel("p"); plt.show()
```

With more data, the prior matters less and MAP approaches MLE.

### The big connection: regularization is a prior

| Prior on weights | MAP penalty | Name |
|---|---|---|
| **Gaussian** `w ~ N(0, τ²)` | `+ λ Σ w²` | **L2 / ridge / weight decay** |
| **Laplace** | `+ λ Σ \|w\|` | **L1 / lasso** |

So "add L2 regularization" means "assume weights are probably small". It reduces overfitting for the same reason a prior fixes the coin example.

### Full Bayesian vs MAP

| | Gives you | Cost |
|---|---|---|
| MLE | One best parameter from data | Cheap |
| MAP | One best parameter with a prior | Cheap |
| Full Bayesian | A **distribution** over parameters (uncertainty) | Expensive (MCMC, variational inference) |

---

## 11. Entropy 🔴

### The idea

**Entropy** measures **uncertainty** or **average surprise**. A fair coin is more unpredictable than a coin that lands heads 99% of the time.

### Surprise of one event

```text
surprise(x) = −log₂ P(x)       (in bits)
```

- Certain event (`P = 1`): 0 bits of surprise.
- `P = 1/2`: 1 bit.
- `P = 1/1024`: 10 bits.

### Entropy of a distribution

```text
H(P) = − Σ P(x) · log₂ P(x)       (the average surprise)
```

```python
def entropy(p, base=2):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                               # 0·log 0 is treated as 0
    return -np.sum(p * np.log(p)) / np.log(base)

print(entropy([0.5, 0.5]))              # 1.0 bit   fair coin
print(entropy([0.9, 0.1]))              # 0.469     biased coin
print(entropy([1.0, 0.0]))              # 0.0       no uncertainty
print(entropy([0.25] * 4))              # 2.0 bits  four equal outcomes
print(entropy([1/6] * 6))               # 2.585 bits  fair die
```

### Properties

| Fact | Meaning |
|---|---|
| `H ≥ 0` | Never negative |
| Maximum when all outcomes are equally likely | `log₂ n` for `n` outcomes |
| Zero when one outcome is certain | No uncertainty |
| Units | bits with `log₂`, **nats** with natural log (ML libraries use nats) |

### Plot: entropy of a coin vs its bias

```python
ps = np.linspace(0.001, 0.999, 300)
H = -(ps * np.log2(ps) + (1 - ps) * np.log2(1 - ps))
plt.plot(ps, H); plt.xlabel("P(heads)"); plt.ylabel("entropy (bits)"); plt.grid(True); plt.show()
```

The curve peaks at 1 bit when `p = 0.5`.

### Where entropy shows up

| Use | Detail |
|---|---|
| **Decision trees** | Choose splits that reduce entropy the most (information gain) |
| **Compression** | Entropy is the lower bound on bits per symbol |
| **Language models** | Perplexity = `2^H`, the "effective number of choices" |
| **Exploration in RL** | Entropy bonus keeps policies from collapsing |
| **Uncertainty** | High output entropy means the model is unsure |

### Information gain example

A node has 10 samples: 5 positive, 5 negative (`H = 1` bit). A split produces left `[4 pos, 1 neg]` and right `[1 pos, 4 neg]`.

```python
H_parent = entropy([0.5, 0.5])
H_left = entropy([0.8, 0.2])
H_right = entropy([0.2, 0.8])
gain = H_parent - (0.5 * H_left + 0.5 * H_right)
print(gain)           # about 0.278 bits
```

---

## 12. Cross-entropy 🔴

### The idea

`H(P, Q)` is the average surprise when events really follow `P` but you **believe** they follow `Q`.

```text
H(P, Q) = − Σ P(x) · log Q(x)
```

- If `Q = P`, cross-entropy equals entropy (the best possible).
- If `Q` is wrong, cross-entropy is **bigger**.

### Cross-entropy as the classification loss

In classification the true label is **one-hot** (`P` = 1 for the true class, 0 elsewhere). So the sum collapses to one term:

```text
loss = − log Q(true class)
```

"How surprised was the model by the correct answer?"

| Predicted probability of the true class | Loss |
|:-:|:-:|
| 0.99 | 0.010 |
| 0.9 | 0.105 |
| 0.5 | 0.693 |
| 0.1 | 2.303 |
| 0.01 | 4.605 |

Confidently wrong predictions are punished heavily.

```python
def cross_entropy(p_true, q_pred, eps=1e-12):
    q_pred = np.clip(q_pred, eps, 1.0)       # avoid log(0)
    return -np.sum(p_true * np.log(q_pred))

y = np.array([0, 1, 0])                       # true class is index 1
print(cross_entropy(y, np.array([0.1, 0.8, 0.1])))      # 0.223  (good prediction)
print(cross_entropy(y, np.array([0.7, 0.1, 0.2])))      # 2.303  (bad prediction)
print(cross_entropy(y, np.array([1/3, 1/3, 1/3])))      # 1.099  (clueless)
```

### Binary cross-entropy

For a yes/no label `y ∈ {0, 1}` and predicted probability `p`:

```text
BCE = −[ y · log p + (1 − y) · log(1 − p) ]
```

```python
def bce(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

y = np.array([1, 0, 1, 1])
p = np.array([0.9, 0.2, 0.7, 0.4])
print(bce(y, p))       # about 0.4004
```

### Connection to MLE

Averaged over a dataset, **cross-entropy loss = negative log-likelihood** of the labels under the model. Minimizing cross-entropy **is** maximum likelihood.

### Why not MSE for classification?

With a sigmoid output, MSE gives a tiny gradient when the model is confidently wrong (the sigmoid is flat there), so learning stalls. Cross-entropy's gradient with respect to the logit is simply `p − y`, which stays large when the error is large.

```python
# gradient comparison at z = -6, true label y = 1  (confidently wrong)
sigmoid = lambda z: 1 / (1 + np.exp(-z))
z, y = -6.0, 1.0
p = sigmoid(z)
grad_mse = 2 * (p - y) * p * (1 - p)        # chain rule through the sigmoid
grad_ce = p - y
print(grad_mse, grad_ce)                     # about -0.005 vs -0.9975
```

### Perplexity (language models)

```text
perplexity = exp(cross-entropy in nats)
```

A model with perplexity 20 is as uncertain as if it were choosing uniformly among 20 words at each step. Lower is better.

---

## 13. KL divergence 🔴

### The idea

`KL(P ‖ Q)` measures how different `Q` is from `P`: the **extra** surprise you pay for using `Q` instead of the truth `P`.

```text
KL(P ‖ Q) = Σ P(x) · log( P(x) / Q(x) )  =  H(P, Q) − H(P)
```

So: **cross-entropy = entropy + KL divergence.**

### Properties

| Fact | Meaning |
|---|---|
| `KL ≥ 0` | Zero only when `P = Q` |
| **Not symmetric** | `KL(P ‖ Q) ≠ KL(Q ‖ P)` |
| Not a true distance | Does not satisfy the triangle inequality |
| Infinite if `Q(x) = 0` where `P(x) > 0` | You said "impossible" about something that happened |

```python
def kl(p, q, eps=1e-12):
    p = np.asarray(p, float); q = np.clip(np.asarray(q, float), eps, 1)
    mask = p > 0
    return np.sum(p[mask] * np.log(p[mask] / q[mask]))

P = np.array([0.5, 0.3, 0.2])
Q = np.array([0.4, 0.4, 0.2])
print(kl(P, Q), kl(Q, P))                         # two different numbers
print(cross_entropy(P, Q), entropy(P, base=np.e) + kl(P, Q))   # equal
```

### Why it matters

| Use | Detail |
|---|---|
| **Training classifiers** | Minimizing cross-entropy = minimizing `KL(P_data ‖ Q_model)` since `H(P)` is fixed |
| **VAEs** (Month 10) | KL term keeps the latent distribution near a prior |
| **Knowledge distillation** | A small model matches a big model's output distribution |
| **RLHF / PPO** (Month 9) | A KL penalty keeps the tuned model close to the original |
| **Detecting data drift** | Compare feature distributions before and after |

### Mutual information 🟢

How much knowing `X` reduces uncertainty about `Y`: `I(X; Y) = H(Y) − H(Y | X)`. Used in feature selection.

---

## 14. Softmax and the classification loss 🔴

A neural network outputs raw scores (**logits**). **Softmax** turns them into probabilities that sum to 1.

```text
softmax(zᵢ) = exp(zᵢ) / Σⱼ exp(zⱼ)
```

```python
def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)       # subtract max for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

logits = np.array([2.0, 1.0, 0.1])
probs = softmax(logits)
print(probs, probs.sum())           # [0.659 0.242 0.099] 1.0
```

Properties: output is positive, sums to 1, and the biggest logit gets the biggest probability.

### Temperature

Dividing logits by a temperature `T` changes how sharp the distribution is. Language model decoding uses this.

```python
for T in [0.5, 1.0, 2.0]:
    print(T, softmax(logits / T).round(3))
# low T → peaked (confident), high T → flat (random)
```

### Cross-entropy from logits (stable)

```python
def cross_entropy_from_logits(logits, true_idx):
    z = logits - logits.max()
    log_probs = z - np.log(np.exp(z).sum())      # log-softmax
    return -log_probs[true_idx]

print(cross_entropy_from_logits(np.array([2.0, 1.0, 0.1]), 0))     # 0.417
```

### The gradient is beautifully simple

For softmax followed by cross-entropy, the gradient with respect to the logits is:

```text
∂loss/∂zᵢ = softmax(z)ᵢ − yᵢ          (prediction minus label)
```

```python
y_onehot = np.array([1, 0, 0])
print(softmax(logits) - y_onehot)       # [-0.341  0.242  0.099]
```

Compare to the numerical gradient to be sure:

```python
def loss_fn(z):
    return cross_entropy_from_logits(z, 0)

num = np.array([(loss_fn(logits + h) - loss_fn(logits - h)) / 2e-5
                for h in np.eye(3) * 1e-5])
print(num)
```

This `p − y` form appears in logistic regression (Month 3), neural networks (Month 5) and transformers (Month 7).

---

## 15. Deliverable: MLE and cross-entropy from scratch

**Notebook title:** *MLE and cross-entropy from scratch.*

### Part A: MLE

1. **Bernoulli:** simulate 50 flips of a coin with `p = 0.3`. Plot the log-likelihood over `p`. Mark the true value and the MLE on the plot. Repeat with 5, 50 and 500 flips on the same figure (curves get sharper with more data).
2. **Gaussian:** simulate 200 samples from `N(10, 3²)`. Compute `μ̂` and `σ̂` in closed form, and also find them with **gradient descent** on the negative log-likelihood. Compare. Draw the likelihood contour with both answers.
3. **Poisson:** for event counts `[3, 5, 2, 4, 6, 3, 4, 5]`, derive the MLE `λ̂ = mean` and verify numerically by scanning `λ`.
4. **Bias check:** show by simulation that `σ̂²` with `1/n` is biased low and `1/(n−1)` is not (use `n = 5`, 50,000 trials).

### Part B: from likelihood to loss functions

1. Generate regression data `y = 2x + 1 + N(0, 1)`. Compute the **Gaussian negative log-likelihood** of a line `y = wx + b` over a grid of `(w, b)`. Show it has the **same minimum** as MSE.
2. Generate binary labels from `p = sigmoid(1.5x − 0.5)`. Fit `w, b` by gradient descent on **binary cross-entropy**, using the gradient `p − y`. Compare with the true values.

```python
rng = np.random.default_rng(3)
x = rng.normal(0, 2, 500)
true_p = 1 / (1 + np.exp(-(1.5 * x - 0.5)))
y = (rng.random(500) < true_p).astype(float)

w, b, lr = 0.0, 0.0, 0.1
losses = []
for _ in range(500):
    p = 1 / (1 + np.exp(-(w * x + b)))
    losses.append(bce(y, p))
    w -= lr * np.mean((p - y) * x)
    b -= lr * np.mean(p - y)
print(w, b)            # near 1.5 and -0.5
plt.plot(losses); plt.xlabel("step"); plt.ylabel("BCE"); plt.show()
```

### Part C: information theory

1. Write `entropy`, `cross_entropy` and `kl` functions from scratch (use the code in this note).
2. Plot the binary entropy curve.
3. Verify numerically that `H(P, Q) = H(P) + KL(P ‖ Q)` for three random distribution pairs.
4. Verify that `KL(P ‖ Q) ≠ KL(Q ‖ P)`.
5. Build a table showing cross-entropy loss for predicted probabilities of the true class: 0.99, 0.9, 0.5, 0.1, 0.01.
6. Implement stable `softmax` and `cross_entropy_from_logits`. Verify the gradient `softmax(z) − y` against the numerical gradient.
7. Show the effect of temperature on a softmax.

### Part D: statistics warm-up (short)

1. A 95% confidence interval for a model's test accuracy (using the proportion formula) at test sizes 100, 1,000 and 10,000. Plot how the interval narrows.
2. An A/B test calculation using the code in section 8.

### Part E: conclusion

Answer in your own words:

- Why is minimizing cross-entropy the same as maximum likelihood?
- Why is MSE the right loss under Gaussian noise?
- What do L2 regularization and a Gaussian prior have in common?
- What does a high cross-entropy tell you about a model?

### Deliverable checklist

- [ ] Bernoulli and Gaussian MLE, closed form and gradient descent.
- [ ] Likelihood plots with the MLE marked.
- [ ] MSE and NLL minimum shown to agree.
- [ ] Logistic regression fitted by cross-entropy gradient descent.
- [ ] `entropy`, `cross_entropy`, `kl`, `softmax` implemented and tested.
- [ ] `H(P, Q) = H(P) + KL` verified numerically.
- [ ] Gradient `softmax − y` verified against a numerical gradient.
- [ ] Written conclusion.
- [ ] Pushed to GitHub.

---

## 16. Exercises

1. Data: `[2, 4, 4, 4, 5, 5, 7, 9]`. Compute the mean, median, and the sample standard deviation.
2. A sample of 64 has mean 50 and standard deviation 8. Give a 95% confidence interval for the mean.
3. A coin lands heads 58 times in 100. Compute the z-statistic against `p = 0.5` and say whether it is significant at 5%.
4. Derive the MLE of `p` for `k` successes in `n` Bernoulli trials.
5. Derive the MLE of `λ` for a Poisson sample `x1..xn`. (Hint: the log-likelihood is `Σ (xi log λ − λ − log xi!)`.)
6. Compute the entropy of `[0.7, 0.2, 0.1]` in bits.
7. A classifier predicts `[0.2, 0.7, 0.1]` and the true class is index 2. What is the cross-entropy loss?
8. Compute `KL(P ‖ Q)` for `P = [0.5, 0.5]` and `Q = [0.9, 0.1]` and for `KL(Q ‖ P)`.
9. Explain why predicting probability 0 for a class that actually occurs gives an infinite loss.
10. Plot polynomial fits of degree 1, 3, 9 to noisy data and identify under- and overfit.
11. An A/B test shows 480/10,000 vs 540/10,000 conversions. Compute the two-proportion z-test p-value.
12. Why does applying a log to the likelihood not change where the maximum is?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | Mean 5, median 4.5, sample std about 2.14 |
| 2 | `SE = 1`, CI `50 ± 1.96` → `[48.04, 51.96]` |
| 3 | `z = 1.6`, `p ≈ 0.11` → not significant |
| 4 | `p̂ = k / n` |
| 5 | `λ̂ = (1/n) Σ xi` (the sample mean) |
| 6 | About `1.157` bits |
| 7 | `−ln(0.1) = 2.303` |
| 8 | `KL(P‖Q) ≈ 0.511`, `KL(Q‖P) ≈ 0.368` (in nats) |
| 9 | `−log 0 → ∞`. The model called an event impossible and it happened |
| 11 | `p1 = 0.048, p2 = 0.054`, pooled `0.051`, `z ≈ 1.93`, `p ≈ 0.054` (not quite significant) |
| 12 | `log` is strictly increasing, so the same parameter value gives the maximum |

---

## 17. Common mistakes

| Mistake | Fix |
|---|---|
| Reading "p = 0.03" as "97% chance the effect is real" | A p-value is `P(data this extreme \| H0)` |
| Declaring victory from one test of many | Correct for multiple comparisons |
| Peeking at an A/B test and stopping early | Fix the sample size beforehand |
| Using mean for skewed data | Use median and IQR |
| Dividing by `n` for a sample variance | Use `ddof=1` |
| Taking `log(0)` | Clip probabilities with a small epsilon |
| Using MSE with a sigmoid for classification | Use cross-entropy |
| Computing softmax without subtracting the max | Overflow. Always stabilize |
| Reporting accuracy without a confidence interval | Show the uncertainty |
| Confusing `KL(P‖Q)` with `KL(Q‖P)` | Direction matters |
| Evaluating on training data | Use held-out data |

---

## 18. Self-check

- [ ] I can compute and interpret mean, median, std, IQR, and outliers.
- [ ] I can explain selection, survivorship and sampling bias.
- [ ] I can explain the bias-variance tradeoff and show under/overfitting with polynomial fits.
- [ ] I can build and interpret a 95% confidence interval.
- [ ] I can state what a p-value is and is not.
- [ ] I can run and interpret an A/B test.
- [ ] I can derive the MLE for a coin and a Gaussian.
- [ ] I can explain why MSE and cross-entropy come from likelihood.
- [ ] I can explain MAP and the link to L2 regularization.
- [ ] I can compute entropy, cross-entropy and KL divergence.
- [ ] I know the gradient of softmax plus cross-entropy is `p − y`.
- [ ] My MLE and cross-entropy notebook is on GitHub.

### Quick quiz

1. What does MLE choose? **The parameters that make the observed data most probable.**
2. What loss does MLE give under Gaussian noise? **Mean squared error.**
3. What is cross-entropy for a one-hot label? **Minus the log of the predicted probability of the true class.**
4. Which is larger, `H(P, Q)` or `H(P)`? **`H(P, Q)` (equal only when `Q = P`).**
5. What does L2 regularization correspond to in Bayesian terms? **A Gaussian prior on the weights (MAP estimate).**

### 🎥 Parallel watching

StatQuest: *Maximum Likelihood*, *Entropy*, *Cross Entropy*, *KL Divergence*, *Confidence Intervals*, *p-values*, *Bias and Variance*.

---

## 19. Month 2 final checkpoint

You are ready for Month 3 when you can do all of these without notes:

- [ ] Derive the gradient of mean squared error for `ŷ = w·x + b` by hand.
- [ ] Derive the gradient of binary cross-entropy for logistic regression and show it is `(p − y)·x`.
- [ ] Explain how the chain rule leads to backpropagation using a small graph.
- [ ] Explain MLE, and show how it produces MSE and cross-entropy.
- [ ] Compute an eigendecomposition and an SVD in NumPy and say what they mean.
- [ ] Run gradient descent on a function, and diagnose a too-large learning rate.
- [ ] Explain the bias-variance tradeoff with a picture.

If any are shaky, repeat that week before moving on. These ideas return in every later month.

[⬅ Week 7](week-07-probability.md) · [Month 2 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Month 3 ➡](../month-03/README.md)
