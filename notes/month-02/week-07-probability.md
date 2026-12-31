# Week 7: Probability

[⬅ Week 6](week-06-calculus.md) · [Month 2 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 8 ➡](week-08-statistics-mle-information-theory.md)

> **Goal of this week:** think clearly about uncertainty. Models do not output facts. They output probabilities, and you need to read them correctly.
> **Time:** 10–14 hours · **Deliverable:** a notebook of probability simulations.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [Why probability matters in AI](#1-why-probability-matters-in-ai)
2. [Basic ideas: sample space, events, probability](#2-basic-ideas-sample-space-events-probability-)
3. [Rules of probability](#3-rules-of-probability-)
4. [Conditional probability and independence](#4-conditional-probability-and-independence-)
5. [Bayes' theorem](#5-bayes-theorem-)
6. [Random variables](#6-random-variables-)
7. [PMF, PDF, CDF](#7-pmf-pdf-cdf-)
8. [Expectation, variance, covariance, correlation](#8-expectation-variance-covariance-correlation-)
9. [Common distributions](#9-common-distributions-)
10. [Joint, marginal, conditional distributions](#10-joint-marginal-and-conditional-distributions-)
11. [Law of large numbers and central limit theorem](#11-law-of-large-numbers-and-central-limit-theorem-)
12. [Monte Carlo simulation](#12-monte-carlo-simulation-)
13. [Deliverable: probability simulations](#13-deliverable-probability-simulations)
14. [Exercises](#14-exercises)
15. [Common mistakes](#15-common-mistakes)
16. [Self-check](#16-self-check)

```python
import numpy as np
import matplotlib.pyplot as plt
from math import comb, factorial, exp, sqrt, pi
rng = np.random.default_rng(42)
```

---

## 1. Why probability matters in AI

| In AI | Probability idea |
|---|---|
| A classifier says "92% cat" | A probability distribution over classes (softmax) |
| A language model picks the next word | Sampling from a distribution over the vocabulary |
| Training a model | Choosing weights that make the data **likely** (maximum likelihood) |
| Spam filter | **Bayes' theorem** |
| Testing if a change helped | Hypothesis tests (Week 8) |
| Randomly shuffling and splitting data | Random sampling |
| Dropout, data augmentation | Controlled randomness |
| Noise in measurements | Gaussian distribution |

---

## 2. Basic ideas: sample space, events, probability 🔴

| Term | Meaning | Example (one die roll) |
|---|---|---|
| **Experiment** | Something with an uncertain result | Roll a die |
| **Outcome** | One possible result | 4 |
| **Sample space** `Ω` | Set of all outcomes | `{1, 2, 3, 4, 5, 6}` |
| **Event** | A set of outcomes you care about | "even number" = `{2, 4, 6}` |
| **Probability** `P(A)` | A number from 0 to 1 | `P(even) = 3/6 = 0.5` |

For equally likely outcomes:

```text
P(A) = (number of outcomes in A) / (total outcomes)
```

### Two meanings of probability

| View | Meaning |
|---|---|
| **Frequentist** | The long-run fraction of times an event happens |
| **Bayesian** | A degree of belief that can be updated with evidence |

Both are used in ML. Frequentist for evaluation and testing, Bayesian for updating beliefs and priors.

### Check by simulation

```python
rolls = rng.integers(1, 7, size=100_000)         # a fair die
print((rolls % 2 == 0).mean())                    # about 0.5
print((rolls == 6).mean())                        # about 0.1667
```

---

## 3. Rules of probability 🔴

| Rule | Formula | Example |
|---|---|---|
| Range | `0 ≤ P(A) ≤ 1` | |
| Certain event | `P(Ω) = 1` | |
| **Complement** | `P(not A) = 1 − P(A)` | `P(not 6) = 5/6` |
| **Addition** (either) | `P(A or B) = P(A) + P(B) − P(A and B)` | |
| **Mutually exclusive** | `P(A or B) = P(A) + P(B)` | `P(1 or 2) = 1/3` |
| **Multiplication** (both, independent) | `P(A and B) = P(A)·P(B)` | Two coins both heads: `0.25` |

### Example: two dice

`P(sum = 7)`: outcomes `(1,6), (2,5), (3,4), (4,3), (5,2), (6,1)` = 6 out of 36 = `1/6`.

```python
d1 = rng.integers(1, 7, 200_000)
d2 = rng.integers(1, 7, 200_000)
print(((d1 + d2) == 7).mean())      # about 0.1667
```

### "At least one" trick

Use the complement. Probability of at least one 6 in four rolls:

```text
1 − (5/6)⁴ = 1 − 0.482 = 0.518
```

```python
print(1 - (5 / 6) ** 4)
trials = rng.integers(1, 7, size=(100_000, 4))
print((trials == 6).any(axis=1).mean())    # about 0.518
```

### Counting (combinatorics) quick reference

| Tool | Formula | Meaning |
|---|---|---|
| Factorial `n!` | `n·(n−1)·...·1` | Ways to order `n` things |
| Permutations | `n! / (n−k)!` | Ordered picks of `k` from `n` |
| Combinations `C(n, k)` | `n! / (k!(n−k)!)` | Unordered picks |

```python
print(comb(5, 2))              # 10
print(factorial(5))            # 120
```

---

## 4. Conditional probability and independence 🔴

### Conditional probability

`P(A | B)` means "the probability of A **given that** B happened". You shrink the world to just the cases where B is true.

```text
P(A | B) = P(A and B) / P(B)
```

### Example: a deck of cards

`P(king | face card)`. There are 12 face cards and 4 are kings, so `4/12 = 1/3`.

Using the formula: `P(king and face) / P(face) = (4/52) / (12/52) = 1/3`.

### Example with a table

100 students: 60 study the night before, 40 do not. Of those who studied, 54 passed. Of those who did not, 20 passed.

| | Passed | Failed | Total |
|---|:-:|:-:|:-:|
| Studied | 54 | 6 | 60 |
| Did not study | 20 | 20 | 40 |
| Total | 74 | 26 | 100 |

- `P(pass) = 74/100 = 0.74`
- `P(pass | studied) = 54/60 = 0.90`
- `P(pass | did not study) = 20/40 = 0.50`

Studying changes the probability, so "pass" and "studied" are **not independent**.

### Independence

`A` and `B` are **independent** if knowing one tells you nothing about the other:

```text
P(A | B) = P(A)     or equivalently     P(A and B) = P(A)·P(B)
```

- Two coin flips: independent.
- Drawing two cards without replacement: **not** independent.
- Naive Bayes classifiers **assume** features are independent given the class. That assumption is often wrong, but still works well.

### Chain rule of probability

```text
P(A and B and C) = P(A) · P(B | A) · P(C | A and B)
```

Language models use exactly this: the probability of a sentence is a product of "next word given the words so far".

---

## 5. Bayes' theorem 🔴

### The formula

```text
              P(B | A) · P(A)
P(A | B)  =  ─────────────────
                  P(B)
```

Named parts:

| Part | Name | Meaning |
|---|---|---|
| `P(A)` | **Prior** | Belief before seeing evidence |
| `P(B \| A)` | **Likelihood** | How likely the evidence is if `A` is true |
| `P(B)` | **Evidence** | Overall chance of the evidence |
| `P(A \| B)` | **Posterior** | Updated belief after the evidence |

`P(B)` comes from the **law of total probability**:

```text
P(B) = P(B | A)·P(A) + P(B | not A)·P(not A)
```

### The classic: a medical test

- 1% of people have the disease (`P(D) = 0.01`).
- The test catches it 99% of the time (`P(+ | D) = 0.99`).
- The test gives a false alarm for 5% of healthy people (`P(+ | not D) = 0.05`).

You test positive. What is the chance you actually have the disease?

```text
P(+) = 0.99·0.01 + 0.05·0.99 = 0.0099 + 0.0495 = 0.0594
P(D | +) = 0.0099 / 0.0594 ≈ 0.167
```

**Only about 17%**, even with a "99% accurate" test. Healthy people are so many that their false alarms outnumber the true cases.

```python
p_d = 0.01
p_pos_given_d = 0.99
p_pos_given_not_d = 0.05

p_pos = p_pos_given_d * p_d + p_pos_given_not_d * (1 - p_d)
posterior = p_pos_given_d * p_d / p_pos
print(posterior)       # 0.1667
```

### Natural frequencies (easier to feel)

Imagine 10,000 people:

```text
100 have the disease  → 99 test positive
9,900 are healthy     → 495 test positive (5%)
Positives total: 99 + 495 = 594.  True cases among them: 99 / 594 ≈ 16.7%
```

### Live example: spam filter

Words in an email help estimate spam probability.

```python
p_spam = 0.4
p_word_given_spam = 0.30        # "free" appears in 30% of spam
p_word_given_ham = 0.02         # and in 2% of normal mail

p_word = p_word_given_spam * p_spam + p_word_given_ham * (1 - p_spam)
print(p_word_given_spam * p_spam / p_word)      # about 0.909
```

### Updating step by step

Posterior becomes the new prior when more evidence arrives. A second independent positive test:

```python
prior = posterior
p_pos2 = p_pos_given_d * prior + p_pos_given_not_d * (1 - prior)
print(p_pos_given_d * prior / p_pos2)     # about 0.80
```

### Why it matters in ML

- **Naive Bayes** classifier.
- **Bayesian inference** and priors on weights (Week 8: MAP).
- Interpreting classifier outputs: a positive prediction means little if the real rate is tiny (**base rate** matters).

---

## 6. Random variables 🔴

A **random variable** (RV) is a number produced by a random process.

| RV `X` | Type | Values |
|---|---|---|
| Result of a die roll | **Discrete** | 1, 2, 3, 4, 5, 6 |
| Number of heads in 10 flips | Discrete | 0 to 10 |
| Number of emails per hour | Discrete | 0, 1, 2, ... |
| A person's height | **Continuous** | any real number in a range |
| Waiting time for a bus | Continuous | any value ≥ 0 |

Convention: capital `X` is the random variable, lowercase `x` is a value it can take. `P(X = x)` is the probability that `X` equals `x`.

```python
heads = rng.binomial(n=10, p=0.5, size=5)
print(heads)        # five samples of "number of heads in 10 flips"
```

---

## 7. PMF, PDF, CDF 🔴

### PMF: probability mass function (discrete)

Gives `P(X = x)` for each value. All values sum to 1.

Fair die: `P(X = k) = 1/6` for `k = 1..6`.

```python
values = np.arange(1, 7)
pmf = np.full(6, 1 / 6)
plt.bar(values, pmf); plt.xlabel("x"); plt.ylabel("P(X = x)"); plt.title("Fair die PMF"); plt.show()
print(pmf.sum())      # 1.0 (up to rounding)
```

### PDF: probability density function (continuous)

For continuous variables, the chance of any **exact** value is 0. Instead the PDF `f(x)` gives **density**. **Area under the curve** gives probability:

```text
P(a ≤ X ≤ b) = area under f(x) from a to b
```

- `f(x)` can be bigger than 1 (it is a density, not a probability).
- The total area is 1.

### CDF: cumulative distribution function

```text
F(x) = P(X ≤ x)
```

It goes from 0 up to 1 and never decreases. It works for both discrete and continuous variables.

```python
# CDF of a fair die
cdf = np.cumsum(pmf)
print(cdf)         # [0.167 0.333 0.5 0.667 0.833 1.]
```

| Question | Use |
|---|---|
| Probability of exactly `k` (discrete) | PMF |
| Probability of falling in an interval | CDF difference `F(b) − F(a)` |
| Shape of the distribution | PDF / histogram |
| Percentiles | Inverse CDF |

### Empirical distributions from data

```python
data = rng.normal(170, 8, 5000)          # heights
plt.hist(data, bins=40, density=True, alpha=0.6)   # density=True → area = 1
plt.xlabel("height"); plt.show()

sorted_data = np.sort(data)
ecdf = np.arange(1, len(data) + 1) / len(data)
plt.plot(sorted_data, ecdf); plt.title("Empirical CDF"); plt.grid(True); plt.show()
```

---

## 8. Expectation, variance, covariance, correlation 🔴

### Expectation (mean) `E[X]`

The probability-weighted average. The "center of mass".

```text
E[X] = Σ x · P(X = x)           (discrete)
```

Fair die: `E[X] = (1 + 2 + 3 + 4 + 5 + 6)/6 = 3.5`.

```python
print((values * pmf).sum())          # 3.5
print(rng.integers(1, 7, 100_000).mean())   # about 3.5
```

Properties:

| Property | Formula |
|---|---|
| Linearity | `E[aX + b] = a·E[X] + b` |
| Sum | `E[X + Y] = E[X] + E[Y]` (always, even if dependent) |
| Product (independent) | `E[XY] = E[X]·E[Y]` |

### Variance `Var(X)`

How spread out values are around the mean.

```text
Var(X) = E[(X − μ)²] = E[X²] − (E[X])²
```

- **Standard deviation** `σ = sqrt(Var)` has the same units as `X`.

Fair die: `E[X²] = 91/6 ≈ 15.17`, so `Var = 15.17 − 3.5² = 2.917`, `σ ≈ 1.708`.

```python
mean = (values * pmf).sum()
var = ((values - mean) ** 2 * pmf).sum()
print(mean, var, np.sqrt(var))       # 3.5 2.9167 1.7078
```

Properties:

| Property | Formula |
|---|---|
| Scaling | `Var(aX + b) = a²·Var(X)` (shifting does not change spread) |
| Sum (independent) | `Var(X + Y) = Var(X) + Var(Y)` |

### Sample vs population variance

When you estimate from data, divide by `n − 1` instead of `n` (Bessel's correction), because the sample mean is already fitted to the same data.

```python
sample = rng.normal(0, 2, 10)
print(np.var(sample))            # divides by n
print(np.var(sample, ddof=1))    # divides by n - 1  (sample variance)
```

### Covariance

Do two variables move together?

```text
Cov(X, Y) = E[(X − μx)(Y − μy)]
```

| Sign | Meaning |
|---|---|
| Positive | When `X` is high, `Y` tends to be high |
| Negative | When `X` is high, `Y` tends to be low |
| Near 0 | No linear relationship |

### Correlation

Covariance rescaled to be between −1 and 1, so units do not matter:

```text
ρ = Cov(X, Y) / (σx · σy)
```

```python
x = rng.normal(0, 1, 5000)
y = 0.8 * x + 0.6 * rng.normal(0, 1, 5000)
print(np.corrcoef(x, y)[0, 1])          # about 0.8
print(np.cov(x, y))                     # 2x2 covariance matrix
```

> ⚠️ **Correlation is not causation.** Ice cream sales and drownings both rise in summer. Also, correlation only detects **linear** relationships (`y = x²` can have correlation 0).

### Covariance matrix

For many variables, the covariance matrix has variances on the diagonal and covariances off the diagonal. You used its eigenvectors in Week 5 (PCA preview).

```python
X = np.column_stack([x, y, rng.normal(size=5000)])
print(np.cov(X.T).round(2))
```

---

## 9. Common distributions 🔴

### Summary table

| Distribution | Type | Models | Parameters | Mean | Variance |
|---|---|---|---|---|---|
| **Bernoulli** | Discrete | One yes/no trial | `p` | `p` | `p(1−p)` |
| **Binomial** | Discrete | Number of successes in `n` trials | `n, p` | `np` | `np(1−p)` |
| **Poisson** | Discrete | Number of events in a time window | `λ` | `λ` | `λ` |
| **Uniform** | Continuous | Everything equally likely in `[a, b]` | `a, b` | `(a+b)/2` | `(b−a)²/12` |
| **Gaussian (Normal)** | Continuous | Natural variation, noise | `μ, σ` | `μ` | `σ²` |
| Exponential | Continuous | Waiting time between events | `λ` | `1/λ` | `1/λ²` |
| 🟢 Beta | Continuous on [0,1] | Belief about a probability | `α, β` | `α/(α+β)` | |
| 🟢 Gamma | Continuous ≥ 0 | Waiting times, rates | `k, θ` | `kθ` | `kθ²` |
| 🟢 Dirichlet | Vectors that sum to 1 | Belief about a set of probabilities | `α` | | |

### Bernoulli

One trial with success probability `p`.

```python
flips = rng.binomial(1, 0.3, size=10)     # Bernoulli is Binomial with n=1
print(flips)
```

Used for: click or no click, spam or not spam, one output of a binary classifier.

### Binomial

Number of successes in `n` independent Bernoulli trials.

```text
P(X = k) = C(n, k) · pᵏ · (1 − p)ⁿ⁻ᵏ
```

Example: `P(exactly 3 heads in 5 fair flips) = C(5,3) · 0.5⁵ = 10/32 = 0.3125`.

```python
def binom_pmf(k, n, p):
    return comb(n, k) * p**k * (1 - p)**(n - k)

print(binom_pmf(3, 5, 0.5))                     # 0.3125
ks = np.arange(0, 11)
pmf = [binom_pmf(k, 10, 0.3) for k in ks]
plt.bar(ks, pmf); plt.title("Binomial(n=10, p=0.3)"); plt.show()

# simulation agrees
sim = rng.binomial(5, 0.5, size=200_000)
print((sim == 3).mean())                         # about 0.3125
```

### Poisson

Counts of rare, independent events in a fixed interval, with average rate `λ`.

```text
P(X = k) = λᵏ · e^(−λ) / k!
```

Example: a help desk receives on average 4 calls per hour. Probability of exactly 6 calls:

```python
def poisson_pmf(k, lam):
    return lam**k * exp(-lam) / factorial(k)

print(poisson_pmf(6, 4))                  # about 0.1042
print((rng.poisson(4, 200_000) == 6).mean())
```

Used for: requests per second to a server, typos per page, number of arrivals. The Poisson is also a good model for traffic in system design.

### Uniform

```python
u = rng.uniform(2, 8, 100_000)
print(u.mean(), u.var())                  # about 5.0 and 3.0
```

Used for: random initialization, random sampling, the basis of all random number generators.

### Gaussian (Normal)

The famous bell curve. Parameters: mean `μ` (center) and standard deviation `σ` (spread).

```text
f(x) = 1 / (σ·sqrt(2π)) · exp( −(x − μ)² / (2σ²) )
```

**68–95–99.7 rule:**

| Range | Share of data |
|---|---|
| `μ ± 1σ` | about 68% |
| `μ ± 2σ` | about 95% |
| `μ ± 3σ` | about 99.7% |

```python
def normal_pdf(x, mu, sigma):
    return np.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))

xs = np.linspace(-6, 6, 400)
for mu, sigma in [(0, 1), (0, 2), (2, 0.5)]:
    plt.plot(xs, normal_pdf(xs, mu, sigma), label=f"μ={mu}, σ={sigma}")
plt.legend(); plt.grid(True); plt.title("Gaussian curves"); plt.show()

samples = rng.normal(0, 1, 1_000_000)
for k in (1, 2, 3):
    print(k, (np.abs(samples) < k).mean())     # 0.683, 0.954, 0.997
```

**Standardizing (z-score):** `z = (x − μ) / σ`. Tells you how many standard deviations a value is from the mean. You did this with NumPy broadcasting in Month 1.

Why Gaussians are everywhere:

- The **central limit theorem** (below) makes averages Gaussian.
- Measurement noise is often Gaussian.
- Maths is convenient (sums of Gaussians are Gaussian).
- Weights are often initialized from a Gaussian.

### Exponential 🟡

Waiting time between Poisson events. "Memoryless".

```python
waits = rng.exponential(scale=1 / 4, size=100_000)    # rate 4 per hour → mean 0.25 h
print(waits.mean())                                     # about 0.25
```

### Beta, Gamma, Dirichlet 🟢

- **Beta(α, β)**: a distribution over a probability. Beta(1,1) is flat. Used as a prior for a coin's bias (Week 8).
- **Gamma**: positive values, flexible shape.
- **Dirichlet**: a distribution over probability vectors. Used in topic models (LDA).

```python
print(rng.beta(2, 5, 5))       # five plausible values for a probability
print(rng.dirichlet([1, 1, 1], 2))   # two probability vectors, each sums to 1
```

### Which distribution to pick

| Situation | Distribution |
|---|---|
| Yes/no event | Bernoulli |
| Count of yes in `n` tries | Binomial |
| Count of events in an interval | Poisson |
| Time until the next event | Exponential |
| Bounded, no preference | Uniform |
| Sum or average of many small effects, noise | Gaussian |
| Uncertain probability | Beta |

---

## 10. Joint, marginal and conditional distributions 🟡

### Joint

`P(X = x, Y = y)`: the probability of both together. A table for discrete variables.

Example: weather (`Sunny`, `Rainy`) and umbrella (`Yes`, `No`):

| | Umbrella: Yes | Umbrella: No | **Marginal (weather)** |
|---|:-:|:-:|:-:|
| **Sunny** | 0.10 | 0.50 | **0.60** |
| **Rainy** | 0.30 | 0.10 | **0.40** |
| **Marginal (umbrella)** | **0.40** | **0.60** | 1.00 |

### Marginal

Sum out the other variable: `P(X = x) = Σ_y P(X = x, Y = y)`. It is the row or column totals above.

### Conditional

`P(Y | X) = P(X, Y) / P(X)`.

`P(umbrella = Yes | Rainy) = 0.30 / 0.40 = 0.75`.

```python
joint = np.array([[0.10, 0.50],
                  [0.30, 0.10]])          # rows: Sunny, Rainy; cols: Yes, No

marg_weather = joint.sum(axis=1)          # [0.6 0.4]
marg_umbrella = joint.sum(axis=0)         # [0.4 0.6]
cond_umbrella_given_rain = joint[1] / marg_weather[1]
print(marg_weather, marg_umbrella, cond_umbrella_given_rain)      # [0.6 0.4] [0.4 0.6] [0.75 0.25]

independent = np.outer(marg_weather, marg_umbrella)
print(np.allclose(joint, independent))     # False → not independent
```

If the joint equals the product of the marginals, the variables are independent.

### Multivariate Gaussian 🟡

Several variables with a mean **vector** and a **covariance matrix**.

```python
mean = [0, 0]
cov = [[1.0, 0.8],
       [0.8, 1.0]]
pts = rng.multivariate_normal(mean, cov, size=1000)
plt.scatter(pts[:, 0], pts[:, 1], alpha=0.4); plt.axis("equal"); plt.show()
```

---

## 11. Law of large numbers and central limit theorem 🟡

### Law of large numbers (LLN)

> The more samples you take, the closer the sample average gets to the true expected value.

```python
rolls = rng.integers(1, 7, size=10_000)
running_mean = np.cumsum(rolls) / np.arange(1, len(rolls) + 1)

plt.plot(running_mean)
plt.axhline(3.5, color="r", linestyle="--", label="true mean 3.5")
plt.xscale("log"); plt.xlabel("number of rolls"); plt.legend(); plt.show()
```

Why it matters: evaluating a model on a bigger test set gives a more reliable accuracy.

### Central limit theorem (CLT)

> The **average (or sum) of many independent random values** looks **Gaussian**, no matter the shape of the original distribution.

Details: for `n` samples of a variable with mean `μ` and standard deviation `σ`, the sample mean is approximately Gaussian with mean `μ` and standard deviation `σ / sqrt(n)`.

```python
fig, axes = plt.subplots(1, 4, figsize=(15, 3))
for ax, n in zip(axes, [1, 2, 5, 50]):
    means = rng.exponential(1.0, size=(20_000, n)).mean(axis=1)    # a very skewed distribution
    ax.hist(means, bins=50, density=True)
    ax.set_title(f"mean of n = {n}")
plt.tight_layout(); plt.show()
```

The skewed exponential becomes a bell curve as `n` grows.

Check the `σ / sqrt(n)` rule:

```python
n = 50
means = rng.exponential(1.0, size=(20_000, n)).mean(axis=1)
print(means.std())            # about 1 / sqrt(50) = 0.1414
```

### Why it matters

| Use | Reason |
|---|---|
| **Confidence intervals** (Week 8) | Sample means are Gaussian, so you can compute margins of error |
| **A/B tests** | Same reason |
| Noise often looks Gaussian | Many small effects add up |
| Standard error shrinks like `1 / sqrt(n)` | To halve the error, you need 4× the data |

---

## 12. Monte Carlo simulation 🟡

**Monte Carlo** = estimate an answer by random sampling. Useful when the exact math is hard.

### Estimate π

Throw random points into a unit square. The fraction inside the quarter circle is `π/4`.

```python
n = 1_000_000
pts = rng.uniform(0, 1, size=(n, 2))
inside = (pts ** 2).sum(axis=1) < 1
print(4 * inside.mean())        # about 3.14
```

### Birthday problem

How likely is it that two people share a birthday in a group of 23?

```python
def birthday_sim(people, trials=20_000):
    hits = 0
    for _ in range(trials):
        b = rng.integers(0, 365, people)
        if len(set(b)) < people:
            hits += 1
    return hits / trials

print(birthday_sim(23))          # about 0.507  (surprisingly high)
```

Exact: `1 − (365/365 · 364/365 · ... · 343/365) ≈ 0.507`.

### Monty Hall

You pick one of three doors. The host (who knows where the car is) opens a different door with a goat. Should you switch?

```python
def monty(switch, trials=100_000):
    wins = 0
    for _ in range(trials):
        car = rng.integers(3)
        pick = rng.integers(3)
        # host opens a goat door that is neither the pick nor the car
        options = [d for d in range(3) if d != pick and d != car]
        opened = options[rng.integers(len(options))]
        if switch:
            pick = [d for d in range(3) if d != pick and d != opened][0]
        wins += (pick == car)
    return wins / trials

print("stay:", monty(False))     # about 0.333
print("switch:", monty(True))    # about 0.667
```

Switching wins 2/3 of the time. When intuition and math disagree, simulate.

### Why Monte Carlo matters in AI

- Sampling from models (language model decoding).
- Estimating expectations that have no closed form.
- Reinforcement learning rollouts (Month 10).
- Bayesian inference (MCMC, awareness only).

### Markov chains 🟢

A process where the next state depends only on the current state. Example: weather today predicts tomorrow.

```python
P = np.array([[0.8, 0.2],      # from Sunny: 80% stay sunny, 20% rain
              [0.4, 0.6]])     # from Rainy: 40% turn sunny, 60% stay rainy
state = np.array([1.0, 0.0])   # start sunny
for day in range(20):
    state = state @ P
print(state)                   # settles near [0.667, 0.333], the stationary distribution
```

Used in language modeling (n-grams), PageRank, MCMC and RL (Markov decision processes).

---

## 13. Deliverable: probability simulations

**Notebook title:** *Probability simulations.*

Goal: verify theory with simulation. For each section, show the **formula or exact answer**, the **simulation**, and a **plot or comparison**.

### Section 1: basic probability

1. Fair die, two dice sum distribution: simulate 200,000 rolls of two dice and plot the histogram next to the exact probabilities (`1/36` to `6/36`).
2. "At least one 6 in four rolls" exact vs simulated.
3. Birthday problem for group sizes 5, 10, 23, 40, 60 as a plot, with the exact curve.

```python
sizes = np.arange(2, 71)
exact = [1 - np.prod([(365 - i) / 365 for i in range(n)]) for n in sizes]
plt.plot(sizes, exact); plt.axhline(0.5, color="gray", ls="--"); plt.xlabel("people"); plt.show()
```

### Section 2: Bayes

1. The medical test example: exact posterior and a simulation of 1,000,000 people.
2. Vary prevalence (0.1%, 1%, 10%, 50%) and plot the posterior. Explain the base rate effect.
3. Monty Hall: stay vs switch.

```python
def medical_sim(n=1_000_000, prev=0.01, sens=0.99, fpr=0.05):
    sick = rng.random(n) < prev
    pos = np.where(sick, rng.random(n) < sens, rng.random(n) < fpr)
    return sick[pos].mean()

print(medical_sim())      # about 0.167
```

### Section 3: distributions

For each of Bernoulli, Binomial, Poisson, Uniform, Gaussian, Exponential:

1. Draw 100,000 samples with `rng`.
2. Plot a histogram (`density=True`) with the theoretical PMF or PDF overlaid.
3. Compare sample mean and variance to the formulas.

Make a summary table:

| Distribution | Sample mean | Theory mean | Sample var | Theory var |
|---|---|---|---|---|
| Binomial(10, 0.3) | | 3.0 | | 2.1 |
| Poisson(4) | | 4 | | 4 |
| Uniform(2, 8) | | 5 | | 3 |
| Normal(0, 2) | | 0 | | 4 |
| Exponential(rate 4) | | 0.25 | | 0.0625 |

### Section 4: law of large numbers

Plot running means for a die, a coin, and a Gaussian. Run 5 separate sequences on the same plot to show they all converge.

### Section 5: central limit theorem

Show the sample mean of `n = 1, 2, 5, 30, 100` for **three** starting distributions: uniform, exponential, and a bimodal one (mix of two Gaussians). Overlay the Gaussian predicted by the CLT. Verify the `σ / sqrt(n)` rule in a table.

```python
def clt_demo(sampler, ns, true_sigma):
    for n in ns:
        means = sampler((20_000, n)).mean(axis=1)
        print(f"n={n:<4} observed std={means.std():.4f}  predicted={true_sigma / np.sqrt(n):.4f}")

clt_demo(lambda size: rng.uniform(0, 1, size), [1, 5, 30, 100], true_sigma=np.sqrt(1 / 12))
```

### Section 6: Monte Carlo

1. Estimate π with 10², 10⁴, 10⁶ points. Plot the error against the sample size on a log-log plot (it should fall like `1 / sqrt(n)`).
2. Estimate `P(X + Y > 1.5)` for two independent `Uniform(0, 1)` variables. Exact answer is `0.125`.

### Section 7: joint distributions

Build the weather and umbrella table in NumPy. Compute marginals, conditionals, and test for independence. Add a simulated dataset and compare empirical frequencies with the table.

### Section 8: conclusion

Write 6–10 sentences:

- Which result surprised you most (probably Bayes or birthday)?
- Where did simulation and theory agree, and how close?
- How does the CLT connect to evaluating a model on a test set?

### Deliverable checklist

- [ ] Each experiment has exact theory, simulation and a plot.
- [ ] A distribution summary table with sample vs theory.
- [ ] LLN and CLT plots.
- [ ] Monte Carlo error decreasing with sample size.
- [ ] Written conclusion.
- [ ] Pushed to GitHub.

---

## 14. Exercises

1. Two fair coins are flipped. What is the probability of exactly one head?
2. A bag has 3 red and 2 blue balls. Two are drawn **without replacement**. What is the probability both are red?
3. `P(rain) = 0.3`, `P(late | rain) = 0.5`, `P(late | no rain) = 0.1`. Find `P(late)` and then `P(rain | late)`.
4. A factory has two machines: A makes 60% of items with a 2% defect rate, B makes 40% with a 5% defect rate. An item is defective. What is the probability it came from B?
5. A random variable takes values 1, 2, 3 with probabilities 0.2, 0.5, 0.3. Find `E[X]` and `Var(X)`.
6. If `X` has mean 10 and variance 4, what are the mean and variance of `3X − 2`?
7. Using the binomial formula, what is the probability of at least 2 heads in 4 fair flips?
8. Calls arrive at a rate of 2 per minute (Poisson). What is the probability of no calls in one minute?
9. Heights are Normal(170, 8). What fraction of people are taller than 186 cm (two standard deviations above the mean)?
10. Simulate 10,000 averages of 40 dice rolls. What mean and standard deviation do you expect? Check by code.
11. Why can `P(X = 5)` be exactly 0 for a continuous variable even though 5 is possible?
12. Two variables have correlation 0. Does that mean they are independent? Give a counter-example.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | `0.5` |
| 2 | `(3/5)·(2/4) = 0.3` |
| 3 | `P(late) = 0.5·0.3 + 0.1·0.7 = 0.22`. `P(rain \| late) = 0.15/0.22 ≈ 0.682` |
| 4 | `0.05·0.4 / (0.02·0.6 + 0.05·0.4) = 0.02 / 0.032 = 0.625` |
| 5 | `E = 2.1`, `E[X²] = 0.2 + 2 + 2.7 = 4.9`, `Var = 4.9 − 4.41 = 0.49` |
| 6 | Mean `28`, variance `9·4 = 36` |
| 7 | `1 − (1/16 + 4/16) = 11/16 = 0.6875` |
| 8 | `e⁻² ≈ 0.135` |
| 9 | About `2.3%` (`z = 2`, one-sided tail ≈ 0.0228) |
| 10 | Mean `3.5`, std `1.708 / sqrt(40) ≈ 0.27` |
| 11 | Probability is area under a density, and a single point has zero width |
| 12 | No. `X ~ Uniform(−1, 1)` and `Y = X²` have correlation 0 but `Y` is fully determined by `X` |

---

## 15. Common mistakes

| Mistake | Fix |
|---|---|
| Confusing `P(A \| B)` with `P(B \| A)` | Write out which is the condition. Use Bayes to convert |
| Ignoring the base rate | Always ask how common the thing is overall |
| Multiplying probabilities that are not independent | Use `P(A)·P(B \| A)` |
| Adding probabilities of events that overlap | Subtract the overlap |
| Thinking a PDF value is a probability | A PDF is density. Probability needs an area |
| Dividing by `n` instead of `n − 1` for sample variance | Use `ddof=1` |
| "Due for a win" (gambler's fallacy) | Independent events have no memory |
| Treating correlation as causation | Look for confounders |
| Forgetting to seed the random generator | Use `default_rng(seed)` for repeatable results |
| Expecting small simulations to match theory exactly | Error shrinks like `1 / sqrt(n)` |

---

## 16. Self-check

- [ ] I can compute probabilities with the complement, addition and multiplication rules.
- [ ] I can compute conditional probability from a table.
- [ ] I can apply Bayes' theorem, and explain the base rate effect.
- [ ] I can explain discrete vs continuous random variables.
- [ ] I can say the difference between PMF, PDF and CDF.
- [ ] I can compute expectation, variance and standard deviation.
- [ ] I can explain covariance and correlation, and their limits.
- [ ] I know when to use Bernoulli, Binomial, Poisson, Uniform and Gaussian.
- [ ] I know the 68–95–99.7 rule.
- [ ] I can state the LLN and CLT and show them in code.
- [ ] I can use Monte Carlo simulation to check an answer.
- [ ] My simulations notebook is on GitHub.

### Quick quiz

1. A test is 99% accurate. Does a positive result mean 99% chance of disease? **No. It depends on the base rate (Bayes).**
2. What is the mean of Binomial(100, 0.2)? **20**
3. What does the CLT say about averages? **They become approximately Gaussian as `n` grows, with std `σ / sqrt(n)`.**
4. What is the area under any PDF? **1**
5. Why does the Poisson distribution matter in system design? **It models arrivals, such as requests per second.**

### 🎥 Parallel watching

StatQuest (Josh Starmer): probability, distributions, and the central limit theorem playlists.

[⬅ Week 6](week-06-calculus.md) · [Month 2 index](README.md) · [Next: Week 8 ➡](week-08-statistics-mle-information-theory.md)
