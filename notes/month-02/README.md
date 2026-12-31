# ➗ Month 2: Mathematics Core

[📅 Back to the 14-month plan](../../AI-Learning-Plan-14-Months.md) · [🗺️ Roadmap](../../AI-Learning-Roadmap.md) · [⬅ Month 1 notes](../month-01/README.md)

> Deep study notes for Weeks 5–8. Every idea is paired with NumPy code, so you can see the math run. Each note has plain-language explanations, worked examples, a deliverable walkthrough, exercises with answers, common mistakes, and a self-check.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📚 Weekly notes

| Week | Notes | Main topics | Deliverable |
|:---:|---|---|---|
| **5** | [Linear Algebra](week-05-linear-algebra.md) | Vectors, dot product, norms, matrix multiplication, inverse, transformations, rank, determinant, projections, eigenvalues, SVD | Notebook: image compression with SVD |
| **6** | [Calculus](week-06-calculus.md) | Derivatives and rules, numerical differentiation, partial derivatives, gradient, chain rule, backprop by hand, gradient descent in 1D and 2D, Jacobian, Hessian | Notebook: gradient descent visualized |
| **7** | [Probability](week-07-probability.md) | Events, conditional probability, Bayes, random variables, PMF/PDF/CDF, expectation and variance, distributions, LLN, CLT, Monte Carlo | Notebook: probability simulations |
| **8** | [Statistics, MLE and Information Theory](week-08-statistics-mle-information-theory.md) | Descriptive stats, bias-variance, confidence intervals, hypothesis tests, A/B tests, MLE, MAP, entropy, cross-entropy, KL divergence, softmax | Notebook: MLE and cross-entropy from scratch |

---

## 🗓️ Suggested weekly schedule

| Day | What to do |
|---|---|
| Mon – Thu | Read one section at a time. Type every example yourself and change the numbers to see what happens. |
| Fri – Sat | Do the exercises by hand first, then build the deliverable notebook without the notes open. |
| Sun | Take the self-check and quiz. Write a short summary in your own words. Push your code to GitHub. |

## 🔗 How the weeks connect

```text
Week 5  Linear algebra     data = vectors and matrices, models = transformations
   ↓
Week 6  Calculus           how a change in a weight changes the loss (gradients)
   ↓
Week 7  Probability        describing uncertainty and randomness
   ↓
Week 8  Statistics + MLE   turning data into estimates, and deriving loss functions
   ↓
Month 3: classical ML, where you use all four ideas at once
```

## 🧩 Where each idea shows up later

| Idea | Used in |
|---|---|
| Dot product, matrix multiply | Every neural network layer (Month 5), attention (Month 7) |
| Eigenvectors, SVD | PCA (Month 4), recommenders, LoRA fine-tuning (Month 9) |
| Gradient, chain rule | Backpropagation (Month 5), training every model |
| Bayes' theorem | Naive Bayes (Month 3), Bayesian methods |
| Gaussian, CLT | Initialization, noise, confidence intervals |
| MLE | Where MSE and cross-entropy losses come from |
| Cross-entropy, KL divergence | Classification, language models, RLHF |
| Bias-variance | Regularization, cross-validation, ensembles (Month 3) |
| Hypothesis tests, A/B | Evaluating models and product changes |

## 🎥 Parallel watching (2 h/week)

- 3Blue1Brown, *Essence of Linear Algebra* episodes 7–16, *Essence of Calculus*, and *Neural Networks* chapters 1–4.
- StatQuest: probability, distributions, CLT, MLE, entropy, cross-entropy, KL divergence.
- Book (optional, you may already have it): *Mathematics for Machine Learning*, chapters 2–6.

## 🏁 Month 2 checkpoint

Without notes:

- Derive the gradient of mean squared error and of logistic (binary cross-entropy) loss by hand.
- Explain how the chain rule leads to backpropagation.
- Explain MLE and how it produces MSE and cross-entropy.
- Compute an eigendecomposition and SVD in NumPy and say what they mean.

The full checklist is at the end of [Week 8](week-08-statistics-mle-information-theory.md#19-month-2-final-checkpoint).

[Start Week 5 ➡](week-05-linear-algebra.md)
