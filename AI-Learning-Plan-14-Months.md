<div align="center">

# 🚀 AI Zero-to-Hero

### A 56-week plan from Python basics to deploying LLM applications

![Duration](https://img.shields.io/badge/Duration-14%20months-blue)
![Weeks](https://img.shields.io/badge/Weeks-56-green)
![Effort](https://img.shields.io/badge/Effort-10--14%20h%2Fweek-orange)
![Output](https://img.shields.io/badge/Output-1%20deliverable%2Fweek-purple)

</div>

---

## 🎨 Legend

| Tag | Meaning | What to do |
|:---:|---|---|
| 🔴 | **Focus** | Master it. Build it from scratch. |
| 🟡 | **Working** | Learn it and use it through libraries. |
| 🟢 | **Aware** | Know it exists and when to use it. |

---

## 🗺️ Big Picture

| 📅 Month | 🗓️ Weeks | 🎯 Phase |
|:---:|:---:|---|
| 1 | 1–4 | 🐍 Setup, Python, NumPy, pandas |
| 2 | 5–8 | ➗ Math core: linear algebra, calculus, probability, statistics |
| 3–4 | 9–16 | 📊 Classical machine learning |
| 5–6 | 17–24 | 🧠 Deep learning: backprop, PyTorch, CNNs, attention |
| 7 | 25–28 | 🔧 Transformers from scratch |
| 8–9 | 29–36 | 🤖 LLM apps, RAG, agents, LoRA, evaluation |
| 10 | 37–40 | 🎨 NLP, generative models, reinforcement learning |
| 11–12 | 41–48 | 🏭 MLOps and production |
| 13 | 49–52 | 🏆 Capstone, specialization, portfolio |
| 14 | 53–56 | 🔬 Advanced topics, research, job readiness |

## 🔁 Weekly Rhythm

| 📚 Mon – Thu | 🛠️ Fri – Sat | 📝 Sunday |
|---|---|---|
| Learn the topic<br>Code along | Build from scratch<br>No tutorial open | Review and summarize<br>Push code, plan next week |

> **Rule:** every week ends with a deliverable pushed to GitHub. If you can't produce it, repeat the week instead of moving on.

---

# 🐍 Month 1: Setup, Python, Scientific Python

> 📆 Weeks 1–4 · 📘 **Deep notes:** click a week number below, or open the [Month 1 notes index](notes/month-01/README.md).

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **[1 📘](notes/month-01/week-01-tools-and-python-basics.md)**<br>Tools and basics | 🟡 Python, venv/uv<br>🟡 VS Code, Jupyter<br>🟡 Git and GitHub<br>🟡 Command line<br>🟡 Types, loops, conditionals<br>🟢 Docker overview | Create a repo and virtual environment. Solve 15 small exercises. | Repo with a notebook that prints a plot |
| **[2 📘](notes/month-01/week-02-core-python-and-oop.md)**<br>Core Python and OOP | 🔴 Functions, lambda, comprehensions<br>🔴 list, tuple, dict, set<br>🔴 Classes, inheritance<br>🟡 File I/O, JSON, CSV<br>🟡 try/except, modules | A command-line expense tracker using classes and file storage. | CLI project with a README |
| **[3 📘](notes/month-01/week-03-numpy.md)**<br>NumPy | 🔴 Arrays, shapes, dtype<br>🔴 Indexing, slicing<br>🔴 Broadcasting, vectorization<br>🔴 axis operations, `linalg`<br>🟡 Generators, decorators | Implement mean, std, dot product, matmul with and without loops. Compare speed. | Notebook: vectorization vs loops |
| **[4 📘](notes/month-01/week-04-pandas-and-plotting.md)**<br>pandas and plots | 🔴 DataFrame, filtering<br>🔴 groupby, merge, pivot<br>🔴 Missing values<br>🟡 Matplotlib, Seaborn<br>🟡 Big-O basics | Clean and analyze a public dataset (e.g. Titanic). | Analysis report with 4+ plots |

> 🧮 **Math in parallel (2 h/week):** 3Blue1Brown "Essence of Linear Algebra", episodes 1–6.
>
> 🏁 **Checkpoint:** clean a messy CSV, compute statistics, plot and report without looking up basic syntax.

---

# ➗ Month 2: Mathematics Core

> 📆 Weeks 5–8 · Pair every concept with NumPy code. · 📘 **Deep notes:** click a week number below, or open the [Month 2 notes index](notes/month-02/README.md).

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **[5 📘](notes/month-02/week-05-linear-algebra.md)**<br>Linear algebra | 🔴 Dot product, norms<br>🔴 Matrix multiplication, inverse<br>🔴 Eigenvalues, eigenvectors<br>🔴 SVD<br>🟡 Rank, span, basis, determinant | Eigendecomposition and SVD in NumPy. Compress an image with truncated SVD. | Notebook: image compression with SVD |
| **[6 📘](notes/month-02/week-06-calculus.md)**<br>Calculus | 🔴 Derivatives, chain rule<br>🔴 Partial derivatives, gradient<br>🔴 Computational graph<br>🟡 Jacobian, Hessian, integrals | Numerical differentiation. Gradient descent on 1D and 2D functions, with the path plotted. | Notebook: gradient descent visualized |
| **[7 📘](notes/month-02/week-07-probability.md)**<br>Probability | 🔴 Conditional probability, Bayes<br>🔴 PMF, PDF, CDF<br>🔴 Expectation, variance, covariance<br>🔴 Gaussian, Binomial, Poisson<br>🟢 Beta, Gamma, Dirichlet | Simulate distributions. Verify the law of large numbers and the central limit theorem. | Notebook: probability simulations |
| **[8 📘](notes/month-02/week-08-statistics-mle-information-theory.md)**<br>Statistics and information | 🔴 Bias-variance tradeoff<br>🔴 MLE<br>🔴 Entropy, cross-entropy, KL<br>🟡 Confidence intervals, hypothesis tests, A/B<br>🟡 MAP | Fit a Gaussian by MLE by hand and in code. Analyze a synthetic A/B test. | Notebook: MLE and cross-entropy from scratch |

> 🏁 **Checkpoint:** derive the gradient of MSE and logistic loss by hand. Explain how the chain rule leads to backpropagation.

---

# 📊 Month 3: Classical ML I

> 📆 Weeks 9–12 · Andrew Ng's ML Specialization + scikit-learn · 📘 **Deep notes:** click a week number below, or open the [Month 3 notes index](notes/month-03/README.md).

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **[9 📘](notes/month-03/week-09-ml-workflow-and-linear-regression.md)**<br>Linear regression | 🔴 ML workflow, train/val/test<br>🔴 Overfitting, data leakage<br>🔴 MSE, normal equation<br>🔴 Gradient descent | Linear regression from scratch (both methods). Compare with scikit-learn. | `linear_regression.py` + notebook |
| **[10 📘](notes/month-03/week-10-logistic-regression-and-regularization.md)**<br>Logistic regression | 🔴 Sigmoid, cross-entropy<br>🔴 Decision boundary<br>🔴 L1, L2, elastic net<br>🟡 Polynomial features | Logistic regression from scratch with L2. Plot decision boundaries. | `logistic_regression.py` + notebook |
| **[11 📘](notes/month-03/week-11-evaluation-metrics-and-decision-trees.md)**<br>Evaluation and trees | 🔴 Precision, recall, F1<br>🔴 Confusion matrix, ROC-AUC, PR<br>🔴 RMSE, MAE, R²<br>🔴 k-fold, stratified CV<br>🔴 Decision trees (Gini, entropy) | Decision tree from scratch. A reusable metrics helper. | `decision_tree.py` + metrics notebook |
| **[12 📘](notes/month-03/week-12-ensembles-and-titanic.md)**<br>Ensembles | 🔴 Random forests, bagging<br>🔴 XGBoost, LightGBM, CatBoost<br>🟡 Hyperparameter tuning<br>🟢 AdaBoost | Kaggle **Titanic** with a pipeline, cross-validation, and tuning. | Kaggle submission + write-up |

---

# 📊 Month 4: Classical ML II

> 📆 Weeks 13–16 · 📘 **Deep notes:** click a week number below, or open the [Month 4 notes index](notes/month-04/README.md).

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **[13 📘](notes/month-04/week-13-more-algorithms.md)**<br>More algorithms | 🟡 SVM, kernels<br>🟡 k-NN<br>🟡 Naive Bayes<br>🟡 Stacking, ensembling | Compare 6 algorithms on one dataset with the same CV setup. | Model comparison notebook |
| **[14 📘](notes/month-04/week-14-unsupervised-learning.md)**<br>Unsupervised | 🔴 k-means<br>🔴 PCA (link to SVD)<br>🟡 DBSCAN, hierarchical<br>🟡 GMM, EM<br>🟡 t-SNE, UMAP, Isolation Forest | k-means and PCA from scratch. Cluster a real dataset. | `kmeans.py`, `pca.py` + notebook |
| **[15 📘](notes/month-04/week-15-feature-engineering-and-pipelines.md)**<br>Features and pipelines | 🔴 Missing values, outliers<br>🔴 Encoding, scaling<br>🔴 sklearn `Pipeline`<br>🟡 Imbalanced data, SHAP<br>🟢 Calibration | Rebuild an earlier project as a clean pipeline. Handle a fraud-style imbalanced set. | Imbalanced classification notebook |
| **[16 📘](notes/month-04/week-16-recommenders-time-series-sql.md)**<br>Recommenders, time series, SQL | 🟡 Collaborative filtering, matrix factorization<br>🟡 ARIMA, Prophet, lag features<br>🔴 SQL: JOIN, GROUP BY, windows | Kaggle **House Prices** end to end. 30 SQL practice queries. | Kaggle submission + SQL file |

> 🏁 **Checkpoint:** two Kaggle tabular projects with pipelines, plus from-scratch linear regression, logistic regression, decision tree, k-means, and PCA.

---

# 🧠 Month 5: Deep Learning I

> 📆 Weeks 17–20 · Karpathy "Zero to Hero", fast.ai, d2l.ai · 📘 **Deep notes:** click a week number below, or open the [Month 5 notes index](notes/month-05/README.md).

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **[17 📘](notes/month-05/week-17-neural-networks-and-backprop.md)**<br>Backprop from scratch | 🔴 Neuron, layers<br>🔴 ReLU, GELU, sigmoid, softmax<br>🔴 Forward pass, loss<br>🔴 Backpropagation | Follow micrograd: a tiny autograd engine and small MLP, no framework. | micrograd-style repo |
| **[18 📘](notes/month-05/week-18-pytorch-fundamentals.md)**<br>PyTorch | 🔴 Tensors, autograd<br>🔴 `nn.Module`, `Dataset`, `DataLoader`<br>🔴 Training and validation loops<br>🔴 Checkpointing, shape debugging | MLP on MNIST or Fashion-MNIST with a clean training loop. | Reusable `train.py` template |
| **[19 📘](notes/month-05/week-19-optimization-and-regularization.md)**<br>Optimization | 🔴 SGD, momentum, Adam, AdamW<br>🔴 LR schedules, warmup<br>🔴 BatchNorm, LayerNorm<br>🔴 Dropout, weight decay<br>🟡 Initialization, mixed precision | Controlled experiments: same model, different optimizers and regularizers. | Experiment comparison notebook |
| **[20 📘](notes/month-05/week-20-diagnosing-training-and-makemore.md)**<br>Diagnosing training | 🔴 Exploding, vanishing gradients<br>🔴 Bad learning rates<br>🟡 TensorBoard, W&B<br>🟢 TensorFlow, JAX | Karpathy makemore parts 1–3: character-level language model with an MLP. | Character-level model + experiment log |

---

# 🧠 Month 6: Deep Learning II

> 📆 Weeks 21–24 · 📘 **Deep notes:** click a week number below, or open the [Month 6 notes index](notes/month-06/README.md).

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **[21 📘](notes/month-06/week-21-convolutional-neural-networks.md)**<br>CNNs | 🔴 Convolution, padding, stride<br>🔴 Pooling, receptive field<br>🔴 LeNet, AlexNet, VGG | Train a CNN on CIFAR-10. | CNN notebook with error analysis |
| **[22 📘](notes/month-06/week-22-resnet-and-transfer-learning.md)**<br>ResNet and transfer learning | 🔴 Residual connections, ResNet<br>🔴 Transfer learning, fine-tuning<br>🟢 EfficientNet, MobileNet, ConvNeXt | Fine-tune a pretrained ResNet on a custom image dataset. | Image classifier with a demo |
| **[23 📘](notes/month-06/week-23-vision-survey.md)**<br>Vision survey | 🟡 YOLO detection<br>🟡 U-Net, SAM segmentation<br>🟡 Vision Transformers, CLIP<br>🟢 OCR, pose estimation | Run YOLO on your images. Try CLIP zero-shot classification. | Vision demo notebook |
| **[24 📘](notes/month-06/week-24-embeddings-sequences-and-attention.md)**<br>Embeddings and sequences | 🔴 Word2Vec, GloVe<br>🔴 Attention (Bahdanau)<br>🟡 RNN, LSTM, GRU, seq2seq<br>🟡 Autoencoders | Small RNN/LSTM on text. A simple attention layer. | Sequence model notebook |

> 🏁 **Midpoint checkpoint:** write a full PyTorch training loop with no tutorial, fine-tune a pretrained model, and explain backprop on a whiteboard. Redo any 🔴 topic you can't explain, and adjust the plan if you are ahead or behind.

---

# 🔧 Month 7: Transformers from Scratch

> 📆 Weeks 25–28 · Karpathy "Let's build GPT", The Illustrated Transformer · 📘 **Deep notes:** click a week number below, or open the [Month 7 notes index](notes/month-07/README.md).

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **[25 📘](notes/month-07/week-25-tokenization-and-language-modeling.md)**<br>Tokenization | 🔴 BPE, WordPiece, SentencePiece<br>🔴 Embeddings<br>🔴 Next-token objective, perplexity | BPE tokenizer from scratch. Bigram language model. | Tokenizer + bigram model repo |
| **[26 📘](notes/month-07/week-26-self-attention.md)**<br>Self-attention | 🔴 Scaled dot-product attention<br>🔴 Multi-head attention<br>🔴 Causal masking<br>🔴 Sinusoidal, RoPE positions | Attention and multi-head attention from scratch. Verify shapes and masks. | `attention.py` with shape tests |
| **[27 📘](notes/month-07/week-27-mini-gpt.md)**<br>Mini-GPT | 🔴 Feed-forward block<br>🔴 Residuals<br>🔴 LayerNorm, RMSNorm<br>🔴 Decoder-only architecture | Build and train a mini-GPT on Shakespeare. Generate text. | `mini_gpt` repo with train and sample scripts |
| **[28 📘](notes/month-07/week-28-decoding-and-pretrained-models.md)**<br>Decoding and pretrained models | 🔴 Greedy, beam, top-k, top-p, temperature<br>🔴 BERT vs GPT vs T5<br>🔴 Hugging Face transformers<br>🟡 KV cache, FlashAttention, GQA, scaling laws | Load GPT-2 and BERT. Write your own sampling functions. | Decoding strategy comparison notebook |

> 🏁 **Checkpoint:** explain every line of your own GPT, including the tensor shapes at each step.

---

# 🤖 Month 8: Building with LLMs

> 📆 Weeks 29–32 · Highest practical return. Learn raw API calls before frameworks. · 📘 **Deep notes:** click a week number below, or open the [Month 8 notes index](notes/month-08/README.md).

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **[29 📘](notes/month-08/week-29-apis-and-prompting.md)**<br>APIs and prompting | 🔴 LLM APIs, streaming<br>🔴 Token costs, rate limits<br>🔴 Zero/few-shot, chain-of-thought<br>🔴 Structured JSON output | CLI assistant with streaming, retries, and cost logging. | CLI assistant repo |
| **[30 📘](notes/month-08/week-30-rag-basics.md)**<br>RAG basics | 🔴 Embeddings, semantic search<br>🔴 FAISS, Chroma, pgvector<br>🔴 Chunking, retrieval, citations | RAG over your own documents, with no framework. | RAG v1 repo |
| **[31 📘](notes/month-08/week-31-advanced-rag-and-evaluation.md)**<br>Advanced RAG and evaluation | 🔴 Hybrid search (BM25 + vector)<br>🔴 Reranking, query rewriting<br>🔴 Eval sets, LLM-as-judge<br>🟡 LangChain, LlamaIndex | Create a 50-question eval set. Measure v1, improve, re-measure. | RAG v2 + before/after evaluation report |
| **[32 📘](notes/month-08/week-32-tools-and-agents.md)**<br>Tools and agents | 🔴 Function calling<br>🔴 ReAct loops, planning, memory<br>🟡 MCP, multi-agent, LangGraph<br>🟡 Vision, speech, Whisper | A research-assistant agent with search, calculator, files, step limits, and logging. | Agent repo with traces |

---

# 🤖 Month 9: Training, Fine-Tuning, Evaluating LLMs

> 📆 Weeks 33–36 · 📘 **Deep notes:** click a week number below, or open the [Month 9 notes index](notes/month-09/README.md).

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **[33 📘](notes/month-09/week-33-supervised-fine-tuning.md)**<br>Supervised fine-tuning | 🔴 Pretraining objectives<br>🔴 SFT, instruction tuning<br>🔴 HF `datasets`, `trl`, `Trainer`<br>🟡 Data curation, dedup | Prepare an instruction dataset. Fine-tune a small model. | SFT notebook (Colab or Kaggle GPU) |
| **[34 📘](notes/month-09/week-34-lora-and-qlora.md)**<br>LoRA and QLoRA | 🔴 LoRA, QLoRA<br>🟡 Adapters, `peft`<br>🟢 FSDP, ZeRO, parallelism | QLoRA-fine-tune a 1–3B open model on a task. Compare to the base model. | Fine-tune + before/after evaluation |
| **[35 📘](notes/month-09/week-35-alignment-and-efficiency.md)**<br>Alignment and efficiency | 🟡 RLHF, DPO, RLVR<br>🟡 Distillation, synthetic data<br>🟡 INT8, 4-bit, GGUF, GPTQ, AWQ<br>🟡 Ollama, llama.cpp, vLLM | Run a quantized model locally. Benchmark speed, memory, and quality. | Quantization benchmark notebook |
| **[36 📘](notes/month-09/week-36-evaluation-and-security.md)**<br>Evaluation and security | 🔴 Custom eval sets<br>🔴 Hallucination, grounding<br>🔴 Prompt injection, jailbreaks<br>🟡 Guardrails, bias, tracing<br>🟢 Interpretability | An evaluation harness. Red-team your own RAG app and agent, then fix the findings. | Harness + red-team report |

---

# 🎨 Month 10: NLP, Generative Models, Reinforcement Learning

> 📆 Weeks 37–40

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **37**<br>Classical NLP | 🟡 Preprocessing, n-grams<br>🟡 NER, POS<br>🟡 Classification, sentiment<br>🟡 Summarization, QA, translation<br>🟢 LDA | Text classifier with TF-IDF and with fine-tuned BERT. Compare. | Comparison notebook |
| **38**<br>Generative models | 🟡 VAE<br>🟡 Diffusion (DDPM, latent)<br>🟡 Mixture of Experts<br>🟢 GANs, flows, GNNs, Mamba | Run Stable Diffusion via `diffusers`. Small VAE on MNIST. | Generative models notebook |
| **39**<br>RL fundamentals | 🟡 MDPs, rewards<br>🟡 Bellman equations<br>🟡 Monte Carlo, TD learning<br>🟡 Exploration vs exploitation | Tabular Q-learning on a Gymnasium environment. | Q-learning notebook |
| **40**<br>Deep RL | 🟡 DQN, REINFORCE<br>🟡 Actor-critic, PPO<br>🟡 GRPO and LLM alignment<br>🟢 Multi-agent, model-based RL | Train PPO on CartPole or LunarLander with Stable-Baselines3. | RL project + short write-up |

---

# 🏭 Month 11: MLOps and Production I

> 📆 Weeks 41–44

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **41**<br>APIs | 🔴 FastAPI, Pydantic<br>🟡 Async basics, error handling<br>🟡 Project structure, secrets<br>🟢 pytest for ML code | Wrap your best model or RAG app in a FastAPI service with tests. | API service repo |
| **42**<br>Docker and databases | 🔴 Dockerfile, images<br>🔴 docker-compose<br>🔴 Postgres in an app | Containerize the API with a database. | Dockerized service |
| **43**<br>Tracking and CI/CD | 🟡 MLflow, W&B<br>🟡 GitHub Actions<br>🟢 DVC | Add experiment tracking and a CI pipeline (lint, test, build). | CI-passing repo |
| **44**<br>Cloud deployment | 🟡 Compute, storage, IAM<br>🟡 Managed ML services<br>🟢 Kubernetes | Deploy your container to a cloud service or a small VM. | A live, working URL |

---

# 🏭 Month 12: MLOps II and Capstone Start

> 📆 Weeks 45–48

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **45**<br>Performance | 🟡 Batching, caching, latency<br>🟡 vLLM, Triton<br>🟡 Cost control<br>🟢 ONNX, TensorRT | Load-test your service. Add caching and measure the change. | Load test report |
| **46**<br>Monitoring | 🟡 Logs, metrics, tracing<br>🟡 Data and concept drift<br>🟡 Privacy, responsible AI<br>🟢 Feature stores, Airflow, Spark | Structured logging and a basic dashboard on the deployed service. | Monitoring dashboard + docs |
| **47**<br>Capstone planning | 🔴 One-page design<br>🔴 Metrics and success criteria | Data pipeline and a baseline version. | Design doc + baseline |
| **48**<br>Capstone build | 🔴 Core features<br>🔴 Evaluation | Implement the main model or system and its evaluation. | Working core system |

### 🏆 Capstone options (pick one)

| # | Option |
|:---:|---|
| 1 | **LLM app:** RAG plus agents with evaluation, monitoring, and a UI |
| 2 | **Fine-tuned model:** domain-specific, with a served API |
| 3 | **Computer vision:** detection or segmentation demo |
| 4 | **Tabular or time-series system** with drift monitoring |
| 5 | **Research reproduction:** reimplement a recent paper |

---

# 🏆 Month 13: Capstone, Specialization, Portfolio

> 📆 Weeks 49–52

| Week | 🎯 Focus | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **49**<br>Improve | Error analysis, fix weakest parts | Complete features. Improve using evaluation results. | Capstone with measured gains |
| **50**<br>Ship | Deployment, monitoring, security | Security review, documentation, architecture diagram. | Deployed capstone with README and evaluation report |
| **51**<br>Specialize | 🔴 Pick one: LLM engineering, vision, NLP, RL, MLOps, or research | A focused course and one extra project. | Specialization mini-project |
| **52**<br>Portfolio | Presentation | Clean up repos. Write 2–3 posts (what you built, what failed, the numbers). Record a short demo video. | Public portfolio |

---

# 🔬 Month 14: Advanced Topics and Job Readiness

> 📆 Weeks 53–56

| Week | 📖 Learn | 🛠️ Build | ✅ Deliverable |
|:---:|---|---|---|
| **53**<br>Advanced sampler | 🟢 Learning theory<br>🟢 Bayesian methods<br>🟢 Causal inference<br>🟢 Meta-learning<br>🟢 Continual, federated learning | Read one overview per topic and note what interests you. | Reading notes |
| **54**<br>Reading research | 🟢 arXiv, Papers with Code<br>🟢 Reasoning models, test-time compute<br>🟢 Efficient inference<br>🟢 World models, AI safety | Read 3 papers. Write a one-page summary of each. | Paper summaries |
| **55**<br>Reproduce or contribute | 🟢 Open-source ML projects | Reimplement one paper's core idea at small scale, or contribute to an open-source ML project. | Reproduction repo or merged pull request |
| **56**<br>Interview preparation | 🔴 ML fundamentals Q&A<br>🔴 Coding practice<br>🔴 ML system design<br>🔴 Explaining your projects | Three mock interviews. Share your portfolio and apply. | Resume, portfolio links, interview notes |

---

# 🧭 Keeping on Track

| ✅ Monthly review | 🐢 If you fall behind | ⚡ Fast track (about 6 months) |
|---|---|---|
| Can I explain the 🔴 topics without notes?<br>Did I build the core algorithms from scratch?<br>Is every deliverable on GitHub?<br>What did I skip? Schedule it.<br>Reteach the hardest concept in writing. | Do not compress. Repeat the week.<br>16 months is still a success.<br>Stuck for over 2 hours? Write the question down and return tomorrow. | Weeks 1–4 Python<br>Light math, Weeks 5–8<br>ML basics, Weeks 9–12 (skim)<br>Weeks 17–20 neural nets and PyTorch<br>Weeks 25–28 transformers<br>Weeks 29–36 and 41–44 LLM apps and deployment |

---

# 📚 Resources by Phase

| Phase | Resources |
|---|---|
| 🐍 Python, NumPy, pandas | Python tutorial, Kaggle Learn, library docs |
| ➗ Math | 3Blue1Brown, Khan Academy, StatQuest, *Mathematics for Machine Learning* |
| 📊 Classical ML | Andrew Ng's ML Specialization, scikit-learn docs, Kaggle |
| 🧠 Deep learning | Karpathy "Zero to Hero", fast.ai, d2l.ai, PyTorch tutorials |
| 🔧 Transformers and LLMs | Karpathy "Let's build GPT", Hugging Face LLM course, Stanford CS224N and CS336, Jay Alammar, Lilian Weng |
| 🎮 Reinforcement learning | Hugging Face Deep RL course, Sutton and Barto, David Silver lectures |
| 🏭 MLOps | Made With ML, Full Stack Deep Learning, FastAPI and Docker docs |
| 🔬 Research | arXiv, Papers with Code |

---

# 🎯 Where You Will Be After 14 Months

| 🛠️ Build | 🧪 Train | 🚢 Ship |
|---|---|---|
| Neural networks and a small GPT from scratch<br>RAG and agent applications | Fine-tune open models with LoRA<br>Measure improvements with evaluation sets | Containerized APIs with monitoring<br>A public portfolio and a capstone |

<div align="center">

<sub>Course and resource names were not re-checked for current availability.</sub>

</div>
