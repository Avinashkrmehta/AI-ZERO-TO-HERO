# AI Zero-to-Hero: Detailed Topic Index

## How to read this index

| Tag | Meaning | What to do |
|---|---|---|
| 🔴 **FOCUS** | Core skill. Interviews and real work depend on it. | Study deeply, implement from scratch, do exercises. |
| 🟡 **WORKING** | Needed to be productive. | Learn the concept, use it via libraries, build one small example. |
| 🟢 **AWARE** | Good to know exists. | Read an overview, know when to use it, revisit only if needed. |

Time estimates assume 1–2 hours a day. Each stage ends with a **checkpoint**. Do not move on until you can pass it.

---

## STAGE 0: Setup and Tools (1 week)

| Topic | Tag | Notes |
|---|---|---|
| Python installation, virtual environments (venv/conda/uv) | 🟡 | Always isolate projects. |
| Jupyter Notebook / VS Code notebooks | 🟡 | For experiments. |
| Git and GitHub basics (commit, branch, push, pull request) | 🟡 | Every project goes on GitHub. |
| Command line basics | 🟡 | Navigation, pip, running scripts. |
| Google Colab / Kaggle notebooks (free GPU) | 🟡 | Use when you need a GPU. |
| Docker basics | 🟢 | Revisit in the deployment stage. |

**Checkpoint:** Create a repo, a virtual environment, and run a notebook that prints a plot.

---

## STAGE 1: Python for AI (3–4 weeks)

### 1.1 Core Python
| Topic | Tag |
|---|---|
| Variables, types, operators | 🟡 |
| Conditionals, loops, comprehensions | 🔴 |
| Functions, arguments, `*args/**kwargs`, lambda | 🔴 |
| Data structures: list, tuple, dict, set | 🔴 |
| Strings and f-strings, file I/O, JSON/CSV | 🟡 |
| Error handling (try/except) | 🟡 |
| Modules, packages, imports | 🟡 |
| Object-oriented programming: classes, inheritance, dunder methods | 🔴 (PyTorch is class-based) |
| Iterators, generators, decorators, context managers | 🟡 |
| Type hints, logging, `argparse` | 🟢 |
| Async, multithreading, multiprocessing | 🟢 |
| Testing with `pytest` | 🟢 |

### 1.2 Scientific Python stack
| Library | Topics | Tag |
|---|---|---|
| **NumPy** | arrays, shapes, dtype, indexing and slicing, broadcasting, vectorization, reshape/transpose, axis operations, random, linear algebra functions | 🔴 |
| **pandas** | Series/DataFrame, read/write files, selecting/filtering, groupby, merge/join, pivot, missing values, apply, time series | 🔴 |
| **Matplotlib** | line/scatter/hist/bar plots, subplots, labels | 🟡 |
| **Seaborn / Plotly** | statistical and interactive plots | 🟢 |
| SciPy | optimization, stats, sparse matrices | 🟢 |

### 1.3 Data structures and algorithms (light)
| Topic | Tag |
|---|---|
| Big-O notation | 🟡 |
| Sorting, searching, hashing | 🟡 |
| Trees, graphs, heaps | 🟢 |
| Dynamic programming | 🟢 |

**Checkpoint:** Clean a messy CSV with pandas, compute statistics with NumPy, and produce 4 plots without looking up basic syntax.

---

## STAGE 2: Mathematics (6–8 weeks, run in parallel with Stages 1 and 3)

Learn the math just in time. Do not postpone coding until the math is "finished".

### 2.1 Linear Algebra
| Topic | Tag |
|---|---|
| Scalars, vectors, matrices, tensors | 🔴 |
| Vector operations, dot product, norms (L1, L2) | 🔴 |
| Matrix multiplication, transpose, inverse | 🔴 |
| Linear transformations (geometric view) | 🔴 |
| Systems of linear equations | 🟡 |
| Rank, linear independence, basis, span | 🟡 |
| Eigenvalues and eigenvectors | 🔴 |
| Singular Value Decomposition (SVD) | 🔴 |
| PCA connection | 🔴 |
| Orthogonality, projections | 🟡 |
| Determinant | 🟡 |
| Matrix decompositions (LU, QR, Cholesky) | 🟢 |

### 2.2 Calculus
| Topic | Tag |
|---|---|
| Functions, limits, derivatives | 🔴 |
| Rules: product, quotient, chain rule | 🔴 |
| Partial derivatives, gradient | 🔴 |
| Jacobian, Hessian | 🟡 |
| Gradient descent geometry | 🔴 |
| Integrals (basic) | 🟡 |
| Taylor series | 🟢 |
| Multivariable chain rule and the computational graph (basis of backprop) | 🔴 |

### 2.3 Probability
| Topic | Tag |
|---|---|
| Sample space, events, conditional probability | 🔴 |
| Bayes' theorem | 🔴 |
| Random variables, PMF/PDF/CDF | 🔴 |
| Expectation, variance, covariance, correlation | 🔴 |
| Distributions: Bernoulli, Binomial, Poisson, Uniform, Gaussian | 🔴 |
| Exponential, Beta, Gamma, Dirichlet | 🟢 |
| Joint, marginal, conditional distributions | 🟡 |
| Law of large numbers, central limit theorem | 🟡 |
| Maximum Likelihood Estimation (MLE) | 🔴 |
| Maximum A Posteriori (MAP), Bayesian inference | 🟡 |
| Markov chains | 🟢 |
| Monte Carlo methods, MCMC | 🟢 |

### 2.4 Statistics
| Topic | Tag |
|---|---|
| Descriptive statistics | 🔴 |
| Sampling, bias, variance | 🔴 |
| Confidence intervals | 🟡 |
| Hypothesis testing, p-values | 🟡 |
| A/B testing | 🟡 |
| Correlation vs. causation | 🟡 |
| Bias-variance tradeoff | 🔴 |

### 2.5 Information Theory and Optimization
| Topic | Tag |
|---|---|
| Entropy, cross-entropy | 🔴 |
| KL divergence | 🔴 |
| Mutual information | 🟢 |
| Convex vs. non-convex functions | 🟡 |
| Gradient descent, SGD, mini-batch | 🔴 |
| Momentum, RMSProp, Adam | 🔴 |
| Learning rate schedules | 🟡 |
| Lagrange multipliers, duality | 🟢 |

**Checkpoint:** Derive the gradient of linear regression and logistic regression loss by hand. Explain why the chain rule gives backpropagation.

---

## STAGE 3: Classical Machine Learning (8 weeks)

### 3.1 ML fundamentals
| Topic | Tag |
|---|---|
| Supervised, unsupervised, semi-supervised, self-supervised, reinforcement learning | 🔴 |
| Features, labels, train/validation/test split | 🔴 |
| Overfitting, underfitting | 🔴 |
| Loss functions (MSE, MAE, cross-entropy, hinge) | 🔴 |
| Cross-validation (k-fold, stratified, time series) | 🔴 |
| Regularization (L1, L2, elastic net) | 🔴 |
| Hyperparameter tuning (grid, random, Bayesian) | 🟡 |
| Data leakage | 🔴 |

### 3.2 Supervised algorithms
| Algorithm | Tag |
|---|---|
| Linear regression (from scratch) | 🔴 |
| Polynomial regression | 🟡 |
| Logistic regression (from scratch) | 🔴 |
| k-Nearest Neighbors | 🟡 |
| Naive Bayes | 🟡 |
| Decision trees (splitting, Gini, entropy) | 🔴 |
| Random forests, bagging | 🔴 |
| Gradient boosting: XGBoost, LightGBM, CatBoost | 🔴 (dominant on tabular data) |
| AdaBoost | 🟢 |
| Support Vector Machines, kernels | 🟡 |
| Stacking and ensembling | 🟡 |

### 3.3 Unsupervised learning
| Topic | Tag |
|---|---|
| k-Means | 🔴 |
| Hierarchical clustering | 🟡 |
| DBSCAN | 🟡 |
| Gaussian Mixture Models, EM algorithm | 🟡 |
| PCA | 🔴 |
| t-SNE, UMAP | 🟡 |
| Anomaly detection (Isolation Forest) | 🟡 |
| Association rules | 🟢 |

### 3.4 Evaluation
| Topic | Tag |
|---|---|
| Accuracy, precision, recall, F1 | 🔴 |
| Confusion matrix, ROC-AUC, PR curve | 🔴 |
| RMSE, MAE, R² | 🔴 |
| Handling imbalanced data (SMOTE, class weights, threshold tuning) | 🟡 |
| Calibration | 🟢 |
| Learning curves, error analysis | 🟡 |

### 3.5 Feature engineering and data work
| Topic | Tag |
|---|---|
| Missing value handling, outliers | 🔴 |
| Encoding categorical features | 🔴 |
| Scaling and normalization | 🔴 |
| Feature selection and importance, SHAP | 🟡 |
| Text features: TF-IDF, bag of words | 🟡 |
| Pipelines in scikit-learn | 🔴 |
| Recommender systems (collaborative filtering, matrix factorization) | 🟡 |
| Time-series forecasting (ARIMA, Prophet, lag features) | 🟡 |

**Checkpoint:** Complete 2 Kaggle tabular projects with a proper pipeline and cross-validation. Implement linear regression, logistic regression, and a decision tree from scratch in NumPy.

---

## STAGE 4: Deep Learning (10 weeks)

### 4.1 Neural network foundations
| Topic | Tag |
|---|---|
| Perceptron, neuron, layers | 🔴 |
| Activation functions (ReLU, GELU, sigmoid, tanh, softmax) | 🔴 |
| Forward pass, loss, backpropagation (from scratch) | 🔴 |
| Weight initialization (Xavier, He) | 🟡 |
| Batch/Layer normalization | 🔴 |
| Dropout, weight decay, early stopping, data augmentation | 🔴 |
| Optimizers (SGD, Adam, AdamW), schedulers, warmup | 🔴 |
| Vanishing/exploding gradients, gradient clipping | 🔴 |
| Mixed precision, GPU basics | 🟡 |

### 4.2 PyTorch (primary framework)
| Topic | Tag |
|---|---|
| Tensors, autograd | 🔴 |
| `nn.Module`, `Dataset`, `DataLoader` | 🔴 |
| Training loop, validation loop, checkpointing | 🔴 |
| Debugging shapes and devices | 🔴 |
| TensorBoard / Weights & Biases | 🟡 |
| TensorFlow/Keras, JAX | 🟢 |

### 4.3 Computer Vision
| Topic | Tag |
|---|---|
| Convolution, padding, stride, pooling | 🔴 |
| CNN architectures: LeNet, AlexNet, VGG, ResNet | 🔴 (ResNet especially) |
| EfficientNet, MobileNet, ConvNeXt | 🟢 |
| Transfer learning and fine-tuning | 🔴 |
| Object detection (YOLO, Faster R-CNN) | 🟡 |
| Segmentation (U-Net, Mask R-CNN, SAM) | 🟡 |
| Vision Transformers (ViT) | 🟡 |
| CLIP and multimodal embeddings | 🟡 |
| OCR, face recognition, pose estimation | 🟢 |

### 4.4 Sequence models (historical, but explains the transformer)
| Topic | Tag |
|---|---|
| RNN, backprop through time | 🟡 |
| LSTM, GRU | 🟡 |
| Seq2seq, encoder-decoder | 🟡 |
| Word embeddings (Word2Vec, GloVe) | 🔴 |
| Attention mechanism (Bahdanau) | 🔴 |

### 4.5 Generative models
| Topic | Tag |
|---|---|
| Autoencoders, VAE | 🟡 |
| GANs | 🟢 |
| Diffusion models (DDPM, Stable Diffusion, latent diffusion) | 🟡 |
| Normalizing flows, energy-based models | 🟢 |

### 4.6 Graph and other architectures
| Topic | Tag |
|---|---|
| Graph neural networks (GCN, GAT) | 🟢 |
| Mixture of Experts | 🟡 (appears in modern LLMs) |
| State space models (Mamba) | 🟢 |

**Checkpoint:** Write a full training loop in PyTorch with no tutorial. Train a ResNet via transfer learning. Implement a small neural net with manual backprop.

---

## STAGE 5: Transformers and Large Language Models (10 weeks)

### 5.1 Transformer internals
| Topic | Tag |
|---|---|
| Tokenization (BPE, WordPiece, SentencePiece) | 🔴 |
| Embeddings, positional encodings (sinusoidal, RoPE, ALiBi) | 🔴 |
| Self-attention, multi-head attention, masking (from scratch) | 🔴 |
| Feed-forward blocks, residual connections, LayerNorm/RMSNorm | 🔴 |
| Encoder-only (BERT), decoder-only (GPT), encoder-decoder (T5) | 🔴 |
| KV cache, FlashAttention, grouped-query attention | 🟡 |
| Scaling laws, context length, long-context techniques | 🟡 |
| Decoding: greedy, beam, top-k, top-p, temperature | 🔴 |

### 5.2 Training LLMs
| Topic | Tag |
|---|---|
| Pretraining objectives (next-token prediction, masked LM) | 🔴 |
| Data curation, deduplication, filtering | 🟡 |
| Distributed training (data/tensor/pipeline parallel, ZeRO, FSDP) | 🟢 |
| Supervised fine-tuning (SFT), instruction tuning | 🔴 |
| Parameter-efficient fine-tuning: LoRA, QLoRA, adapters | 🔴 |
| RLHF, DPO, preference optimization, RLVR | 🟡 |
| Distillation, synthetic data | 🟡 |
| Quantization (INT8, 4-bit, GGUF, GPTQ, AWQ) | 🟡 |
| Pruning | 🟢 |

### 5.3 Using LLMs (highest practical return)
| Topic | Tag |
|---|---|
| Prompt engineering: zero/few-shot, chain-of-thought, structured output | 🔴 |
| API usage (OpenAI, Anthropic, Google, open models), streaming, cost control | 🔴 |
| Embeddings and semantic search | 🔴 |
| Vector databases (FAISS, Chroma, pgvector, Pinecone, Qdrant) | 🔴 |
| **RAG**: chunking, retrieval, reranking, hybrid search, query rewriting | 🔴 |
| Function/tool calling | 🔴 |
| Agents: planning, memory, multi-step loops, ReAct | 🔴 |
| Model Context Protocol (MCP) | 🟡 |
| Multi-agent systems | 🟡 |
| Frameworks (LangChain, LlamaIndex, LangGraph) | 🟡 (learn plain API calls first) |
| Hugging Face (`transformers`, `datasets`, `peft`, `trl`) | 🔴 |
| Running local models (Ollama, llama.cpp, vLLM) | 🟡 |
| Multimodal models (vision, audio, speech: Whisper, TTS) | 🟡 |

### 5.4 Evaluation, safety, and reliability
| Topic | Tag |
|---|---|
| LLM evaluation: benchmarks, LLM-as-judge, custom eval sets | 🔴 |
| Hallucination, grounding, citations | 🔴 |
| Prompt injection, jailbreaks, data leakage | 🔴 |
| Guardrails, moderation | 🟡 |
| Bias and fairness | 🟡 |
| Interpretability (attention maps, probing, mechanistic interpretability) | 🟢 |
| Observability, tracing, logging | 🟡 |

**Checkpoint:** Build a GPT-style model from scratch (Karpathy-style). Build a RAG application with an evaluation set. Fine-tune a small model with LoRA.

---

## STAGE 6: Natural Language Processing (classical foundations, 2–3 weeks, optional but useful)

| Topic | Tag |
|---|---|
| Text preprocessing, regex, stemming, lemmatization | 🟡 |
| N-grams, language models, perplexity | 🟡 |
| POS tagging, named entity recognition | 🟡 |
| Text classification, sentiment analysis | 🟡 |
| Machine translation, summarization, QA | 🟡 |
| Topic modeling (LDA) | 🟢 |

---

## STAGE 7: Reinforcement Learning (4–6 weeks, specialization)

| Topic | Tag |
|---|---|
| MDPs, rewards, policies, value functions | 🟡 |
| Bellman equations | 🟡 |
| Dynamic programming, Monte Carlo, TD learning | 🟡 |
| Q-learning, DQN | 🟡 |
| Policy gradients, REINFORCE | 🟡 |
| Actor-critic, PPO | 🟡 (PPO and GRPO matter for LLM alignment) |
| Exploration vs. exploitation | 🟡 |
| Multi-agent RL, model-based RL | 🟢 |
| Gymnasium environments | 🟡 |

---

## STAGE 8: MLOps and Production (6 weeks)

| Topic | Tag |
|---|---|
| Project structure, config management | 🟡 |
| Experiment tracking (MLflow, W&B) | 🟡 |
| Data versioning (DVC) | 🟢 |
| REST APIs (FastAPI) | 🔴 |
| Docker | 🔴 |
| Cloud basics (AWS/GCP/Azure), managed ML services | 🟡 |
| Serving: batching, caching, latency, vLLM/Triton | 🟡 |
| CI/CD for ML | 🟡 |
| Monitoring: drift, performance, cost | 🟡 |
| Model optimization: ONNX, TensorRT, quantization | 🟢 |
| Kubernetes | 🟢 |
| Feature stores, data pipelines (Airflow, Spark) | 🟢 |
| Databases and SQL | 🔴 (SQL is needed in nearly every data role) |
| Privacy, compliance, responsible AI | 🟡 |

**Checkpoint:** Deploy a model or RAG app behind an API in a container, with logging and a basic monitoring dashboard.

---

## STAGE 9: Advanced and Research Topics (ongoing, all 🟢 unless you specialize)

| Area | Topics |
|---|---|
| Theory | statistical learning theory, PAC learning, generalization bounds |
| Probabilistic ML | Gaussian processes, Bayesian neural networks, variational inference |
| Causal inference | do-calculus, causal graphs, uplift modeling |
| Optimization | second-order methods, meta-learning |
| Learning paradigms | few-shot, continual, federated, contrastive, self-supervised |
| Robustness | adversarial examples, out-of-distribution detection |
| Efficiency | speculative decoding, sparse models, edge/on-device AI |
| Reasoning and agents | test-time compute, tool use, planning, world models |
| Robotics and embodied AI | perception, control, sim-to-real |
| AI safety and alignment | scalable oversight, red-teaming, interpretability |
| Research skills | read papers (arXiv), reimplement, write up experiments, reproduce results |

---

## Where to put your time (summary)

| Share of effort | Areas |
|---|---|
| ~35% 🔴 | Python/NumPy/pandas, linear algebra, calculus, probability, classical ML core, PyTorch, backprop, transformer internals, LLM application building (RAG, agents, evaluation) |
| ~40% 🟡 | Statistics, feature engineering, CNNs, RNNs, fine-tuning, RL basics, MLOps, vector databases, evaluation tools |
| ~25% 🟢 | Research topics, theory, niche architectures, distributed training, advanced optimization |

## Suggested sequence and timeline

| Stage | Duration | Overlap |
|---|---|---|
| 0 Setup | 1 week | |
| 1 Python | 3–4 weeks | |
| 2 Math | 6–8 weeks | Runs alongside Stages 1, 3 and 4 |
| 3 Classical ML | 8 weeks | |
| 4 Deep learning | 10 weeks | |
| 5 Transformers and LLMs | 10 weeks | |
| 6 NLP | 2–3 weeks | Optional |
| 7 RL | 4–6 weeks | Specialization |
| 8 MLOps | 6 weeks | Can start during Stage 5 |
| 9 Advanced | Ongoing | |

Total: about 10–14 months to reach strong job-ready skill at 1–2 hours a day. If your goal is only to build LLM applications, you can compress this to 4–6 months by taking the 🔴 items from Stages 1, 2 (light), 3 (light), 4.1–4.2, and all of 5.3–5.4.

## Free resource map

| Stage | Resource |
|---|---|
| Python | Python official tutorial, Kaggle Learn (Python, Pandas) |
| Math | 3Blue1Brown (linear algebra, calculus, neural networks), Khan Academy, StatQuest (statistics), *Mathematics for Machine Learning* |
| Classical ML | Andrew Ng's ML Specialization, scikit-learn docs, Kaggle Learn |
| Deep learning | fast.ai, Karpathy's "Neural Networks: Zero to Hero", Dive into Deep Learning (d2l.ai), PyTorch tutorials |
| LLMs | Karpathy's "Let's build GPT" and "Intro to LLMs", Hugging Face LLM course, Stanford CS224N and CS336 lectures, Jay Alammar's blog |
| RL | Hugging Face Deep RL course, Sutton and Barto (free book), David Silver's lectures |
| MLOps | Made With ML, FastAPI and Docker docs, Full Stack Deep Learning |
| Research | arXiv, Papers with Code, Lilian Weng's blog |

## Weekly routine (recommended)

- **4 days:** learn a topic (video or reading) and code along.
- **2 days:** build or implement something from scratch without a tutorial.
- **1 day:** review notes, summarize what you learned, and push code to GitHub.

## Projects by stage

1. Data analysis report (Stage 1).
2. Linear and logistic regression from scratch (Stages 2–3).
3. Kaggle tabular competition (Stage 3).
4. Image classifier with transfer learning (Stage 4).
5. Mini-GPT from scratch (Stage 5).
6. RAG chatbot over your own documents, with an evaluation set (Stage 5).
7. Tool-using agent (Stage 5).
8. Fine-tuned small model with LoRA (Stage 5).
9. Deployed API with monitoring (Stage 8).
10. Capstone in your chosen specialization.
