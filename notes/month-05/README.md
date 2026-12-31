# 🧠 Month 5: Deep Learning I

[📅 Back to the 14-month plan](../../AI-Learning-Plan-14-Months.md) · [🗺️ Roadmap](../../AI-Learning-Roadmap.md) · [⬅ Month 4 notes](../month-04/README.md)

> Deep study notes for Weeks 17–20. You build backpropagation from scratch (micrograd), move to PyTorch, learn the optimizers and regularizers that make deep networks train, learn to diagnose training problems, and build your first language model (makemore).

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📚 Weekly notes

| Week | Notes | Main topics | Deliverable |
|:---:|---|---|---|
| **17** | [Neural Networks and Backpropagation from Scratch](week-17-neural-networks-and-backprop.md) | Neurons, activations, MLPs, forward pass, backprop on a graph, micrograd `Value` engine, topological sort, vectorized NumPy backprop, gradient checking | micrograd-style repo with tests |
| **18** | [PyTorch Fundamentals](week-18-pytorch-fundamentals.md) | Tensors, shapes, devices, autograd, `nn.Module`, losses, optimizers, `Dataset`/`DataLoader`, train/eval loops, checkpoints, early stopping, debugging, sanity checks | Reusable `train.py` for MNIST |
| **19** | [Optimization, Normalization and Regularization](week-19-optimization-and-regularization.md) | SGD, momentum, RMSProp, Adam, AdamW, learning-rate finding, schedules, warmup, initialization, BatchNorm, LayerNorm, dropout, batch size, mixed precision | Experiment comparison notebook |
| **20** | [Diagnosing Training and Building makemore](week-20-diagnosing-training-and-makemore.md) | Loss curves, vanishing/exploding gradients, saturation, clipping, hooks, TensorBoard/W&B, bigram model, NLL, sampling, Bengio MLP with embeddings, LR finder | makemore (bigram + MLP) with an experiment log |

---

## 🗓️ Suggested weekly schedule

| Day | What to do |
|---|---|
| Mon – Thu | Read a section, then type and run its code. Watch the matching Karpathy lecture alongside Weeks 17 and 20. |
| Fri – Sat | Build the deliverable from an empty file. |
| Sun | Self-check and quiz. Update your experiment log. Push to GitHub. |

## 🔗 How the weeks connect

```text
Week 17  backprop by hand     how learning actually works (scalars, then matrices)
   ↓
Week 18  PyTorch              the same thing, automated and fast
   ↓
Week 19  optimization         making training fast, stable and well-generalized
   ↓
Week 20  diagnosing + makemore  finding problems, and your first language model
   ↓
Month 6: CNNs, transfer learning, embeddings and attention
```

## 🧩 What you will have built by the end

| Item | Contains |
|---|---|
| `engine.py`, `nn.py` (Week 17) | A scalar autograd engine and MLP, with gradient-check tests |
| `numpy_mlp.py` (Week 17) | A vectorized network with hand-written backprop |
| `train.py` (Week 18) | A reusable training script: data, loop, checkpoints, early stopping, logging |
| Experiment notebook (Week 19) | Controlled comparisons of optimizers, schedules, init, normalization, regularization |
| makemore (Week 20) | Bigram and MLP character-level language models, with an experiment log |

## ✅ Verified on

Every code example with numbers in these notes was run with Python 3.13, NumPy 2.4, scikit-learn 1.9 and **PyTorch 2.16.0 (CPU build)**. The training results use scikit-learn's 8×8 digits dataset and Karpathy's `names.txt`, so they run offline on a laptop CPU. Your numbers may differ slightly with other versions or hardware.

Not run when the notes were checked:

- **torchvision / MNIST** (Week 18 deliverable): `torchvision` wasn't installed. Install it with `pip install torchvision --index-url https://download.pytorch.org/whl/cpu`.
- **TensorBoard, Weights & Biases** (Week 20): install with `pip install tensorboard wandb`.
- **GPU mixed precision** (Week 19): needs an NVIDIA GPU. The CPU `bfloat16` example was run.
- The `nn.Module` version of the makemore MLP (Week 20, section 18).

PyTorch was installed (CPU build) to check these notes: `pip install torch --index-url https://download.pytorch.org/whl/cpu`. Remove it with `pip uninstall torch` if you don't want it.

## 🎥 Parallel learning

- **Andrej Karpathy, *Neural Networks: Zero to Hero*** (YouTube), lectures 1–4: micrograd, makemore parts 1–3. The core of this month.
- PyTorch official tutorials: *Learn the Basics*.
- *Dive into Deep Learning* (d2l.ai), chapters 2–5, 8.5 and 12.
- fast.ai, *Practical Deep Learning for Coders*, lessons 1–5 for a top-down complement.
- 3Blue1Brown, *Neural Networks*, chapters 1–4.

## 🏁 Month 5 checkpoint

A full PyTorch training loop written from memory, backprop implemented by hand, optimizer and regularization choices you can justify, and a working character-level language model. The full checklist is at the end of [Week 20](week-20-diagnosing-training-and-makemore.md#24-month-5-checkpoint).

[Start Week 17 ➡](week-17-neural-networks-and-backprop.md)
