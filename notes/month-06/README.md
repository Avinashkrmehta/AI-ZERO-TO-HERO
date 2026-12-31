# 🧠 Month 6: Deep Learning II

[📅 Back to the 14-month plan](../../AI-Learning-Plan-14-Months.md) · [🗺️ Roadmap](../../AI-Learning-Roadmap.md) · [⬅ Month 5 notes](../month-05/README.md)

> Deep study notes for Weeks 21–24. You learn convolutional networks and train one on CIFAR-10, understand residual connections and transfer learning, survey modern vision (detection, segmentation, ViT, CLIP), and finish with embeddings, recurrent networks and attention, the bridge to transformers in Month 7. This month ends at the plan's **midpoint**.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📚 Weekly notes

| Week | Notes | Main topics | Deliverable |
|:---:|---|---|---|
| **21** | [Convolutional Neural Networks](week-21-convolutional-neural-networks.md) | Convolution by hand, filters, channels, padding, stride, output size, pooling, receptive field, parameter counts, LeNet, AlexNet, VGG, CIFAR-10, augmentation, error analysis | CIFAR-10 CNN notebook with error analysis |
| **22** | [ResNet and Transfer Learning](week-22-resnet-and-transfer-learning.md) | Degradation problem, residual blocks, gradient flow, ResNet family, pretrained weights, linear probes, staged fine-tuning, `ImageFolder`, Gradio demo, MobileNet/EfficientNet/ConvNeXt | Fine-tuned classifier on your own images, with a demo |
| **23** | [A Survey of Modern Computer Vision](week-23-vision-survey.md) | IoU, NMS, one- and two-stage detectors, YOLO, mAP, semantic/instance segmentation, U-Net, Dice, SAM, Vision Transformers, CLIP, zero-shot classification | Vision demo notebook (YOLO, CLIP, U-Net) |
| **24** | [Embeddings, Sequence Models and Attention](week-24-embeddings-sequences-and-attention.md) | One-hot vs embeddings, word2vec with negative sampling, GloVe/fastText, RNN, BPTT, LSTM, GRU, char-level LSTM, seq2seq, bottleneck, Bahdanau attention, autoencoders | Sequence model notebook |

---

## 🗓️ Suggested weekly schedule

| Day | What to do |
|---|---|
| Mon – Thu | Read a section, then type and run its code. Use a free GPU (Colab or Kaggle) for Weeks 21–22 if you can. |
| Fri – Sat | Build the deliverable. Weeks 22 and 23 use your own photos. |
| Sun | Self-check and quiz. Push to GitHub. At the end of Week 24, do the midpoint reflection. |

## 🔗 How the weeks connect

```text
Week 21  CNNs                 local filters with shared weights → image features
   ↓
Week 22  ResNet + transfer    residual connections; reuse pretrained features
   ↓
Week 23  vision survey        detection, segmentation, ViT (images as tokens), CLIP (images + text)
   ↓
Week 24  sequences            embeddings, LSTMs, and attention fixing the seq2seq bottleneck
   ↓
Month 7: transformers from scratch (self-attention, residuals, LayerNorm, embeddings: all met this month)
```

## 🧩 Ideas from this month that return in Month 7

| Idea | Where you met it | Role in transformers |
|---|---|---|
| Residual connections | Week 22 | Around every attention and feed-forward layer |
| LayerNorm | Month 5, Week 19 | In every transformer block |
| Embeddings | Week 24 (and makemore) | Token and position embeddings |
| Attention (queries, keys, values) | Week 24 | Self-attention is the core operation |
| Patches as tokens | Week 23 (ViT) | Shows transformers work beyond text |
| Contrastive embeddings | Week 23 (CLIP) | Embedding models for search and RAG (Month 8) |
| Transfer learning | Week 22 | Pretraining and fine-tuning LLMs (Months 7–9) |

## ✅ Verified on

The code with numbers in these notes was run on a CPU with Python 3.13, PyTorch 2.16.0 (CPU build) and torchvision, using CIFAR-10 (training on subsets to keep CPU runs short), ResNet-18 ImageNet weights, scikit-learn's digits, Karpathy's `names.txt`, and synthetic data. Your numbers will differ somewhat with other versions, seeds or hardware, and will be higher with a GPU and full datasets.

Not run when the notes were checked (libraries not installed, or a GPU or very large downloads needed):

- **YOLO / SAM** (`ultralytics`), **CLIP** (`open_clip_torch` or `transformers`), **Gradio** and **gensim / GloVe**. Install with `pip install ultralytics open_clip_torch gradio gensim`.
- Fine-tuning on your own photo dataset (the method was checked on CIFAR-10).

`torchvision` (CPU build) was installed to check these notes: `pip install torchvision --index-url https://download.pytorch.org/whl/cpu`. CIFAR-10 downloads from the University of Toronto server, which can take 10+ minutes.

## 🎥 Parallel learning

- Stanford **CS231n** (CNNs for visual recognition): notes and lectures.
- Stanford **CS224N** (NLP with deep learning): lectures on word vectors, RNNs, seq2seq and attention.
- *Dive into Deep Learning* (d2l.ai): chapters 7–10 and 14.
- Jay Alammar's illustrated guides (word2vec, seq2seq with attention).
- Papers: ResNet (2015), U-Net (2015), ViT (2020), CLIP (2021), Bahdanau attention (2014).

## 🏁 Month 6 and midpoint checkpoint

A CNN that clearly beats an MLP on CIFAR-10, a fine-tuned pretrained model with a demo, a working vision notebook, and a sequence notebook showing attention fixing the seq2seq bottleneck. The full checklist and the midpoint reflection are at the end of [Week 24](week-24-embeddings-sequences-and-attention.md#24-month-6-and-midpoint-checkpoint).

[Start Week 21 ➡](week-21-convolutional-neural-networks.md)
