# Week 22: ResNet and Transfer Learning

[⬅ Week 21](week-21-convolutional-neural-networks.md) · [Month 6 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 23 ➡](week-23-vision-survey.md)

> **Goal of this week:** understand residual connections, the idea that made very deep networks trainable (and that every transformer uses), and learn **transfer learning**: reusing a model pretrained on millions of images to solve your own problem with little data.
> **Time:** 10–14 hours · **Deliverable:** fine-tune a pretrained ResNet on a custom image dataset, with a demo.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [The degradation problem](#1-the-degradation-problem-)
2. [Residual connections](#2-residual-connections-)
3. [Why residuals help gradients flow](#3-why-residuals-help-gradients-flow-)
4. [The ResNet block in code](#4-the-resnet-block-in-code-)
5. [The ResNet family](#5-the-resnet-family-)
6. [What transfer learning is](#6-what-transfer-learning-is-)
7. [Loading pretrained models in torchvision](#7-loading-pretrained-models-in-torchvision-)
8. [Strategy 1: feature extraction (linear probe)](#8-strategy-1-feature-extraction-linear-probe-)
9. [Strategy 2: fine-tuning](#9-strategy-2-fine-tuning-)
10. [Measured: transfer learning vs training from scratch](#10-measured-transfer-learning-vs-training-from-scratch-)
11. [Building a custom image dataset](#11-building-a-custom-image-dataset-)
12. [Inference and a simple demo](#12-inference-and-a-simple-demo-)
13. [Other modern architectures](#13-other-modern-architectures-)
14. [Deliverable: fine-tuned classifier with a demo](#14-deliverable-fine-tuned-classifier-with-a-demo)
15. [Exercises](#15-exercises)
16. [Common mistakes](#16-common-mistakes)
17. [Self-check](#17-self-check)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms, models
```

---

## 1. The degradation problem 🔴

You'd expect a deeper network to be at least as good as a shallow one: the extra layers could just learn to pass their input through unchanged. In practice (He et al., 2015), plain networks of 56 layers had **higher training error** than 20-layer ones.

That isn't overfitting (the **training** error is worse). It is an **optimization** problem: very deep plain networks are hard to train. Vanishing gradients (Week 20) are part of the reason, and BatchNorm helps but doesn't fully fix it.

---

## 2. Residual connections 🔴

**Idea:** instead of asking a block of layers to learn the full mapping `H(x)`, let it learn only the **change** `F(x) = H(x) − x`, and add the input back:

```text
output = F(x) + x
```

```text
        x ─────────────────────┐   (shortcut / skip connection)
        │                      │
   [conv → BN → ReLU]          │
        │                      │
   [conv → BN]                 │
        │                      │
        └──────── (+) ◀────────┘
                   │
                 ReLU
                   │
                output
```

If the best thing for a block to do is nothing, it only has to push `F(x)` toward 0, which is easy (small weights). Doing nothing is now the default, so adding depth can't make things much worse, and every block can add a small improvement on top.

---

## 3. Why residuals help gradients flow 🔴

Differentiate `y = x + F(x)`:

```text
∂y/∂x = 1 + ∂F/∂x
```

The `1` means the gradient always has a direct path back through the shortcut, however small `∂F/∂x` is. Gradients don't have to pass through every layer's weights to reach the start of the network.

### Measured: 30 layers, plain vs residual

Each layer is `tanh(Linear(x))` with small weights (std 0.05). One backward pass, gradient norm of the **first** layer's weights:

| Network | First-layer gradient norm |
|---|:-:|
| Plain: `x ← tanh(Wx)` | **1.74e-13** (vanished) |
| Residual: `x ← x + tanh(Wx)` | **4.38** |

The plain network's first layer gets a gradient about 10¹³ times smaller, so it effectively never learns. The skip connection gives the gradient a direct path back.

```python
class Block(nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.residual = residual
        self.lin = nn.Linear(64, 64)
        nn.init.normal_(self.lin.weight, 0, 0.05)

    def forward(self, x):
        return x + torch.tanh(self.lin(x)) if self.residual else torch.tanh(self.lin(x))

for residual in [False, True]:
    torch.manual_seed(0)
    net = nn.Sequential(*[Block(residual) for _ in range(30)], nn.Linear(64, 1))
    net(torch.randn(64, 64)).pow(2).mean().backward()
    print(residual, net[0].lin.weight.grad.norm().item())
```

This is the same idea as the LSTM's cell state (Week 24): an additive path that keeps information and gradients flowing. Every transformer (Month 7) wraps attention and feed-forward layers in residual connections for this reason.

---

## 4. The ResNet block in code 🔴

When the block changes the number of channels or downsamples (stride 2), `x` and `F(x)` have different shapes and can't be added. A **projection shortcut** (a 1×1 conv with the same stride) fixes the shape.

```python
class BasicBlock(nn.Module):
    """The ResNet-18/34 block: two 3×3 convs plus a shortcut."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:                        # shapes differ → project x
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                                          nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))                    # add, then ReLU

block = BasicBlock(64, 128, stride=2)
print(block(torch.randn(2, 64, 32, 32)).shape)                   # torch.Size([2, 128, 16, 16])
print(sum(p.numel() for p in block.parameters()))                # 230144
```

### Bottleneck block (ResNet-50 and deeper)

`1×1` conv to shrink channels → `3×3` conv → `1×1` conv to expand them again. It's cheaper than two 3×3 convs on wide layers, so very deep networks stay affordable.

---

## 5. The ResNet family 🟡

| Model | Layers | Block | Parameters | ImageNet top-1 (torchvision, default weights) |
|---|:-:|---|:-:|:-:|
| ResNet-18 | 18 | Basic | 11.7 M | about 69.8% |
| ResNet-34 | 34 | Basic | 21.8 M | about 73.3% |
| **ResNet-50** | 50 | Bottleneck | 25.6 M | about 80.9% (V2 weights) |
| ResNet-101 | 101 | Bottleneck | 44.5 M | about 81.9% (V2 weights) |

The accuracy figures are those published in the torchvision documentation for its weights; check `weights.meta` for the exact numbers of the version you load.

### Structure

```text
input (3, 224, 224)
  conv 7×7, stride 2  + max pool    → (64, 56, 56)
  layer1: blocks at 64 channels     → (64, 56, 56)
  layer2: blocks at 128, stride 2   → (128, 28, 28)
  layer3: blocks at 256, stride 2   → (256, 14, 14)
  layer4: blocks at 512, stride 2   → (512, 7, 7)
  global average pool               → (512,)
  fc: Linear(512, 1000)             → ImageNet logits
```

The last layer, `fc`, is the only ImageNet-specific part. Everything before it is a general-purpose feature extractor, which is what transfer learning reuses.

---

## 6. What transfer learning is 🔴

**ImageNet** has about 1.28 million labeled images in 1,000 classes. A network trained on it learns features that are useful for almost any photo: edges, textures, shapes, object parts.

**Transfer learning:** start from those weights and adapt them to your task instead of starting from random numbers.

| Situation | Why transfer learning wins |
|---|---|
| Little labeled data (hundreds of images) | The features are already learned |
| Limited compute | Minutes instead of days |
| Similar domain (natural photos) | Features transfer very well |
| Different domain (X-rays, satellite) | Still usually better than from scratch, but fine-tune more layers |

The same idea dominates NLP (fine-tuning pretrained language models, Months 7–9).

### Two strategies

| Strategy | What trains | Use when |
|---|---|---|
| **Feature extraction** (linear probe) | Only a new final layer | Very little data, or a quick baseline |
| **Fine-tuning** | Some or all layers, with small learning rates | More data, or your images differ from ImageNet |

---

## 7. Loading pretrained models in torchvision 🔴

```python
weights = models.ResNet18_Weights.DEFAULT            # the best available weights
model = models.resnet18(weights=weights)             # downloads ~45 MB the first time
model.eval()

print(model.fc)                                       # Linear(in_features=512, out_features=1000)
preprocess = weights.transforms()                    # the exact preprocessing the model expects
print(preprocess)                                     # resize 256 → center crop 224 → normalize
categories = weights.meta["categories"]               # the 1,000 ImageNet class names
```

### Use the same preprocessing as pretraining

| Step | Value |
|---|---|
| Resize, center crop | 256 → 224 (for ResNet's default weights) |
| Normalize, mean | `[0.485, 0.456, 0.406]` |
| Normalize, std | `[0.229, 0.224, 0.225]` |

Feeding images with different normalization quietly ruins accuracy. Taking `weights.transforms()` avoids the mistake.

### Classify a photo with the ImageNet head

```python
from PIL import Image
img = preprocess(Image.open("my_photo.jpg").convert("RGB")).unsqueeze(0)   # (1, 3, 224, 224)
with torch.no_grad():
    probs = model(img).softmax(1)[0]
top5 = probs.topk(5)
for p, i in zip(top5.values, top5.indices):
    print(f"{categories[i]:<25} {p:.3f}")
```

---

## 8. Strategy 1: feature extraction (linear probe) 🔴

Freeze the whole network, remove `fc`, compute a 512-number **embedding** for every image once, then train a small classifier on those embeddings.

```python
backbone = nn.Sequential(*list(model.children())[:-1])     # everything except fc
backbone.eval()

@torch.no_grad()
def extract(loader):
    feats, labels = [], []
    for xb, yb in loader:
        feats.append(backbone(xb).flatten(1))                # (B, 512)
        labels.append(yb)
    return torch.cat(feats), torch.cat(labels)

# F_train, y_train = extract(train_loader); F_test, y_test = extract(test_loader)
head = nn.Linear(512, n_classes)
# ...train `head` on F_train for a few dozen epochs: seconds, even on a CPU...
```

Any classifier works on top, including scikit-learn's `LogisticRegression` (Month 3).

| ✅ | ❌ |
|---|---|
| Very fast: the expensive network runs once per image | Features can't adapt to your data |
| Hard to overfit | Weaker when your images look unlike ImageNet |
| A strong baseline in minutes | |

---

## 9. Strategy 2: fine-tuning 🔴

Replace the head, then train some or all of the pretrained layers too, with **small learning rates** so you nudge the good weights rather than destroy them.

```python
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, n_classes)       # new head, randomly initialized

# Stage 1: freeze everything except the new head
for p in model.parameters():
    p.requires_grad = False
for p in model.fc.parameters():
    p.requires_grad = True

# Stage 2: also unfreeze the last block, with a smaller learning rate than the head
for p in model.layer4.parameters():
    p.requires_grad = True
optimizer = torch.optim.AdamW([
    {"params": model.layer4.parameters(), "lr": 1e-4},
    {"params": model.fc.parameters(), "lr": 1e-3},
], weight_decay=1e-4)
```

Trainable parameters in ResNet-18 with a 10-class head:

| Setting | Trainable parameters |
|---|:-:|
| Only the new head | **5,130** (512 × 10 + 10) |
| Head + `layer4` | **8,398,858** (layer4 alone holds about 72% of ResNet-18's weights) |
| Everything | about 11.2 M |

### A fine-tuning recipe

```text
1. Replace the head. Freeze the backbone. Train the head for a few epochs (lr ≈ 1e-3).
2. Unfreeze the last block or two. Train with lower rates (≈ 1e-4), the head a bit higher.
3. Optionally unfreeze everything with an even lower rate (1e-5 to 1e-4).
4. Use augmentation, AdamW, a short warmup and cosine decay, early stopping on validation.
```

| Why each step | |
|---|---|
| Train the head first | A random head sends large, random gradients into the backbone and damages it |
| Lower learning rates for earlier layers (**discriminative learning rates**) | Early layers hold generic features (edges) that need little change |
| Keep `model.train()` / `model.eval()` correct | ResNets use BatchNorm. With tiny batches, consider freezing BN statistics by keeping those layers in eval mode |

---

## 10. Measured: transfer learning vs training from scratch 🔴

A small experiment on a CPU: **2,000 CIFAR-10 training images** (a "small data" setting), tested on 1,000 test images. For the pretrained ResNet-18, CIFAR images were upscaled to 112×112 so ImageNet features apply better.

| Approach | Training | Test accuracy |
|---|---|:-:|
| SmallCNN from scratch (Week 21) at 32×32, with augmentation | 15 epochs | 52.5% |
| **ResNet-18 linear probe** (frozen, linear head trained on embeddings) | 60 epochs of the head only | **76.9%** |
| ResNet-18 linear probe, scikit-learn logistic regression on the same embeddings | | 75.4% |
| ResNet-18 fine-tuning `layer4` + head | 2 epochs | 77.7% |

With only 2,000 images, the pretrained features win by about 24 points over training from scratch. Extracting the embeddings took 27 seconds and the linear head trains in seconds. Fine-tuning `layer4` added under 1 point here (30 seconds of training); with more data or more epochs the gap from fine-tuning usually grows. The from-scratch CNN reached 73.8% in Week 21, but that used 5× more images. Pretraining matters most when labeled data is scarce.

---

## 11. Building a custom image dataset 🔴

### `ImageFolder`: one subfolder per class

```text
data/
├── train/
│   ├── cats/   (img001.jpg, img002.jpg, ...)
│   └── dogs/
├── val/
│   ├── cats/
│   └── dogs/
└── test/
    ├── cats/
    └── dogs/
```

```python
weights = models.ResNet18_Weights.DEFAULT
norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    norm,
])
eval_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), norm,
])

train_ds = datasets.ImageFolder("data/train", transform=train_tf)
val_ds = datasets.ImageFolder("data/val", transform=eval_tf)
print(train_ds.classes, train_ds.class_to_idx)         # folder names become labels
```

### Getting images

| Source | Notes |
|---|---|
| **Your own photos** | The most fun deliverable: houseplants, your city's buildings, foods, your handwriting |
| Kaggle datasets | Many small, ready-made image datasets |
| torchvision built-ins | `Flowers102`, `OxfordIIITPet`, `Food101`, `EuroSAT` (download sizes from a few hundred MB upward) |
| Web scraping | Check licenses and terms of use |

### Practical tips

- **20–100 images per class** is often enough for a decent fine-tuned model.
- Check for **near-duplicates** across train and test (burst photos!), which leak and inflate scores.
- Keep classes roughly **balanced**, or use class weights (Month 4, Week 15).
- **Look at the images** after augmentation to confirm the labels still make sense.

---

## 12. Inference and a simple demo 🟡

### Save and load

```python
torch.save({"model_state": model.state_dict(), "classes": train_ds.classes}, "classifier.pt")

ckpt = torch.load("classifier.pt", weights_only=True)
model = models.resnet18()
model.fc = nn.Linear(512, len(ckpt["classes"]))
model.load_state_dict(ckpt["model_state"])
model.eval()
```

### Predict one image

```python
from PIL import Image

@torch.no_grad()
def predict(path, model, classes, tf=eval_tf, k=3):
    img = tf(Image.open(path).convert("RGB")).unsqueeze(0)
    probs = model(img).softmax(1)[0]
    top = probs.topk(min(k, len(classes)))
    return [(classes[i], round(p.item(), 3)) for p, i in zip(top.values, top.indices)]
```

### A web demo with Gradio

```python
# pip install gradio
import gradio as gr

def classify(image):
    x = eval_tf(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = model(x).softmax(1)[0]
    return {c: float(p) for c, p in zip(ckpt["classes"], probs)}

gr.Interface(fn=classify, inputs=gr.Image(type="pil"), outputs=gr.Label(num_top_classes=3)).launch()
```

That opens a local web page where you upload an image and see the predictions. You can host it for free on Hugging Face Spaces. `gradio` was not installed when these notes were checked, so this snippet is untested.

---

## 13. Other modern architectures 🟢

| Model | Idea | Parameters | Good for |
|---|---|:-:|---|
| **MobileNet** (v2, v3) | Depthwise-separable convolutions: far fewer operations | MobileNetV3-small: 2.5 M | Phones, edge devices |
| **EfficientNet** | Scale depth, width and resolution together | B0: 5.3 M | Strong accuracy per parameter |
| **ConvNeXt** | A ResNet modernized with transformer-era design choices | Tiny: 28.6 M | Strong general-purpose CNN |
| **Vision Transformer (ViT)** | Transformer on image patches (Week 23) | ViT-B/16: 86.6 M | Large-scale pretraining, multimodal models |

Parameter counts from `torchvision.models`. All are fine-tuned the same way: replace the last layer, freeze or use small learning rates elsewhere. The **`timm`** library offers hundreds of pretrained image models with one API (`timm.create_model("convnext_tiny", pretrained=True, num_classes=5)`).

### Choosing a backbone

| Constraint | Choice |
|---|---|
| Laptop CPU, quick experiments | ResNet-18, MobileNetV3, EfficientNet-B0 |
| Best accuracy with a GPU | ConvNeXt, EfficientNet-B3+, ViT |
| Running on a phone | MobileNet, EfficientNet-Lite, quantized models (Month 9) |

---

## 14. Deliverable: fine-tuned classifier with a demo

### Step 1: a dataset

Pick 3–6 classes you care about. Collect **at least 40 images per class** (your phone camera works), or use a small Kaggle or torchvision dataset. Split into train / val / test (for example 70 / 15 / 15) in `ImageFolder` layout. Check for duplicates across splits.

### Step 2: baselines

1. Train the Week 21 SmallCNN from scratch at a small resolution.
2. ResNet-18 linear probe: extract embeddings once, train a linear head (PyTorch or scikit-learn).

### Step 3: fine-tune

1. Stage 1: head only, 5 epochs.
2. Stage 2: unfreeze `layer4`, discriminative learning rates, 5–10 epochs with early stopping.
3. Optional stage 3: unfreeze everything at lr 1e-5.
4. Try a second backbone (EfficientNet-B0 or ConvNeXt-Tiny).

### Step 4: evaluate

1. A table of every approach: trainable parameters, epochs, val accuracy, test accuracy, training time.
2. Confusion matrix and the most confident mistakes (Week 21).
3. Test on 5–10 brand-new photos you took after training. Does it hold up?

### Step 5: demo

1. Save the best model and class names.
2. A `predict(path)` function.
3. A Gradio app (local, or on Hugging Face Spaces).
4. A short README with a screenshot or GIF of the demo.

### Deliverable checklist

- [ ] A custom dataset in `ImageFolder` layout with clean train/val/test splits.
- [ ] Scratch CNN and linear probe baselines.
- [ ] Two-stage fine-tuning with discriminative learning rates.
- [ ] Comparison table, confusion matrix, error examples.
- [ ] Tested on new photos taken after training.
- [ ] Saved model and a working demo.
- [ ] README with results and a demo screenshot.
- [ ] Pushed to GitHub (store large weights with Git LFS, or link to them).

---

## 15. Exercises

1. Plain 56-layer networks had higher **training** error than 20-layer ones. Why is that not overfitting?
2. Write the forward pass of a residual block in one line.
3. Why does `y = x + F(x)` help gradients reach early layers?
4. When does a ResNet block need a projection shortcut?
5. What is the only ImageNet-specific layer in a ResNet?
6. Why must you use the same normalization as the pretrained model?
7. Feature extraction vs fine-tuning: which would you choose for 50 images per class of ordinary photos? For 5,000 X-ray images?
8. Why train the new head first before unfreezing the backbone?
9. Why use smaller learning rates for earlier layers?
10. How many parameters does `nn.Linear(512, 5)` add as a new head?
11. Name a backbone for a phone app and one for maximum accuracy on a GPU.
12. Your test accuracy is 99% but the model fails on your new photos. Name two possible causes.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | Overfitting means low training error and high test error. Here the training error itself was worse, so the deep network was harder to optimize |
| 2 | `out = relu(F(x) + x)` |
| 3 | The derivative is `1 + ∂F/∂x`: the `1` gives a direct gradient path through the shortcut |
| 4 | When it changes the number of channels or the spatial size (stride 2) |
| 5 | The final fully connected layer `fc` |
| 6 | The weights were learned on inputs with those statistics; different inputs produce different, worse features |
| 7 | Few ordinary photos: feature extraction (then maybe light fine-tuning). Many X-rays: fine-tune more layers, since the domain differs from ImageNet |
| 8 | A randomly initialized head produces large, noisy gradients that would damage the pretrained features |
| 9 | Early layers hold generic features that need little change |
| 10 | `512 × 5 + 5 = 2,565` |
| 11 | Phone: MobileNetV3 or EfficientNet-Lite. GPU accuracy: ConvNeXt, EfficientNet-B3+ or ViT |
| 12 | Leakage (near-duplicate images across splits), or a distribution shift (different lighting, background or camera than the training photos) |

---

## 16. Common mistakes

| Mistake | Fix |
|---|---|
| Wrong preprocessing for a pretrained model | Use `weights.transforms()` or its exact mean/std |
| Forgetting to replace `fc` | The model still predicts 1,000 ImageNet classes |
| High learning rate on the pretrained layers | 1e-4 or lower; train the head first |
| Optimizer created before unfreezing layers | Build the optimizer after setting `requires_grad` |
| Passing frozen parameters to the optimizer | Harmless but wasteful; pass only trainable ones |
| Leaving the model in train mode for evaluation | `model.eval()` (BatchNorm!) |
| Duplicate photos across splits | Deduplicate before splitting |
| Judging only on the test split | Also test on genuinely new images |
| Committing large weight files to Git | Git LFS or external storage |

---

## 17. Self-check

- [ ] I can explain the degradation problem.
- [ ] I can write a residual block and explain why it helps gradients.
- [ ] I know when a projection shortcut is needed.
- [ ] I can describe ResNet's structure and its family.
- [ ] I can explain transfer learning and when it helps.
- [ ] I can load a pretrained torchvision model with the right preprocessing.
- [ ] I can do feature extraction (linear probe).
- [ ] I can fine-tune in stages with discriminative learning rates.
- [ ] I can build an `ImageFolder` dataset.
- [ ] I can save, load and serve a model with a simple demo.
- [ ] I know MobileNet, EfficientNet, ConvNeXt and ViT at a high level.
- [ ] My fine-tuned classifier and demo are on GitHub.

### Quick quiz

1. What does a residual block output? **`F(x) + x` (usually followed by ReLU).**
2. Which layer do you replace for a new task? **The final classifier (`fc` in ResNet).**
3. What does a linear probe train? **Only a linear classifier on frozen features.**
4. Typical learning rate when fine-tuning pretrained layers? **About 1e-4 or lower.**
5. Which normalization do torchvision's ImageNet models expect? **Mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.**

### 🎥 Parallel learning

- He et al., *Deep Residual Learning for Image Recognition* (2015): short and readable.
- PyTorch tutorial: *Transfer Learning for Computer Vision*.
- fast.ai lesson 1–2 (they fine-tune a pretrained model in a handful of lines).
- *Dive into Deep Learning* (d2l.ai), sections 8.6 (ResNet) and 14.2 (fine-tuning).

[⬅ Week 21](week-21-convolutional-neural-networks.md) · [Month 6 index](README.md) · [Next: Week 23 ➡](week-23-vision-survey.md)
