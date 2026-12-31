# Week 21: Convolutional Neural Networks

[⬅ Month 5 Week 20](../month-05/week-20-diagnosing-training-and-makemore.md) · [Month 6 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 22 ➡](week-22-resnet-and-transfer-learning.md)

> **Goal of this week:** understand convolution, the operation behind almost every image model, and train your own CNN on CIFAR-10. You will see why a CNN beats an MLP on images with fewer parameters.
> **Time:** 10–14 hours · **Deliverable:** a CNN notebook on CIFAR-10 with error analysis.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [Why MLPs are a poor fit for images](#1-why-mlps-are-a-poor-fit-for-images)
2. [Images as tensors](#2-images-as-tensors-)
3. [The convolution operation](#3-the-convolution-operation-)
4. [Filters detect patterns](#4-filters-detect-patterns-)
5. [Channels: many filters, many inputs](#5-channels-many-filters-many-inputs-)
6. [Padding, stride and the output-size formula](#6-padding-stride-and-the-output-size-formula-)
7. [Pooling](#7-pooling-)
8. [Receptive field](#8-receptive-field-)
9. [Parameter counts: why convolution is efficient](#9-parameter-counts-why-convolution-is-efficient-)
10. [The anatomy of a CNN](#10-the-anatomy-of-a-cnn-)
11. [Classic architectures: LeNet, AlexNet, VGG](#11-classic-architectures-lenet-alexnet-vgg-)
12. [CIFAR-10 and data augmentation](#12-cifar-10-and-data-augmentation-)
13. [Training a CNN on CIFAR-10](#13-training-a-cnn-on-cifar-10-)
14. [Error analysis](#14-error-analysis-)
15. [Seeing what a CNN learned](#15-seeing-what-a-cnn-learned-)
16. [Deliverable: CIFAR-10 CNN notebook](#16-deliverable-cifar-10-cnn-notebook)
17. [Exercises](#17-exercises)
18. [Common mistakes](#18-common-mistakes)
19. [Self-check](#19-self-check)

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
```

---

## 1. Why MLPs are a poor fit for images

In Week 18 an MLP classified 8×8 digits well. Real photos are a different story.

| Problem | Detail |
|---|---|
| **Too many parameters** | A 224×224 color image has 150,528 numbers. One dense layer to 1,000 units needs 150 million weights |
| **No sense of position** | Flattening throws away which pixels are neighbors. Shuffle the pixels the same way in every image and an MLP learns just as well, which shows it doesn't use spatial structure |
| **No reuse** | A cat in the top-left and a cat in the bottom-right need separate weights to recognize |

Images have structure we can build into the model:

1. **Locality:** nearby pixels are related (an edge is a few neighboring pixels).
2. **Translation:** a pattern means the same thing wherever it appears.

A **convolutional** layer uses both: small filters that look at local patches, with the **same weights slid across the whole image**.

---

## 2. Images as tensors 🔴

| Image | Shape in PyTorch | Notes |
|---|---|---|
| Grayscale | `(1, H, W)` | One channel |
| Color (RGB) | `(3, H, W)` | Red, green, blue channels |
| A batch | `(B, C, H, W)` | **Channels first**: PyTorch's convention |

Libraries like PIL, OpenCV and Matplotlib use `(H, W, C)` with values 0–255. `transforms.ToTensor()` converts to `(C, H, W)` floats in 0–1. To display a tensor: `plt.imshow(img.permute(1, 2, 0))`.

---

## 3. The convolution operation 🔴

Slide a small grid of weights (the **kernel** or **filter**) over the image. At each position, multiply element-wise and sum: that's one output number.

### By hand

A 4×4 image and a 2×2 kernel:

```text
image                 kernel
1  2  3  0            1   0
0  1  2  3            0  −1
3  0  1  2
2  3  0  1
```

Top-left position: `1·1 + 2·0 + 0·0 + 1·(−1) = 0`. Slide one step right: `2·1 + 3·0 + 1·0 + 2·(−1) = 0`. Repeating over all 3×3 positions gives:

```text
output (3×3)
 0   0   0
 0   0   0
 0   0   0
```

Every output is 0 here because this kernel computes `top-left − bottom-right`, and this image has the same value along every diagonal. A different kernel or image gives non-zero values.

```python
img = torch.tensor([[1., 2, 3, 0],
                    [4, 5, 6, 1],
                    [7, 8, 9, 2],
                    [0, 1, 2, 3]])
k = torch.tensor([[1., 0],
                  [0, -1]])                                 # top-left minus bottom-right

out = torch.zeros(3, 3)
for i in range(3):
    for j in range(3):
        out[i, j] = (img[i:i + 2, j:j + 2] * k).sum()        # the loop, written out

print(out)
# [[-4, -4, 2],
#  [-4, -4, 4],
#  [ 6,  6, 6]]
print(F.conv2d(img.view(1, 1, 4, 4), k.view(1, 1, 2, 2)).view(3, 3))   # PyTorch agrees
```

For example, `out[0, 0] = 1·1 + 2·0 + 4·0 + 5·(−1) = −4`.

> Technically this is **cross-correlation** (the kernel isn't flipped), but deep learning calls it convolution. Since the kernel weights are learned, the difference doesn't matter.

### Key properties

| Property | Meaning |
|---|---|
| **Local connectivity** | Each output looks at a small patch only |
| **Weight sharing** | The same kernel is used at every position |
| **Translation equivariance** | Shift the input, and the output shifts the same way |

---

## 4. Filters detect patterns 🔴

A kernel responds strongly where the image looks like it. A **Sobel** filter detects vertical edges:

```python
sobel_x = torch.tensor([[-1., 0, 1],
                        [-2., 0, 2],
                        [-1., 0, 1]]).view(1, 1, 3, 3)

image = torch.zeros(1, 1, 6, 6)
image[..., :, 3:] = 1                     # left half dark, right half bright: a vertical edge
print(F.conv2d(image, sobel_x).view(4, 4))
# [[0, 4, 4, 0],
#  [0, 4, 4, 0],
#  [0, 4, 4, 0],
#  [0, 4, 4, 0]]   ← large values exactly where the edge is
```

Classic computer vision used hand-designed filters like this. A CNN **learns** its filters from data: the first layer usually ends up with edge and color detectors, and deeper layers combine them into textures, parts and whole objects.

---

## 5. Channels: many filters, many inputs 🔴

Real layers have:

- **Input channels** `C_in`: an RGB image has 3. A kernel spans **all** of them, so its shape is `(C_in, k, k)`.
- **Output channels** `C_out`: the number of different filters. Each produces one **feature map**.

```text
input (3, 32, 32) ──▶ 16 filters, each (3, 3, 3) ──▶ output (16, 32, 32)
```

```python
conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
print(conv.weight.shape)        # torch.Size([16, 3, 3, 3]): (C_out, C_in, k, k)
print(conv.bias.shape)          # torch.Size([16])
```

---

## 6. Padding, stride and the output-size formula 🔴

| Setting | Meaning |
|---|---|
| **Kernel size** `k` | Filter width (3 is by far the most common) |
| **Padding** `p` | Zeros added around the border, so edges get processed and size can be kept |
| **Stride** `s` | Step size when sliding. `s = 2` halves the output size |

### Output size

```text
out = floor((in + 2p − k) / s) + 1
```

Checked on a 32×32 input:

| k | s | p | Output | Note |
|:-:|:-:|:-:|:-:|---|
| 3 | 1 | 0 | 30×30 | Shrinks by `k − 1` |
| 3 | 1 | 1 | **32×32** | **"same" padding**: `p = (k − 1)/2` keeps the size |
| 5 | 1 | 2 | 32×32 | Same padding for k = 5 |
| 3 | 2 | 1 | 16×16 | Stride 2 halves it |
| 7 | 2 | 3 | 16×16 | ResNet's first layer |

```python
x = torch.randn(1, 3, 32, 32)
for k, s, p in [(3, 1, 0), (3, 1, 1), (5, 1, 2), (3, 2, 1), (7, 2, 3)]:
    y = nn.Conv2d(3, 8, k, stride=s, padding=p)(x)
    print(k, s, p, tuple(y.shape), (32 + 2 * p - k) // s + 1)
```

Write the shape after every layer in a comment while designing a network. It catches most bugs before they happen.

---

## 7. Pooling 🔴

**Pooling** shrinks feature maps by summarizing small windows.

| Type | Output per window | Use |
|---|---|---|
| **Max pooling** | The largest value ("is the pattern present here?") | Classic CNNs |
| Average pooling | The mean | Smoother |
| **Global average pooling** | One number per channel over the whole map | Replaces big dense layers at the end of modern CNNs |

```python
x = torch.randn(1, 3, 32, 32)
print(nn.MaxPool2d(2)(x).shape)                   # (1, 3, 16, 16): halves height and width
print(nn.AdaptiveAvgPool2d(1)(x).shape)           # (1, 3, 1, 1): global average pooling
```

Pooling has **no learned parameters**. It reduces computation, grows the receptive field, and makes the network tolerant to small shifts. Many modern networks use **stride-2 convolutions** instead of pooling to downsample.

---

## 8. Receptive field 🟡

The **receptive field** of a unit is the region of the input image that can affect it.

| Layers | Receptive field |
|---|---|
| One 3×3 conv | 3×3 |
| Two stacked 3×3 convs | 5×5 |
| Three stacked 3×3 convs | **7×7** |
| Pooling / stride 2 in between | Grows much faster |

Early layers see small patches (edges). Deep layers see large regions (whole objects). This is the feature hierarchy from Week 17, built into the architecture.

### Why stacks of 3×3 beat one big kernel

Three 3×3 layers see the same 7×7 region as one 7×7 layer, but with 64 channels in and out:

| | Parameters | Non-linearities |
|---|:-:|:-:|
| One 7×7 conv | 49 × 64 × 64 = **200,704** | 1 |
| Three 3×3 convs | 3 × 9 × 64 × 64 = **110,592** | 3 |

Fewer weights and more ReLUs. This was the key insight of VGG.

---

## 9. Parameter counts: why convolution is efficient 🔴

```text
Conv2d params = C_out × (C_in × k × k) + C_out (biases)
Linear params = out × in + out
```

Mapping a 3×32×32 image to 16 outputs:

| Layer | Parameters |
|---|:-:|
| `nn.Conv2d(3, 16, 3)` | 16 × 27 + 16 = **448** |
| `nn.Linear(3072, 16)` | 3072 × 16 + 16 = **49,168** |

The conv layer has about 110× fewer weights, and its parameter count doesn't depend on the image size at all.

---

## 10. The anatomy of a CNN 🔴

```text
input (3, 32, 32)
  [Conv → BatchNorm → ReLU] × 2     → (32, 32, 32)
  MaxPool                           → (32, 16, 16)
  [Conv → BatchNorm → ReLU] × 2     → (64, 16, 16)
  MaxPool                           → (64,  8,  8)
  [Conv → BatchNorm → ReLU]         → (128, 8,  8)
  MaxPool                           → (128, 4,  4)
  Flatten → Dropout → Linear        → 10 logits
```

The pattern: **spatial size shrinks, channels grow.** Early layers keep detail, later layers hold more abstract features.

```python
class SmallCNN(nn.Module):
    def __init__(self, c=32, p_drop=0.2):
        super().__init__()

        def block(c_in, c_out):
            return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),   # BatchNorm adds its own bias
                    nn.BatchNorm2d(c_out),
                    nn.ReLU()]

        self.features = nn.Sequential(
            *block(3, c), *block(c, c), nn.MaxPool2d(2),               # 32 → 16
            *block(c, 2 * c), *block(2 * c, 2 * c), nn.MaxPool2d(2),   # 16 → 8
            *block(2 * c, 4 * c), nn.MaxPool2d(2),                     # 8 → 4
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(p_drop), nn.Linear(4 * c * 4 * 4, 10))

    def forward(self, x):
        return self.head(self.features(x))

model = SmallCNN()
print(model(torch.zeros(2, 3, 32, 32)).shape)                  # torch.Size([2, 10])
print(sum(p.numel() for p in model.parameters()))              # 160234
```

`nn.BatchNorm2d` normalizes each channel over the batch **and** all spatial positions (Week 19, applied to images).

---

## 11. Classic architectures: LeNet, AlexNet, VGG 🔴

| Model | Year | Idea | Parameters |
|---|:-:|---|:-:|
| **LeNet-5** | 1998 | Conv → pool → conv → pool → dense. Read handwritten digits for banks | 61,706 |
| **AlexNet** | 2012 | Much bigger, ReLU, dropout, data augmentation, trained on GPUs. Won ImageNet by a huge margin and started the deep learning boom | 61.1 M |
| **VGG-16** | 2014 | Only 3×3 convs, stacked deep (16 layers) | 138.4 M |
| GoogLeNet / Inception 🟢 | 2014 | Parallel branches with different kernel sizes | about 6.6 M |
| **ResNet** | 2015 | Residual connections, 50–152 layers (Week 22) | 11.7 M (ResNet-18) |

Parameter counts above come from `torchvision.models` (and the LeNet class below).

### LeNet-5 in PyTorch

```python
class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),     # (6, 14, 14)
            nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),               # (16, 5, 5)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

print(sum(p.numel() for p in LeNet().parameters()))     # 61,706
```

The original used tanh/sigmoid and average pooling; modern versions use ReLU and max pooling.

### Where the parameters live

In VGG-16, **about 89%** of its 138 million parameters are in the three fully connected layers at the end, not the convolutions. That's why later architectures replaced those layers with **global average pooling** plus one small linear layer.

```python
import torchvision
vgg = torchvision.models.vgg16()
dense = sum(p.numel() for p in vgg.classifier.parameters())
print(dense / sum(p.numel() for p in vgg.parameters()))      # about 0.89
```

---

## 12. CIFAR-10 and data augmentation 🔴

### The dataset

60,000 color images of 32×32 pixels in 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. 50,000 for training, 10,000 for testing. It's much harder than digits: tiny, low-resolution photos of objects in varied poses and backgrounds.

```python
from torchvision import datasets, transforms

mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)    # per-channel statistics of CIFAR-10

train_tf = transforms.Compose([
    transforms.RandomCrop(32, padding=4),       # shift the image a few pixels
    transforms.RandomHorizontalFlip(),          # mirror left-right
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])
test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

train_ds = datasets.CIFAR10("data", train=True, download=True, transform=train_tf)    # 170 MB download
test_ds = datasets.CIFAR10("data", train=False, download=True, transform=test_tf)
print(train_ds.classes)
```

> The download comes from the University of Toronto server and can be slow (it took over 10 minutes when these notes were checked). Start it early, or download in a Colab notebook.

### Data augmentation

Create varied versions of each training image on the fly, so the model sees "new" data every epoch. It is the most effective regularizer for images.

| Transform | Effect | Careful when |
|---|---|---|
| `RandomCrop(32, padding=4)` | Small shifts | |
| `RandomHorizontalFlip()` | Mirror | Text, digits, anything where left/right matters |
| `RandomRotation(15)` | Small rotations | Digits 6 vs 9 |
| `ColorJitter(0.2, 0.2, 0.2)` | Brightness, contrast, saturation | Color is the label (ripe vs unripe fruit) |
| `RandomResizedCrop(224)` | Random zoom and crop | Standard for ImageNet-size images |
| `RandAugment()`, `TrivialAugmentWide()` | Automatic augmentation policies | |
| Cutout / `RandomErasing()` | Hide a random patch | |
| MixUp / CutMix 🟢 | Blend two images and their labels | |

**Rules:** augment **training data only**. Validation and test data get only the deterministic `ToTensor` + `Normalize`. Augmentations must keep the label correct.

---

## 13. Training a CNN on CIFAR-10 🔴

The training loop is the same as Week 18. Here AdamW and a one-cycle schedule (Week 19).

To keep the run short on a laptop CPU, the numbers below use a **10,000-image subset** of the training set and **2,000 test images**. On a GPU with all 50,000 images, the same CNN reaches noticeably higher accuracy (roughly the high 80s with 20–30 epochs).

```python
from torch.utils.data import DataLoader, Subset

g = torch.Generator().manual_seed(0)
train_idx = torch.randperm(50_000, generator=g)[:10_000].tolist()
test_idx = torch.randperm(10_000, generator=g)[:2_000].tolist()
train_dl = DataLoader(Subset(train_ds, train_idx), batch_size=128, shuffle=True)
test_dl = DataLoader(Subset(test_ds, test_idx), batch_size=500)

def fit(model, train_dl, epochs, lr=1e-3):
    torch.manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3 * lr, total_steps=epochs * len(train_dl))
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            sched.step()                                  # one-cycle steps every batch
        # ... evaluate on test_dl with model.eval() and torch.no_grad() ...
```

### Results (10,000 training images, CPU)

| Model | Parameters | Epochs | Augmentation | Test accuracy |
|---|:-:|:-:|:-:|:-:|
| MLP (3072 → 512 → 256 → 10) | 1,707,274 | 5 | No | 47.6% |
| SmallCNN | 160,234 | 8 | No | 73.8% |
| **SmallCNN** | 160,234 | 8 | **Yes** | **73.6%** |

The CNN beats the MLP by about 26 points with **10× fewer parameters**. That gap is the payoff of local connectivity and weight sharing.

Augmentation did **not** raise test accuracy in this short run (73.6% vs 73.8%, within noise on 2,000 test images). Look at the training loss instead. Without augmentation it fell to **0.388** while test loss stopped improving (0.765 → 0.767), so the model was starting to memorise. With augmentation the training loss was still **0.799**, close to the test loss of 0.759, so the model was not overfitting and had room to keep learning. Augmentation usually pays off with longer training. Try both for 30 epochs as an exercise and compare (this longer run was not done for these notes).

### Speed tips

| Tip | Detail |
|---|---|
| Use a GPU | 10–50× faster for CNNs. Free on Colab and Kaggle |
| `num_workers=2–4` in the DataLoader | Augmentation runs in parallel (needs the `if __name__ == "__main__":` guard on Windows) |
| Mixed precision | Week 19 |
| `torch.backends.cudnn.benchmark = True` | Lets cuDNN pick the fastest algorithms for fixed image sizes |

---

## 14. Error analysis 🔴

Accuracy alone hides **what** goes wrong. Look at the mistakes.

### Per-class accuracy and the confusion matrix

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

model.eval()
preds, labels = [], []
with torch.no_grad():
    for xb, yb in test_dl:
        preds.append(model(xb).argmax(1)); labels.append(yb)
preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()

cm = confusion_matrix(labels, preds)
per_class = cm.diagonal() / cm.sum(axis=1)
for name, acc in zip(train_ds.classes, per_class):
    print(f"{name:<11} {acc:.2f}")
ConfusionMatrixDisplay(cm, display_labels=train_ds.classes).plot(xticks_rotation=45); plt.show()
```

Results for the augmented SmallCNN:

| Class | Accuracy | | Class | Accuracy |
|---|:-:|---|---|:-:|
| airplane | 0.80 | | dog | 0.67 |
| automobile | **0.88** | | frog | 0.81 |
| bird | 0.62 | | horse | 0.71 |
| cat | **0.52** | | ship | 0.81 |
| deer | 0.66 | | truck | **0.88** |

The most common mistake was **cat → dog** (36 test images). Animals with similar shapes and textures (cat, dog, bird, deer) are the hard classes. Vehicles with distinct outlines (automobile, truck) are the easy ones.

### Look at the worst mistakes

Show the test images the model got wrong **with the highest confidence**. They often reveal:

| Finding | Action |
|---|---|
| Label errors in the dataset | Nothing to fix in the model (CIFAR-10 has a few) |
| Genuinely ambiguous images | Accept, or gather clearer data |
| A systematic confusion (cat ↔ dog) | More data or augmentation for those classes, a bigger model |
| The model relies on the background (ship = water) | Augmentation, more varied data |

---

## 15. Seeing what a CNN learned 🟡

### First-layer filters

```python
w = model.features[0].weight.detach()                     # (32, 3, 3, 3)
w = (w - w.min()) / (w.max() - w.min())                   # scale to 0–1 for display
fig, axes = plt.subplots(4, 8, figsize=(8, 4))
for ax, f in zip(axes.flat, w):
    ax.imshow(f.permute(1, 2, 0)); ax.axis("off")
plt.suptitle("First-layer filters"); plt.show()
```

3×3 filters are tiny; on bigger networks (AlexNet's 11×11 filters) they look like edges at various angles and color blobs.

### Feature maps

Use a forward hook (Week 20) to capture the output of a conv layer for one image and plot several channels. Early layers look like edge-detected versions of the image; later ones are coarse and abstract.

### Saliency and Grad-CAM 🟢

**Grad-CAM** highlights the image regions that most influenced a prediction, using the gradients flowing into the last conv layer. Try the `pytorch-grad-cam` library. It is a good check that the model looks at the object, not the background.

---

## 16. Deliverable: CIFAR-10 CNN notebook

Use a GPU (Colab or Kaggle) if you can, and the **full** training set.

### Part 1: convolution basics

1. The by-hand convolution and `F.conv2d` agree.
2. Apply Sobel (x and y), blur and sharpen filters to a real photo. Show the results.
3. Verify the output-size formula for 5 settings.
4. Count parameters by hand for a conv layer and a linear layer, then check with code.

### Part 2: models

1. An MLP baseline.
2. LeNet-style CNN (adapt the first layer to 3 channels and 32×32 input).
3. Your SmallCNN with BatchNorm.
4. A bigger version (`c = 64`) or a VGG-style net with more blocks.

Make one results table: parameters, epochs, train accuracy, test accuracy, time per epoch.

### Part 3: experiments (one change at a time)

1. With and without data augmentation.
2. With and without BatchNorm.
3. Dropout 0 vs 0.2 vs 0.5.
4. Max pooling vs stride-2 convolutions.
5. Optimizer: AdamW vs SGD with momentum 0.9 and a cosine schedule.

### Part 4: error analysis

1. Confusion matrix and per-class accuracy.
2. The 16 most confident mistakes, with true and predicted labels.
3. Two paragraphs: which classes are hard and why, and what you would try next.

### Part 5: visualization

1. First-layer filters.
2. Feature maps from two layers for one image.
3. Optional: Grad-CAM on a few correct and incorrect predictions.

### Deliverable checklist

- [ ] Convolution by hand, filters on a real photo, output-size checks.
- [ ] MLP vs LeNet vs SmallCNN vs a bigger CNN table.
- [ ] Augmentation, BatchNorm, dropout, pooling and optimizer experiments.
- [ ] Confusion matrix, per-class accuracy, worst mistakes.
- [ ] Filter and feature-map visualizations.
- [ ] Best model checkpoint saved.
- [ ] README with your test accuracy.
- [ ] Pushed to GitHub (no dataset files).

---

## 17. Exercises

1. Convolve the 3×3 image `[[1,2,3],[4,5,6],[7,8,9]]` with the 2×2 kernel `[[1,0],[0,1]]` (no padding, stride 1).
2. What output size do you get from a 28×28 input with `k = 5`, `p = 0`, `s = 1`? With `k = 3`, `p = 1`, `s = 2`?
3. What padding keeps the size the same for `k = 7`, `s = 1`?
4. How many parameters does `nn.Conv2d(64, 128, 3)` have?
5. Why does a conv layer's parameter count not depend on the image size?
6. What is the receptive field of four stacked 3×3 convolutions?
7. What does max pooling with window 2 do to a `(B, 64, 16, 16)` tensor?
8. Why did later CNNs replace large fully connected layers with global average pooling?
9. Name two augmentations that are wrong for handwritten digit classification. Why?
10. Why must the test set not be augmented?
11. Your CNN confuses cats and dogs most. Name two things to try.
12. Why use `bias=False` in a conv layer followed by BatchNorm?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | `[[1+5, 2+6], [4+8, 5+9]] = [[6, 8], [12, 14]]` |
| 2 | `24×24`. `floor((28 + 2 − 3)/2) + 1 = 14`, so `14×14` |
| 3 | `p = 3` |
| 4 | `128 × 64 × 9 + 128 = 73,856` |
| 5 | The same small kernel is reused at every position |
| 6 | 9×9 |
| 7 | Halves height and width: `(B, 64, 8, 8)` |
| 8 | Those layers held most of the parameters (about 89% in VGG-16) and overfit; global pooling has no parameters and works for any input size |
| 9 | Horizontal flips and large rotations: they change meaning (a mirrored 2, a 6 that becomes a 9) |
| 10 | Test results must reflect real, unmodified data, and be the same every time |
| 11 | More or more varied training data (augmentation), a bigger or deeper model, or transfer learning (Week 22) |
| 12 | BatchNorm subtracts the mean and adds its own learned shift, so a conv bias would be cancelled out and wasted |

---

## 18. Common mistakes

| Mistake | Fix |
|---|---|
| `(H, W, C)` instead of `(C, H, W)` | `permute(2, 0, 1)` or use `ToTensor()` |
| Wrong `in_features` after flattening | Run a dummy input through `features` and print the shape |
| Augmenting the test set | Separate train and test transforms |
| Flip/rotate augmentations that change the label | Choose augmentations that keep the meaning |
| Forgetting `Normalize` (or using the wrong mean/std) | Use the dataset's statistics (or ImageNet's for pretrained models) |
| Training a big CNN on a CPU for hours | Use Colab/Kaggle GPUs, or a subset while developing |
| Comparing models trained for different epochs | Fix the budget |
| Reporting only overall accuracy | Add per-class accuracy and a confusion matrix |

---

## 19. Self-check

- [ ] I can compute a convolution by hand.
- [ ] I can explain local connectivity, weight sharing and translation equivariance.
- [ ] I can use the output-size formula and "same" padding.
- [ ] I know what channels, filters and feature maps are.
- [ ] I can explain pooling and global average pooling.
- [ ] I can explain the receptive field and why stacks of 3×3 convs work.
- [ ] I can count the parameters of conv and linear layers.
- [ ] I know LeNet, AlexNet and VGG and what each contributed.
- [ ] I can set up CIFAR-10 with correct augmentation.
- [ ] I trained a CNN that clearly beats an MLP.
- [ ] I did error analysis with a confusion matrix and the worst mistakes.
- [ ] My CNN notebook is on GitHub.

### Quick quiz

1. Output size of a 32×32 input, `k = 3`, `p = 1`, `s = 1`? **32×32.**
2. Shape of `nn.Conv2d(3, 16, 5)`'s weight? **(16, 3, 5, 5).**
3. Receptive field of three 3×3 convs? **7×7.**
4. What does data augmentation do? **Creates varied versions of training images so the model generalizes better.**
5. Why do CNNs need fewer parameters than MLPs on images? **Small kernels with weights shared across all positions.**

### 🎥 Parallel learning

- Stanford **CS231n** (Convolutional Neural Networks for Visual Recognition): lecture notes on CNNs, and the lectures on YouTube.
- *Dive into Deep Learning* (d2l.ai), chapters 7 (CNNs) and 8 (modern CNNs).
- fast.ai, *Practical Deep Learning for Coders*, lessons on image classification.
- 3Blue1Brown, *But what is a convolution?*

[⬅ Month 5 Week 20](../month-05/week-20-diagnosing-training-and-makemore.md) · [Month 6 index](README.md) · [Next: Week 22 ➡](week-22-resnet-and-transfer-learning.md)
