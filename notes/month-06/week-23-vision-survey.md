# Week 23: A Survey of Modern Computer Vision

[⬅ Week 22](week-22-resnet-and-transfer-learning.md) · [Month 6 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Next: Week 24 ➡](week-24-embeddings-sequences-and-attention.md)

> **Goal of this week:** go beyond "what is in this image?" to "where is it?" (detection), "which pixels belong to it?" (segmentation), and "how does an image relate to text?" (CLIP). You also meet Vision Transformers, which link vision to the transformer architecture of Month 7.
> **Time:** 10–14 hours · **Deliverable:** a vision demo notebook: YOLO on your own images, CLIP zero-shot classification, and a small segmentation model.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware. Most of this week is 🟡: learn what each tool does, how to use it, and how it is evaluated.

---

## 📑 Contents

1. [The main vision tasks](#1-the-main-vision-tasks)
2. [Bounding boxes and IoU](#2-bounding-boxes-and-iou-)
3. [Non-maximum suppression](#3-non-maximum-suppression-)
4. [How detectors work: two-stage and one-stage](#4-how-detectors-work-two-stage-and-one-stage-)
5. [YOLO in practice](#5-yolo-in-practice-)
6. [Evaluating detectors: precision, recall, mAP](#6-evaluating-detectors-precision-recall-map-)
7. [Segmentation: semantic, instance, panoptic](#7-segmentation-semantic-instance-panoptic-)
8. [U-Net](#8-u-net-)
9. [Segmentation metrics: IoU and Dice](#9-segmentation-metrics-iou-and-dice-)
10. [Segment Anything (SAM)](#10-segment-anything-sam-)
11. [Vision Transformers (ViT)](#11-vision-transformers-vit-)
12. [CLIP: connecting images and text](#12-clip-connecting-images-and-text-)
13. [Zero-shot classification with CLIP](#13-zero-shot-classification-with-clip-)
14. [Other tasks: OCR, pose, depth, generation](#14-other-tasks-ocr-pose-depth-generation-)
15. [Choosing a model and libraries](#15-choosing-a-model-and-libraries-)
16. [Deliverable: vision demo notebook](#16-deliverable-vision-demo-notebook)
17. [Exercises](#17-exercises)
18. [Common mistakes](#18-common-mistakes)
19. [Self-check](#19-self-check)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou, nms
```

---

## 1. The main vision tasks

| Task | Question | Output | Example |
|---|---|---|---|
| **Classification** (Weeks 21–22) | What is in the image? | One label | "cat" |
| **Detection** | What is where? | Boxes + labels + scores | "cat at (40, 60, 200, 220), 0.94" |
| **Semantic segmentation** | Which class is each pixel? | A class per pixel | Road, sky, car pixels |
| **Instance segmentation** | Which object does each pixel belong to? | A mask per object | Car #1, car #2 separately |
| **Keypoints / pose** | Where are the joints? | Points | Elbows, knees |
| **Image–text matching** | Does this caption fit this image? | A similarity score | CLIP |
| **Generation** 🟢 | Make a new image | An image | Diffusion models (Month 10) |

```text
classification      detection            semantic seg.        instance seg.
   "cat"         ┌──────┐               ████ cat pixels       ████ cat 1
                 │ cat  │ 0.94          ░░░░ background       ▓▓▓▓ cat 2
                 └──────┘
```

---

## 2. Bounding boxes and IoU 🔴

### Box formats

| Format | Values | Used by |
|---|---|---|
| `xyxy` | `(x_min, y_min, x_max, y_max)` | torchvision, most code |
| `xywh` | `(x_min, y_min, width, height)` | COCO annotations |
| `cxcywh` | `(center_x, center_y, width, height)` | YOLO (often normalized to 0–1) |

Mixing formats is the most common detection bug. `torchvision.ops.box_convert` converts between them.

### Intersection over Union (IoU)

How much do two boxes overlap?

```text
IoU = area of overlap / area of union          0 = no overlap, 1 = identical
```

```text
┌─────────┐
│  A  ┌───┼─────┐
│     │▓▓▓│     │      overlap = 5×5 = 25
└─────┼───┘  B  │      union   = 100 + 100 − 25 = 175
      └─────────┘      IoU     = 25 / 175 = 0.143
```

```python
def iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
    return inter / union

print(iou([0, 0, 10, 10], [5, 5, 15, 15]))            # 0.142857

a = torch.tensor([[0., 0, 10, 10]])
b = torch.tensor([[5., 5, 15, 15], [0, 0, 10, 10], [20, 20, 30, 30]])
print(box_iou(a, b))                                   # [[0.1429, 1.0, 0.0]]
```

IoU is used three times in detection: to match predictions to ground truth during training, to remove duplicates (NMS), and to decide whether a prediction counts as correct when evaluating.

---

## 3. Non-maximum suppression 🔴

A detector usually predicts several overlapping boxes for the same object. **NMS** keeps the best one and removes the rest.

```text
1. Sort boxes by score (highest first).
2. Keep the top box.
3. Remove every remaining box whose IoU with it is above a threshold (e.g. 0.5).
4. Repeat with the next remaining box.
```

```python
boxes = torch.tensor([[10., 10, 50, 50],     # 0: score 0.90
                      [12, 12, 52, 52],      # 1: score 0.85, overlaps 0 heavily
                      [100, 100, 140, 140],  # 2: score 0.80, a different object
                      [11, 9, 49, 51]])      # 3: score 0.60, overlaps 0 heavily
scores = torch.tensor([0.90, 0.85, 0.80, 0.60])

def nms_scratch(boxes, scores, threshold=0.5):
    order = scores.argsort(descending=True).tolist()
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if box_iou(boxes[i:i + 1], boxes[j:j + 1]).item() < threshold]
    return keep

print(nms_scratch(boxes, scores))        # [0, 2]
print(nms(boxes, scores, 0.5).tolist())  # [0, 2]  torchvision's fast version agrees
```

| Threshold | Effect |
|---|---|
| Low (0.3) | Removes more boxes. Can delete a real neighbor in crowded scenes |
| High (0.7) | Keeps more boxes. More duplicates |

NMS runs **per class**: a "person" box shouldn't suppress an overlapping "bicycle" box. Use `torchvision.ops.batched_nms`.

---

## 4. How detectors work: two-stage and one-stage 🟡

All modern detectors put a **head** on top of a CNN or transformer **backbone** (like the ResNet from Week 22).

| Family | Idea | Examples | Trade-off |
|---|---|---|---|
| **Two-stage** | 1) propose regions likely to contain objects, 2) classify and refine each | R-CNN → Fast R-CNN → **Faster R-CNN**, Mask R-CNN | Accurate, slower |
| **One-stage** | Predict boxes and classes for a dense grid in one pass | **YOLO**, SSD, RetinaNet | Fast, real-time |
| **Transformer** | Predict a set of boxes directly with attention, no NMS | DETR, RT-DETR | Clean design, needs more training |

### Key ideas

| Idea | Meaning |
|---|---|
| **Anchors** | Predefined box shapes at each grid location. The model predicts offsets from them. Newer YOLOs are anchor-free |
| **Feature pyramid (FPN)** | Combine features from several layers to find small and large objects |
| **Multi-part loss** | Classification loss + box regression loss (often IoU-based) + objectness |
| **Confidence threshold** | Drop predictions below a score (e.g. 0.25) before NMS |

### torchvision's detectors 🟢

```python
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn_v2(weights=weights).eval()
# model([image_tensor]) returns [{"boxes": ..., "labels": ..., "scores": ...}]
```

---

## 5. YOLO in practice 🟡

**YOLO** ("You Only Look Once") is the most popular family of real-time detectors. The `ultralytics` package wraps it in a simple API.

```bat
pip install ultralytics
```

### Run a pretrained model

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")                # "n" = nano, the smallest; downloads automatically
results = model("my_photo.jpg", conf=0.25)
for r in results:
    for box in r.boxes:
        cls = int(box.cls)
        print(model.names[cls], round(float(box.conf), 2), box.xyxy.tolist())
    r.save(filename="my_photo_detected.jpg")   # image with boxes drawn on it
```

The pretrained models detect the 80 **COCO** classes (person, car, dog, cup, ...).

| Size | Speed | Accuracy |
|---|---|---|
| `n` (nano) | Fastest, runs on a laptop CPU | Lowest |
| `s`, `m` | Balanced | |
| `l`, `x` | Slowest, needs a GPU | Highest |

Model names change with releases (`yolov8n.pt`, `yolo11n.pt`, ...). Check the ultralytics docs for the current one.

### Fine-tune on your own objects

1. Label images with a tool such as **Label Studio**, **CVAT** or **Roboflow**, exporting in YOLO format: one `.txt` per image with `class cx cy w h` (normalized 0–1) per line.
2. Write a `data.yaml`:

```yaml
path: datasets/helmets
train: images/train
val: images/val
names:
  0: helmet
  1: no_helmet
```

3. Train, starting from pretrained weights (transfer learning, Week 22):

```python
model = YOLO("yolo11n.pt")
model.train(data="data.yaml", epochs=50, imgsz=640)
metrics = model.val()                     # reports precision, recall, mAP50, mAP50-95
```

> `ultralytics` was not installed when these notes were checked, so the YOLO snippets are untested. Install it, then run them on your own photos in the deliverable.

---

## 6. Evaluating detectors: precision, recall, mAP 🟡

A prediction is a **true positive** if it has the right class **and** IoU ≥ a threshold (often 0.5) with a ground-truth box not already matched. Otherwise it is a **false positive**. Unmatched ground-truth boxes are **false negatives**.

### Average precision (AP)

Sort predictions by confidence, sweep the threshold, and compute the area under the precision–recall curve (Month 3, Week 11). That gives AP for one class.

```python
from sklearn.metrics import average_precision_score
# predictions sorted by confidence; 1 = matched a real object, 0 = false positive
print(average_precision_score([1, 0, 1, 1, 0, 1], [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]))   # 0.7708
```

(This simple version assumes every real object appears among the predictions. Real detection evaluation also accounts for objects that were never predicted.)

### mAP

| Metric | Meaning |
|---|---|
| **AP** | Area under the PR curve for one class |
| **mAP** | Mean AP over all classes |
| **mAP@0.5** (mAP50) | IoU threshold 0.5 (lenient) |
| **mAP@0.5:0.95** | Average over IoU thresholds 0.5, 0.55, ..., 0.95 (strict). COCO's main metric |

Also report **speed** (milliseconds per image) and model size. Real-time applications need both.

---

## 7. Segmentation: semantic, instance, panoptic 🟡

| Type | Output | Distinguishes two cars? | Example models |
|---|---|---|---|
| **Semantic** | A class for every pixel | No | U-Net, DeepLab, SegFormer |
| **Instance** | A mask per object | Yes | Mask R-CNN, YOLO-seg |
| **Panoptic** | Both: every pixel gets a class, and objects get IDs | Yes | Mask2Former |

Segmentation is everywhere in medicine (tumor outlines), self-driving (drivable road), satellite images (buildings, crops) and photo editing (background removal).

### The loss

Semantic segmentation is **classification at every pixel**. The model outputs `(B, n_classes, H, W)` logits and the target is `(B, H, W)` class indices, so `F.cross_entropy` works directly. For small objects, add or swap in a **Dice loss** (section 9), which isn't swamped by the many background pixels.

---

## 8. U-Net 🟡

U-Net (2015, originally for medical images) is the classic segmentation architecture.

```text
input ─▶ [conv] ─────────────────────────────── skip ──────────────────▶ [conv] ─▶ 1×1 conv ─▶ mask
            │ pool                                                         ▲ upsample
            ▼                                                              │
          [conv] ────────────── skip ─────────────▶ [conv]─────────────────┘
            │ pool                                    ▲ upsample
            ▼                                         │
          [bottleneck conv] ──────────────────────────┘

        encoder (shrinks, learns "what")      decoder (grows, recovers "where")
```

| Part | Job |
|---|---|
| **Encoder** | Convs + pooling, like a classifier: spatial size shrinks, channels grow |
| **Bottleneck** | Smallest, most abstract representation |
| **Decoder** | Upsampling (transposed convs) back to full size |
| **Skip connections** | Concatenate encoder features into the decoder at the same scale, so fine details (edges) aren't lost |

### A tiny U-Net

```python
class DoubleConv(nn.Sequential):
    def __init__(self, c_in, c_out):
        super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU())


class TinyUNet(nn.Module):
    def __init__(self, c=16, n_classes=2):
        super().__init__()
        self.down1 = DoubleConv(3, c)
        self.down2 = DoubleConv(c, 2 * c)
        self.bottleneck = DoubleConv(2 * c, 4 * c)
        self.up2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2)    # doubles height and width
        self.dec2 = DoubleConv(4 * c, 2 * c)                         # 4c in: upsampled + skip
        self.up1 = nn.ConvTranspose2d(2 * c, c, 2, stride=2)
        self.dec1 = DoubleConv(2 * c, c)
        self.out = nn.Conv2d(c, n_classes, 1)                        # per-pixel class scores
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x1 = self.down1(x)                     # (B, c,  64, 64)
        x2 = self.down2(self.pool(x1))         # (B, 2c, 32, 32)
        x3 = self.bottleneck(self.pool(x2))    # (B, 4c, 16, 16)
        y = self.dec2(torch.cat([self.up2(x3), x2], dim=1))   # skip from x2
        y = self.dec1(torch.cat([self.up1(y), x1], dim=1))    # skip from x1
        return self.out(y)                     # (B, n_classes, 64, 64)

net = TinyUNet()
print(net(torch.randn(2, 3, 64, 64)).shape)    # torch.Size([2, 2, 64, 64])
print(sum(p.numel() for p in net.parameters()))   # 117,058
```

### Train it on synthetic data (runs on a CPU)

Images with one bright disc on a noisy background; the task is to find the disc's pixels.

```python
import random

def make_disc_images(n, size=64):
    X = torch.rand(n, 3, size, size) * 0.3
    Y = torch.zeros(n, size, size, dtype=torch.long)
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    for i in range(n):
        cx, cy, r = random.randint(15, 48), random.randint(15, 48), random.randint(6, 14)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
        X[i, :, mask] += 0.5
        Y[i, mask] = 1
    return X, Y

random.seed(0); torch.manual_seed(0)
X_tr, Y_tr = make_disc_images(200)
X_va, Y_va = make_disc_images(50)

net = TinyUNet()
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
for epoch in range(10):
    for i in range(0, 200, 16):
        loss = F.cross_entropy(net(X_tr[i:i + 16]), Y_tr[i:i + 16])
        opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():
    pred = net(X_va).argmax(1)
inter = ((pred == 1) & (Y_va == 1)).sum().item()
union = ((pred == 1) | (Y_va == 1)).sum().item()
print(f"validation IoU {inter / union:.3f}")     # about 0.971 (pixel accuracy 0.998)
```

On this easy synthetic task, 10 epochs reach a validation IoU of about **0.97** in under two minutes on a CPU. Real datasets are much harder; use a pretrained encoder (the `segmentation_models_pytorch` library makes this one line).

---

## 9. Segmentation metrics: IoU and Dice 🟡

| Metric | Formula | Range |
|---|---|---|
| **IoU** (Jaccard) | `|A ∩ B| / |A ∪ B|` | 0–1 |
| **Dice** (F1 for pixels) | `2·|A ∩ B| / (|A| + |B|)` | 0–1, always ≥ IoU |
| **Pixel accuracy** | Correct pixels / all pixels | Misleading when background dominates |
| **mIoU** | Mean IoU over classes | Standard benchmark metric |

Two 4×4 squares, offset by one pixel:

```python
pred = torch.zeros(8, 8); pred[2:6, 2:6] = 1      # 16 pixels
gt = torch.zeros(8, 8);   gt[3:7, 3:7] = 1        # 16 pixels, shifted by 1
inter = (pred * gt).sum()                          # 9 pixels
union = ((pred + gt) > 0).sum()                    # 23 pixels
print(inter / union, 2 * inter / (pred.sum() + gt.sum()))    # IoU 0.391, Dice 0.5625
```

> In the U-Net example, pixel accuracy was 99.8% but IoU was 97%. With a tiny object on a big background, a model that predicts "background everywhere" would still get very high pixel accuracy. Always report IoU or Dice.

**Dice loss** = `1 − Dice` (computed on predicted probabilities). Often combined with cross-entropy for medical images.

---

## 10. Segment Anything (SAM) 🟢

**SAM** (Meta, 2023) is a **promptable** segmentation model trained on over a billion masks. Give it a point, a box, or (in later versions) text, and it returns a mask for that object, even for object types it never saw labeled.

| Prompt | Result |
|---|---|
| Click a point | The mask of the object under that point |
| Draw a box | The mask of the object inside the box |
| No prompt ("automatic mode") | Masks for everything in the image |

Uses: fast labeling of new datasets (click instead of drawing outlines), photo editing, combining with a detector (detector gives boxes → SAM gives masks).

```python
# pip install ultralytics   (one easy way to try it)
from ultralytics import SAM
sam = SAM("sam2_b.pt")
results = sam("my_photo.jpg", points=[[400, 300]], labels=[1])   # 1 = "this point is on the object"
```

SAM 2 also tracks objects through video. Untested here (library not installed).

---

## 11. Vision Transformers (ViT) 🟡

**Idea:** treat an image like a sentence. Cut it into patches, turn each patch into a vector ("token"), and run a transformer (Month 7) over the sequence of patches.

```text
224×224 image ─▶ 14×14 grid of 16×16 patches = 196 patches
              ─▶ each patch → linear layer → 768-dim token
              ─▶ add position embeddings, prepend a [CLS] token
              ─▶ transformer encoder (self-attention between all patches)
              ─▶ [CLS] output → classification head
```

### Patch embedding is just a strided convolution

A conv with kernel size = stride = patch size cuts the image into non-overlapping patches and projects each one:

```python
patch_embed = nn.Conv2d(3, 768, kernel_size=16, stride=16)
z = patch_embed(torch.randn(1, 3, 224, 224))     # (1, 768, 14, 14)
tokens = z.flatten(2).transpose(1, 2)            # (1, 196, 768): 196 tokens of size 768
```

### CNN vs ViT

| | CNN (ResNet) | ViT |
|---|---|---|
| Built-in assumptions | Locality, translation equivariance (Week 21) | Almost none: attention connects every patch to every other from layer 1 |
| Data needed | Works on smaller datasets | Needs huge pretraining (or strong augmentation) to beat CNNs |
| Global context | Grows slowly with depth | Immediate |
| Size | ResNet-50: 25.6 M params | ViT-B/16: **86.6 M** params |
| Today | Still excellent, efficient | Dominant at large scale, and the image encoder in CLIP and many multimodal LLMs |

```python
import torchvision
vit = torchvision.models.vit_b_16(weights=torchvision.models.ViT_B_16_Weights.DEFAULT)
```

Fine-tuning a pretrained ViT follows exactly the Week 22 recipe: replace `vit.heads`, freeze or use a low learning rate for the rest. Hybrids like **ConvNeXt** (a CNN redesigned with transformer ideas) and **Swin** (a transformer with local windows) sit in between.

---

## 12. CLIP: connecting images and text 🟡

**CLIP** (OpenAI, 2021) learns a shared space where an image and a sentence describing it end up close together.

### Training: contrastive learning

```text
batch of N (image, caption) pairs
   image encoder (ViT or ResNet) → N image vectors
   text encoder (transformer)    → N text vectors
   similarity matrix N × N: every image vs every caption
   goal: high on the diagonal (true pairs), low everywhere else
```

```text
             caption1  caption2  caption3  caption4
image1     [   ✓✓✓        ✗         ✗         ✗   ]
image2     [    ✗        ✓✓✓        ✗         ✗   ]
image3     [    ✗         ✗        ✓✓✓        ✗   ]
image4     [    ✗         ✗         ✗        ✓✓✓  ]
```

### The loss in five lines

It is cross-entropy where the "correct class" for image `i` is caption `i`, applied in both directions:

```python
torch.manual_seed(0)
image_emb = F.normalize(torch.randn(4, 8), dim=1)                        # 4 images
text_emb = F.normalize(image_emb + 0.1 * torch.randn(4, 8), dim=1)      # 4 matching captions (similar)

logits = image_emb @ text_emb.T / 0.07          # cosine similarities / temperature
labels = torch.arange(4)                        # image i matches caption i
loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
print(loss.item(), logits.argmax(1).tolist())   # 0.1026, [0, 1, 2, 3]: every image picks its own caption
```

CLIP was trained on about **400 million** image–caption pairs from the internet, with no hand-made labels. The same contrastive idea powers image search, embedding models for RAG (Month 8), and the vision side of multimodal LLMs.

---

## 13. Zero-shot classification with CLIP 🟡

**Zero-shot** = classify into categories the model was never explicitly trained on, without any training examples.

```text
1. Write a caption for each class: "a photo of a cat", "a photo of a dog", ...
2. Encode all captions → text vectors.
3. Encode the image → an image vector.
4. The class whose caption is most similar wins.
```

```python
# pip install open_clip_torch
import open_clip
from PIL import Image

model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
model.eval()

classes = ["cat", "dog", "car", "pizza", "mountain"]
image = preprocess(Image.open("my_photo.jpg")).unsqueeze(0)
text = tokenizer([f"a photo of a {c}" for c in classes])

with torch.no_grad():
    img_f = F.normalize(model.encode_image(image), dim=-1)
    txt_f = F.normalize(model.encode_text(text), dim=-1)
    probs = (100 * img_f @ txt_f.T).softmax(dim=-1)[0]

for c, p in sorted(zip(classes, probs.tolist()), key=lambda t: -t[1]):
    print(f"{c:<10} {p:.3f}")
```

The Hugging Face `transformers` library has the same thing as `CLIPModel` and `CLIPProcessor` (`"openai/clip-vit-base-patch32"`). The model download is several hundred MB. `open_clip` and `transformers` were not installed when these notes were checked, so these snippets are untested.

### Prompt engineering matters

| Prompt | Effect |
|---|---|
| `"cat"` | Works, but worse |
| `"a photo of a cat"` | The standard template, noticeably better |
| Average of several templates ("a blurry photo of a cat", "a drawing of a cat", ...) | Better still (prompt ensembling) |

### Limits

- Weak at counting, fine-grained classes (aircraft models), and reading small text.
- Inherits biases from internet captions.
- For a specific task with labeled data, a **linear probe** on CLIP image features (Week 22's feature extraction) usually beats zero-shot.

---

## 14. Other tasks: OCR, pose, depth, generation 🟢

| Task | What it does | Tools to try |
|---|---|---|
| **OCR** | Read text in images | Tesseract (`pytesseract`), EasyOCR, PaddleOCR, TrOCR; vision LLMs for documents |
| **Pose estimation** | Find body keypoints | YOLO-pose (`yolo11n-pose.pt`), MediaPipe, OpenPose |
| **Face detection / recognition** | Find faces, match identities | MediaPipe, InsightFace. Handle with care: privacy and consent |
| **Depth estimation** | Distance per pixel from one image | Depth Anything, MiDaS |
| **Tracking** | Follow objects across video frames | ByteTrack, BoT-SORT (built into ultralytics) |
| **Image generation** | Create images from text | Stable Diffusion, `diffusers` (Month 10) |
| **Vision-language models** | Answer questions about images | LLaVA, GPT-4o-class models, Qwen-VL (Month 8) |

---

## 15. Choosing a model and libraries 🟡

| Need | Start with |
|---|---|
| Classify images, custom classes, some labeled data | Fine-tune ResNet / EfficientNet / ConvNeXt (Week 22) |
| Classify with no labeled data | CLIP zero-shot |
| Detect objects in real time | YOLO (ultralytics) |
| Detect with maximum accuracy | Faster R-CNN, DETR-family |
| Pixel masks, custom data | U-Net with a pretrained encoder, or YOLO-seg |
| Masks without training | SAM (with a point or box prompt) |
| Image search / similarity | CLIP or DINOv2 embeddings + a vector index (Month 8) |

| Library | For |
|---|---|
| `torchvision` | Models, datasets, transforms, box ops |
| `ultralytics` | YOLO detection, segmentation, pose, tracking, SAM |
| `timm` | Hundreds of pretrained image backbones |
| `segmentation_models_pytorch` | U-Net/FPN/DeepLab with pretrained encoders |
| `transformers` (Hugging Face) | ViT, CLIP, DETR, SegFormer and more |
| `open_clip` | CLIP models |
| `albumentations` | Augmentation that also transforms boxes and masks |
| `OpenCV` (`cv2`) | Reading video, drawing boxes, classic image processing |

### Ethics and privacy

Vision systems can identify people and track them. Before collecting or analyzing images of people, think about consent, local laws (such as GDPR), bias across skin tones and ages, and whether the task should be done at all.

---

## 16. Deliverable: vision demo notebook

### Setup

```bat
pip install ultralytics open_clip_torch pillow
```

Collect 10–20 of **your own photos**: streets, your desk, pets, food, people (with permission).

### Part 1: object detection with YOLO

1. Run a pretrained YOLO (`n` or `s`) on all your photos. Save the annotated images.
2. Make a table: image, objects found, confidences, inference time.
3. Try `conf=0.1`, `0.25` and `0.6`. What changes?
4. Find failures: missed objects, wrong labels, duplicates. Explain why (small, occluded, unusual angle, not a COCO class).
5. Run the IoU and NMS code from sections 2–3 on a few of YOLO's own boxes, and check your NMS gives the same result as `torchvision.ops.nms`.

### Part 2: zero-shot classification with CLIP

1. Choose 5–10 classes that match your photos (and a couple that don't).
2. Classify every photo with the single template "a photo of a {}". Then with an ensemble of 3–5 templates. Compare.
3. Try tricky labels: "a photo of my desk" vs "a photo of an office", or emotions ("a happy dog" vs "a sad dog").
4. Image search: encode all your photos, then rank them for a text query ("something red", "food", "outdoors").

### Part 3: segmentation

1. Train the TinyUNet on the synthetic discs (section 8). Report IoU and Dice, and show predicted masks next to the targets.
2. Make the task harder (more noise, two discs, squares as distractors). How does IoU change?
3. Optional: run a pretrained segmentation model (`YOLO("yolo11n-seg.pt")` or SAM with a point prompt) on your photos.

### Part 4: ViT and CLIP internals

1. Show the patch-embedding shape calculation for 224×224 images with 16×16 and 32×32 patches.
2. Implement the CLIP contrastive loss on random embeddings. Show what happens to the loss as the matching pairs become noisier.

### Part 5: write-up

For each tool: what it's good at, one failure you found, and one real use case you can imagine.

### Deliverable checklist

- [ ] YOLO run on 10+ of your own photos, with a results table and failure analysis.
- [ ] Confidence threshold experiment.
- [ ] Your IoU and NMS match torchvision.
- [ ] CLIP zero-shot with single and ensembled prompts, plus text-to-image search.
- [ ] TinyUNet trained, with IoU and Dice reported and masks shown.
- [ ] Patch-embedding shapes and the contrastive loss implemented.
- [ ] Written comparison and an ethics note.
- [ ] Pushed to GitHub (don't upload photos of people without permission).

---

## 17. Exercises

1. Convert the box `(cx=50, cy=40, w=20, h=10)` to `xyxy`.
2. Compute the IoU of `[0, 0, 4, 4]` and `[2, 2, 6, 6]`.
3. Three boxes have scores 0.9, 0.8, 0.7. Box 2 overlaps box 1 with IoU 0.8, box 3 overlaps box 1 with IoU 0.1. Which survive NMS at 0.5?
4. Why must NMS run per class?
5. What is the difference between mAP@0.5 and mAP@0.5:0.95?
6. Semantic vs instance segmentation: which one distinguishes two people standing side by side?
7. Why does U-Net use skip connections?
8. A mask prediction has IoU 0.6. What is its Dice score? (Use `Dice = 2·IoU / (1 + IoU)`.)
9. How many patch tokens does a 224×224 image produce with 32×32 patches?
10. In CLIP's loss, what is the "correct class" for image `i`?
11. What is zero-shot classification?
12. When would you choose fine-tuning over CLIP zero-shot?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | `(40, 35, 60, 45)` |
| 2 | Overlap 2×2 = 4, union 16 + 16 − 4 = 28, IoU = 1/7 ≈ 0.143 |
| 3 | Boxes 1 and 3 |
| 4 | Otherwise an object of one class could delete an overlapping object of another class (a person on a bicycle) |
| 5 | mAP@0.5 counts a match at IoU ≥ 0.5; mAP@0.5:0.95 averages over stricter thresholds too, rewarding precise boxes |
| 6 | Instance segmentation |
| 7 | To pass fine spatial detail from the encoder straight to the decoder, which pooling would otherwise lose |
| 8 | `1.2 / 1.6 = 0.75` |
| 9 | `(224/32)² = 49` |
| 10 | Caption `i` (the diagonal of the similarity matrix) |
| 11 | Classifying into categories without any training examples for them, by comparing with text descriptions |
| 12 | When you have labeled examples, need high accuracy on specific or fine-grained classes, or CLIP's predictions are poor for your domain |

---

## 18. Common mistakes

| Mistake | Fix |
|---|---|
| Mixing box formats (`xyxy` vs `xywh` vs `cxcywh`) | Convert explicitly with `box_convert` and check by drawing |
| Forgetting that YOLO labels are normalized 0–1 | Multiply by image width and height |
| NMS across all classes | Use per-class (`batched_nms`) |
| Reporting only pixel accuracy for segmentation | Report IoU / Dice |
| Resizing an image but not its masks or boxes | Transform them together (`albumentations`) |
| Using a ViT from scratch on a small dataset | Use pretrained weights |
| CLIP with bare class names | Use templates like "a photo of a {}" |
| Trusting zero-shot for critical decisions | Evaluate on labeled samples first |
| Ignoring privacy with images of people | Get consent, minimize data, consider bias |

---

## 19. Self-check

- [ ] I can name the main vision tasks and their outputs.
- [ ] I can compute IoU and implement NMS.
- [ ] I can explain two-stage vs one-stage detectors.
- [ ] I can run YOLO and fine-tune it on a custom dataset.
- [ ] I can explain AP, mAP@0.5 and mAP@0.5:0.95.
- [ ] I can tell semantic, instance and panoptic segmentation apart.
- [ ] I can explain and build a small U-Net.
- [ ] I can compute IoU and Dice for masks.
- [ ] I know what SAM does and how it's prompted.
- [ ] I can explain how ViT turns an image into tokens.
- [ ] I can explain CLIP's contrastive training and zero-shot classification.
- [ ] My vision demo notebook is on GitHub.

### Quick quiz

1. What does NMS remove? **Lower-scoring boxes that overlap a higher-scoring box above an IoU threshold.**
2. Which architecture uses an encoder, a decoder and skip connections for masks? **U-Net.**
3. How does ViT tokenize an image? **It splits it into patches and projects each patch to a vector.**
4. What does CLIP's loss encourage? **High similarity for matching image–caption pairs and low similarity for all others.**
5. Which is stricter: mAP@0.5 or mAP@0.5:0.95? **mAP@0.5:0.95.**

### 🎥 Parallel learning

- Ultralytics documentation: Quickstart, Predict, Train (docs.ultralytics.com).
- Papers to skim: *You Only Look Once* (Redmon et al., 2016), *U-Net* (Ronneberger et al., 2015), *An Image is Worth 16×16 Words* (ViT, Dosovitskiy et al., 2020), *Learning Transferable Visual Models From Natural Language Supervision* (CLIP, Radford et al., 2021), *Segment Anything* (Kirillov et al., 2023).
- Stanford CS231n lecture notes on detection and segmentation.

[⬅ Week 22](week-22-resnet-and-transfer-learning.md) · [Month 6 index](README.md) · [Next: Week 24 ➡](week-24-embeddings-sequences-and-attention.md)
