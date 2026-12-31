# Week 24: Embeddings, Sequence Models and Attention

[⬅ Week 23](week-23-vision-survey.md) · [Month 6 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Month 7 ➡](../month-07/README.md)

> **Goal of this week:** learn how text becomes vectors (embeddings), how recurrent networks read sequences, why they struggle with long inputs, and how **attention** fixes that. Attention is the core idea of the transformer you build next month. You also meet autoencoders.
> **Time:** 10–14 hours · **Deliverable:** a sequence model notebook: word2vec from scratch, a character-level LSTM, and a seq2seq model with and without attention.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

**Part A: Embeddings**

1. [Why text needs embeddings](#1-why-text-needs-embeddings-)
2. [The distributional idea](#2-the-distributional-idea-)
3. [Word2Vec: skip-gram with negative sampling](#3-word2vec-skip-gram-with-negative-sampling-)
4. [Word2Vec from scratch in PyTorch](#4-word2vec-from-scratch-in-pytorch-)
5. [GloVe, fastText and pretrained vectors](#5-glove-fasttext-and-pretrained-vectors-)
6. [Working with embeddings: similarity and analogies](#6-working-with-embeddings-similarity-and-analogies-)

**Part B: Recurrent networks**

7. [Sequence data and the recurrent idea](#7-sequence-data-and-the-recurrent-idea-)
8. [The vanilla RNN](#8-the-vanilla-rnn-)
9. [Why RNNs forget: vanishing gradients through time](#9-why-rnns-forget-vanishing-gradients-through-time-)
10. [LSTM](#10-lstm-)
11. [GRU](#11-gru-)
12. [RNNs in PyTorch: shapes and padding](#12-rnns-in-pytorch-shapes-and-padding-)
13. [A character-level LSTM language model](#13-a-character-level-lstm-language-model-)

**Part C: Seq2seq and attention**

14. [Encoder–decoder (seq2seq)](#14-encoderdecoder-seq2seq-)
15. [The bottleneck problem](#15-the-bottleneck-problem-)
16. [Bahdanau attention](#16-bahdanau-attention-)
17. [Attention results and visualization](#17-attention-results-and-visualization-)
18. [From Bahdanau attention to the transformer](#18-from-bahdanau-attention-to-the-transformer-)

**Part D: Autoencoders**

19. [Autoencoders](#19-autoencoders-)

**Part E: Practice**

20. [Deliverable: sequence model notebook](#20-deliverable-sequence-model-notebook)
21. [Exercises](#21-exercises)
22. [Common mistakes](#22-common-mistakes)
23. [Self-check](#23-self-check)
24. [Month 6 and midpoint checkpoint](#24-month-6-and-midpoint-checkpoint)

```python
import math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
```

---

# Part A: Embeddings

## 1. Why text needs embeddings 🔴

Models need numbers. How do you turn the word "cat" into a vector?

### One-hot vectors

Give every word in a 50,000-word vocabulary its own position:

```text
cat  = [0, 0, 1, 0, 0, ..., 0]      (50,000 numbers, one 1)
dog  = [0, 0, 0, 1, 0, ..., 0]
```

| Problem | Why it hurts |
|---|---|
| Huge and sparse | 50,000 numbers per word, almost all zero |
| **No meaning** | Every pair of words is equally different: `cat · dog = 0` and `cat · car = 0` |

### Embeddings

A short, dense, **learned** vector per word (typically 50–1,000 numbers), where similar words get similar vectors:

```text
cat  = [ 0.21, -0.40,  0.77, ...]      (300 numbers)
dog  = [ 0.19, -0.35,  0.70, ...]      ← close to cat
car  = [-0.62,  0.88, -0.10, ...]      ← far from both
```

An embedding table is just a matrix of shape `(vocab_size, dim)`. Looking up a word = taking its row. You used one in Week 20 (`C` in makemore). In PyTorch it is `nn.Embedding(vocab_size, dim)`, and it is mathematically the same as one-hot × weight matrix (Week 20, section 14), just much faster.

---

## 2. The distributional idea 🔴

> "You shall know a word by the company it keeps." (J. R. Firth, 1957)

Words that appear in **similar contexts** have **similar meanings**:

```text
"I drank a cup of ___"        → tea, coffee, water
"The ___ barked at the mailman" → dog
```

So if we train a model to **predict context words**, the vectors it learns for words with similar contexts will be similar. No labels are needed: the text itself provides the training signal. This is **self-supervised learning**, the same principle behind modern language models.

---

## 3. Word2Vec: skip-gram with negative sampling 🔴

**Word2Vec** (Mikolov et al., 2013) comes in two flavors:

| Variant | Task |
|---|---|
| **Skip-gram** | Given a center word, predict the words around it |
| **CBOW** | Given the surrounding words, predict the center word |

### Building training pairs (window size 2)

```text
sentence: "the cat sat on the mat"
center "sat" → context: the, cat, on, the
pairs: (sat, the), (sat, cat), (sat, on), (sat, the)
```

### The expensive way: softmax over the whole vocabulary

Predicting the context word with a softmax over 50,000 words at every step is slow.

### The cheap way: negative sampling

Turn it into **binary classification**: "is this (center, context) pair real, or random?"

```text
real pair       (sat, cat)                → label 1
random pairs    (sat, banana), (sat, of)  → label 0     (k "negative" words, k ≈ 5)
```

Each word has **two** vectors: `v` (when it's the center) and `u` (when it's a context word). The loss for one real pair `(c, o)` with negatives `n₁..nₖ`:

```text
loss = −log σ(u_o · v_c)  −  Σᵢ log σ(−u_nᵢ · v_c)
       ↑ pull real pairs together   ↑ push random pairs apart
```

Negatives are sampled in proportion to `count^0.75`, which gives rare words a little more chance than their raw frequency. After training, the center vectors `v` are the word embeddings.

---

## 4. Word2Vec from scratch in PyTorch 🔴

A toy corpus with three categories of words (animals, fruits, cities), each used in its own sentence templates:

```python
random.seed(0); torch.manual_seed(0)
animals = ["cat", "dog", "lion", "tiger", "horse", "cow"]
fruits = ["apple", "banana", "mango", "orange", "grape", "pear"]
cities = ["paris", "london", "tokyo", "delhi", "berlin", "rome"]
templates = {
    "a": ["the {} eats food", "a {} runs fast", "my {} sleeps all day", "the {} is an animal", "a wild {} hunts"],
    "f": ["i eat a {} daily", "the {} is sweet", "a ripe {} fruit", "fresh {} juice tastes good", "she bought a {} today"],
    "c": ["i flew to {} city", "{} is a big city", "we visited {} last year", "the capital {} has museums", "people live in {} city"],
}
words_for = {"a": animals, "f": fruits, "c": cities}
sentences = []
for _ in range(3000):
    kind = random.choice("afc")
    sentences.append(random.choice(templates[kind]).format(random.choice(words_for[kind])).split())

vocab = sorted({w for s in sentences for w in s})
w2i = {w: i for i, w in enumerate(vocab)}
V = len(vocab)                                           # 60 words

counts = np.zeros(V)
pairs = []
for s in sentences:
    ids = [w2i[w] for w in s]
    for w in ids:
        counts[w] += 1
    for i, center in enumerate(ids):
        for j in range(max(0, i - 2), min(len(ids), i + 3)):     # window of 2
            if j != i:
                pairs.append((center, ids[j]))
pairs = torch.tensor(pairs)                              # 38,048 pairs

noise = torch.tensor(counts ** 0.75, dtype=torch.float)
noise /= noise.sum()                                     # negative-sampling distribution
```

### The model and training loop

```python
D, K = 16, 5                                             # embedding size, negatives per pair
W_center = nn.Embedding(V, D)
W_context = nn.Embedding(V, D)
nn.init.uniform_(W_center.weight, -0.5 / D, 0.5 / D)
nn.init.zeros_(W_context.weight)
opt = torch.optim.Adam(list(W_center.parameters()) + list(W_context.parameters()), lr=0.01)

for epoch in range(5):
    perm = torch.randperm(len(pairs))
    total = 0.0
    for i in range(0, len(pairs), 512):
        batch = pairs[perm[i:i + 512]]
        c, o = batch[:, 0], batch[:, 1]
        neg = torch.multinomial(noise, len(batch) * K, replacement=True).view(len(batch), K)

        v_c = W_center(c)                                             # (B, D)
        pos_score = (v_c * W_context(o)).sum(1)                       # (B,)
        neg_score = torch.bmm(W_context(neg), v_c.unsqueeze(2)).squeeze(2)   # (B, K)
        loss = -(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score).sum(1)).mean()

        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() * len(batch)
    print(epoch, round(total / len(pairs), 4))
# loss: 3.061 → 2.378 → 1.600 → 1.394 → 1.347
```

### Did it learn meaning?

```python
E = F.normalize(W_center.weight.detach(), dim=1)        # unit vectors → dot product = cosine

def nearest(word, k=4):
    sims = E @ E[w2i[word]]
    idx = sims.argsort(descending=True)[1:k + 1]          # skip the word itself
    return [(vocab[i], round(sims[i].item(), 2)) for i in idx]

print(nearest("cat"))      # horse, lion, tiger, cow
print(nearest("mango"))    # banana, grape, apple, orange
print(nearest("tokyo"))    # berlin, rome, delhi, paris
```

| Average cosine similarity | Value |
|---|:-:|
| animal ↔ animal | 0.995 |
| animal ↔ fruit | 0.441 |
| fruit ↔ city | 0.359 |

Without ever being told the categories, the model grouped every word with its own kind, purely from the contexts it appeared in.

> The within-group similarities are close to 1.0 because, in this toy corpus, every animal appears in **exactly** the same templates, so their contexts are identical. In real text, "cat" and "dog" share many contexts but not all, so their similarity is high but not 1.0, and the embeddings capture finer distinctions.

For real text, use the `gensim` library (`gensim.models.Word2Vec(sentences, vector_size=100, window=5, sg=1)`), which is heavily optimized.

---

## 5. GloVe, fastText and pretrained vectors 🟡

| Method | Idea | Strength |
|---|---|---|
| **Word2Vec** (2013) | Predict context words (skip-gram or CBOW) | Simple, fast |
| **GloVe** (2014) | Factorize a global word co-occurrence matrix (Month 4: matrix factorization) | Uses whole-corpus statistics |
| **fastText** (2016) | Word2Vec on **character n-grams** ("where" = `<wh, whe, her, ere, re>`) | Handles rare and unseen words and typos |
| **Contextual embeddings** (ELMo 2018, BERT 2018, ...) | A vector per word **in context** | "bank" (river) ≠ "bank" (money) |

### Loading pretrained GloVe vectors

```python
# pip install gensim        (the first call downloads ~130 MB for the 100-dim vectors)
import gensim.downloader as api
glove = api.load("glove-wiki-gigaword-100")
glove.most_similar("king", topn=3)
glove.most_similar(positive=["king", "woman"], negative=["man"], topn=1)   # typically "queen"
```

`gensim` was not installed when these notes were checked, so this snippet is untested.

### The big limitation of static embeddings

One vector per word, whatever the sentence. "I sat by the river **bank**" and "I deposited money at the **bank**" get the same vector. Transformers (Month 7) produce **contextual** embeddings that solve this, and they're what you'll use for search and RAG (Month 8).

---

## 6. Working with embeddings: similarity and analogies 🟡

| Operation | How |
|---|---|
| Similarity | Cosine similarity (Month 2, Week 5) |
| Nearest neighbors | Rank all words by cosine |
| Analogies | `vec("king") − vec("man") + vec("woman") ≈ vec("queen")` |
| Visualization | PCA or t-SNE to 2D (Month 4, Week 14) |
| Sentence vector (simple) | Average the word vectors |
| As model input | Initialize `nn.Embedding` from pretrained vectors, freeze or fine-tune |

```python
pretrained = torch.randn(V, 100)                    # stand-in for real GloVe vectors
emb = nn.Embedding.from_pretrained(pretrained, freeze=True)
```

### Bias in embeddings

Embeddings learn the associations in their training text, including stereotypes. Classic studies found occupation words closer to one gender than another. Check for this before using embeddings in decisions about people.

---

# Part B: Recurrent networks

## 7. Sequence data and the recurrent idea 🔴

Text, speech, sensor readings, prices and user click streams are **sequences**: the order matters, and lengths vary.

The makemore MLP (Week 20) saw a **fixed window** of 3 characters. A **recurrent neural network** reads the sequence one step at a time and carries a **hidden state** forward, a running summary of everything so far:

```text
x₁ ──▶[RNN]──▶ h₁ ──▶[RNN]──▶ h₂ ──▶[RNN]──▶ h₃ ...
         ▲              ▲              ▲
         x₁             x₂             x₃          (the same weights at every step)
```

Using the **same weights at every step** (weight sharing over time) is what lets it handle any length.

| Pattern | Example |
|---|---|
| Many → one | Sentiment of a review (use the last hidden state) |
| One → many | Generate a caption from an image |
| Many → many (same length) | Tag each word (part of speech), next-character prediction |
| Many → many (different lengths) | Translation (seq2seq, Part C) |

---

## 8. The vanilla RNN 🟡

```text
hₜ = tanh(W_xh · xₜ + W_hh · hₜ₋₁ + b)
yₜ = W_hy · hₜ
```

```python
class VanillaRNNCell(nn.Module):
    def __init__(self, n_in, n_hidden):
        super().__init__()
        self.x2h = nn.Linear(n_in, n_hidden)
        self.h2h = nn.Linear(n_hidden, n_hidden, bias=False)

    def forward(self, x, h):
        return torch.tanh(self.x2h(x) + self.h2h(h))

cell = VanillaRNNCell(10, 32)
h = torch.zeros(4, 32)                 # batch of 4, start with an empty memory
for t in range(7):                     # a sequence of 7 steps
    h = cell(torch.randn(4, 10), h)
print(h.shape)                         # torch.Size([4, 32])
```

Training uses **backpropagation through time (BPTT)**: unroll the loop into one long computation graph and run ordinary backprop (Week 17) through it.

---

## 9. Why RNNs forget: vanishing gradients through time 🔴

Backprop through time multiplies by `W_hh` and by the tanh derivative **once per time step**. Over 50 steps, that is 50 multiplications. It is the deep-network problem from Week 20, now in the time direction:

```text
∂loss/∂h₁ = (∂h₅₀/∂h₄₉) · (∂h₄₉/∂h₄₈) · ... · (∂h₂/∂h₁) · ∂loss/∂h₅₀
            └──────── 49 factors, each often < 1 ────────┘   → vanishes
```

| Consequence | Example |
|---|---|
| Can't learn **long-range** dependencies | "The **keys** that I left on the table this morning **were** ..." (plural verb depends on a word 10 steps back) |
| Exploding gradients sometimes | Fixed by **gradient clipping** (Week 20) |

The fix is a better cell design: the LSTM.

---

## 10. LSTM 🔴

The **Long Short-Term Memory** cell (Hochreiter & Schmidhuber, 1997) adds a separate **cell state** `c` that information flows along mostly unchanged, controlled by **gates**.

```text
            ┌──────────── cell state c (a "conveyor belt") ────────────┐
cₜ₋₁ ──────(× forget)───────(+ input × candidate)──────────────────▶ cₜ
                                                        │
                                                      tanh
                                                        │
                                                  (× output) ──▶ hₜ
```

| Gate | Formula | Job |
|---|---|---|
| **Forget** `f` | `σ(W_f·[hₜ₋₁, xₜ] + b_f)` | What to erase from memory (0 = forget, 1 = keep) |
| **Input** `i` | `σ(W_i·[hₜ₋₁, xₜ] + b_i)` | How much new information to write |
| **Candidate** `g` | `tanh(W_g·[hₜ₋₁, xₜ] + b_g)` | The new information itself |
| **Output** `o` | `σ(W_o·[hₜ₋₁, xₜ] + b_o)` | What part of memory to reveal as `hₜ` |

```text
cₜ = f ⊙ cₜ₋₁ + i ⊙ g          (⊙ = element-wise multiply)
hₜ = o ⊙ tanh(cₜ)
```

### Why it remembers

The cell state update is mostly **addition**, with the forget gate as a multiplier the network can hold near 1. Gradients flow back along `c` without being squashed at every step, the same principle as the **residual connections** in ResNet (Week 22).

---

## 11. GRU 🟡

The **Gated Recurrent Unit** (2014) simplifies the LSTM: no separate cell state, two gates instead of three.

| Gate | Job |
|---|---|
| **Update** `z` | How much of the old state to keep vs replace |
| **Reset** `r` | How much of the old state to use when computing the candidate |

```text
hₜ = (1 − z) ⊙ hₜ₋₁ + z ⊙ h̃ₜ
```

| | Vanilla RNN | GRU | LSTM |
|---|---|---|---|
| Gates | 0 | 2 | 3 |
| Parameters (same hidden size) | 1× | ≈ 3× | ≈ 4× |
| Long-range memory | Poor | Good | Good |
| Speed | Fastest | Faster than LSTM | Slowest |

GRU and LSTM usually perform similarly. Try both.

---

## 12. RNNs in PyTorch: shapes and padding 🔴

```python
lstm = nn.LSTM(input_size=24, hidden_size=128, num_layers=1, batch_first=True)
x = torch.randn(64, 16, 24)          # (batch, time, features) because batch_first=True
output, (h_n, c_n) = lstm(x)
print(output.shape)                  # (64, 16, 128): the hidden state at every time step
print(h_n.shape, c_n.shape)          # (1, 64, 128) each: the final step, per layer
```

| Return value | Shape | Use for |
|---|---|---|
| `output` | `(B, T, H)` | Per-step predictions (language models, tagging) |
| `h_n` | `(num_layers × directions, B, H)` | Whole-sequence summary (classification) |
| `c_n` | Same as `h_n` | LSTM only: final cell state |

`nn.GRU` and `nn.RNN` return `(output, h_n)` without `c_n`.

> ⚠️ Without `batch_first=True`, PyTorch expects `(time, batch, features)`. Forgetting this gives wrong results without any error when `T == B`, and a confusing error otherwise.

### Options

| Option | Effect |
|---|---|
| `num_layers=2` | Stack two RNNs (the second reads the first's outputs) |
| `bidirectional=True` | Also read right-to-left; output size doubles. Great for classification and tagging, not for generation (it would see the future) |
| `dropout=0.2` | Dropout between stacked layers |

### Variable lengths

Pad shorter sequences to the same length, and tell the loss to **ignore the padding**:

```python
loss = F.cross_entropy(logits.reshape(-1, vocab), targets.reshape(-1), ignore_index=-100)
```

For RNN efficiency, `nn.utils.rnn.pack_padded_sequence` skips padding entirely.

---

## 13. A character-level LSTM language model 🔴

The makemore task from Week 20 again, but now the model reads **the whole name so far** instead of a 3-character window.

### Data: one row per name

```python
words = open("names.txt").read().splitlines()           # from Week 20
random.seed(42); random.shuffle(words)
chars = sorted(set("".join(words)))
stoi = {s: i + 1 for i, s in enumerate(chars)}; stoi["."] = 0
itos = {i: s for s, i in stoi.items()}
n1, n2 = int(0.8 * len(words)), int(0.9 * len(words))

def encode(names, T=16):
    X = torch.zeros(len(names), T, dtype=torch.long)
    Y = torch.full((len(names), T), -100, dtype=torch.long)      # -100 = ignored by the loss
    for i, w in enumerate(names):
        ids = ([0] + [stoi[c] for c in w] + [0])[:T + 1]
        X[i, :len(ids) - 1] = torch.tensor(ids[:-1])            # input:  . e m m a
        Y[i, :len(ids) - 1] = torch.tensor(ids[1:])             # target: e m m a .
    return X, Y

X_tr, Y_tr = encode(words[:n1])
X_dev, Y_dev = encode(words[n1:n2])
print(X_tr.shape)          # (25626, 16)
```

Every position predicts the next character, so one name gives many training signals in a single forward pass.

### Model

```python
class CharRNN(nn.Module):
    def __init__(self, kind="lstm", vocab=27, n_embd=24, n_hidden=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, n_embd)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = rnn_cls(n_embd, n_hidden, batch_first=True)
        self.head = nn.Linear(n_hidden, vocab)

    def forward(self, x, h=None):
        out, h = self.rnn(self.emb(x), h)
        return self.head(out), h           # logits (B, T, vocab) and the final state
```

### Training

```python
def train_char_rnn(kind, steps=3000):
    torch.manual_seed(0)
    model = CharRNN(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(steps):
        ix = torch.randint(0, len(X_tr), (64,))
        logits, _ = model(X_tr[ix])
        loss = F.cross_entropy(logits.reshape(-1, 27), Y_tr[ix].reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)        # standard for RNNs
        opt.step()
    model.eval()
    with torch.no_grad():
        logits, _ = model(X_dev)
        dev = F.cross_entropy(logits.reshape(-1, 27), Y_dev.reshape(-1), ignore_index=-100).item()
    return model, dev
```

### Results (3,000 steps of 64 names, CPU, about 40–90 seconds each)

| Model | Parameters | Dev loss |
|---|:-:|:-:|
| Bigram counts (Week 20) | 729 | 2.454 (all data) |
| MLP, 3-character window (Week 20) | 11,897 | 2.122 |
| Vanilla RNN | 23,843 | 2.060 |
| GRU | 63,267 | 2.008 |
| **LSTM** | 82,979 | **1.992** |

The recurrent models beat the fixed-window MLP because they see the whole prefix. The gated cells beat the vanilla RNN. Names are short, so the gap is modest; it grows on longer sequences. The training budgets differ (Week 20's MLP took 60,000 steps of 32 three-character windows), so treat this as a rough comparison.

### Sampling: carry the hidden state

```python
g = torch.Generator().manual_seed(2147483647)
model.eval()
with torch.no_grad():
    for _ in range(8):
        x, h, out = torch.tensor([[0]]), None, []
        for _ in range(20):
            logits, h = model(x, h)                      # feed one character, keep the state
            ix = torch.multinomial(F.softmax(logits[0, -1], 0), 1, generator=g).item()
            if ix == 0:
                break
            out.append(itos[ix]); x = torch.tensor([[ix]])
        print("".join(out))
# javari  mari  moliellah  jazzied  jenai  kamside  enia  graylynn
```

---

# Part C: Seq2seq and attention

## 14. Encoder–decoder (seq2seq) 🔴

For tasks where the output is a different sequence than the input (translation, summarization, question answering), use **two** RNNs:

```text
ENCODER reads the input             DECODER writes the output
 "je" "suis" "étudiant"              <start> "I"   "am"  "a"  "student"
   ↓     ↓       ↓                     ↓      ↓     ↓     ↓      ↓
 [GRU]→[GRU]→[GRU] ──▶ h (context) ──▶[GRU]→[GRU]→[GRU]→[GRU]→[GRU]
                                        ↓      ↓     ↓     ↓      ↓
                                       "I"   "am"   "a" "student" <end>
```

1. The **encoder** compresses the whole input into its final hidden state.
2. The **decoder** starts from that state and generates one token at a time, each time feeding in the token it just produced.

### Teacher forcing

During training, feed the decoder the **correct** previous token (not its own prediction). This trains much faster and more stably. At test time, the decoder must feed in its own predictions, which can compound errors (called **exposure bias**).

---

## 15. The bottleneck problem 🔴

The decoder sees the input **only through one fixed-size vector**. For a short input that works. For a long one, the vector can't hold everything, so early words get blurred or lost.

### A task that makes this visible: reverse a sequence of digits

Input `3 1 4 1 5 9`, output `9 5 1 4 1 3`. To output the **first** digit, the model needs the **last** input; to output the last, it needs the first, which the encoder read long ago.

```python
VOCAB, SOS, EOS = 12, 10, 11        # digits 0–9, plus start and end tokens

def make_batch(n, min_len=4, max_len=12):
    L = random.randint(min_len, max_len)
    src = torch.randint(0, 10, (n, L))
    tgt = src.flip(1)                                        # the reversed sequence
    dec_in = torch.cat([torch.full((n, 1), SOS), tgt], 1)    # <sos> 9 5 1 4 1 3
    dec_out = torch.cat([tgt, torch.full((n, 1), EOS)], 1)   # 9 5 1 4 1 3 <eos>
    return src, dec_in, dec_out
```

---

## 16. Bahdanau attention 🔴

**Idea** (Bahdanau, Cho & Bengio, 2014): don't squeeze the input into one vector. Keep **all** encoder hidden states, and at every decoder step, **look back** at them and take a weighted average of the relevant ones.

```text
encoder states:   h₁    h₂    h₃    h₄    h₅    h₆
                   │     │     │     │     │     │
scores (how relevant to the current decoder state s):
                  0.1   0.2   0.1   0.3   2.1   4.0
softmax → weights: .01   .02   .01   .02   .14   .80      (sum to 1)
context = Σ weight × hᵢ   → mostly h₆ this step
```

### The three steps

```text
1. score each encoder state:   eᵢ = vᵀ · tanh(W_q · s + W_k · hᵢ)     ("additive" attention)
2. normalize:                  αᵢ = softmax(e)ᵢ
3. context vector:             c = Σᵢ αᵢ · hᵢ
```

The decoder then uses `[its input, c]` to update its state and predict the next token.

### Code

```python
class BahdanauAttention(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.W_query = nn.Linear(hidden, hidden, bias=False)
        self.W_key = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, 1, bias=False)

    def forward(self, query, keys):
        # query: decoder state (B, H)   keys: all encoder states (B, T, H)
        scores = self.v(torch.tanh(self.W_query(query).unsqueeze(1) + self.W_key(keys))).squeeze(2)  # (B, T)
        weights = F.softmax(scores, dim=1)                         # (B, T), each row sums to 1
        context = (weights.unsqueeze(2) * keys).sum(1)             # (B, H)
        return context, weights


class Encoder(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 32)
        self.gru = nn.GRU(32, hidden, batch_first=True)

    def forward(self, src):
        return self.gru(self.emb(src))           # all states (B, T, H), final state (1, B, H)


class Decoder(nn.Module):
    def __init__(self, use_attention, hidden=64):
        super().__init__()
        self.use_attention = use_attention
        self.emb = nn.Embedding(VOCAB, 32)
        extra = hidden if use_attention else 0
        self.cell = nn.GRUCell(32 + extra, hidden)
        self.out = nn.Linear(hidden + extra, VOCAB)
        self.attn = BahdanauAttention(hidden) if use_attention else None

    def step(self, token, h, enc_states):
        e = self.emb(token)
        if self.use_attention:
            context, w = self.attn(h, enc_states)
            h = self.cell(torch.cat([e, context], 1), h)
            return self.out(torch.cat([h, context], 1)), h, w
        h = self.cell(e, h)
        return self.out(h), h, None

    def forward(self, dec_in, h, enc_states):               # teacher forcing
        logits = []
        for t in range(dec_in.shape[1]):
            out, h, _ = self.step(dec_in[:, t], h, enc_states)
            logits.append(out)
        return torch.stack(logits, 1)
```

### Training

```python
def train_seq2seq(use_attention, steps=2500):
    torch.manual_seed(0); random.seed(0)
    enc, dec = Encoder(), Decoder(use_attention)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=3e-3)
    for _ in range(steps):
        src, dec_in, dec_out = make_batch(64)
        enc_states, h = enc(src)
        logits = dec(dec_in, h[0], enc_states)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), dec_out.reshape(-1))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return enc, dec
```

### Greedy decoding at test time

```python
@torch.no_grad()
def reverse_accuracy(enc, dec, length, n=500):
    src = torch.randint(0, 10, (n, length))
    target = src.flip(1)
    enc_states, h = enc(src)
    h, token, preds = h[0], torch.full((n,), SOS), []
    for _ in range(length):
        out, h, _ = dec.step(token, h, enc_states)
        token = out.argmax(1)                    # feed back its own prediction
        preds.append(token)
    preds = torch.stack(preds, 1)
    return (preds == target).float().mean().item(), (preds == target).all(1).float().mean().item()
```

---

## 17. Attention results and visualization 🔴

Same encoder, same decoder size, same 2,500 training steps (about one minute on a CPU):

| Model | Length 6: digits correct | Length 6: whole sequence correct | Length 12: digits correct | Length 12: whole sequence correct |
|---|:-:|:-:|:-:|:-:|
| Seq2seq, **no attention** | 99.7% | 99.2% | 66.3% | **9.8%** |
| Seq2seq **with attention** | 99.9% | 99.8% | 98.1% | **96.2%** |

On short sequences both work. On 12-digit sequences, the bottlenecked model gets only about **1 in 10** sequences fully right, and the attention model gets almost all of them. That is the bottleneck problem and its fix, measured. (These numbers come from running the code above exactly. An earlier run with a different random test set gave 11.6% vs 89.6%, so expect a few points of variation, but the gap is always large.)

### What the attention looks at

For the input `1 2 3 4 5 6`, the position with the highest attention weight at each output step was:

```text
output step:              1    2    3    4    5    6
most-attended input pos:  6    6    5    4    3    2
```

The attention walks **backwards** through the input, as reversal requires. It runs one step behind the output position (at step 2 it still looks mostly at position 6, and so on), because the decoder also receives its previous output digit as input and combines it with the attended state. Plotting the full weight matrix as a heatmap (`plt.imshow`) shows a clear anti-diagonal band.

Attention weights are a useful debugging and teaching view of what the model uses, but they are not a complete explanation of its decisions.

---

## 18. From Bahdanau attention to the transformer 🔴

| Step | Year | Idea |
|---|:-:|---|
| Seq2seq | 2014 | Encoder RNN → one vector → decoder RNN |
| **Bahdanau (additive) attention** | 2014 | Decoder attends over all encoder states |
| Luong (multiplicative) attention | 2015 | Score with a dot product: `sᵀ W h` |
| **Transformer** ("Attention Is All You Need") | 2017 | Remove the RNN entirely. Use **self-attention**: every token attends to every other token, all in parallel |

### The vocabulary you'll use next month

Bahdanau attention already has the pieces of transformer attention:

| Bahdanau | Transformer name | Meaning |
|---|---|---|
| Decoder state `s` | **Query** | What I'm looking for |
| Encoder states `hᵢ` (to score) | **Keys** | What each position offers |
| Encoder states `hᵢ` (to average) | **Values** | What each position gives back |
| `vᵀ tanh(W_q s + W_k h)` | `q · k / √d` (scaled dot product) | Faster to compute with matrix multiplication |

```text
Attention(Q, K, V) = softmax(Q Kᵀ / √d) V        ← the formula of Month 7
```

### Why transformers replaced RNNs

| RNNs | Transformers |
|---|---|
| Process tokens one at a time: slow, can't parallelize over time | Process all tokens at once: fast on GPUs |
| Information travels step by step: long paths | Any token reaches any other in one step |
| Still useful for streaming, small devices, some time series | Dominant for language, and increasingly vision and audio |

---

# Part D: Autoencoders

## 19. Autoencoders 🟡

An **autoencoder** learns to **copy its input through a narrow bottleneck**:

```text
input (64) ─▶ encoder ─▶ code z (2) ─▶ decoder ─▶ reconstruction (64)
loss = how different the reconstruction is from the input (MSE)
```

Because the code is small, the network must learn the most important structure of the data. No labels are needed.

```python
class Autoencoder(nn.Module):
    def __init__(self, z_dim=2):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, z_dim))
        self.decoder = nn.Sequential(nn.Linear(z_dim, 32), nn.ReLU(), nn.Linear(32, 64), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))
```

Trained on the 8×8 digits (pixels scaled to 0–1) for 300 epochs, compared with PCA (Month 4, Week 14) at the same code size:

| Code size | Autoencoder reconstruction MSE | PCA reconstruction MSE |
|:-:|:-:|:-:|
| 2 | **0.035** | 0.052 |
| 8 | **0.013** | 0.024 |

A **linear** autoencoder learns the same subspace as PCA. Adding non-linearities lets it capture curved structure, so it reconstructs better at the same size.

### Variants and uses

| Variant | Idea | Use |
|---|---|---|
| **Denoising** | Add noise to the input, reconstruct the **clean** version | Robust features, cleaning images |
| **Sparse** | Penalize active code units | Interpretable features |
| **Convolutional** | Conv encoder, transposed-conv decoder | Images |
| **Variational (VAE)** | The code is a probability distribution; you can sample new data | Generation (Month 10) |

| Application | How |
|---|---|
| Dimensionality reduction | Use the code `z` as features or for plotting |
| **Anomaly detection** | Train on normal data; large reconstruction error = unusual (Month 4, Week 14) |
| Denoising | Denoising autoencoder |
| Pretraining | Learn features from unlabeled data |

---

# Part E: Practice

## 20. Deliverable: sequence model notebook

### Part 1: embeddings

1. Implement skip-gram with negative sampling (section 4). Train on the toy corpus and show nearest neighbors and the category similarity table.
2. Train it on **real text**: a few books from Project Gutenberg (lowercase, split on spaces, keep the 5,000 most common words). Show nearest neighbors for 10 words of your choice. They will be noisier than the toy corpus, which is expected.
3. Plot the embeddings in 2D with PCA or t-SNE, labeling the points.
4. Optional: load pretrained GloVe with `gensim` and try analogies.

### Part 2: character-level RNNs

1. Train vanilla RNN, GRU and LSTM on names (section 13) with the same budget. Make a table of parameters, dev loss and training time.
2. Add your Week 20 MLP to the table.
3. Sample 20 names from the best model.
4. Experiment: 2 layers, hidden size 256, dropout. Log each run (Week 20 experiment log).
5. Remove gradient clipping and compare the training curves.

### Part 3: seq2seq and attention

1. Build the reversal task, encoder, decoder and Bahdanau attention (sections 15–16).
2. Train with and without attention. Report accuracy per sequence length from 4 to 16 as a line plot (two lines).
3. Plot the attention weights for one example as a heatmap.
4. Optional harder task: **sorting** digits, or adding two numbers written as digit strings.

### Part 4: autoencoder

1. Train the autoencoder on 8×8 digits (or MNIST) with code sizes 2, 8 and 32. Compare with PCA.
2. Plot the 2D codes colored by digit label.
3. Train a **denoising** version (add Gaussian noise with std 0.3 to inputs, reconstruct clean images). Show noisy, reconstructed and clean images side by side.

### Part 5: conclusion

Explain in your own words: what embeddings capture, why gated RNNs beat vanilla RNNs, what the bottleneck problem is, and how attention fixes it.

### Deliverable checklist

- [ ] Word2vec from scratch on a toy corpus and on real text, with neighbors and a 2D plot.
- [ ] RNN vs GRU vs LSTM (vs MLP) comparison table, plus samples.
- [ ] Seq2seq with and without attention: accuracy-vs-length plot.
- [ ] Attention heatmap.
- [ ] Autoencoder vs PCA table, 2D code plot, denoising demo.
- [ ] Written conclusion.
- [ ] Pushed to GitHub.

---

## 21. Exercises

1. What two problems do one-hot vectors have that embeddings solve?
2. List the skip-gram pairs for the center word "sat" in "the cat sat on the mat" with window 1.
3. In negative sampling, what label do real pairs get and what label do random pairs get?
4. Why does fastText handle unseen words better than Word2Vec?
5. Why do static embeddings struggle with the word "bank"?
6. Write the vanilla RNN update equation.
7. Why do vanilla RNNs struggle with long-range dependencies?
8. Which LSTM gate decides what to erase from memory?
9. `nn.LSTM(24, 128, batch_first=True)` gets input `(64, 16, 24)`. What shapes are `output` and `h_n`?
10. What is teacher forcing, and what problem can it cause at test time?
11. In the reversal experiment, why does attention help much more on length-12 sequences than on length-6?
12. Write the three steps of Bahdanau attention.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | They're huge and sparse, and every pair of words is equally different (no notion of similarity) |
| 2 | `(sat, cat)`, `(sat, on)` |
| 3 | Real: 1. Random: 0 |
| 4 | It builds word vectors from character n-grams, so new words share pieces with known ones |
| 5 | One vector per word must cover both meanings (river bank and money bank) |
| 6 | `hₜ = tanh(W_xh·xₜ + W_hh·hₜ₋₁ + b)` |
| 7 | Gradients are multiplied once per time step during BPTT and vanish over many steps |
| 8 | The forget gate |
| 9 | `output`: (64, 16, 128). `h_n`: (1, 64, 128) |
| 10 | Feeding the correct previous token during training. At test time the model sees its own (possibly wrong) outputs, so errors can compound (exposure bias) |
| 11 | A longer input doesn't fit into one fixed-size vector; attention lets the decoder look at each input position directly |
| 12 | Score each encoder state against the decoder state; softmax the scores into weights; take the weighted sum of encoder states as the context |

---

## 22. Common mistakes

| Mistake | Fix |
|---|---|
| Treating static embeddings as context-aware | Use contextual models (Month 7) when meaning depends on the sentence |
| Forgetting `batch_first=True` | Shapes silently mean `(time, batch, feature)` |
| Computing the loss on padding | `ignore_index` or masking |
| No gradient clipping for RNNs | `clip_grad_norm_(..., 1.0)` |
| Bidirectional RNN for generation | It sees the future. Use unidirectional |
| Resetting the hidden state every step while sampling | Carry `h` forward |
| Comparing models with different training budgets as if fair | Fix steps or compute, or say so |
| Reading attention weights as a full explanation | They show where the model looked, not why |
| Autoencoder with a code as big as the input | It just copies. Make the bottleneck small (or add noise / sparsity) |
| Using embeddings in decisions about people without a bias check | Test for stereotyped associations |

---

## 23. Self-check

- [ ] I can explain why embeddings beat one-hot vectors.
- [ ] I can explain the distributional idea and skip-gram with negative sampling.
- [ ] I implemented word2vec and found sensible nearest neighbors.
- [ ] I know Word2Vec vs GloVe vs fastText, and the limits of static embeddings.
- [ ] I can write the RNN update and explain BPTT and vanishing gradients through time.
- [ ] I can explain the LSTM's gates and cell state, and the GRU.
- [ ] I know the PyTorch RNN shapes, `batch_first`, padding and `ignore_index`.
- [ ] I trained a character-level LSTM and sampled from it.
- [ ] I can explain seq2seq, teacher forcing and the bottleneck problem.
- [ ] I implemented Bahdanau attention and showed it helps on long sequences.
- [ ] I can map Bahdanau attention to queries, keys and values.
- [ ] I can build an autoencoder and explain its uses.
- [ ] My sequence notebook is on GitHub.

### Quick quiz

1. What does negative sampling turn word2vec into? **Binary classification: real pair or random pair.**
2. What part of the LSTM lets gradients flow over long spans? **The additively updated cell state, controlled by the forget gate.**
3. What is the seq2seq bottleneck? **The whole input is squeezed into one fixed-size vector.**
4. What does attention compute? **A weighted average of encoder states, with weights from a softmax over relevance scores.**
5. How does a linear autoencoder relate to PCA? **It learns the same subspace.**

### 🎥 Parallel learning

- Stanford **CS224N** (NLP with Deep Learning) lectures 1–2 (word vectors) and 5–7 (RNNs, LSTMs, seq2seq, attention). Free on YouTube.
- Jay Alammar, *The Illustrated Word2vec* and *Visualizing A Neural Machine Translation Model (Mechanics of Seq2seq Models With Attention)*.
- Christopher Olah, *Understanding LSTM Networks* (blog post).
- Papers: Mikolov et al. 2013 (word2vec), Hochreiter & Schmidhuber 1997 (LSTM), Bahdanau et al. 2014 (*Neural Machine Translation by Jointly Learning to Align and Translate*).

---

## 24. Month 6 and midpoint checkpoint

This is the **halfway point** of the plan. You are ready for Month 7 (transformers) when you can do these without notes:

- [ ] Write a full PyTorch training loop (data, model, loss, optimizer, validation, checkpointing) with no tutorial.
- [ ] Explain backpropagation on a whiteboard with a small graph.
- [ ] Explain convolution, padding, stride, pooling and receptive fields, and build a CNN.
- [ ] Explain residual connections and fine-tune a pretrained ResNet.
- [ ] Explain what detection, segmentation, ViT and CLIP do.
- [ ] Explain embeddings, LSTMs, and how attention fixes the seq2seq bottleneck.

### Midpoint reflection

Look back at Weeks 1–24:

1. Which 🔴 topics can't you explain without notes? Redo those sections.
2. Are you ahead or behind the schedule? Adjust the rest of the plan (the plan's buffer rule: add a week rather than rushing).
3. Which deliverable are you proudest of? Polish its README: it belongs in your portfolio.

[⬅ Week 23](week-23-vision-survey.md) · [Month 6 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)
