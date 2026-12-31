# Week 27: Build and Train a Mini-GPT

[⬅ Week 26](week-26-self-attention.md) · [Month 7 index](README.md) · [Week 28 ➡](week-28-decoding-and-pretrained-models.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)

> **Goal of this week:** assemble everything into a complete **decoder-only transformer** (a small GPT), train it on Shakespeare, generate text, and run ablations that show why each piece (positions, residual connections) matters. You can explain every line, including tensor shapes.
> **Time:** 12–16 hours · **Deliverable:** a `mini_gpt` repo with `model.py`, `train.py` and `sample.py`, a results table and a short write-up.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [The architecture on one page](#1-the-architecture-on-one-page-)
2. [The feed-forward block](#2-the-feed-forward-block-)
3. [Residual connections](#3-residual-connections-)
4. [LayerNorm and RMSNorm](#4-layernorm-and-rmsnorm-)
5. [Pre-norm vs post-norm](#5-pre-norm-vs-post-norm-)
6. [The transformer block](#6-the-transformer-block-)
7. [The full GPT model](#7-the-full-gpt-model-)
8. [Initialization and weight tying](#8-initialization-and-weight-tying-)
9. [Counting parameters](#9-counting-parameters-)
10. [Data and batches](#10-data-and-batches-)
11. [The training loop](#11-the-training-loop-)
12. [Results](#12-results-)
13. [Generating text](#13-generating-text-)
14. [Ablations: what each piece buys you](#14-ablations-what-each-piece-buys-you-)
15. [Decoder-only, encoder-only, encoder–decoder](#15-decoder-only-encoder-only-encoderdecoder-)
16. [Scaling up: from this model to GPT-2](#16-scaling-up-from-this-model-to-gpt-2-)
17. [Debugging a transformer](#17-debugging-a-transformer-)
18. [Deliverable: `mini_gpt` repo](#18-deliverable-mini_gpt-repo)
19. [Exercises](#19-exercises)
20. [Common mistakes](#20-common-mistakes)
21. [Self-check](#21-self-check)

```python
import math, time
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
```

---

## 1. The architecture on one page 🔴

A GPT is an embedding layer, a stack of identical **blocks**, a final normalization, and a linear layer that produces next-token scores.

```text
token ids (B, T)
   │ token embedding  (+ position embedding)          → (B, T, C)
   ▼
┌───────────── Block × n_layer ─────────────┐
│  x = x + Attention( LayerNorm(x) )        │   tokens look at earlier tokens
│  x = x + MLP( LayerNorm(x) )              │   each token is processed on its own
└───────────────────────────────────────────┘
   │ final LayerNorm
   ▼
 linear (C → vocab)                                   → logits (B, T, vocab)
   │ softmax (inside the loss)
   ▼
 next-token probabilities at every position
```

| Part | Job |
|---|---|
| Embeddings | Turn ids and positions into vectors |
| Attention (Week 26) | **Mix information between tokens** |
| MLP (feed-forward) | **Transform each token's vector** independently, where much of the model's knowledge is stored |
| Residual connections | Let information and gradients flow around each sublayer |
| LayerNorm | Keep activations well-scaled |
| Output layer | Turn the final vectors into scores over the vocabulary |

"**Decoder-only**" means causal attention only (no cross-attention). This is the architecture behind GPT-2/3/4, Llama, Mistral and Claude-style assistants.

---

## 2. The feed-forward block 🔴

After attention has mixed information between tokens, each token goes through a small two-layer network **separately** (the same weights at every position):

```python
class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),     # expand
            nn.GELU(),                                 # non-linearity
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),     # project back
            nn.Dropout(cfg.dropout),
        )
    def forward(self, x):
        return self.net(x)
```

| Detail | Why |
|---|---|
| Expand to `4C` then back to `C` | A wide hidden layer gives capacity. `4×` is the original transformer's choice |
| **GELU** | A smooth ReLU variant used by GPT-2 and BERT. Newer models often use SwiGLU (a gated variant) |
| No mixing across positions | Attention is the only place tokens talk to each other |

The MLP holds about **two thirds** of each block's parameters (see section 9).

---

## 3. Residual connections 🔴

Each sublayer **adds** its output to its input instead of replacing it:

```python
x = x + self.attn(self.ln1(x))
x = x + self.mlp(self.ln2(x))
```

Same idea as ResNet (Week 22): the identity path gives gradients a clear route to early layers and makes deep stacks trainable. Each layer only needs to learn a **correction** to what is already there.

The ablation in section 14 shows how much this matters: with the residual connections removed, the same model stays stuck at a loss near a trivial unigram baseline.

---

## 4. LayerNorm and RMSNorm 🔴

**LayerNorm** normalizes each token's vector across its channels: subtract the mean, divide by the standard deviation, then apply a learned scale and shift. (BatchNorm from Week 19 normalizes across the batch, which is awkward for variable-length text, so transformers use LayerNorm.)

```python
class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))      # learned scale (gamma)
        self.bias = nn.Parameter(torch.zeros(d))       # learned shift (beta)
    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias
```

**RMSNorm** (used by Llama and many newer models) skips the mean subtraction and the bias, dividing only by the root-mean-square. It is a bit cheaper and works about as well:

```python
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
```

Checked against PyTorch on a random `(4, 10, 128)` input (mean 2, spread 3):

| Check | Result |
|---|:-:|
| Our LayerNorm vs `nn.LayerNorm`, max difference | 4.8e-07 |
| Our RMSNorm vs `nn.RMSNorm(128, eps=1e-5)`, max difference | 0.0 |
| After LayerNorm: mean of each token vector | 0.0 |
| After LayerNorm: standard deviation | 1.0 |

(`nn.RMSNorm` exists in recent PyTorch versions, 2.4 and later.)

| | LayerNorm | RMSNorm |
|---|---|---|
| Subtracts mean | Yes | No |
| Parameters per layer | `2C` (scale, shift) | `C` (scale) |
| Used by | GPT-2, BERT | Llama, Mistral, Gemma |

---

## 5. Pre-norm vs post-norm 🟡

| | Post-norm (original 2017) | **Pre-norm** (GPT-2 and later) |
|---|---|---|
| Block | `x = LN(x + Attn(x))` | `x = x + Attn(LN(x))` |
| Residual path | Passes through a norm each time | **Clean identity path** |
| Training deep models | Needs careful warmup, can diverge | More stable |

Our blocks are pre-norm. The residual stream (`x`) flows from the embeddings to the output with only additions, which is why gradients reach early layers easily. The final `ln_f` before the output layer cleans up the stream at the end.

---

## 6. The transformer block 🔴

First, the attention layer. This version uses PyTorch's fused `scaled_dot_product_attention` (the same math as Week 26, checked there against our hand-written version):

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = [t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))
```

Then the block that combines attention, MLP, norms and residuals:

```python
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x
```

The shape is `(B, T, C)` in and out, so any number of blocks can be stacked.

---

## 7. The full GPT model 🔴

The hyperparameters live in a dataclass:

```python
@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 64      # maximum context length T
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
```

The model:

```python
class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight            # weight tying (section 8)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, "sequence longer than the context window"
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T))     # (B, T, C)
        x = self.drop(x)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))                       # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
```

Shape trace for `B = 32`, `T = 64`:

| Step | Shape |
|---|---|
| `idx` | `(32, 64)` integers |
| `tok_emb(idx)` | `(32, 64, 128)` |
| `pos_emb(arange(64))` | `(64, 128)`, broadcast over the batch |
| After each block | `(32, 64, 128)` |
| `logits` | `(32, 64, 65)` (checked in the run) |
| loss | one number |

The model computes a prediction at **every** position at once (position `t` predicts the token at `t + 1`), which is why one forward pass gives `B × T` training examples.

---

## 8. Initialization and weight tying 🔴

**Initialization.** Weights start small (normal with standard deviation 0.02) and biases at zero. With small weights the first predictions are nearly uniform, so the **starting loss should be close to `ln(vocab) = ln 65 = 4.17`**. In our run the evaluation at step 0 gave **4.21 (train) and 4.20 (validation)**: right where it should be. A random batch in training mode gave 3.81, which is also in the right range (dropout and a single batch add noise). A starting loss of 20 or more would signal a bug (Week 20).

**Weight tying.** The line `self.lm_head.weight = self.tok_emb.weight` makes the output layer **share** the embedding matrix. The embedding maps a token to a vector, and the output layer maps a vector back to token scores, which are two views of the same relationship. Tying saves `vocab × C` parameters (a large fraction in big-vocabulary models) and often helps. GPT-2 does this.

---

## 9. Counting parameters 🔴

For `vocab = 65`, `block_size = 64`, `n_layer = 4`, `n_head = 4`, `n_embd = 128`:

| Part | Formula | Count |
|---|---|:-:|
| Token embedding (tied with the output layer) | `65 × 128` | 8,320 |
| Position embedding | `64 × 128` | 8,192 |
| Attention per block | `4C² + 4C` | 66,048 |
| MLP per block | `(C·4C + 4C) + (4C·C + C)` = `8C² + 5C` | 131,712 |
| Two LayerNorms per block | `2 × 2C` | 512 |
| **One block** | | **198,272** |
| 4 blocks | | 793,088 |
| Final LayerNorm | `2C` | 256 |
| **Total** | 8,320 + 8,192 + 793,088 + 256 | **809,856** |

The code agrees (`sum(p.numel() for p in model.parameters())` returns 809,856; PyTorch counts the tied matrix once).

Per block, the MLP is 66% of the parameters and the attention 33%. This is the general pattern: the feed-forward layers hold most of the weights.

---

## 10. Data and batches 🔴

Same as Week 25: character-level Shakespeare, 90% train and 10% validation.

```python
text = open("input.txt", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split, B, T, g):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,), generator=g)
    x = torch.stack([d[i:i + T] for i in ix])
    y = torch.stack([d[i + 1:i + T + 1] for i in ix])
    return x, y
```

A fixed random generator `g` makes runs reproducible.

---

## 11. The training loop 🔴

```python
@torch.no_grad()
def estimate_loss(model, iters=50, B=32):
    model.eval()                                         # turns dropout off
    g = torch.Generator().manual_seed(123)               # same batches every time
    out = {}
    for split in ["train", "val"]:
        losses = [model(*get_batch(split, B, model.cfg.block_size, g))[1].item() for _ in range(iters)]
        out[split] = sum(losses) / len(losses)
    model.train()
    return out

def train(cfg, steps, lr=1e-3, B=32, eval_every=500):
    torch.manual_seed(1337)
    model = GPT(cfg)
    g = torch.Generator().manual_seed(1337)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps + 1):
        if step % eval_every == 0:
            l = estimate_loss(model)
            print(f"step {step} train {l['train']:.4f} val {l['val']:.4f}")
        if step == steps:
            break
        xb, yb = get_batch("train", B, cfg.block_size, g)
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # protect against loss spikes
        opt.step()
    return model
```

Choices (same toolbox as Weeks 18–20): AdamW, learning rate 1e-3 (fine for a small model, much smaller for big ones), batch of 32 sequences of 64 characters, gradient clipping at 1.0, evaluation on fixed batches with dropout off. We use a constant learning rate for simplicity. Real runs add warmup and cosine decay.

---

## 12. Results 🔴

Training on a CPU for **3,000 steps** (batch 32, context 64, so `3000 × 32 × 64 = 6,144,000` tokens seen, about 5.5 passes over the data) took **378 seconds** (0.126 s per step).

| Step | Train loss | Validation loss |
|:-:|:-:|:-:|
| 0 | 4.2079 | 4.2039 |
| 500 | 2.0866 | 2.1200 |
| 1000 | 1.7836 | 1.9110 |
| 1500 | 1.6540 | 1.8034 |
| 2000 | 1.5797 | 1.7516 |
| 2500 | 1.5184 | 1.6832 |
| 3000 | **1.4873** | **1.6522** |

Final validation perplexity: `exp(1.6522) = 5.22` characters of uncertainty per character.

| Model (Weeks 25–27) | Validation loss | Perplexity |
|---|:-:|:-:|
| Uniform | 4.1744 | 65 |
| Unigram | 3.3473 | 28.4 |
| Bigram | 2.4819 | 11.96 |
| **Mini-GPT, 3,000 steps** | **1.6522** | **5.22** |

The GPT beats the bigram by 0.83 nats. Context is doing the work: the bigram sees 1 character and the GPT sees up to 64.

Notice that the gap between train (1.49) and validation (1.65) loss is growing: 0.03 at step 500 and 0.17 at the end. The model is starting to **memorize** the training text. A bigger model or longer training on this 1 MB file would overfit more. Dropout and more data are the usual remedies.

---

## 13. Generating text 🔴

Add a `generate` method. Feed the context in, take the **last position's** logits, turn them into probabilities, sample one token, append it, and repeat:

```python
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, generator=None):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])         # crop to the context window
            logits = logits[:, -1, :] / temperature                 # only the last position matters
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, 1, generator=generator)), dim=1)
        return idx
```

Sample (400 characters from a start of `\n`, `model.eval()`):

```text
thou must know sell I do a meanst you.
If let than of thy hounts here hath think o'ell:
Then him stands, your wakes man.

COMINIUS:
What my father well you for 'Swiiness,
By the contrume.

First MarcastER:
I pray
Thee of of not say, if come duty of with the med
And no.

King Servant:
Engle hath you go, we would said do lie,
...
```

What the model learned from 6 million characters and 800,000 parameters: the **format** of a play (speaker names in capitals followed by colons, short lines, line breaks), common words and English spelling patterns. What it did not learn: meaning. It invents words (`contrume`, `Swiiness`) and the sentences do not make sense. Quality comes from scale: more data, more parameters, more training.

The `crop to the context window` line matters. If the sequence grows past `block_size`, the position embedding has no row for it and the model would crash.

---

## 14. Ablations: what each piece buys you 🔴

An **ablation** removes one component and measures what happens. All three runs below used **600 steps** with the same seed and settings:

| Variant | Train loss | Validation loss |
|---|:-:|:-:|
| **Full model** | 2.0094 | **2.0675** |
| **No position embeddings** | 2.2721 | **2.3110** |
| **No residual connections** | 3.3145 | **3.3453** |

Reading the table:

| Result | Explanation |
|---|---|
| No positions: loss 0.24 higher | The model can still use the causal mask to see how many tokens came before, so it does not collapse, but it cannot tell **which** earlier token is where. It falls between the bigram (2.48) and the full model |
| **No residuals: loss 3.35** | The model fails to learn context at all. Its validation loss of 3.3453 is almost exactly the **unigram** baseline (3.3473): it learned only character frequencies. Without the identity path, a 4-block stack with this learning rate and short training is much harder to optimize |

These runs are short (600 steps), so the exact numbers will move with longer training, and the no-residual model may eventually make progress. The lesson is robust: **the residual connection is what makes depth trainable**.

Other ablations to run yourself: remove LayerNorm. Use 1 head instead of 4. Use 1 layer instead of 4. Remove the MLP. Change the learning rate.

---

## 15. Decoder-only, encoder-only, encoder–decoder 🔴

| Family | Attention | Training objective | Examples | Good for |
|---|---|---|---|---|
| **Decoder-only** | Causal | Predict the next token | GPT-2/3/4, Llama, Mistral, Claude-style | Generation, chat, code, general assistants |
| **Encoder-only** | Bidirectional (no mask) | Fill in masked tokens | BERT, RoBERTa | Embeddings, classification, search |
| **Encoder–decoder** | Bidirectional encoder + causal decoder with cross-attention | Turn input text into output text | T5, BART, original Transformer | Translation, summarization |

Most current large language models are decoder-only, because one simple objective (next token) on huge text scales well and the same model can do many tasks through prompting. Week 28 loads a GPT-2 (decoder-only), a BERT (encoder-only) and shows a T5 (encoder–decoder).

---

## 16. Scaling up: from this model to GPT-2 🟡

The model you built is the same architecture as GPT-2, just smaller. GPT-2 small, from its Hugging Face config (checked in Week 28):

| | Our mini-GPT | GPT-2 small |
|---|:-:|:-:|
| Layers | 4 | 12 |
| Heads | 4 | 12 |
| Embedding size | 128 | 768 |
| Context length | 64 | 1,024 |
| Vocabulary | 65 characters | 50,257 BPE tokens |
| **Parameters** | **0.81 M** | **124.4 M** |

(The 124,439,808 for GPT-2 is the count PyTorch gives for the Hugging Face GPT-2 architecture with its default 50,257-token vocabulary.)

What changes at scale, beyond making things bigger:

| Topic | In real training |
|---|---|
| Data | Hundreds of billions to trillions of tokens, filtered and de-duplicated |
| Learning rate | Warmup, then cosine decay. Lower peak for larger models |
| Precision | bfloat16 mixed precision (Week 19) |
| Parallelism | Many GPUs: data, tensor, pipeline parallelism |
| Position encoding | RoPE (Week 26) |
| Normalization | RMSNorm (section 4) |
| Efficiency | FlashAttention, KV cache for inference (Week 28) |

**Compute estimate.** A common rule: training takes about `6 × N × D` floating-point operations for `N` parameters and `D` tokens. For our run: `6 × 809,856 × 6,144,000 = 3.0 × 10¹³`, about 30 trillion operations, done in 6 minutes on a CPU. Week 28 covers scaling laws.

---

## 17. Debugging a transformer 🔴

| Symptom | Likely cause | Check |
|---|---|---|
| Starting loss far above `ln(vocab)` | Weights too large, or a loss-shape bug | Initialization. `logits.view(-1, V)` with `targets.view(-1)` |
| Training loss drops suspiciously fast, generation is garbage | **Causal mask missing**: the model sees the answer | The Week 26 causality test |
| Loss stuck near the unigram value | Residual connections missing, learning rate too low, or LayerNorm placement wrong | Compare to the baseline table. Try a bigger learning rate |
| Loss goes `nan` | Learning rate too high, or no gradient clipping | Lower the learning rate. Clip gradients |
| Crash on `pos_emb` during generation | Sequence longer than `block_size` | Crop `idx[:, -block_size:]` |
| Generated text is identical every time | Always taking the argmax, or the same seed | Sample with `multinomial`. Change the seed |
| Validation loss rises while training loss falls | Overfitting | More data, more dropout, a smaller model, early stopping |
| Shapes fail in `view` | Non-contiguous tensor | `.contiguous()` before `.view` |

**Overfit one batch first** (Week 20): train on a single batch of 32 sequences and check that the loss goes close to 0. If it cannot, there is a bug in the model or the loss.

---

## 18. Deliverable: `mini_gpt` repo

```text
mini_gpt/
├── model.py          # GPTConfig, CausalSelfAttention, MLP, Block, GPT
├── data.py           # download, encode, get_batch
├── train.py          # training loop, evaluation, checkpoint saving
├── sample.py         # load a checkpoint, generate text
├── tests/            # shape test, causality test, parameter-count test
├── results.md        # loss table, ablation table, sample text
└── README.md
```

**Checklist**

- [ ] Starting loss within about 0.1 of `ln(vocab)`.
- [ ] You can overfit a single batch to near-zero loss.
- [ ] A causality test: changing a future token does not change earlier logits.
- [ ] A parameter count that matches your hand calculation.
- [ ] Validation loss below the bigram baseline (2.48), ideally near 1.65 or lower.
- [ ] `sample.py` loads a saved checkpoint and prints text.
- [ ] At least two ablations (for example no positions, one head) in `results.md`.
- [ ] Save checkpoints with `torch.save({"cfg": vars(cfg), "state": model.state_dict(), "chars": chars}, path)`.

**Stretch:** replace LayerNorm with RMSNorm, GELU with SwiGLU, and learned positions with RoPE. Add a learning-rate schedule with warmup. Train on your own text (your notes, a book). Use the BPE tokenizer from Week 25 instead of characters.

---

## 19. Exercises

1. What does each of the two sublayers in a block do, in one sentence each?
2. Why is the MLP applied "position-wise"?
3. Write the block as two lines of code with pre-norm and residuals.
4. Compute the parameters of one block for `C = 64`.
5. For `vocab = 100`, `block_size = 32`, `n_layer = 2`, `C = 64`, count all parameters (tied output layer).
6. What loss should an untrained 100-token model start near?
7. Why must `generate` crop the context to `block_size`?
8. What is weight tying and what does it save?
9. Why does the "no residual" ablation train so poorly?
10. Validation loss of the mini-GPT is 1.65 and of the bigram 2.48. Express the improvement as a ratio of perplexities.
11. Which family (decoder-only, encoder-only, encoder–decoder) would you pick for (a) a chatbot, (b) semantic search embeddings, (c) translation?
12. Your training loss falls to 0.5 while validation loss rises from 1.7 to 2.1. What is happening and what do you do?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | Attention mixes information **between** tokens. The MLP transforms each token's vector **on its own** |
| 2 | The same two-layer network is applied independently at every position. Tokens only communicate through attention |
| 3 | `x = x + attn(ln1(x))` then `x = x + mlp(ln2(x))` |
| 4 | Attention: `4·64² + 4·64 = 16,640`. MLP: `8·64² + 5·64 = 33,088`. LayerNorms: `2·2·64 = 256`. Total **49,984** |
| 5 | Embeddings `100·64 = 6,400`, positions `32·64 = 2,048`, blocks `2 × 49,984 = 99,968`, final LayerNorm `128`. Total **108,544** |
| 6 | About `ln 100 = 4.605` |
| 7 | The position embedding table has only `block_size` rows. Longer input crashes it, and the model never trained on longer contexts |
| 8 | The output layer reuses the embedding matrix. It saves `vocab × C` parameters |
| 9 | Without the identity path, gradients and information must pass through every layer's transformation, which makes optimization hard. In our short run the model only learned character frequencies (loss 3.35 versus 2.07 with residuals) |
| 10 | `exp(2.48) / exp(1.65) = 11.9 / 5.2` which is about **2.3×** |
| 11 | (a) decoder-only, (b) encoder-only, (c) encoder–decoder (or a decoder-only model prompted to translate) |
| 12 | **Overfitting.** Add dropout or data, shrink the model, stop early at the best validation loss |

---

## 20. Common mistakes

| Mistake | Fix |
|---|---|
| Forgetting `model.eval()` when evaluating or sampling | Dropout stays on. Use `eval()` and `torch.no_grad()` |
| Forgetting `model.train()` after evaluation | Dropout stays off during training. `estimate_loss` restores it |
| Not cropping the context in `generate` | `idx[:, -block_size:]` |
| Evaluating on random fresh batches each time | Fix the seed so numbers are comparable between steps |
| Sampling from the logits of every position | Use only `logits[:, -1, :]` for the next token |
| Applying `softmax` before `cross_entropy` | `cross_entropy` takes raw logits |
| Using post-norm without warmup | Use pre-norm (as here), or add warmup |
| Counting a tied matrix twice when estimating parameters | Count the shared embedding / output matrix once (`model.parameters()` does) |
| Judging a model from one training run | Seeds matter. Repeat when differences are small |
| Believing the ablation numbers are permanent | They depend on training length and learning rate. Report the settings |

---

## 21. Self-check

- [ ] I can draw the GPT architecture and explain each part.
- [ ] I can write the attention, MLP and block classes from memory.
- [ ] I can explain residual connections, LayerNorm, RMSNorm and pre-norm.
- [ ] I can trace every tensor shape from token ids to logits.
- [ ] I can count the parameters of the whole model.
- [ ] I know what the starting loss should be, and why.
- [ ] I trained a mini-GPT and beat the bigram baseline.
- [ ] I generated text and can explain what it did and did not learn.
- [ ] I ran at least two ablations and can explain the results.
- [ ] I can compare decoder-only, encoder-only and encoder–decoder models.
- [ ] My `mini_gpt` repo is on GitHub.

### Quick quiz

1. What does the MLP in a block do? **Transforms each token's vector independently (most of the parameters).**
2. Why a residual connection? **A direct path for information and gradients, which lets deep stacks train.**
3. Where does a language model take its prediction from? **The logits at the last position.**
4. What loss does an untrained model show? **About ln(vocab).**
5. What is a decoder-only model? **A transformer with causal self-attention that predicts the next token.**

### 🎥 Parallel learning

- Andrej Karpathy, *Let's build GPT: from scratch, in code, spelled out* and the `nanoGPT` repo.
- Jay Alammar, *The Illustrated GPT-2*.
- Papers: *Attention Is All You Need* (2017), GPT-2 (Radford et al., 2019), *On Layer Normalization in the Transformer Architecture* (pre-norm), RMSNorm (Zhang & Sennrich, 2019).

[⬅ Week 26](week-26-self-attention.md) · [Month 7 index](README.md) · [Week 28 ➡](week-28-decoding-and-pretrained-models.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)
