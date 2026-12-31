# Week 26: Self-Attention

[⬅ Week 25](week-25-tokenization-and-language-modeling.md) · [Month 7 index](README.md) · [Week 27 ➡](week-27-mini-gpt.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)

> **Goal of this week:** understand **self-attention**, the operation that makes transformers work, and implement it from scratch: scaled dot-product attention, causal masking, multi-head attention and position encodings. You check every piece against PyTorch's own implementation and test shapes and masks.
> **Time:** 10–14 hours · **Deliverable:** `attention.py` with tests for shapes, masking and agreement with PyTorch.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [The problem attention solves](#1-the-problem-attention-solves-)
2. [Queries, keys and values](#2-queries-keys-and-values-)
3. [Scaled dot-product attention](#3-scaled-dot-product-attention-)
4. [Why divide by √d](#4-why-divide-by-d-)
5. [Causal masking](#5-causal-masking-)
6. [A worked example you can run](#6-a-worked-example-you-can-run-)
7. [Multi-head attention](#7-multi-head-attention-)
8. [Multi-head attention from scratch](#8-multi-head-attention-from-scratch-)
9. [Shape tracing](#9-shape-tracing-)
10. [Counting parameters](#10-counting-parameters-)
11. [Attention has no sense of order](#11-attention-has-no-sense-of-order-)
12. [Positional encodings: learned and sinusoidal](#12-positional-encodings-learned-and-sinusoidal-)
13. [Rotary position embeddings (RoPE)](#13-rotary-position-embeddings-rope-)
14. [Self-attention vs cross-attention](#14-self-attention-vs-cross-attention-)
15. [Cost: why long contexts are expensive](#15-cost-why-long-contexts-are-expensive-)
16. [Reading attention patterns](#16-reading-attention-patterns-)
17. [Deliverable: `attention.py` with tests](#17-deliverable-attentionpy-with-tests)
18. [Exercises](#18-exercises)
19. [Common mistakes](#19-common-mistakes)
20. [Self-check](#20-self-check)

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
```

---

## 1. The problem attention solves 🔴

In Week 25 the bigram model predicted the next character from **only the current one**. Real language needs more context: in "The animals didn't cross the street because **they** were tired", the word "they" depends on "animals", several tokens back.

An RNN (Week 24) carries context through one hidden state, one step at a time. That is slow to train (it cannot be parallelized across time) and it forgets over long ranges.

**Self-attention** lets every token look **directly** at every other token and take a weighted average of what it finds, with the weights learned from the content:

```text
For each position, ask: "which earlier positions are relevant to me, and how much?"
Then collect information from them in those proportions.
```

All positions are computed **at the same time** with matrix multiplications, which is why transformers train efficiently on GPUs.

---

## 2. Queries, keys and values 🔴

Each token's vector `x` is projected three ways with three learned matrices:

| Name | Computed as | Role | Analogy |
|---|---|---|---|
| **Query** `q` | `x W_Q` | "What am I looking for?" | A search query |
| **Key** `k` | `x W_K` | "What do I contain, for matching?" | The label on a document |
| **Value** `v` | `x W_V` | "What do I hand over if chosen?" | The document content |

The **score** between token `i` (asking) and token `j` (offering) is the dot product `q_i · k_j`. A high score means "j is relevant to i". Scores are turned into weights with a softmax, and the output for `i` is the weighted sum of the **values**:

```text
output_i = Σ_j  weight(i, j) · v_j        where weight(i, ·) = softmax_j( q_i · k_j / √d )
```

This is the Bahdanau-attention idea from Week 24 (score, softmax, weighted sum), now applied **within one sequence**, so it is called **self**-attention.

---

## 3. Scaled dot-product attention 🔴

For a whole sequence at once, with `Q, K, V` of shape `(T, d)`:

```text
Attention(Q, K, V) = softmax( Q Kᵀ / √d ) V
```

| Step | Operation | Shape (single head, one sequence) |
|---|---|---|
| 1 | `Q Kᵀ` (all pairs of scores) | `(T, d) @ (d, T) = (T, T)` |
| 2 | divide by `√d` | `(T, T)` |
| 3 | (decoder only) mask future positions | `(T, T)` |
| 4 | softmax over the **last** dimension (each row sums to 1) | `(T, T)` |
| 5 | multiply by `V` | `(T, T) @ (T, d) = (T, d)` |

The `(T, T)` matrix is the **attention matrix**. Row `i` says how much token `i` takes from each token `j`.

---

## 4. Why divide by √d 🔴

A dot product of two `d`-dimensional vectors with unit-variance entries has variance **`d`**. Large scores make softmax almost one-hot, which gives tiny gradients and a model that "looks at one thing". Dividing by `√d` brings the variance back to about 1.

Measured with 10,000 random pairs of standard-normal vectors:

| `d` | Variance of `q · k` | Variance of `q · k / √d` |
|:-:|:-:|:-:|
| 16 | 15.8 | **0.988** |
| 64 | 62.6 | **0.978** |
| 512 | 504.8 | **0.986** |

The raw variance is about `d`, and scaling brings it to about 1. The effect on softmax, with `d = 512` and 16 random keys (average of the largest weight in each row):

| | Largest softmax weight |
|---|:-:|
| Unscaled scores | **0.975** (nearly one-hot) |
| Scaled by `1/√d` | **0.262** (spread out) |

```python
d = 512
q = torch.randn(16, d); k = torch.randn(16, d)
s = q @ k.T
print(F.softmax(s, -1).max(-1).values.mean())                 # about 0.975
print(F.softmax(s / math.sqrt(d), -1).max(-1).values.mean())  # about 0.262
```

(Your exact numbers vary with the random seed, but the gap is large.)

---

## 5. Causal masking 🔴

A **language model** predicts the next token, so token `i` must not see tokens `j > i`. Otherwise it would simply copy the answer. A **causal mask** blocks the future:

```python
T = 4
mask = torch.tril(torch.ones(T, T, dtype=torch.bool))     # lower triangle = allowed
print(mask.int())
# tensor([[1, 0, 0, 0],
#         [1, 1, 0, 0],
#         [1, 1, 1, 0],
#         [1, 1, 1, 1]])
```

Set the blocked scores to **−∞ before the softmax**. They become weight exactly 0 and the remaining weights still sum to 1:

```python
scores = scores.masked_fill(~mask, float("-inf"))
weights = F.softmax(scores, dim=-1)
```

If all scores are equal, a causal softmax gives each token a uniform average over **itself and the earlier tokens**:

```python
eq = F.softmax(torch.zeros(4, 4).masked_fill(~mask, float("-inf")), -1)
# [[1.0,   0,     0,     0   ],
#  [0.5,   0.5,   0,     0   ],
#  [0.333, 0.333, 0.333, 0   ],
#  [0.25,  0.25,  0.25,  0.25]]
```

| Where masks are used | Mask |
|---|---|
| GPT-style (decoder) language models | **Causal** (lower triangle) |
| BERT-style (encoder) models | None. Every token sees all tokens |
| Padding | A mask that hides padded positions |

---

## 6. A worked example you can run 🔴

```python
torch.manual_seed(0)
B, T, C = 1, 4, 8
x = torch.randn(B, T, C)
Wq, Wk, Wv = (nn.Linear(C, C, bias=False) for _ in range(3))

q, k, v = Wq(x), Wk(x), Wv(x)                          # each (1, 4, 8)
scores = q @ k.transpose(-2, -1) / math.sqrt(C)        # (1, 4, 4)
mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
scores = scores.masked_fill(~mask, float("-inf"))
w = F.softmax(scores, dim=-1)
out = w @ v                                            # (1, 4, 8)
print(w[0])
```

Output (random weights, so values are not meaningful, but the structure is):

```text
[[1.000, 0.000, 0.000, 0.000],
 [0.494, 0.506, 0.000, 0.000],
 [0.324, 0.313, 0.364, 0.000],
 [0.244, 0.274, 0.223, 0.259]]
```

What to notice:

1. The upper triangle is exactly 0 (the future is hidden).
2. Each row sums to 1.
3. Token 0 can only attend to itself, so its row is `[1, 0, 0, 0]`.
4. With untrained weights, rows are close to uniform. Training makes them sharp where it helps.

**Check against PyTorch's built-in implementation:**

```python
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print((out - ref).abs().max())        # about 6e-08 (rounding error only)
```

`F.scaled_dot_product_attention` is the fused, fast version you should use in real models (it can use FlashAttention kernels on GPU). Writing it by hand once is how you learn what it does.

---

## 7. Multi-head attention 🔴

One attention operation can focus on one kind of relationship at a time. **Multi-head attention** runs `h` smaller attentions **in parallel** with different learned projections, then concatenates them. One head might track the previous token, another the subject of a verb, another a matching bracket.

```text
embedding size C = 128, heads h = 4  →  each head works in head size C/h = 32 dimensions
```

Splitting does **not** add cost: `h` heads of size `C/h` together cost about the same as one head of size `C`. The outputs are concatenated back to size `C` and mixed by a final projection `W_O`.

---

## 8. Multi-head attention from scratch 🔴

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        assert n_embd % n_head == 0, "embedding size must divide evenly into heads"
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)        # Q, K and V in one matrix multiply
        self.proj = nn.Linear(n_embd, n_embd)           # output projection W_O

    def forward(self, x, causal=True):
        B, T, C = x.shape
        hs = C // self.n_head                           # head size
        q, k, v = self.qkv(x).split(C, dim=2)           # each (B, T, C)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)    # (B, h, T, hs)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        att = q @ k.transpose(-2, -1) / math.sqrt(hs)        # (B, h, T, T)
        if causal:
            att = att.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v                                          # (B, h, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)     # re-join the heads: (B, T, C)
        return self.proj(y)
```

Three details that cause most bugs:

| Detail | Why |
|---|---|
| `.view(B, T, n_head, hs).transpose(1, 2)` | Split the channel dimension into heads, then move the head dimension next to batch so the matmul treats each head separately |
| Scale by `√hs` (head size), not `√C` | Each score is a dot product over `hs` numbers |
| `.contiguous()` before the final `.view` | `transpose` returns a non-contiguous tensor and `.view` needs contiguous memory |

**Check against PyTorch's `nn.MultiheadAttention`** by copying our weights into it:

```python
torch.manual_seed(0)
mha = MultiHeadAttention(32, 4)
ref = nn.MultiheadAttention(32, 4, batch_first=True)
with torch.no_grad():
    ref.in_proj_weight.copy_(mha.qkv.weight); ref.in_proj_bias.copy_(mha.qkv.bias)
    ref.out_proj.weight.copy_(mha.proj.weight); ref.out_proj.bias.copy_(mha.proj.bias)

x = torch.randn(2, 5, 32)
y1 = mha(x)
y2, _ = ref(x, x, x, attn_mask=torch.triu(torch.ones(5, 5, dtype=torch.bool), 1), need_weights=False)
print((y1 - y2).abs().max())          # about 9e-08
```

The two implementations agree to rounding error. (In `nn.MultiheadAttention`, a `True` in a boolean `attn_mask` means **blocked**, so the mask is the upper triangle.)

### Test that the mask really blocks the future

Change only the **last** token's input and compare outputs:

```python
x2 = x.clone(); x2[:, -1] += 10.0
with torch.no_grad():
    ya, yb = mha(x), mha(x2)
print((ya[:, :-1] - yb[:, :-1]).abs().max())     # 0.0   earlier positions unchanged
print((ya[:, -1]  - yb[:, -1]).abs().max())      # 4.864 last position changes
```

Earlier outputs are **exactly** unchanged, so no information flows backward. This is the most important test for a language model: a leak here makes training loss look great and generation useless.

---

## 9. Shape tracing 🔴

Be able to write the shape of every tensor. For `B = 2`, `T = 5`, `C = 32`, `h = 4` (head size 8):

| Step | Tensor | Shape |
|---|---|---|
| Input | `x` | `(2, 5, 32)` |
| After `qkv` | `qkv(x)` | `(2, 5, 96)` |
| After split | `q, k, v` | each `(2, 5, 32)` |
| After view + transpose | `q, k, v` | each `(2, 4, 5, 8)` |
| Scores | `q @ kᵀ` | `(2, 4, 5, 5)` |
| After softmax | `att` | `(2, 4, 5, 5)` (rows sum to 1) |
| Weighted values | `att @ v` | `(2, 4, 5, 8)` |
| After transpose + view | `y` | `(2, 5, 32)` |
| After `proj` | output | `(2, 5, 32)` |

The output has the same shape as the input, so attention layers can be stacked and wrapped with residual connections (Week 27).

---

## 10. Counting parameters 🔴

For embedding size `C`, one multi-head attention layer has:

| Part | Parameters |
|---|:-:|
| `W_Q, W_K, W_V` (together, `C → 3C`) | `3C² + 3C` |
| `W_O` (`C → C`) | `C² + C` |
| **Total** | **`4C² + 4C`** |

The number of heads does **not** change the count. With `C = 128`: `4 × 128² + 4 × 128 = 66,048`, and the code gives the same:

```python
print(sum(p.numel() for p in MultiHeadAttention(128, 4).parameters()))   # 66048
```

---

## 11. Attention has no sense of order 🔴

Self-attention treats its input as a **set**. Shuffle the tokens, and each token's output is the same, just shuffled too (this is called **permutation equivariance**). We can test it without a mask:

```python
perm = torch.tensor([3, 0, 4, 1, 2])
with torch.no_grad():
    y_perm_in = mha(x[:, perm], causal=False)        # shuffle input, then attend
    y_perm_out = mha(x, causal=False)[:, perm]       # attend, then shuffle output
print((y_perm_in - y_perm_out).abs().max())          # about 9e-08: identical
```

So "dog bites man" and "man bites dog" would look the same to a pure attention layer. The model needs to be **told the position** of each token. There are two families:

| Approach | How |
|---|---|
| **Add** a position vector to each token embedding (learned or sinusoidal) | Section 12 |
| **Rotate** the queries and keys by an angle that depends on position (RoPE) | Section 13 |

(The causal mask also leaks some order information, because token `i` sees exactly `i + 1` tokens. But that is not enough for rich position awareness.)

---

## 12. Positional encodings: learned and sinusoidal 🔴

### Learned position embeddings

Treat position like a vocabulary: an embedding table with one row per position, up to a maximum length. This is what GPT-2 and our mini-GPT use.

```python
pos_emb = nn.Embedding(block_size, n_embd)
x = tok_emb(idx) + pos_emb(torch.arange(T))      # (B, T, C) + (T, C), broadcast over the batch
```

The model cannot handle positions beyond `block_size`, and positions it never saw in training are untrained rows.

### Sinusoidal encodings (original transformer, 2017)

Fixed, not learned. Position `p` and channel pair `i` use sines and cosines of different frequencies:

```text
PE(p, 2i)   = sin( p / 10000^(2i/d) )
PE(p, 2i+1) = cos( p / 10000^(2i/d) )
```

```python
def sinusoidal(T, d):
    pos = torch.arange(T).unsqueeze(1).float()
    i = torch.arange(0, d, 2).float()
    freq = torch.exp(-math.log(10000.0) * i / d)
    pe = torch.zeros(T, d)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe

pe = sinusoidal(100, 64)
print(pe[0][:4])    # [0.0, 1.0, 0.0, 1.0]        position 0: sin(0)=0, cos(0)=1
print(pe[1][:4])    # [0.841, 0.54, 0.682, 0.732]
```

Low channels oscillate quickly and high channels slowly, like the digits of a number in different bases. Two measured properties (`d = 64`):

| Pair of positions | Dot product |
|---|:-:|
| (0, 0) | 32.0 (always `d/2`) |
| (0, 1) | 30.917 |
| (0, 5) | **23.504** |
| (10, 15) | **23.504** (same distance of 5, same value) |
| (0, 50) | 15.674 |

Nearby positions are more similar than far ones, and the similarity depends on the **distance** between positions, not the absolute positions. That is why this encoding can, in principle, generalize to relative offsets.

---

## 13. Rotary position embeddings (RoPE) 🔴

Modern open models (Llama, Mistral, Qwen and others) use **RoPE**. Instead of adding a position vector to the input, it **rotates** each pair of channels of the query and key by an angle proportional to the position. Then the dot product `q_m · k_n` depends only on the **relative offset** `m − n`.

```python
def rope(x, pos, base=10000.0):
    d = x.shape[-1]
    freq = base ** (-torch.arange(0, d, 2).float() / d)      # one frequency per channel pair
    ang = pos[:, None].float() * freq[None]                  # (T, d/2) angle = position × frequency
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]                      # split into pairs
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin                     # 2-D rotation of each pair
    out[..., 1::2] = x1 * sin + x2 * cos
    return out
```

Test with one random query and key (`d = 64`), placed at different positions:

```python
torch.manual_seed(0)
q = torch.randn(64); k = torch.randn(64)
def score(m, n):
    return (rope(q[None], torch.tensor([m])) * rope(k[None], torch.tensor([n]))).sum().item()

print(score(3, 1), score(10, 8), score(100, 98))     # -10.1427  -10.1427  -10.1427
print(score(3, 0))                                   # -8.2811   different offset (3), different score
print((q @ k).item())                                # -11.4345  with no rotation at all
```

| Positions (m, n) | Offset m − n | Score |
|---|:-:|:-:|
| (3, 1) | 2 | −10.1427 |
| (10, 8) | 2 | −10.1427 |
| (100, 98) | 2 | −10.1427 |
| (3, 0) | 3 | −8.2811 |

The score is identical for equal offsets, wherever they occur. The score changes when the offset changes. Rotation also preserves length: the vector's norm stays 8.3705 before and after rotating (rotations do not stretch).

| | Learned | Sinusoidal | RoPE |
|---|---|---|---|
| Where applied | Added to the input | Added to the input | Applied to `q` and `k` inside each attention layer |
| Relative positions | Must be learned | Possible | **Built in** |
| Length beyond training | Not possible | Weak | Better, and extendable with scaling tricks (Week 28 notes) |
| Used by | GPT-2, BERT | Original Transformer | Llama family, Mistral, Qwen |

You do not need RoPE to build the mini-GPT in Week 27. It is here so you can read modern model code.

---

## 14. Self-attention vs cross-attention 🔴

| | Self-attention | Cross-attention |
|---|---|---|
| `Q` comes from | The sequence itself | The decoder |
| `K`, `V` come from | The same sequence | A **different** sequence (the encoder output) |
| Used in | GPT, BERT, every layer | Encoder–decoder models (T5, original translation Transformer), image–text models |

The formula is identical. Only the source of `K` and `V` changes. This is exactly Bahdanau attention (Week 24): the decoder state is the query, the encoder states are keys and values.

---

## 15. Cost: why long contexts are expensive 🔴

The attention matrix is `T × T` per head per layer. Both compute and memory grow with **T²**.

Memory for **just the attention matrix**, in float32, for one head in one layer:

| Context `T` | Matrix size |
|:-:|:-:|
| 1,024 | **4 MiB** |
| 8,192 | **256 MiB** |
| 131,072 | **65,536 MiB (64 GiB)** |

Multiply by the number of heads and layers, and a naive implementation is impossible at long lengths. Real systems avoid storing the matrix: **FlashAttention** computes attention in small tiles in fast memory and never materializes the full `T × T` matrix. It gives the same result with far less memory traffic. Week 28 covers it, plus the KV cache.

Doubling the context makes attention about **4×** more costly. That is why context length is a major engineering constraint.

---

## 16. Reading attention patterns 🟡

You can inspect the weights of a trained model, as you did in Week 24:

| Pattern | What it looks like |
|---|---|
| **Previous-token head** | Bright band just below the diagonal |
| **Attend to the first token** | A bright first column. Often a "no-op" resting place |
| **Broad average** | Roughly uniform rows |
| **Syntactic heads** | Verb to subject, closing bracket to opening bracket |

Caution (same as Week 24): attention weights show **where** information came from, not a full explanation of **why** the model produced its output. Treat them as a clue.

---

## 17. Deliverable: `attention.py` with tests

```text
attention-from-scratch/
├── attention.py          # scaled_dot_product, MultiHeadAttention, sinusoidal, rope
├── test_attention.py     # the tests below
└── README.md             # shapes table, what each test proves
```

**Tests to write (use `pytest`)**

| Test | Assert |
|---|---|
| Shapes | Output has the input shape. Attention weights are `(B, h, T, T)` |
| Rows sum to 1 | `att.sum(-1)` is close to 1 |
| Causality | Changing token `t` leaves outputs at positions `< t` **exactly** unchanged |
| Matches PyTorch | Equal to `F.scaled_dot_product_attention` (single head) and to `nn.MultiheadAttention` (with copied weights), tolerance about `1e-6` |
| Parameter count | `4C² + 4C` |
| Divisibility | `n_embd` not divisible by `n_head` raises an error |
| Permutation | Without a mask, shuffling the input shuffles the output |
| RoPE | Score depends only on the offset. Norm is preserved |
| Sinusoidal | Position 0 is `[0, 1, 0, 1, ...]`. Shape is `(T, d)` |

**Stretch:** add a padding mask. Implement grouped-query attention (Week 28). Plot the attention matrix of your Week 27 GPT.

---

## 18. Exercises

1. Write the attention formula and the shape of each matrix for `T = 6`, `d = 16`.
2. Why is the softmax taken over the **last** dimension of the score matrix?
3. If all scores in a row are equal, what are the attention weights (no mask)? With a causal mask at position 3 (0-indexed)?
4. Why do we set masked scores to `−inf` instead of `0` before the softmax?
5. Why divide by `√d`? What happens without it for large `d`?
6. `C = 96`, `h = 6`. What is the head size? How many parameters does the attention layer have?
7. For `B = 3`, `T = 10`, `C = 64`, `h = 8`, give the shape of the attention weights.
8. Can you make `n_embd = 100`, `n_head = 8` work? Why or why not?
9. Why does a pure attention layer need position information?
10. What does RoPE guarantee about `q_m · k_n`?
11. A model has context 4,096 and you double it to 8,192. By roughly what factor does the attention matrix grow?
12. Name one use of cross-attention.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | `softmax(Q Kᵀ / √d) V`. `Q, K, V`: `(6, 16)`. Scores `(6, 6)`. Output `(6, 16)` |
| 2 | Row `i` is the set of weights over the tokens that `i` reads from, and it must sum to 1 |
| 3 | Uniform: `1/T` each. With a causal mask at position 3: `[0.25, 0.25, 0.25, 0.25]` (4 visible tokens) |
| 4 | `exp(−inf) = 0`, so the weight is exactly 0. A score of 0 gives `exp(0) = 1`, which still gets weight |
| 5 | The dot-product variance grows with `d`. Large scores make the softmax nearly one-hot with tiny gradients |
| 6 | Head size `96/6 = 16`. Parameters `4 × 96² + 4 × 96 = 37,248` |
| 7 | `(3, 8, 10, 10)` |
| 8 | No. `100 / 8 = 12.5` is not an integer, so the channels cannot be split evenly. The `assert` fires |
| 9 | It is permutation equivariant: it does not know which token came first |
| 10 | It depends only on the relative offset `m − n` (and the content), not on the absolute positions |
| 11 | About **4×** (it scales with `T²`) |
| 12 | A translation decoder looking at the encoder output. Or an image-captioning decoder looking at image features |

---

## 19. Common mistakes

| Mistake | Fix |
|---|---|
| Softmax over the wrong dimension | `dim=-1`: each query's weights sum to 1 |
| Forgetting the causal mask in a language model | The model sees the answer. Training loss is far too low and generation fails |
| Masking after the softmax | Mask **before** (with `−inf`), so the weights still sum to 1 |
| Using `0` instead of `−inf` for the mask | Masked positions still get weight |
| Scaling by `√C` instead of `√head_size` | Use the dimension of the dot product |
| Skipping `.contiguous()` before `.view` | Error, or wrong memory layout |
| Wrong view/transpose order when splitting heads | Shapes pass but heads are mixed up. Test against PyTorch |
| Boolean mask meaning differs between APIs | In `nn.MultiheadAttention` `True` = blocked. In `F.scaled_dot_product_attention` a boolean `True` = allowed |
| No position information | Add learned/sinusoidal positions, or use RoPE |
| Assuming attention weights fully explain the model | They are a clue, not a proof |

---

## 20. Self-check

- [ ] I can explain why attention replaces recurrence, in plain words.
- [ ] I can explain queries, keys and values and write the attention formula.
- [ ] I can explain the `√d` scaling and show its effect on the softmax.
- [ ] I can explain causal masking and test that no information flows backward.
- [ ] I implemented multi-head attention and matched `nn.MultiheadAttention`.
- [ ] I can trace the shape of every tensor through the layer.
- [ ] I can count the parameters of an attention layer.
- [ ] I can explain why attention needs positions, and the three ways to give them.
- [ ] I can explain why attention cost grows with `T²`.
- [ ] My `attention.py` and tests are on GitHub.

### Quick quiz

1. What does the softmax over `Q Kᵀ` produce? **For each token, a distribution over the tokens it reads from.**
2. What does a causal mask enforce? **Token `i` only sees tokens `≤ i`.**
3. Number of parameters in multi-head attention with embedding size `C`? **`4C² + 4C`, independent of the number of heads.**
4. Why do heads help? **Different heads can capture different relationships at once.**
5. What makes attention cost grow quickly with context? **The `T × T` attention matrix.**

### 🎥 Parallel learning

- Andrej Karpathy, *Let's build GPT: from scratch* (self-attention section).
- Jay Alammar, *The Illustrated Transformer*.
- 3Blue1Brown, *Attention in transformers, step by step* (deep learning series).
- Papers: *Attention Is All You Need* (2017), RoFormer (RoPE, 2021), FlashAttention (2022).

[⬅ Week 25](week-25-tokenization-and-language-modeling.md) · [Month 7 index](README.md) · [Week 27 ➡](week-27-mini-gpt.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)
