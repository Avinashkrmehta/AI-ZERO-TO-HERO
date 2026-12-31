# Week 25: Tokenization and Language Modeling

[⬅ Week 24](../month-06/week-24-embeddings-sequences-and-attention.md) · [Month 7 index](README.md) · [Week 26 ➡](week-26-self-attention.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)

> **Goal of this week:** understand how text becomes the integers a language model reads (tokenization), build a **byte-pair-encoding (BPE) tokenizer from scratch**, and learn what a language model is trying to do (predict the next token). You finish with a simple bigram language model, the baseline your GPT must beat.
> **Time:** 10–14 hours · **Deliverable:** a repo with your BPE tokenizer and a bigram language model, both tested on Shakespeare.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [What a language model is](#1-what-a-language-model-is-)
2. [The text-to-numbers pipeline](#2-the-text-to-numbers-pipeline-)
3. [Character-level tokens](#3-character-level-tokens-)
4. [Bytes and UTF-8](#4-bytes-and-utf-8-)
5. [Byte-pair encoding: the idea](#5-byte-pair-encoding-the-idea-)
6. [BPE from scratch](#6-bpe-from-scratch-)
7. [Pre-tokenization with a regex](#7-pre-tokenization-with-a-regex-)
8. [Vocabulary size trade-offs](#8-vocabulary-size-trade-offs-)
9. [WordPiece, Unigram and SentencePiece](#9-wordpiece-unigram-and-sentencepiece-)
10. [Special tokens](#10-special-tokens-)
11. [Why tokenizers cause strange model behavior](#11-why-tokenizers-cause-strange-model-behavior-)
12. [Embeddings: token ids to vectors](#12-embeddings-token-ids-to-vectors-)
13. [The next-token objective](#13-the-next-token-objective-)
14. [Cross-entropy, bits and perplexity](#14-cross-entropy-bits-and-perplexity-)
15. [Baselines: uniform, unigram, bigram counts](#15-baselines-uniform-unigram-bigram-counts-)
16. [A neural bigram model](#16-a-neural-bigram-model-)
17. [Training batches: `x` and `y`](#17-training-batches-x-and-y-)
18. [Deliverable: tokenizer + bigram repo](#18-deliverable-tokenizer--bigram-repo)
19. [Exercises](#19-exercises)
20. [Common mistakes](#20-common-mistakes)
21. [Self-check](#21-self-check)

```python
import math, re
import torch
import torch.nn as nn
import torch.nn.functional as F
```

**Data:** the "tiny Shakespeare" file (about 1.1 million characters) from Karpathy's char-rnn repo:

```python
import urllib.request
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
urllib.request.urlretrieve(url, "input.txt")
text = open("input.txt", encoding="utf-8").read()
print(len(text))      # 1115394
```

---

## 1. What a language model is 🔴

A **language model** assigns a probability to text. In practice it does one thing:

> Given the tokens so far, output a probability for **every possible next token**.

```text
"The cat sat on the"  →  mat: 0.31   floor: 0.12   chair: 0.08   ...
```

Everything else follows from that: to **generate** text, pick a token from those probabilities, append it, and repeat. ChatGPT-style assistants, code completion and autocomplete are all this loop, with a very large model and extra training.

| Term | Meaning |
|---|---|
| **Token** | One unit of text the model reads or writes (a character, a piece of a word, a byte) |
| **Vocabulary** | The fixed list of all tokens. Each has an integer **id** |
| **Context** | The earlier tokens the model can look at |
| **Autoregressive** | Predicts one token at a time, feeding its own output back in |

This month you build every part of that, starting with the tokens.

---

## 2. The text-to-numbers pipeline 🔴

```text
"Hello world"
   │  tokenizer.encode
   ▼
[15496, 995]              ← token ids (integers)
   │  embedding table
   ▼
2 vectors of size d       ← what the network computes with
   │  transformer layers (Weeks 26–27)
   ▼
logits for the next token ← one score per vocabulary entry
   │  softmax
   ▼
probabilities
   │  decoding (Week 28)
   ▼
next token id → tokenizer.decode → text
```

The tokenizer is a separate program with its own training. It is **fixed before** the model trains, and the model can only ever see tokens in its vocabulary.

---

## 3. Character-level tokens 🔴

The simplest tokenizer: one token per distinct character.

```python
chars = sorted(set(text))
print(len(chars))              # 65
print("".join(chars))
# "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

stoi = {c: i for i, c in enumerate(chars)}      # string to int
itos = {i: c for c, i in stoi.items()}          # int to string
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

print(encode("hii there"))     # [46, 47, 47, 1, 58, 46, 43, 56, 43]
print(decode(encode("hii there")))   # hii there
```

| Pros | Cons |
|---|---|
| Tiny vocabulary (65) | **Long sequences**: 1.1 M characters means 1.1 M tokens |
| Never meets an unknown character in its data | The model must learn spelling and word boundaries itself |
| Trivial to write | Attention cost grows with sequence length (Week 26) |

Real systems use **subword tokens**: common words become one token, rare words split into pieces. Section 5 shows how to build them.

---

## 4. Bytes and UTF-8 🔴

Computers store text as **bytes** (numbers 0–255). **UTF-8** encodes each character as 1 to 4 bytes. English letters take 1, accented letters 2, most emoji 4.

```python
s = "héllo 👋"
print(len(s))                    # 7 characters
print(len(s.encode("utf-8")))    # 11 bytes
print(list(s.encode("utf-8")))
# [104, 195, 169, 108, 108, 111, 32, 240, 159, 145, 139]
#   h   ┗é: 2 bytes┛  l    l    l  space ┗──── 👋: 4 bytes ────┛
```

**Byte-level tokenization** starts from the 256 possible byte values. Then **any** text, in any language or with any emoji, can be encoded, with no "unknown" token. GPT-2 and most modern LLM tokenizers work this way.

---

## 5. Byte-pair encoding: the idea 🔴

**BPE** starts with single bytes and repeatedly **merges the most frequent adjacent pair** into a new token. After many merges, common words and word pieces have their own tokens.

### A toy example by hand

Text: `aaabdaaabac` (11 symbols).

| Step | Most frequent pair | New token | Sequence after the merge | Length |
|:-:|---|:-:|---|:-:|
| 0 | | | `a a a b d a a a b a c` | 11 |
| 1 | `(a, a)` ×4 | `X` | `X a b d X a b a c` | 9 |
| 2 | `(X, a)` ×2 | `Y` | `Y b d Y b a c` | 7 |
| 3 | `(Y, b)` ×2 | `Z` | `Z d Z a c` | 5 |

The sequence shrank from 11 to 5 tokens, and the vocabulary grew by 3. Each merge is one rule. Training BPE means **learning the ordered list of merges**. Encoding new text means **replaying the merges in the same order**.

---

## 6. BPE from scratch 🔴

Four small functions: count pairs, merge a pair, train, encode and decode.

```python
def get_stats(ids, counts=None):
    """Count how often each adjacent pair occurs."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts

def merge(ids, pair, idx):
    """Replace every occurrence of `pair` in `ids` with the new token `idx`."""
    new, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new.append(idx); i += 2
        else:
            new.append(ids[i]); i += 1
    return new

print(merge([5, 6, 6, 7, 9, 1], (6, 7), 99))     # [5, 6, 99, 9, 1]
```

Check against the toy example:

```python
ids = list("aaabdaaabac".encode())
for k in range(3):
    stats = get_stats(ids)
    pair = max(stats, key=stats.get)
    ids = merge(ids, pair, 256 + k)
    print(pair, stats[pair], ids)
# (97, 97) 4 [256, 97, 98, 100, 256, 97, 98, 97, 99]
# (256, 97) 2 [257, 98, 100, 257, 98, 97, 99]
# (257, 98) 2 [258, 100, 258, 97, 99]
```

This matches the table in section 5. Note that ties (several pairs with count 2) are broken by dictionary order. Different tie-breaks give different but equally valid tokenizers.

### Training

```python
def train_bpe(text, n_merges, pattern=None):
    chunks = re.findall(pattern, text) if pattern else [text]
    ids = [list(c.encode("utf-8")) for c in chunks]
    merges, vocab = {}, {i: bytes([i]) for i in range(256)}
    for k in range(n_merges):
        stats = {}
        for ch in ids:
            get_stats(ch, stats)                      # count within each chunk only
        if not stats:
            break
        pair = max(stats, key=stats.get)
        idx = 256 + k
        ids = [merge(ch, pair, idx) for ch in ids]
        merges[pair] = idx
        vocab[idx] = vocab[pair[0]] + vocab[pair[1]]  # bytes of the new token
    return merges, vocab
```

### Encoding and decoding

```python
def bpe_encode(text, merges, pattern=None):
    chunks = re.findall(pattern, text) if pattern else [text]
    res = []
    for c in chunks:
        ids = list(c.encode("utf-8"))
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: merges.get(p, float("inf")))   # earliest-learned merge
            if pair not in merges:
                break                                   # nothing left to merge
            ids = merge(ids, pair, merges[pair])
        res.extend(ids)
    return res

def bpe_decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
```

Why `min(... merges.get(p, inf))`: merges must be applied in the **order they were learned**, so each step picks the pair with the lowest merge index.

Why `errors="replace"`: a model can emit a byte sequence that is not valid UTF-8 (for example half of an emoji). Decoding must not crash.

### Results on Shakespeare (training on the first 100,000 characters, 300 merges)

Tested on a held-out 50,000-character slice. A round trip must reproduce the text exactly:

```python
merges, vocab = train_bpe(text[:100_000], 300)
held = text[1_000_000:1_050_000]
ids = bpe_encode(held, merges)
print(bpe_decode(ids, vocab) == held)                   # True
print(len(held.encode()) / len(ids))                    # 1.918 bytes per token
```

| Measured | Value |
|---|:-:|
| Vocabulary size | 256 + 300 = **556** |
| Held-out bytes | 50,000 |
| Held-out tokens | 26,069 |
| **Compression** | **1.918 bytes per token** |
| Round trip (held-out text, and a string with `é` and an emoji) | exact |

First merges learned (raw bytes): `'e '`, `'th'`, `'t '`, `'s '`, `'ou'`, `', '`, `'d '`, `'er'`, `'an'`, `'in'`, `':\n'`, `' th'`. These are the most common letter pairs in English, and the later ones are bigger chunks like `' th'`.

A sentence tokenized by this small tokenizer:

```text
['First ', 'Citizen', ':', ' w', 'e ', 'are ', 'a', 'c', 'c', 'oun', 't', 'ed ', 'po', 'or ', 'c', 'itizen', 's']
```

Only 300 merges were learned from 100 KB, so many words are still in pieces.

---

## 7. Pre-tokenization with a regex 🔴

Look at the raw tokenizer's learned merges: some tokens straddle word boundaries, like `'to the '`, `', and '` and `'d\n'`. That wastes vocabulary on specific word combinations.

**Fix:** first split the text into chunks (words, numbers, punctuation, whitespace) with a regex, and never merge **across** chunks. GPT-2 does this with a pattern like:

```python
PAT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
print(re.findall(PAT, "Hello world, it's 2024!"))
# ['Hello', ' world', ',', ' it', "'s", ' 2024', '!']
```

(Our `PAT` handles ASCII letters only. GPT-2's real pattern uses Unicode classes `\p{L}` and `\p{N}`, which need the third-party `regex` package.)

Each word keeps its **leading space** (`' world'`), so "world" and " world" are different tokens. Train and encode with the pattern:

```python
merges_r, vocab_r = train_bpe(text[:100_000], 300, PAT)
ids_r = bpe_encode(held, merges_r, PAT)
print(len(held.encode()) / len(ids_r))          # 1.866
```

| | Raw bytes | With regex split |
|---|:-:|:-:|
| Vocabulary | 556 | 556 |
| Held-out tokens | 26,069 | 26,797 |
| Bytes per token | **1.918** | 1.866 |
| Learned tokens that span words | **4** (`'to the '`, `', and '`, `', s'`, `'d\n'`) | **0** |
| Round trip | exact | exact |
| First merges | `'e '`, `'th'` | `' t'`, `'he'`, `'ou'`, `' a'`, `' the'` |
| Longest tokens | `'.\n\nCORIOLANUS:\n'` | `'CORIOLANUS'`, `' Marcius'` |

Compression is slightly **worse** with the regex at this tiny size (1.866 vs 1.918). The regex gives cleaner tokens, no cross-word tokens, and (at large scale) more general ones. The raw version spent merges on speaker labels like `'.\n\nBRUTUS:\n'`, which compress this particular file well but would not generalize to other text. Pre-tokenization is a design choice, not a free win.

Tokens from `"First Citizen: we are accounted poor citizens"` with the regex tokenizer:

```text
['First', ' Citizen', ':', ' we', ' are', ' a', 'c', 'c', 'oun', 't', 'ed', ' p', 'o', 'or', ' c', 'itizen', 's']
```

---

## 8. Vocabulary size trade-offs 🔴

| | Small vocabulary | Large vocabulary |
|---|---|---|
| Sequence length | Long | Short (more text fits in the context window) |
| Embedding and output table | Small | Large: `vocab × d` parameters, and a bigger softmax at every position |
| Rare tokens | Few | Many tokens seen rarely, so poorly trained |
| Spelling and arithmetic | Easier to see characters | Harder: a word is one opaque id |

Typical sizes: GPT-2 **50,257**, BERT **30,522**, T5 **32,100** (these three counts were read from the Hugging Face tokenizers). Larger modern models often use 100,000 to 250,000 so that non-English text compresses better.

A rule of thumb: for English with a GPT-2-size tokenizer, one token is about **3 to 4 characters**, or about three quarters of a word. We measured it in section 11.

---

## 9. WordPiece, Unigram and SentencePiece 🟡

BPE is one of several subword methods.

| Method | How the vocabulary is built | Used by |
|---|---|---|
| **BPE** | Merge the most **frequent** pair, repeatedly | GPT-2, GPT-3/4 family, Llama 3 (byte-level) |
| **WordPiece** | Like BPE, but picks the merge that most improves the likelihood of the training data. Continuation pieces start with `##` | BERT |
| **Unigram** | Start with a huge vocabulary and **prune** tokens that matter least | T5 and many SentencePiece models |
| **SentencePiece** | A **library**, not an algorithm. Works on raw text with no pre-splitting on spaces, marks a word start with `▁`. Supports BPE or Unigram | T5, Llama 1/2, many multilingual models |

Tokens from real tokenizers on the same sentence (run for these notes with the Hugging Face `transformers` library):

```text
"Tokenization is unbelievable!"
BERT (WordPiece):   [CLS] token ##ization is unbelievable ! [SEP]
T5 (SentencePiece): ▁To ken ization ▁is ▁unbelievable ! </s>
```

Notice that BERT lowercases the text (`token...`), marks continuation pieces with `##`, and T5 marks word starts with `▁`.

---

## 10. Special tokens 🔴

Tokens with a control meaning, not a text meaning.

| Token | Purpose | Example |
|---|---|---|
| End of text | Marks the end of a document or the end of generation | GPT-2: `<|endoftext|>` (id **50256**) |
| `[CLS]`, `[SEP]` | BERT: start of input and separator between two segments | |
| `[MASK]` | BERT: the word to predict | |
| Padding | Fills short sequences in a batch. The loss ignores it | |
| Chat markers | Role boundaries like system, user, assistant (Month 9) | |

BERT encodes a sentence pair with segment ids (`token_type_ids`):

```text
tokens:  [CLS] how are you ? [SEP] fine . [SEP]
type id:   0     0    0   0  0   0    1   1   1
```

**Security note:** if user input can contain the literal text of a special token, the application must escape it or the user can inject control tokens. Hugging Face tokenizers treat special-token strings as special by default.

---

## 11. Why tokenizers cause strange model behavior 🔴

Models see token ids, never characters. A lot of "LLM weirdness" comes from this. GPT-2's tokenizer on a few strings (measured with Hugging Face):

| Text | Tokens | Count |
|---|---|:-:|
| `Hello world` | `Hello`, `Ġworld` | 2 |
| `hello world` | `hello`, `Ġworld` | 2 |
| ` Hello` (leading space) | `ĠHello` | 1 |
| `HELLO WORLD` | `HE`, `LL`, `O`, `ĠWORLD` | **4** |
| `unbelievable` | `un`, `bel`, `iev`, `able` | 4 |
| `1234567` | `123`, `45`, `67` | 3 |
| `    return x` (4 spaces) | `Ġ`, `Ġ`, `Ġ`, `Ġreturn`, `Ġx` | 5 |
| `नमस्ते` (Hindi, 6 characters) | 12 byte-level tokens | **12** |

(`Ġ` is how byte-level tokenizers display a space.)

What this explains:

| Behavior | Cause |
|---|---|
| All-caps text costs more and works worse | `HELLO WORLD` splits into fragments |
| Models stumble on counting letters and reversing words | A word is one or a few opaque ids |
| Arithmetic with long numbers is fragile | `1234567` is chopped into arbitrary groups |
| Code with spaces/indentation costs many tokens (GPT-2) | Each space is its own token. Newer tokenizers merge runs of spaces |
| Non-English text is more expensive | Hindi used 12 tokens for 6 characters. Costs and context limits are higher for those languages |
| `" Hello"` and `"Hello"` differ | The leading space belongs to the token |

**Compression of real tokenizers on our held-out Shakespeare slice (50,000 bytes):**

| Tokenizer | Vocabulary | Bytes per token |
|---|:-:|:-:|
| Our BPE, raw bytes | 556 | 1.918 |
| Our BPE, regex split | 556 | 1.866 |
| Hugging Face `tokenizers` BPE, trained on the same 100 KB (556) | 556 | 1.871 |
| **GPT-2** | **50,257** | **3.102** |

The Hugging Face trainer gives almost the same compression as our from-scratch code (1.871 vs 1.866), which is a good check that the implementation is right. GPT-2 compresses much better because its 50,000 merges were learned from a huge corpus.

**Train a tokenizer with the Hugging Face `tokenizers` library (fast, Rust):**

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

tk = Tokenizer(models.BPE())
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=556, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
tk.train_from_iterator([text[:100_000]], trainer)       # about 0.06 s here

enc = tk.encode(held)
print(tk.decode(enc.ids) == held)                       # True
```

Our Python code took 5 to 9 seconds for the same job.

---

## 12. Embeddings: token ids to vectors 🔴

You met embeddings in Week 24. A language model starts with an **embedding table**: a matrix with one row per token.

```python
vocab_size, d = 65, 8
emb = nn.Embedding(vocab_size, d)
ids = torch.tensor([[46, 47, 47]])          # (batch=1, time=3)
print(emb(ids).shape)                       # torch.Size([1, 3, 8])
```

`emb(ids)` just looks up rows. Training adjusts the rows so that tokens used similarly get similar vectors. The shape rule to remember for the whole month:

```text
(B, T) token ids  →  embedding  →  (B, T, C) vectors
B = batch size, T = time (sequence length), C = channels (embedding size)
```

---

## 13. The next-token objective 🔴

Training data is just text. The **label for each position is the next token**, so no human labeling is needed (this is **self-supervised** learning).

```text
tokens:   F   i   r   s   t
inputs:   F   i   r   s        (positions 0..3)
targets:  i   r   s   t        (the same text shifted left by one)
```

One sequence of length T gives **T training examples at once**: predict `i` from `F`, `r` from `Fi`, `s` from `Fir`, and so on. A causal model (Week 26) does all of them in one forward pass.

The loss at each position is **cross-entropy** between the predicted distribution and the true next token (you used it in Week 17):

```text
loss = −log P(correct next token)
```

If the model gives the right token probability 0.5, the loss is 0.69. At probability 0.01 it is 4.6. Average over all positions.

---

## 14. Cross-entropy, bits and perplexity 🔴

| Quantity | Formula | Meaning |
|---|---|---|
| Loss (nats) | mean of −ln p(correct) | What PyTorch's `cross_entropy` reports |
| Bits per token | loss / ln 2 | The same quantity in bits |
| **Perplexity** | `exp(loss)` | The model is as unsure as if choosing uniformly among this many tokens |

**Sanity check:** a model that knows nothing outputs a uniform distribution over the vocabulary. For 65 characters:

```python
print(math.log(65))      # 4.1744   (loss of a clueless model)
print(math.exp(4.1744))  # 65       (perplexity = vocabulary size)
```

At initialization, a correctly built model should start near this loss. If it starts far above (like 20), something is wrong, often too-large initial weights (Week 20).

> **Caution:** perplexity and loss are only comparable between models that use the **same tokenizer and the same test data**. A model with a bigger vocabulary has a larger per-token perplexity, but each token covers more text. To compare tokenizers, use **bits per byte** (or per character).

---

## 15. Baselines: uniform, unigram, bigram counts 🔴

Measure simple models first, so you know what "good" means. Data split: first 90% train, last 10% validation. All losses below are on the validation part.

```python
data = torch.tensor(encode(text))
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
V = len(chars)            # 65
```

**1. Uniform.** Every character equally likely. Loss `ln 65 = 4.1744`, perplexity 65.

**2. Unigram.** Use only how often each character occurs, ignoring context:

```python
counts = torch.bincount(train_data, minlength=V).float() + 1      # +1 smoothing
p_uni = counts / counts.sum()
print(-torch.log(p_uni[val_data]).mean().item())                  # 3.3473
```

**3. Bigram counts.** Predict the next character from **only the current character**. Count every pair in the training data:

```python
N = torch.zeros(V, V)
N.index_put_((train_data[:-1], train_data[1:]), torch.ones(len(train_data) - 1), accumulate=True)
P = (N + 1) / (N + 1).sum(1, keepdim=True)        # each row is a probability distribution (add-one smoothing)

val_nll = -torch.log(P[val_data[:-1], val_data[1:]]).mean().item()
print(val_nll, math.exp(val_nll))                  # 2.4819, 11.96
```

Smoothing (+1) matters. Without it, a pair never seen in training would get probability 0 and a loss of infinity.

What the table learned: after `q`, the next character is `u` with probability **0.898**; the top three are `u`, space and `!`.

| Model | Validation loss (nats) | Perplexity |
|---|:-:|:-:|
| Uniform | 4.1744 | 65 |
| Unigram | 3.3473 | 28.43 |
| **Bigram counts** | **2.4819** | **11.96** |
| Mini-GPT (Week 27) | **1.652** | 5.22 |

Each added piece of context lowers the loss. Your GPT in Week 27 will use up to 64 characters of context and beat the bigram by a wide margin.

---

## 16. A neural bigram model 🔴

The same model as a neural network. The embedding table here has shape `(V, V)`: row `i` holds the **logits** (raw scores) for the next token after token `i`. There is no hidden layer.

```python
class Bigram(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.table = nn.Embedding(V, V)

    def forward(self, idx, targets=None):
        logits = self.table(idx)                              # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
```

`cross_entropy` wants `(N, V)` logits and `(N,)` targets, so we flatten batch and time together with `.view`.

Training:

```python
torch.manual_seed(1337)
m = Bigram(V)
opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
for step in range(5000):
    xb, yb = get_batch(train_data, B=32, T=8)
    _, loss = m(xb, yb)
    opt.zero_grad(); loss.backward(); opt.step()
```

| Measured | Value |
|---|:-:|
| Validation loss before training | 4.7243 |
| Train loss after 5,000 steps | 2.4579 |
| **Validation loss after 5,000 steps** | **2.4822** (perplexity 11.97) |
| Time on CPU | 7 seconds |
| Count-based bigram validation loss | 2.4819 |

The neural model reaches **the same loss as the count table (2.4822 vs 2.4819)**. That is the point: gradient descent on an embedding table recovers the counted statistics. The difference is that the neural version can be extended with more layers and more context, and counting cannot.

Sampling from it:

```text
'\nth rem?\nWe hexpselteredoca meaman youd INAlste grecofurey h fotherere hath thig berelldseaneerilost.\ntho y we w ke RY hees idarthofr nd; my f tsoo we '
```

Looks like English letter patterns (`th`, `hath`, `we`), but with no words or sentences, because each prediction sees only one character. The next two weeks fix this by letting every token look at **all** earlier tokens.

---

## 17. Training batches: `x` and `y` 🔴

```python
def get_batch(data, B=32, T=8):
    ix = torch.randint(len(data) - T - 1, (B,))                 # B random start positions
    x = torch.stack([data[i:i + T] for i in ix])                # (B, T)
    y = torch.stack([data[i + 1:i + T + 1] for i in ix])        # (B, T)  same, shifted by one
    return x, y

xb, yb = get_batch(train_data)
print(xb.shape, yb.shape)        # torch.Size([32, 8]) torch.Size([32, 8])
```

| Name | Meaning |
|---|---|
| `B` (batch size) | Sequences processed in parallel |
| `T` (block size, context length) | Maximum tokens the model sees |
| `x[b, t]` | Input token at position `t` |
| `y[b, t]` | The **correct next token** after `x[b, :t+1]` |

Why `len(data) - T - 1`: the last window needs one extra token for its final target.

**Evaluate with fixed batches.** Training loss on random batches is noisy. For validation, average over many batches drawn with a fixed random seed so numbers are comparable between runs.

---

## 18. Deliverable: tokenizer + bigram repo

Repo `tokenizer-and-bigram/`:

```text
tokenizer-and-bigram/
├── bpe.py            # get_stats, merge, train_bpe, bpe_encode, bpe_decode
├── bigram.py         # count model and neural model, evaluation
├── tests/test_bpe.py # round trip, toy example, unseen characters
├── input.txt         # (or a download script)
└── README.md         # results table, example tokens, what you learned
```

**Checklist**

- [ ] `bpe_decode(bpe_encode(s)) == s` for ASCII, accents and emoji.
- [ ] The toy example `aaabdaaabac` gives the merges in section 6.
- [ ] A held-out compression number (bytes per token) at two or more vocabulary sizes.
- [ ] A comparison to GPT-2's tokenizer on the same text (needs `transformers`).
- [ ] The baseline table: uniform, unigram, count bigram, neural bigram.
- [ ] A short README explaining why the neural bigram equals the count bigram.

**Stretch:** save and load the merges to a file. Add special tokens. Train on a different language and compare bytes per token.

---

## 19. Exercises

1. A text has 1,000 bytes and a tokenizer turns it into 400 tokens. What is the compression in bytes per token?
2. Apply BPE by hand to `abababc`. What are the first two merges and the final sequence? (Break ties by choosing the pair that appears first.)
3. How many bytes is the string `"naïve"` in UTF-8? How many characters?
4. Why can byte-level BPE encode any text but a word-level tokenizer cannot?
5. Why must merges be applied in the order they were learned?
6. What problem does regex pre-tokenization solve?
7. A uniform model over a 50,257-token vocabulary: what are its loss and its perplexity?
8. Your new language model starts with a loss of 25 on a 65-character vocabulary. Name a likely cause.
9. Why does a count-based bigram need smoothing?
10. A model with a 50,000-token vocabulary has perplexity 30 per token. A character-level model has perplexity 5 per character. Which is better?
11. In `get_batch`, what does `y[b, t]` hold for `x[b, t]`?
12. Why does the neural bigram reach almost the same loss as the count table?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | 1000 / 400 = **2.5 bytes per token** |
| 2 | Pair counts: `(a,b)` 3, `(b,a)` 2, `(b,c)` 1. Merge 1: `(a,b)` → `X`: `X X X c`. Merge 2: `(X,X)` appears 2 times (positions 0–1 and 1–2, overlapping; the loop merges left to right) → `Y`: `Y X c`. Final: `Y X c` (3 tokens) |
| 3 | **6 bytes** (`ï` takes 2), **5 characters** |
| 4 | Any text is a sequence of bytes (0–255), and all 256 values are in the starting vocabulary. A word-level vocabulary has no entry for unseen words |
| 5 | A later merge may be built from the result of an earlier one. Replaying out of order gives different (or impossible) results |
| 6 | Without it, merges can cross word boundaries and waste vocabulary on specific phrases |
| 7 | Loss `ln 50257 = 10.82`, perplexity **50,257** |
| 8 | Weights too large at initialization. Logits are too extreme, so the model is confidently wrong. Expected start is about `ln 65 = 4.17` |
| 9 | An unseen pair would get probability 0, so the loss would be infinite. Add-one smoothing gives it a small probability |
| 10 | They are **not comparable** per token. Compare bits per byte, or loss per character, on the same text |
| 11 | The correct next token, which is `x[b, t+1]` (one position later in the data) |
| 12 | With only the current token as input, the best possible prediction is the counted frequencies. Training converges to those counts |

---

## 20. Common mistakes

| Mistake | Fix |
|---|---|
| Comparing perplexity across different tokenizers | Compare bits per byte on the same text |
| Not holding out data when measuring compression | Evaluate on text the tokenizer was not trained on |
| Merges applied out of order when encoding | Always pick the pair with the lowest merge index |
| Decoding bytes with strict UTF-8 | Use `errors="replace"` for model output |
| Forgetting the leading-space convention | `"world"` and `" world"` are different tokens |
| Unsmoothed count models | Add pseudo-counts so no probability is zero |
| Computing the loss on a batch's `(B, T, V)` logits without flattening | `logits.view(-1, V)` and `targets.view(-1)` |
| Training on the whole file and then "validating" on it | Split first. The last 10% for validation |
| Treating the first loss number as a bug when it is near `ln V` | That is correct for an untrained model |
| Letting user text inject special-token strings | Escape or disable special-token parsing for untrusted input |

---

## 21. Self-check

- [ ] I can explain a language model as "probability of the next token".
- [ ] I can describe the text → ids → vectors → logits → text pipeline.
- [ ] I can explain UTF-8 and why byte-level tokenization never fails on input.
- [ ] I implemented BPE training, encoding and decoding, and the round trip is exact.
- [ ] I can explain regex pre-tokenization and what it changes.
- [ ] I can state the vocabulary-size trade-offs.
- [ ] I can name which models use BPE, WordPiece and Unigram/SentencePiece.
- [ ] I can explain why tokenization causes odd behavior with caps, numbers, spaces and other languages.
- [ ] I can compute loss and perplexity, and I know the loss of an untrained model.
- [ ] I built count and neural bigram models and I can explain why they agree.
- [ ] My tokenizer and bigram repo is on GitHub.

### Quick quiz

1. What does a language model output at each step? **A probability distribution over the next token.**
2. What does one BPE merge do? **Replaces the most frequent adjacent pair with a new token.**
3. What is the loss of a model that knows nothing, for vocabulary size V? **ln V.**
4. How do you get the training targets? **Shift the input text by one token.**
5. Why do neural and count bigram models agree? **Both model only the current token, so the optimum is the counted frequencies.**

### 🎥 Parallel learning

- Andrej Karpathy, *Let's build the GPT Tokenizer* (video) and *Let's build GPT: from scratch* (first 30 minutes).
- Karpathy's `minbpe` repo (a reference BPE implementation).
- Hugging Face course, chapter 6 (tokenizers).
- Papers: Sennrich et al. 2016 (BPE for NMT), Kudo & Richardson 2018 (SentencePiece), GPT-2 paper (byte-level BPE).

[⬅ Week 24](../month-06/week-24-embeddings-sequences-and-attention.md) · [Month 7 index](README.md) · [Week 26 ➡](week-26-self-attention.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)
