# Week 28: Decoding and Pretrained Models

[⬅ Week 27](week-27-mini-gpt.md) · [Month 7 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)

> **Goal of this week:** learn how a language model's probabilities become text (**decoding**: greedy, beam search, temperature, top-k, top-p), write your own sampling functions, speed up generation with a **KV cache**, and use real pretrained models through Hugging Face (GPT-2, BERT, T5). You also meet the efficiency ideas behind modern LLMs: grouped-query attention, FlashAttention and scaling laws.
> **Time:** 10–14 hours · **Deliverable:** a decoding strategy comparison notebook.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

**Part A: Decoding**

1. [From probabilities to text](#1-from-probabilities-to-text-)
2. [Temperature](#2-temperature-)
3. [Top-k and top-p (nucleus) sampling](#3-top-k-and-top-p-nucleus-sampling-)
4. [Your own sampling functions](#4-your-own-sampling-functions-)
5. [Comparing strategies on the mini-GPT](#5-comparing-strategies-on-the-mini-gpt-)
6. [Beam search](#6-beam-search-)
7. [Choosing a strategy](#7-choosing-a-strategy-)

**Part B: Making inference fast**

8. [The KV cache](#8-the-kv-cache-)
9. [Multi-query and grouped-query attention](#9-multi-query-and-grouped-query-attention-)
10. [FlashAttention](#10-flashattention-)

**Part C: Pretrained models**

11. [BERT vs GPT vs T5](#11-bert-vs-gpt-vs-t5-)
12. [Hugging Face `transformers`](#12-hugging-face-transformers-)
13. [Running GPT-2](#13-running-gpt-2-)
14. [`generate()` options](#14-generate-options-)
15. [BERT: masked language modeling and contextual embeddings](#15-bert-masked-language-modeling-and-contextual-embeddings-)
16. [How good is a pretrained model on your text?](#16-how-good-is-a-pretrained-model-on-your-text-)
17. [Scaling laws](#17-scaling-laws-)

**Part D: Practice**

18. [Deliverable: decoding comparison notebook](#18-deliverable-decoding-comparison-notebook)
19. [Exercises](#19-exercises)
20. [Common mistakes](#20-common-mistakes)
21. [Self-check](#21-self-check)
22. [Month 7 checkpoint](#22-month-7-checkpoint)

```python
import math, time
import torch
import torch.nn as nn
import torch.nn.functional as F
```

---

# Part A: Decoding

## 1. From probabilities to text 🔴

At every step the model gives a probability for each token. **Decoding** is the rule for choosing one.

| Strategy | Rule | Character |
|---|---|---|
| **Greedy** | Always take the most probable token | Deterministic. Can loop and repeat |
| **Sampling** | Draw a token at random according to its probability | Varied. Can wander into nonsense |
| **Temperature** | Sharpen or flatten the distribution before sampling | Dial between greedy and random |
| **Top-k** | Sample only among the `k` most probable tokens | Cuts the unlikely tail |
| **Top-p (nucleus)** | Sample among the smallest set of tokens whose probabilities add up to `p` | Adapts to how confident the model is |
| **Beam search** | Keep the `b` best partial sequences and extend them all | Finds high-probability sequences. Common in translation |

Decoding does **not** change the model. The same weights can produce dull, repetitive text or creative text, depending on these settings.

---

## 2. Temperature 🔴

Divide the logits by a temperature `T` before the softmax:

```python
probs = F.softmax(logits / T, dim=-1)
```

| `T` | Effect |
|:-:|---|
| `T → 0` | Approaches greedy (the top token gets all the probability) |
| `T = 1` | The model's own distribution |
| `T > 1` | Flatter. More random and more surprising |

With example logits `[2.0, 1.0, 0.5, 0.2, -1.0]`:

| Setting | Probabilities of the 5 tokens |
|---|---|
| `T = 0.5` | 0.823, 0.111, 0.041, 0.022, 0.002 |
| `T = 1.0` | 0.554, 0.204, 0.124, 0.092, 0.028 |
| `T = 2.0` | 0.369, 0.224, 0.174, 0.150, 0.082 |

Lower temperature piles probability onto the top token. Higher temperature spreads it out. Temperature 0 is usually implemented as a plain `argmax`, because dividing by 0 is undefined.

---

## 3. Top-k and top-p (nucleus) sampling 🔴

Even with a good model, the **tail** of the distribution (thousands of tokens each with a tiny probability) adds up. Sampling from it now and then produces a nonsense token that derails the sentence. Truncating the tail fixes this.

**Top-k:** keep the `k` highest logits, set the rest to `−inf`, renormalize. Example with `k = 2`: probabilities `[0.731, 0.269, 0, 0, 0]`.

**Top-p:** sort tokens by probability, keep the smallest group whose total probability reaches `p`. Example with `p = 0.8` on the base distribution (0.554, 0.204, 0.124, 0.092, 0.028):

```text
cumulative: 0.554 → 0.758 → 0.882 (reaches 0.8 here) → stop
keep the first three tokens, renormalize: [0.629, 0.231, 0.140, 0, 0]
```

With `p = 0.5`, only the top token is needed (0.554 > 0.5), so the result is `[1.0, 0, 0, 0, 0]`.

| | Top-k | Top-p |
|---|---|---|
| Size of the kept set | Fixed `k` | **Varies**: few tokens when the model is confident, many when it is unsure |
| Weakness | Too many options when the model is sure, too few when it is unsure | Needs `p` tuned |

Typical defaults: `top_p` 0.9 to 0.95, `top_k` 40 to 50, `temperature` 0.7 to 1.0 for general text. Low temperature (0 to 0.3) for code, extraction and factual tasks. They can be combined (apply temperature, then top-k, then top-p).

---

## 4. Your own sampling functions 🔴

```python
def filter_logits(logits, temperature=1.0, top_k=None, top_p=None):
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < v[..., [-1]], float("-inf"))
    if top_p is not None:
        sorted_logits, idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        remove = probs.cumsum(-1) - probs > top_p           # tokens that are already "past" p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return logits

def sample_next(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)                # greedy
    probs = F.softmax(filter_logits(logits, temperature, top_k, top_p), dim=-1)
    return torch.multinomial(probs, 1, generator=generator)
```

The line `cumsum - probs > top_p` removes a token only if the tokens **before** it already reached `p`. It guarantees the top token always stays, even if its own probability exceeds `p`.

Test it on the example logits:

```python
lg = torch.tensor([2.0, 1.0, 0.5, 0.2, -1.0])
print(F.softmax(filter_logits(lg, top_k=2), -1))     # [0.731, 0.269, 0, 0, 0]
print(F.softmax(filter_logits(lg, top_p=0.8), -1))   # [0.629, 0.231, 0.140, 0, 0]
print(F.softmax(filter_logits(lg, top_p=0.5), -1))   # [1, 0, 0, 0, 0]
print(sample_next(lg, temperature=0))                # tensor([0])
```

All four match the hand calculations above. And sampling at `T = 1` should reproduce the probabilities. Over 10,000 draws, the measured frequencies were:

| Token | 0 | 1 | 2 | 3 | 4 |
|---|:-:|:-:|:-:|:-:|:-:|
| True probability | 0.554 | 0.204 | 0.124 | 0.092 | 0.028 |
| Observed frequency | 0.556 | 0.200 | 0.124 | 0.092 | 0.028 |

---

## 5. Comparing strategies on the mini-GPT 🔴

We load the Week 27 character model and generate **400 characters** from the prompt `ROMEO:\n` with the same random seed, using each strategy. Two simple measurements per text:

| Metric | Meaning |
|---|---|
| **Real-word rate** | Fraction of the lowercase words in the output that appear in the training text. Higher means fewer invented words |
| **Distinct 3-grams** | Fraction of word 3-grams that are unique. Low means repetitive |
| **Average log-probability** | How likely the model thought its own output was (closer to 0 = more likely) |

| Strategy | Real-word rate | Distinct 3-grams | Avg log-prob per char |
|---|:-:|:-:|:-:|
| Greedy | **0.987** | **0.13** | **−0.734** |
| Temperature 0.5 | 0.919 | 1.00 | −1.082 |
| Temperature 1.0 | 0.905 | 1.00 | −1.417 |
| Temperature 1.5 | **0.551** | 1.00 | **−2.312** |
| Top-k 5 | 0.919 | 1.00 | −1.208 |
| Top-p 0.9 | 0.914 | 1.00 | −1.261 |

Starts of the actual outputs:

```text
greedy   'I will not the country of the country of the country,\nAnd the country of the country of the country of the country,\n...'
T = 0.5  'Therefore is with the dead of man and from strength\nAs with the bear chast of blood lies and him.\n\nMOPTA:\nThe well do ...'
T = 1.0  "Thou must know sell I do thee hang,\nAnd gelse than of thy hounty here hath think\nAnd so says him; that's your wakes ..."
T = 1.5  "thore his kind sell WaoHam nexhamb,\nNdwardlet, greep upon his tweetre hath Doth behell!\nThese impst.\n-Boy's reign, Ramecoseo ..."
top-k 5  'Thou have the honest to hanged and and the strenge\nThat is thou where hath thin to his son,\nBut the head the deads and to my crifles the shame ...'
top-p 0.9 'Thou must these not is off me hand,\nNow here from commend his to here his deaths\nAnd so says him.\n\nMOPSA:\nTo you be man. ...'
```

What this shows:

1. **Greedy is the most "likely" and the worst text.** It has the best real-word rate (0.987) and log-probability, but only 13% distinct 3-grams. It fell into the loop "the country of the country of...". Maximizing probability is not the same as writing well.
2. **High temperature breaks the text.** At `T = 1.5` only 55% of the words are real, and the output is mostly invented strings.
3. **Moderate settings (T 0.5 to 1, top-k, top-p) balance** variety and validity. The metric differences between them are small here, so judge by reading, and use more than one sample.
4. **Top-k and top-p** give a similar word quality to `T = 0.5` while staying random. They help most with large vocabularies, where the tail is long.

These are single samples from a tiny model with one seed, so treat the numbers as an illustration. A proper comparison would use many prompts and seeds.

---

## 6. Beam search 🟡

Instead of one path, keep the `b` highest-scoring partial sequences (the **beam**). At each step, extend each by every candidate token, score them by **total log-probability**, and keep the best `b`.

```python
@torch.no_grad()
def beam_search(model, idx, n, beam=5):
    beams = [(0.0, idx)]                                         # (score, token sequence)
    for _ in range(n):
        cand = []
        for score, seq in beams:
            logp = F.log_softmax(model(seq[:, -block_size:])[0][0, -1], -1)
            top = torch.topk(logp, beam)
            for lp, t in zip(top.values.tolist(), top.indices.tolist()):
                cand.append((score + lp, torch.cat([seq, torch.tensor([[t]])], 1)))
        beams = sorted(cand, key=lambda c: c[0], reverse=True)[:beam]
    return beams[0]
```

On the mini-GPT, 40 characters from `ROMEO:\n`:

| Method | Total log-prob | Text |
|---|:-:|---|
| Greedy | −30.032 | `I will not the country of the country of` |
| Beam search (5) | **−29.870** | `Thou hast been that shall been thou have` |

Beam search found a sequence with a higher total probability than greedy (−29.87 vs −30.03), and a different text. The gain is small here.

| | Good for | Weak for |
|---|---|---|
| Beam search | Translation, summarization, speech recognition: tasks with one "right" answer | **Open-ended generation**: beams tend to be bland and repetitive. Cost grows with the beam size |

In Hugging Face, `num_beams=5` turns it on. Adding `no_repeat_ngram_size=2` blocks repeated phrases, a common fix.

---

## 7. Choosing a strategy 🔴

| Task | Setting |
|---|---|
| Code, math, structured output, extraction | Temperature 0 to 0.3 (greedy or nearly) |
| Question answering from documents (RAG, Month 8) | Low temperature |
| Chat and general writing | Temperature 0.7 to 1.0, top-p 0.9 to 0.95 |
| Creative writing, brainstorming | Temperature 1.0 or higher, top-p 0.95 |
| Translation, summarization (seq2seq models) | Beam search (4 to 5 beams) |
| Need the same answer every time | Temperature 0 (and a fixed seed if sampling) |

Two more tools: **repetition penalty** (lowers the probability of already-used tokens) and **stop sequences** (stop when a certain string appears). Both are options in most APIs.

---

# Part B: Making inference fast

## 8. The KV cache 🔴

Generating token `t + 1` needs attention over all `t` earlier tokens. A naive loop **recomputes** every earlier token's keys and values at every step, repeating the same work. But under a causal mask, the keys and values of earlier tokens **never change**. So store them (the **KV cache**), and at each step compute only the new token's `q`, `k`, `v`.

```text
without cache: step t processes all t tokens      → total work grows like T²
with cache:    step t processes 1 new token       → total work grows like T (attention reads the cache)
```

A working implementation for the Week 27 model:

```python
@torch.no_grad()
def forward_with_cache(m, idx, cache, start_pos):
    B, T = idx.shape
    x = m.tok_emb(idx) + m.pos_emb(torch.arange(start_pos, start_pos + T))
    new_cache = []
    for blk, layer_cache in zip(m.blocks, cache):
        a = blk.attn
        h = blk.ln1(x); C = h.size(-1)
        q, k, v = a.qkv(h).split(C, dim=2)
        q, k, v = [t.view(B, T, a.n_head, C // a.n_head).transpose(1, 2) for t in (q, k, v)]
        if layer_cache is not None:                             # append to the stored keys and values
            k = torch.cat([layer_cache[0], k], dim=2)
            v = torch.cat([layer_cache[1], v], dim=2)
        new_cache.append((k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=layer_cache is None)
        x = x + a.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        x = x + blk.mlp(blk.ln2(x))
    return m.lm_head(m.ln_f(x)), new_cache
```

Two details: the first call (the **prefill**, whole prompt, no cache yet) needs the causal mask. Later calls feed one token, which may look at the whole cache, so no mask is needed. And the position embedding must use the true position `start_pos`.

```python
@torch.no_grad()
def gen_cache(m, idx, n):
    logits, cache = forward_with_cache(m, idx, [None] * len(m.blocks), 0)      # prefill
    for _ in range(n):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        pos = idx.size(1)
        idx = torch.cat([idx, nxt], 1)
        logits, cache = forward_with_cache(m, nxt, cache, pos)                  # one token at a time
    return idx
```

**Checks (greedy decoding of 50 tokens with the trained mini-GPT):**

| Check | Result |
|---|:-:|
| Cached and uncached produce the **same tokens** | True |
| Largest difference in the logits | 3.8e-06 (rounding) |
| Shape of the layer-0 cached keys after 57 tokens | `(1, 4, 57, 32)` = (batch, heads, tokens, head size) |

**Speed** (a random-weights model with 4 layers, 8 heads, `C = 256`, context 1,024, greedy, on CPU):

| Tokens generated | Without cache | With cache | Speed-up | Same output |
|:-:|:-:|:-:|:-:|:-:|
| 200 | 0.84 s | 0.21 s | **4.0×** | Yes |
| 500 | 4.79 s | 0.64 s | **7.5×** | Yes |

The longer the generation, the bigger the gain (the no-cache cost grows faster). Hugging Face `generate()` uses a cache by default (`use_cache=True`).

### The cost: memory

The cache stores `2 × layers × kv_heads × head_dim × tokens × bytes` per sequence. Using published model shapes (16-bit values):

| Model | Cache per token | At context length |
|---|:-:|:-:|
| Llama-2-7B style (32 layers, 32 KV heads, head size 128) | 512 KiB | 4,096 tokens: **2.0 GiB** per sequence |
| Llama-3-8B style (32 layers, **8** KV heads, head size 128) | 128 KiB | 8,192 tokens: **1.0 GiB** per sequence |

For a server handling many users, the KV cache (not the weights) often limits how many requests fit on a GPU. That motivates the next section.

---

## 9. Multi-query and grouped-query attention 🟡

The cache size depends on the number of **KV heads**. Standard multi-head attention has as many KV heads as query heads. Cheaper variants share them:

| Variant | Query heads | KV heads | Cache size |
|---|:-:|:-:|:-:|
| **MHA** (multi-head, our model) | `h` | `h` | 1× |
| **MQA** (multi-query) | `h` | 1 | `1/h` |
| **GQA** (grouped-query) | `h` | `g` (for example 8) | `g/h` |

In GQA, groups of query heads share one key/value head. Llama 3 uses 32 query heads and 8 KV heads, a 4× smaller cache than full multi-head. Quality is close to full MHA.

Equivalent to repeating each KV head for its group of query heads. Checked with 8 query heads and 2 KV heads:

```python
q = torch.randn(1, 8, 6, 16); k = torch.randn(1, 2, 6, 16); v = torch.randn(1, 2, 6, 16)
y1 = F.scaled_dot_product_attention(q, k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1), is_causal=True)
y2 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
print((y1 - y2).abs().max())       # 0.0
```

---

## 10. FlashAttention 🟢

Naive attention writes the full `T × T` matrix to GPU memory (Week 26: 64 GiB per head for 131,072 tokens). The speed limit on a GPU is usually **moving data**, not arithmetic.

**FlashAttention** computes exact attention in small tiles that fit in fast on-chip memory, using an "online" softmax. It never stores the full matrix. The result is the same numbers, with memory that grows with `T` instead of `T²`, and much faster runs.

You get it for free: `F.scaled_dot_product_attention` (used in Week 27) picks a FlashAttention kernel when your GPU and data type allow. FlashAttention was **not run** for these notes (it needs a supported GPU), so treat this section as explanation, not a measurement.

---

# Part C: Pretrained models

## 11. BERT vs GPT vs T5 🔴

| | **GPT** | **BERT** | **T5** |
|---|---|---|---|
| Type | Decoder-only | Encoder-only | Encoder–decoder |
| Attention | Causal | Bidirectional | Bidirectional encoder, causal decoder |
| Pretraining | Predict the next token | Predict **masked** tokens (and, originally, next-sentence) | "Span corruption": fill in masked spans, text to text |
| Tokenizer | Byte-level BPE | WordPiece | SentencePiece (Unigram) |
| Output | Text, token by token | A vector per token | Text |
| Typical uses | Chat, generation, code | Classification, embeddings, search, NER | Translation, summarization, any text to text |

Sizes from the Hugging Face model definitions (checked by building them with random weights):

| Model | Layers | Heads | Hidden size | Max positions | Parameters |
|---|:-:|:-:|:-:|:-:|:-:|
| GPT-2 small | 12 | 12 | 768 | 1,024 | **124,439,808** |
| BERT-base uncased | 12 | 12 | 768 | 512 | **109,482,240** |
| T5-small | — | — | — | — | **60,506,624** |

The tokenizers (Week 25, sections 9 and 11) are different for each, as the Week 25 table showed. Always load the tokenizer that matches the model.

---

## 12. Hugging Face `transformers` 🔴

```bash
pip install transformers
```

The version used to check these notes was `transformers` 5.27.1 with `tokenizers` 0.23.3.

| Class | Use |
|---|---|
| `AutoTokenizer` | Load the right tokenizer for a model name |
| `AutoModelForCausalLM` | GPT-style language model (next-token logits) |
| `AutoModelForMaskedLM` | BERT-style model (fill in `[MASK]`) |
| `AutoModel` | The bare network, outputs hidden states |
| `pipeline(task, ...)` | One-line usage for common tasks |
| `model.generate(...)` | Decoding (greedy, beam, sampling) |

Models are downloaded once from the Hugging Face Hub and cached on your disk (GPT-2 is about 0.5 GB). Pass `use_safetensors=True` to refuse the older pickle format. A checkpoint saved with Python's pickle can run **arbitrary code when loaded**, which is why recent PyTorch versions block it by default (`weights_only=True`). While preparing these notes, one tiny test model failed to load for exactly this reason, and we simply switched to a model in the safe format instead of turning the check off.

**Security habit:** only load models from sources you trust, prefer `safetensors`, and never set `trust_remote_code=True` unless you have read the code.

---

## 13. Running GPT-2 🔴

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2", use_safetensors=True)
model.eval()

inp = tok("Hello, my name is", return_tensors="pt")
print(inp["input_ids"])                    # tensor([[15496, 11, 616, 1438, 318]])
with torch.no_grad():
    logits = model(**inp).logits
print(logits.shape)                        # torch.Size([1, 5, 50257])   (batch, tokens, vocabulary)
```

This is the same shape rule as your mini-GPT: one row of scores per input position, and only the **last** row predicts the next token. Its top five predictions:

```python
probs = F.softmax(logits[0, -1], -1)
top = probs.topk(5)
print([(tok.decode(i), round(p, 3)) for p, i in zip(top.values.tolist(), top.indices.tolist())])
# [(' John', 0.01), (' K', 0.008), (' J', 0.008), (' Michael', 0.007), (' L', 0.007)]
```

After "my name is", the model has no idea of the name: the best guess gets only 1% probability, and names with a leading space (` John`) dominate. A model is a probability distribution, not a lookup of facts.

---

## 14. `generate()` options 🔴

```python
kw = dict(max_new_tokens=30, pad_token_id=tok.eos_token_id)

greedy = model.generate(**inp, do_sample=False, **kw)
beam   = model.generate(**inp, num_beams=5, do_sample=False, no_repeat_ngram_size=2, **kw)
torch.manual_seed(0)
sample = model.generate(**inp, do_sample=True, temperature=0.8, top_k=50, top_p=0.9, **kw)
hot    = model.generate(**inp, do_sample=True, temperature=1.5, **kw)
print(tok.decode(greedy[0]))
```

Outputs from the checked run. The `generate` output includes the prompt: the greedy result had shape `(1, 35)`, which is 5 prompt tokens plus 30 new ones.

| Setting | Output |
|---|---|
| Greedy | `Hello, my name is John. I'm a writer, and I'm a writer. I'm a writer. I'm a writer. I'm a writer. I'm` |
| Beam 5, no repeated 2-grams | `Hello, my name is John, and I am a member of the Church of Jesus Christ of Latter-day Saints.\n\nI have been a Mormon since I was a` |
| Sampling (T 0.8, top-k 50, top-p 0.9) | `Hello, my name is Gwynn. I've been in business for about 10 years now, and I've been making friends with many of my colleagues and I've even` |
| Sampling, T 1.5 | `Hello, my name is Gervender. You guys might say "why have I just been called the 'King'?" Now don't be that person, so far.` |

The same behavior as in your mini-GPT: **greedy loops** ("I'm a writer" four times), sampling gives varied but sometimes odd text, and the hot setting produces stranger text. Note too that the model **invents** a biography ("business for 10 years", "Mormon since I was a..."). It is generating plausible text, not recalling facts about anyone. That is the root of hallucination (Month 9).

`pipeline` wraps the same thing:

```python
from transformers import pipeline
gen = pipeline("text-generation", model=model, tokenizer=tok)
print(gen("Hello", max_new_tokens=5, do_sample=False)[0]["generated_text"])
```

### The KV cache in Hugging Face

```python
out = model(**inp, use_cache=True)
cache = out.past_key_values
print(type(cache).__name__, cache.layers[0].keys.shape)   # DynamicCache  torch.Size([1, 12, 5, 64])
```

The cached keys have the same layout as in section 8: `(batch 1, 12 heads, 5 tokens, head size 64)`. (The attribute names of the cache object have changed between `transformers` versions, so check the documentation of the version you use.)

---

## 15. BERT: masked language modeling and contextual embeddings 🔴

BERT reads the whole sentence in both directions and predicts a hidden word:

```python
from transformers import AutoTokenizer, AutoModelForMaskedLM, pipeline

bt = AutoTokenizer.from_pretrained("bert-base-uncased")
bm = AutoModelForMaskedLM.from_pretrained("bert-base-uncased", use_safetensors=True).eval()
fm = pipeline("fill-mask", model=bm, tokenizer=bt)

for r in fm("The capital of France is [MASK].")[:5]:
    print(r["token_str"], round(r["score"], 3))
```

| Prompt | Top predictions |
|---|---|
| `The capital of France is [MASK].` | **paris 0.417**, lille 0.071, lyon 0.063, marseille 0.044, tours 0.030 |
| `She went to the [MASK] to buy some bread.` | **market 0.719**, bakery 0.061, store 0.058, kitchen 0.056, shop 0.017 |

The first answer is right but only 42% sure, and the other candidates are French cities, so it learned "a French place name". The second prompt shows how context matters: "buy some bread" pushes toward shops, and `market` wins, not necessarily the best word.

### Contextual embeddings (the fix for Week 24's "bank" problem)

Week 24 said static embeddings give one vector per word. BERT gives a **different vector for each use**:

```python
e1 = bt("The bank of the river", return_tensors="pt")
e2 = bt("The bank approved my loan", return_tensors="pt")
with torch.no_grad():
    h1 = bm.bert(**e1).last_hidden_state[0, 2]      # position 2 is the token "bank"
    h2 = bm.bert(**e2).last_hidden_state[0, 2]
print(h1.shape, F.cosine_similarity(h1, h2, dim=0))   # torch.Size([768])  0.532
```

The same word `bank` gets two different 768-number vectors, with a cosine similarity of only **0.532** between them. The vector changes with the sentence, as it should. (A single static vector would have a similarity of exactly 1.0.) These contextual vectors are the basis for semantic search and RAG in Month 8.

---

## 16. How good is a pretrained model on your text? 🟡

We can compare the pretrained GPT-2 with our small Shakespeare model on the same kind of text. Per-token perplexities are **not** comparable across tokenizers (Week 25), so convert to **nats per character**:

```python
snippet = text[1_020_000:1_022_500]                       # 2,500 characters of Shakespeare
ids = tok(snippet, return_tensors="pt")["input_ids"]
with torch.no_grad():
    loss = model(ids, labels=ids).loss.item()             # mean loss per token
nats_per_char = loss * (ids.size(1) - 1) / len(snippet)
```

| Model | Loss per character (nats) |
|---|:-:|
| Mini-GPT (0.8 M parameters, trained 6 minutes on Shakespeare) | 1.652 (validation estimate) |
| **GPT-2 small (124 M parameters, never fine-tuned on this file)** | **1.332** (one 2,500-character snippet: 793 tokens, 4.203 nats/token, perplexity 66.9 per token) |

A general-purpose pretrained model **that has never been trained on this file** beats our specialized model, because it saw far more text and has far more capacity and context. Fine-tuning GPT-2 on Shakespeare would improve it further. This is the idea behind transfer learning for language models (Month 9).

Caveats: one short snippet, and our estimate comes from random validation windows, so the numbers are rough. GPT-2's training data may include some Shakespeare.

---

## 17. Scaling laws 🟡

Researchers found that language-model loss falls **smoothly and predictably** as you increase parameters `N`, training tokens `D` and compute `C`.

| Idea | Statement |
|---|---|
| Power laws (Kaplan et al., 2020) | Loss decreases as a power of `N`, `D` and compute, over many orders of magnitude |
| Compute estimate | Training FLOPs ≈ `6 × N × D` |
| **Chinchilla** (Hoffmann et al., 2022) | For a fixed compute budget, parameters and tokens should grow **together**: roughly **20 tokens per parameter** |
| Inference-aware training | Many modern models train on **far more** tokens than 20 per parameter, because a smaller model trained longer is cheaper to serve |

Worked numbers:

| Model | Parameters `N` | Tokens `D` | Tokens per parameter | `6ND` FLOPs |
|---|:-:|:-:|:-:|:-:|
| Our mini-GPT (Week 27 run) | 809,856 | 6,144,000 | **7.6** | 3.0 × 10¹³ |
| Chinchilla-optimal for `N = 809,856` | 809,856 | about 16.2 M | 20 | about 7.9 × 10¹³ |
| A 1-billion-parameter model, Chinchilla-optimal | 1 × 10⁹ | 20 × 10⁹ | 20 | **1.2 × 10²⁰** |

Our mini-GPT saw 7.6 tokens per parameter, less than the roughly 20 that the rule suggests, so training longer would likely have helped (while the train/validation gap in Week 27 shows data repetition starting to matter: the file is only 1 MB). The 20-per-parameter rule is an approximation from specific experiments. Use it as a rough guide.

---

# Part D: Practice

## 18. Deliverable: decoding comparison notebook

A notebook, `decoding_comparison.ipynb`, with these parts:

| Part | Content |
|---|---|
| 1 | Your own `filter_logits` and `sample_next`, tested on the 5-logit example (match section 3 by hand) |
| 2 | Temperature sweep (0.3, 0.7, 1.0, 1.5) on your mini-GPT. For each, 5 samples and a metric (real-word rate, distinct n-grams) |
| 3 | Top-k and top-p sweep. Plot the number of tokens kept by top-p at each step |
| 4 | Beam search vs greedy, with total log-probabilities |
| 5 | KV cache: show identical outputs and a timing table |
| 6 | GPT-2 through Hugging Face with the same prompts and settings. Compare behavior to your mini-GPT |
| 7 | BERT fill-mask and the contextual "bank" similarity |
| 8 | A written conclusion: which setting for which task, and why |

**Checklist**

- [ ] Sampling functions reproduce the hand-calculated probabilities.
- [ ] Observed sampling frequencies match the probabilities.
- [ ] Greedy repetition is shown and explained.
- [ ] A fixed seed and the settings are recorded for every sample.
- [ ] Cached and uncached outputs are identical (assert it).
- [ ] The tokenizer and the model match.
- [ ] No `trust_remote_code=True` and no unsafe pickle loads.

**Stretch:** add repetition penalty. Implement beam search with a length normalization. Try GPT-2 medium. Fine-tune GPT-2 on a small text for a few steps and compare the loss per character with section 16.

---

## 19. Exercises

1. Logits `[3, 1, 0]`. Compute the softmax probabilities at `T = 1`. (Use `e³ ≈ 20.09`, `e¹ ≈ 2.72`, `e⁰ = 1`.)
2. For the same logits at `T = 2`, are the probabilities flatter or sharper? Why?
3. Probabilities `[0.5, 0.3, 0.15, 0.05]`. Which tokens does top-p with `p = 0.7` keep? With `p = 0.9`?
4. Why can greedy decoding loop forever?
5. Why is beam search a poor choice for open-ended creative writing?
6. Why do cached keys and values never need recomputing under a causal mask?
7. A model has 24 layers, 16 KV heads, head size 64. How many bytes of KV cache per token in 16-bit (2 bytes) precision?
8. The same model with GQA at 4 KV heads. What is the cache size now, as a fraction?
9. Why must you use the matching tokenizer for a model?
10. BERT's vector for "bank" in two sentences has a cosine similarity of 0.53. What does that tell you compared with Word2Vec?
11. GPT-2 gives the next name after "my name is" only 1% for the top guess. Is the model broken?
12. A model has 10 billion parameters. By the 20-tokens-per-parameter rule, how many training tokens, and about how many FLOPs (`6ND`)?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | Sum = 20.09 + 2.72 + 1 = 23.81. Probabilities **0.844, 0.114, 0.042** |
| 2 | **Flatter.** Dividing by a larger temperature shrinks the gaps between logits |
| 3 | `p = 0.7`: cumulative 0.5, then 0.8 reaches 0.7, so keep **the first two** (0.5 and 0.3). `p = 0.9`: 0.5, 0.8, 0.95 reaches 0.9, so keep **the first three** |
| 4 | The context after a repetition makes the same repetition most likely again. With no randomness, nothing breaks the cycle |
| 5 | Beam search favors high-probability, "safe" continuations, giving bland, repetitive text. Creative text benefits from variety |
| 6 | Token `i` only attends to tokens `≤ i`, and those tokens' inputs never change as more tokens are added, so their keys and values stay the same |
| 7 | `2 × 24 × 16 × 64 × 2 = 98,304 bytes` (96 KiB) |
| 8 | `4/16 = 1/4`: **24 KiB** per token |
| 9 | The model learned embeddings for that tokenizer's ids. A different tokenizer maps text to different ids, giving garbage |
| 10 | Word2Vec would give exactly 1.0 (one vector per word). BERT's vector depends on the sentence, which is the improvement |
| 11 | No. There are thousands of plausible names, so the probability spreads over many. A calibrated model should be unsure here |
| 12 | `D = 200 × 10⁹ = 2 × 10¹¹` tokens. `6 × 10¹⁰ × 2 × 10¹¹ = 1.2 × 10²²` FLOPs |

---

## 20. Common mistakes

| Mistake | Fix |
|---|---|
| Judging a model by one sample | Use several prompts and seeds |
| Using greedy for open-ended text | Sample with temperature and top-p |
| Temperature exactly 0 inside the softmax | Special-case it as `argmax` |
| Using the wrong tokenizer for a model | Load both from the same name with `Auto*` classes |
| Forgetting `model.eval()` and `torch.no_grad()` | Dropout stays on and memory use grows |
| Forgetting that `generate` output includes the prompt | Slice off `output[0][input_len:]` |
| Passing `pad_token_id` as nothing (GPT-2 has no pad token) | Use `pad_token_id=tok.eos_token_id` |
| Comparing per-token perplexity across tokenizers | Compare nats or bits per character (or byte) |
| Loading unknown pickle checkpoints | Prefer `safetensors`. Do not disable `weights_only` for untrusted files |
| `trust_remote_code=True` without reading the code | Read it first, or avoid it |
| Treating generated facts as true | The model produces plausible text. Verify claims (RAG and evaluation in Months 8 and 9) |
| Wrong position in cached decoding | Use the true position (`start_pos`) for the new token |

---

## 21. Self-check

- [ ] I can explain greedy, sampling, temperature, top-k, top-p and beam search.
- [ ] I wrote top-k and top-p functions and tested them by hand.
- [ ] I can pick decoding settings for code, chat and translation.
- [ ] I can explain the KV cache, implement it, and show it matches uncached output.
- [ ] I can compute the cache size and explain why GQA shrinks it.
- [ ] I can explain in a few words what FlashAttention does.
- [ ] I can compare BERT, GPT and T5 (attention, objective, uses).
- [ ] I ran GPT-2 and BERT with Hugging Face and understand the output shapes.
- [ ] I can explain contextual vs static embeddings with the "bank" example.
- [ ] I can state the scaling-law rules and do the `6ND` arithmetic.
- [ ] I follow safe model-loading habits.
- [ ] My decoding notebook is on GitHub.

### Quick quiz

1. What does lowering the temperature do? **Sharpens the distribution toward the top token.**
2. How is top-p different from top-k? **Top-p keeps a variable number of tokens (until their probability reaches `p`).**
3. Why does a KV cache speed up generation? **Earlier tokens' keys and values are reused instead of recomputed.**
4. What is GQA for? **Smaller KV cache by sharing key/value heads among groups of query heads.**
5. What is BERT trained to do? **Predict masked tokens using context from both sides.**

### 🎥 Parallel learning

- Hugging Face LLM / NLP course (chapters on transformers, tokenizers and `generate`).
- Hugging Face blog: *How to generate text* (decoding methods).
- Holtzman et al., *The Curious Case of Neural Text Degeneration* (nucleus sampling).
- Papers: BERT (2018), GPT-2 (2019), T5 (2019), Chinchilla (2022), GQA (2023), FlashAttention (2022).
- Andrej Karpathy, *Let's reproduce GPT-2 (124M)*.

---

## 22. Month 7 checkpoint

You are ready for Month 8 (LLM applications: prompting, APIs, embeddings and RAG) when you can do the following without notes:

- [ ] Train a BPE tokenizer and explain how it differs from character tokens.
- [ ] Write multi-head causal self-attention and explain every tensor shape.
- [ ] Explain why attention needs position information, and name three ways to supply it.
- [ ] Build and train a GPT with residuals and LayerNorm, and count its parameters.
- [ ] Explain greedy, sampling, temperature, top-k, top-p and beam search, and write the sampling code.
- [ ] Explain the KV cache and why it matters in production.
- [ ] Load GPT-2 and BERT with Hugging Face and explain the difference between them.

> 🏁 **Checkpoint from the plan:** explain every line of your own GPT, including the tensor shapes at each step.

### Not run for these notes

- **FlashAttention kernels** (need a supported GPU).
- Loading **real T5 weights** and **Llama-family models** (large downloads). The T5 tokenizer was run, and T5-small's size was counted from its config with random weights.
- KV-cache sizes for Llama models use their published architecture numbers and were calculated, not measured on real models.

[⬅ Week 27](week-27-mini-gpt.md) · [Month 7 index](README.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md) · [Month 8 ➡](../month-08/README.md)
