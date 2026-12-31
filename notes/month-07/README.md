# 🔧 Month 7: Transformers from Scratch

[📅 Back to the 14-month plan](../../AI-Learning-Plan-14-Months.md) · [🗺️ Roadmap](../../AI-Learning-Roadmap.md) · [⬅ Month 6 notes](../month-06/README.md)

> Deep study notes for Weeks 25–28. You turn text into tokens and build a BPE tokenizer, implement self-attention and multi-head attention, assemble and train a decoder-only GPT on Shakespeare, then learn how generation works (sampling, beam search, KV cache) and use pretrained GPT-2 and BERT through Hugging Face.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📚 Weekly notes

| Week | Notes | Main topics | Deliverable |
|:---:|---|---|---|
| **25** | [Tokenization and Language Modeling](week-25-tokenization-and-language-modeling.md) | Characters, bytes and UTF-8, BPE from scratch, regex pre-tokenization, WordPiece, Unigram, SentencePiece, special tokens, tokenizer quirks, next-token objective, cross-entropy, perplexity, count and neural bigram models | Tokenizer + bigram model repo |
| **26** | [Self-Attention](week-26-self-attention.md) | Queries, keys, values, scaled dot-product attention, why divide by √d, causal masking, multi-head attention from scratch, shape tracing, parameter count, sinusoidal positions, RoPE, cross-attention, T² cost | `attention.py` with shape and mask tests |
| **27** | [Build and Train a Mini-GPT](week-27-mini-gpt.md) | Feed-forward block, residuals, LayerNorm, RMSNorm, pre-norm, GPT class, weight tying, parameter count, training loop, generation, ablations, decoder-only vs encoder-only vs encoder–decoder | `mini_gpt` repo with train and sample scripts |
| **28** | [Decoding and Pretrained Models](week-28-decoding-and-pretrained-models.md) | Greedy, temperature, top-k, top-p, beam search, KV cache, GQA, FlashAttention, BERT vs GPT vs T5, Hugging Face, `generate()`, fill-mask, contextual embeddings, scaling laws | Decoding strategy comparison notebook |

---

## 🗓️ Suggested weekly schedule

| Day | What to do |
|---|---|
| Mon – Thu | Read a section, then type and run its code. Do not copy and paste: typing is how the shapes stick |
| Fri – Sat | Build the deliverable. Week 27 trains for several minutes on a CPU (a free GPU on Colab or Kaggle is much faster) |
| Sun | Self-check and quiz. Push to GitHub |

## 🔗 How the weeks connect

```text
Week 25  tokens + next-token objective   text → ids; baselines to beat (bigram loss 2.48)
   ↓
Week 26  self-attention                  every token reads earlier tokens; masks and positions
   ↓
Week 27  mini-GPT                        attention + MLP + residuals + LayerNorm; trained loss 1.65
   ↓
Week 28  decoding + pretrained models    turn probabilities into text; GPT-2 and BERT; KV cache
   ↓
Month 8: using LLMs (prompting, APIs, embeddings, RAG)
```

## 📈 Results you will reproduce

| Model (character-level Shakespeare, validation loss in nats) | Loss | Perplexity |
|---|:-:|:-:|
| Uniform guess | 4.17 | 65 |
| Unigram | 3.35 | 28.4 |
| Bigram (counts, or neural: both give the same) | 2.48 | 11.96 |
| **Mini-GPT (0.81 M parameters, 3,000 steps, 6 minutes on a CPU)** | **1.65** | **5.22** |

Other measured results in the notes: BPE with 300 merges compresses held-out text to 1.87 to 1.92 bytes per token (GPT-2's 50,257-token vocabulary gets 3.10). Our attention matches PyTorch's within `1e-7`. RoPE scores depend only on relative offset. Removing residual connections leaves the model stuck at the unigram loss. A KV cache gives identical outputs and a 4× to 7.5× speed-up for 200 to 500 generated tokens.

## 🧩 Ideas from this month that return later

| Idea | Where you met it | Where it returns |
|---|---|---|
| Tokens and context windows | Week 25 | Prompting, costs and limits (Month 8) |
| Contextual embeddings | Week 28 (BERT) | Search and RAG (Month 8) |
| Next-token training | Weeks 25 and 27 | Pretraining (Month 9) |
| Decoding settings | Week 28 | Every LLM API (`temperature`, `top_p`, Month 8) |
| KV cache and GQA | Week 28 | Serving and inference cost (Months 10 to 11) |
| Fine-tuning a pretrained model | Week 22 (vision), Week 28 | Fine-tuning LLMs, LoRA (Month 9) |
| Hallucination: fluent text is not fact | Week 28 | Evaluation and RAG (Months 8 and 9) |

## ✅ Verified on

All the numbers in these notes were produced by running the code on a CPU with Python 3.13, PyTorch 2.16.0 (CPU build), `transformers` 5.27.1 and `tokenizers` 0.23.3, on the tiny Shakespeare file, with the real `gpt2` and `bert-base-uncased` models and the `gpt2`, `bert-base-uncased` and `t5-small` tokenizers. Your numbers will differ somewhat with other versions, seeds and hardware.

Not run when the notes were checked:

- **FlashAttention** (needs a supported GPU).
- Real **T5** and **Llama-family** model weights (only the T5 tokenizer and T5-small's parameter count from its config).
- Training on a GPU or on a bigger dataset than tiny Shakespeare.

Install what you need with `pip install transformers tokenizers` (PyTorch from Week 18). The first use of GPT-2 and BERT downloads about 0.5 GB each.

## 🎥 Parallel learning

- Andrej Karpathy, *Neural Networks: Zero to Hero*: *Let's build the GPT Tokenizer*, *Let's build GPT*, *Let's reproduce GPT-2 (124M)*. The `minbpe` and `nanoGPT` repos.
- Jay Alammar, *The Illustrated Transformer* and *The Illustrated GPT-2*.
- 3Blue1Brown, deep learning series, chapters on transformers and attention.
- Hugging Face course (tokenizers, transformers, `generate`).
- Stanford **CS224N** (transformers lectures) and **CS336** (language models from scratch).
- Papers: *Attention Is All You Need* (2017), GPT-2 (2019), BERT (2018), RoFormer / RoPE (2021), Chinchilla (2022), FlashAttention (2022), GQA (2023).

## 🏁 Month 7 checkpoint

Explain every line of your own GPT, including the tensor shapes at each step. The full checklist is at the end of [Week 28](week-28-decoding-and-pretrained-models.md#22-month-7-checkpoint).

[Start Week 25 ➡](week-25-tokenization-and-language-modeling.md) · [Next: Month 8 notes ➡](../month-08/README.md)
