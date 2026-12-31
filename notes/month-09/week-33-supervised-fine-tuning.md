# Week 33: Supervised Fine-Tuning (SFT)

[⬅ Week 32](../month-08/week-32-tools-and-agents.md) · [Month 9 index](README.md) · [Week 34 ➡](week-34-lora-and-qlora.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)

> **Goal of this week:** understand how a pretrained language model becomes an instruction-following one, and do it yourself. You prepare a dataset (with deduplication and a leak-free test set), write the training loop by hand (chat templates, **loss masking**, AdamW, warmup, clipping), fine-tune a small model on a task it fails at, and measure what improved and what was lost.
> **Time:** 12–16 hours · **Deliverable:** an SFT notebook (runs on a free Colab or Kaggle GPU, and a small version runs on a CPU).

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [The stages of building an LLM](#1-the-stages-of-building-an-llm-)
2. [Pretraining objectives](#2-pretraining-objectives-)
3. [What SFT is and what it changes](#3-what-sft-is-and-what-it-changes-)
4. [Chat templates and special tokens](#4-chat-templates-and-special-tokens-)
5. [Loss masking: train on the answer only](#5-loss-masking-train-on-the-answer-only-)
6. [The task and the base model](#6-the-task-and-the-base-model-)
7. [Preparing the data](#7-preparing-the-data-)
8. [Data curation: quality, deduplication, leakage](#8-data-curation-quality-deduplication-leakage-)
9. [The training loop from scratch](#9-the-training-loop-from-scratch-)
10. [Measured: before and after SFT](#10-measured-before-and-after-sft-)
11. [Forgetting](#11-forgetting-)
12. [The Hugging Face way: `datasets`, `Trainer`, `trl`](#12-the-hugging-face-way-datasets-trainer-trl-)
13. [Debugging SFT](#13-debugging-sft-)
14. [Deliverable: SFT notebook](#14-deliverable-sft-notebook)
15. [Exercises](#15-exercises)
16. [Common mistakes](#16-common-mistakes)
17. [Self-check](#17-self-check)

```python
import json, math, random, re, time
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
```

> **What was run.** Everything below was run on a CPU with `HuggingFaceTB/SmolLM2-135M-Instruct` (135 million parameters), a small open model. Its full fine-tuning takes minutes on a laptop CPU. The ideas and the code are the same for a 7B model on a GPU, but the numbers are not: do not read the absolute scores as typical. `trl` and `datasets` were **not** run (section 12 explains how they map to the hand-written loop).

---

## 1. The stages of building an LLM 🔴

```text
1. Pretraining       predict the next token on trillions of tokens of text        → a base model (continues text)
2. SFT               train on (instruction, good answer) examples                 → follows instructions, a format, a style
3. Preference tuning RLHF, DPO and relatives: learn which of two answers is better → safer, more helpful, calibrated
4. Evaluation        measure the result, red-team it                              → decide whether to ship (Week 36)
```

| Stage | Data | Cost | What it teaches |
|---|---|---|---|
| Pretraining | Trillions of tokens, mostly web text, books, code | Millions of dollars of compute | Language, facts, reasoning patterns |
| SFT | Thousands to hundreds of thousands of curated examples | Hours on a few GPUs (or minutes for a small model) | How to **behave**: answer, follow a format, use a tone |
| Preference tuning | Thousands to millions of ranked pairs | Similar to SFT | Which behavior people prefer (Week 35) |

You will rarely pretrain a model. You will often **fine-tune** one, so this month is about stages 2 and 3, and about checking the result.

---

## 2. Pretraining objectives 🔴

You built the main one in Week 27: **causal language modeling** (predict token `t + 1` from tokens up to `t`). Others you should know:

| Objective | Input and target | Model family |
|---|---|---|
| **Causal LM** (next token) | `The cat sat` → `on` | GPT, Llama, Qwen, Claude-style assistants |
| **Masked LM** | `The [MASK] sat on the mat` → `cat` | BERT and relatives |
| **Span corruption** | Drop spans, predict them as text | T5 |
| **Prefix LM** | Bidirectional over a prefix, causal after it | Some research models |

A **base model** only continues text. Ask it a question and it may continue with *more questions*, because on the web a question is often followed by other questions. SFT teaches it that a user message is followed by an answer.

---

## 3. What SFT is and what it changes 🔴

SFT is ordinary next-token training, **on a small curated dataset of conversations**, usually with the loss computed only on the assistant's part. Nothing new about the algorithm. What matters is the data.

| SFT is good at | SFT is poor at |
|---|---|
| A **format** (always output JSON, always use a template) | Adding a lot of **new knowledge** (use RAG, Month 8, or continued pretraining) |
| A **style or tone**, a persona | Fixing deep reasoning weaknesses of a small model |
| A narrow **task** (extraction, classification, routing) | Anything the data does not cover. The model imitates what it saw |
| Making a small model match a big model on **one** task | Staying general: it can forget (section 11) |

**Rule of thumb ("superficial alignment"):** most of what a model *knows* comes from pretraining. SFT mainly teaches *how to present* it. A few hundred to a few thousand excellent examples can change behavior a lot; millions of mediocre ones do not help much.

---

## 4. Chat templates and special tokens 🔴

Chat models are trained on text where roles are marked by **special tokens**. The **chat template** converts a list of messages into that exact text. Different models use different templates, so you must use the model's own:

```python
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
messages = [{"role": "system", "content": "Extract the order details as JSON ..."},
            {"role": "user", "content": "Order #A412: 3 units of Zorvex T123 shipped to Lena Ortiz in Vorlund on 2025-03-04."}]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
```

The real prompt text for one training example (this model uses ChatML-style markers):

```text
<|im_start|>system
Extract the order details as JSON with keys order_id, quantity, product, customer, city, date. Reply with JSON only.<|im_end|>
<|im_start|>user
Order #A237: 2 units of Tavoro T607 shipped to Kofi Costa in Noxley on 2025-04-04.<|im_end|>
<|im_start|>assistant
```

The roles are not words the model "understands" by magic: they are tokens (`<|im_start|>`, `<|im_end|>`) it saw during instruction tuning.

`add_generation_prompt=True` appends the start of the assistant turn, so the model continues with the answer. For **training** you append the answer and the **end-of-turn token** (`tok.eos_token`, here `<|im_end|>`). That token teaches the model **when to stop**. Forgetting it is a classic bug: the fine-tuned model babbles on after the JSON.

**Template mismatch** is the most common silent failure: training with one format and prompting with another gives bad results with no error message. Use `apply_chat_template` in both places.

---

## 5. Loss masking: train on the answer only 🔴

The sequence is `[prompt tokens][answer tokens]`. We only want the model to learn to **produce the answer**, not to predict the instruction text (which is given). So we set the label of every prompt token to `-100`, which PyTorch's `cross_entropy` ignores:

```python
def encode_example(tok, ex, max_len=256, mask_prompt=True):
    p = tok(prompt_text(tok, ex["text"]), add_special_tokens=False)["input_ids"]
    a = tok(json.dumps(ex["gold"]) + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len] if mask_prompt else list(ids)
    return ids, labels

def batch_loss(model, ids, att, lab):
    logits = model(input_ids=ids, attention_mask=att).logits
    # shift: the logits at position t predict the token at t+1
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100)
```

Three details that cause real bugs:

| Detail | Why |
|---|---|
| **Shift** logits and labels by one | The output at position `t` is the prediction for token `t + 1` |
| `ignore_index=-100` | Masked positions contribute nothing to the loss or gradient |
| **Pad on the right** for training, with an attention mask | Padding tokens must not be attended to or trained on. (For *generation* you pad on the left.) |

Measured on one training example and the 135M model (30 layers, hidden size 576, vocabulary 49,152, 134,515,008 parameters):

| Quantity | Value |
|---|:-:|
| Total tokens | 143 |
| Prompt tokens (label `-100`, ignored) | **82** |
| Answer tokens trained on (JSON plus `<|im_end|>`) | **61** |
| Loss on 8 examples before training, **answer tokens only** | **0.148** |
| Loss on the same 8 examples, **all tokens** | 2.211 |
| `ln(vocab size)`, the loss of a model that knows nothing | 10.803 |

The decoded answer tokens end with `<|im_end|>`, which is how the model learns to stop.

Two things to notice. First, masking changes the number you optimize: 0.148 against 2.211 for the same model on the same text. Second, the answer-only loss is **already low** before training (0.148), because most of the JSON is copied from the prompt and the model is good at copying. The base model's failures come from a **few** tokens (a wrong key name, a swapped field), which is why the loss looks small while the exact-match score is poor (section 10). Always look at a task metric, not just the loss.

---

## 6. The task and the base model 🔴

The task is the one the 0.5B model failed in Week 29: **turn an order sentence into JSON** with six fixed keys.

```text
Order #A412: 3 units of Zorvex T123 shipped to Lena Ortiz in Vorlund on 2025-03-04.
→ {"order_id": "A412", "quantity": 3, "product": "Zorvex T123", "customer": "Lena Ortiz", "city": "Vorlund", "date": "2025-03-04"}
```

Four sentence templates exist. **Three are used to build the training data. The fourth is never seen in training**, which lets us test whether the model learned the task or only memorized three patterns:

| Name | Template |
|---|---|
| T1 | `Order #{order_id}: {quantity} units of {product} shipped to {customer} in {city} on {date}.` |
| T2 | `On {date}, {customer} from {city} bought {quantity} x {product} (order {order_id}).` |
| T3 | `{customer} ({city}) ordered {quantity} {product} on {date}. Reference: {order_id}.` |
| **T4 (test only)** | `Shipment {order_id} - {product}, qty {quantity} - for {customer}, {city}, dated {date}.` |

Data: **400 training examples** (templates T1 to T3), and a **test set of 40** (20 new values in T1 to T3, and 20 in T4). A reply counts as **valid** if it contains parseable JSON with all six keys, and **exact** if every field also equals the gold value.

The generator is in the appendix of this note (section 14).

---

## 7. Preparing the data 🔴

An SFT example is a conversation. Usually stored as JSON lines:

```json
{"messages": [{"role": "system", "content": "Extract the order details ..."},
              {"role": "user", "content": "Order #A412: 3 units of ..."},
              {"role": "assistant", "content": "{\"order_id\": \"A412\", ...}"}]}
```

| Source of training data | Notes |
|---|---|
| Human-written | Highest quality, slow and costly |
| **Synthetic from a stronger model** ("distillation", Week 35) | Fast. Check the license of the model that wrote it. Verify quality, because errors are copied |
| Programmatic (this week) | Perfect labels for extraction-like tasks. Risk: too uniform, so the model fails on real-world variety |
| Existing public datasets | Check license, quality, overlap with your test data |

Good instruction data is **diverse** (many phrasings and cases), **correct**, **consistent** in format, and includes **hard and edge cases** (and "I can't do that" examples where relevant). Our programmatic data is clean but narrow, which is exactly why we hold out a fourth template.

---

## 8. Data curation: quality, deduplication, leakage 🟡

**Quality beats quantity.** A small clean dataset often beats a large noisy one.

**Deduplication.** Duplicates waste compute, bias the model toward repeated examples, and (worst) leak test data into training. Two levels:

| Level | How | Catches |
|---|---|---|
| Exact (after normalizing) | Lowercase, remove punctuation and whitespace, then hash | Copies, case and spacing changes |
| Near-duplicate | Compare sets of character n-grams (shingles) with **Jaccard similarity**, or use MinHash for large data | Light rewrites. `|A ∩ B| / |A ∪ B|` |

```python
def norm(s): return re.sub(r"[^a-z0-9]", "", s.lower())
seen, kept = set(), []
for ex in pool:
    h = norm(ex["text"])
    if h in seen: continue
    seen.add(h); kept.append(ex)
```

**Measured.** We took the 400 training examples and injected 30 exact copies and 30 near-copies (UPPERCASE with doubled spaces, or with punctuation changed), giving a pool of 460:

| Step | Result |
|---|:-:|
| Pool with injected duplicates | 460 |
| After normalized-hash deduplication | **400** (60 removed: all of the injected copies) |
| Near-duplicate pairs left with 5-gram Jaccard ≥ 0.9 | 0 |
| Highest Jaccard similarity between any two remaining examples | 0.50 (templated sentences share a lot of structure) |
| Test texts that also appear in the training set | **0** (no leakage) |

The leakage check is cheap and should be automatic. Note how a **templated** dataset has high baseline similarity (0.50). Pick the Jaccard threshold by looking at real pairs, not by copying a number.

**Leakage.** Always check that no test example (or a near copy) appears in the training data, or your score is a lie. Also check that **public benchmarks** you report on are not in your training set.

**Other curation steps:** remove personal data (Week 36), filter toxic or low-quality text, balance categories, keep a held-out validation set, record where every example came from, and respect licenses.

---

## 9. The training loop from scratch 🔴

```python
def train(model, tok, examples, epochs=2, bs=8, lr=5e-5, seed=0):
    random.seed(seed); torch.manual_seed(seed); model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    data = [encode_example(tok, e) for e in examples]
    total = epochs * math.ceil(len(data) / bs); step = 0
    for ep in range(epochs):
        order = list(range(len(data))); random.shuffle(order)
        for i in range(0, len(order), bs):
            warm = min(1.0, (step + 1) / max(1, int(0.05 * total)))      # short linear warmup
            decay = max(0.0, 1 - step / total)                            # linear decay to zero
            for g in opt.param_groups: g["lr"] = lr * warm * decay
            ids, att, lab = collate(tok, [data[j] for j in order[i:i + bs]])
            loss = batch_loss(model, ids, att, lab)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)                   # protect against loss spikes
            opt.step(); step += 1
    model.eval()
```

with the padding function:

```python
def collate(tok, batch):
    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id); lab = torch.full((len(batch), L), -100)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (a, b) in enumerate(batch):
        ids[i, :len(a)] = torch.tensor(a); lab[i, :len(b)] = torch.tensor(b); att[i, :len(a)] = 1
    return ids, att, lab
```

| Hyperparameter | Typical SFT value | Notes |
|---|---|---|
| Learning rate (full fine-tuning) | `1e-5` to `5e-5` for small models, `1e-6` to `2e-5` for 7B+ | Much **lower** than pretraining. Too high destroys what the model knew |
| Epochs | 1 to 3 | More epochs on small data memorize it. Watch validation loss |
| Batch size | 8 to 128 sequences (use gradient accumulation if memory is short) | |
| Schedule | Warmup 3–10%, then linear or cosine decay | |
| Weight decay | 0 to 0.1 | |
| Max sequence length | Just enough for your data | Longer costs memory |
| Precision | bf16 on GPU | fp32 on CPU in these notes |

Memory for full fine-tuning is the main limit: **16 bytes per parameter** for weights, gradients and AdamW states in fp32 (Week 34 section 2 gives the table). A 7B model needs about 112 GB before activations, which is why LoRA exists.

---

## 10. Measured: before and after SFT 🔴

Full fine-tuning of all 134.5 M parameters: 400 examples, 2 epochs, batch size 8 (100 steps), learning rate 5e-5, 7 minutes on this CPU. The loss fell from **0.048** (first 10 steps) to **0.0001**.

| | Valid JSON with the six keys | **All fields exact** | T1 | T2 | T3 | **T4 (unseen template)** |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Base model | 18 / 40 | **6 / 40** | 5 / 7 | 1 / 7 | 0 / 6 | **0 / 20** |
| After SFT | 39 / 40 | **30 / 40** | 7 / 7 | 7 / 7 | 6 / 6 | **10 / 20** |

What the base model did wrong (from its outputs): nested objects such as `"product": {"name": ..., "p...`, a `JSON:` prefix, renamed keys (`"qty"` instead of `"quantity"`), and `"order_id": "Shipment A800"` (taking too much text).

How to read the result:

1. **A large gain on the trained patterns.** Exact matches went from 6 to 30 of 40, and the three templates seen in training reached **20 out of 20**. SFT fixed the format completely.
2. **Only partial transfer to the unseen layout:** T4 went from 0 to 10 of 20. The ten failures were all T4, and they are instructive: the model **put values in the wrong fields**. For `Shipment A981 - Meldrin X988, qty 3 - for Yuki Moreau, Vorlund, dated ...` it wrote `"customer": "Vorlund", "city": "Yuki Moreau"`, and in another case `"city": "Dated 2025-10-01"`. It had learned the three sentence layouts well, but it had not fully learned the *concept* of customer versus city.
3. This is why the fourth template was held out. A test set made from the training templates would have shown 100% and hidden the weakness. The remedy is **more varied training data** (more phrasings), not more epochs. The loss of 0.0001 shows the model had already memorized what it saw.
4. The numbers are from **one run on 40 cases**. A change of one case is 2.5 points. Treat 30/40 against 6/40 as a clear gain, and the T4 result of 10/20 as "roughly half, with a wide interval".

---

## 11. Forgetting 🔴

Fine-tuning moves **all** the weights toward the new task. Skills the model had but the data never exercises can degrade: **catastrophic forgetting**. Always check general ability before and after, with a few generic prompts and a perplexity measurement on ordinary English text.

**Measured**, before and after the fine-tune:

| Check | Before | After |
|---|---|---|
| Perplexity on an English paragraph (lower is better) | 21.94 | 22.04 |
| "What is the capital of France?" | `The capital of France is Paris.` | `"The capital of France is Paris."` (now wrapped in quotation marks) |
| "Write one sentence about the sea." | (fluent prose) | `The sea, a vast and mysterious realm, is a place where the laws of physics and the whims of fate meet. It is a place of endless` |

Forgetting was **mild** here: perplexity moved by 0.1, the facts survived, and the prose is still fluent. The one visible change is **style leakage**: the model now wraps the answer in quotation marks, a habit from always emitting JSON strings. This was a short run (100 steps) at a modest learning rate on a narrow task. Longer runs, higher learning rates and broader data change the picture, so always check.

Ways to reduce forgetting: a **lower learning rate**, **fewer epochs**, mixing some general instruction data into the training set ("replay"), and **parameter-efficient methods** such as LoRA (Week 34), which leave the original weights untouched.

---

## 12. The Hugging Face way: `datasets`, `Trainer`, `trl` 🟡

Not run for these notes. The hand-written loop above is what these libraries do for you, plus conveniences:

| Library | What it adds |
|---|---|
| `datasets` | Load, map, filter, shuffle and cache datasets, including large ones from the Hub, streaming |
| `transformers.Trainer` | The loop with logging, evaluation, checkpoints, mixed precision, gradient accumulation, multi-GPU |
| `trl` (`SFTTrainer`) | Applies the chat template, packs several examples into one sequence, masks the prompt (an "assistant-only loss" option), and supports LoRA through `peft` |

A typical `trl` setup (check the current documentation, the API changes between versions):

```python
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

ds = load_dataset("json", data_files="train.jsonl")["train"]            # rows with a "messages" column
trainer = SFTTrainer(model="HuggingFaceTB/SmolLM2-135M-Instruct", train_dataset=ds,
                     args=SFTConfig(output_dir="out", num_train_epochs=2, per_device_train_batch_size=8,
                                    learning_rate=5e-5, lr_scheduler_type="linear", warmup_ratio=0.05, bf16=True))
trainer.train()
```

Advice: write the loop yourself once (done), then use `trl` and **verify** that it does what you expect (is the prompt masked? is the template applied exactly once? is the end-of-turn token present?). Print one tokenized example.

---

## 13. Debugging SFT 🔴

| Symptom | Likely cause | Check |
|---|---|---|
| Output never stops | End-of-turn token missing in training labels, or not set as the stop token in generation | Print the last tokens of one training example. Pass `eos_token_id` to `generate` |
| Loss starts huge | Wrong labels (not shifted), wrong template, or learning rate far too high | Overfit 8 examples first. The loss should go near 0 |
| Loss drops, but output is garbage | Template mismatch between training and inference | Compare the exact text used in both |
| Model repeats the prompt | Prompt tokens were not masked, or the padding side is wrong at generation | `padding_side="left"` for batched generation |
| Great on training data, bad on new data | Overfitting, narrow data | More varied data, fewer epochs, a held-out test of **different** phrasings |
| General ability collapses | Learning rate too high, too many epochs | Lower the rate, add replay data, use LoRA |
| Test score suspiciously perfect | Leakage | Deduplicate against the test set |
| Different results every run | Randomness | Fix seeds, and average several runs for small data |

**Overfit a tiny batch first.** If 8 examples cannot reach near-zero loss, there is a bug in the pipeline, not a data problem.

---

## 14. Deliverable: SFT notebook

A notebook, runnable on a free GPU (Colab or Kaggle) and, with a small model, on a CPU:

```text
sft-notebook/
├── 1_data.ipynb         # build or load data, clean, deduplicate, split, check leakage, save jsonl
├── 2_baseline.ipynb     # evaluate the base model on a held-out test set (with a held-out "style" of input)
├── 3_sft.ipynb          # tokenization, loss masking, the training loop (or trl), checkpoints
├── 4_evaluate.ipynb     # before/after table with intervals, failure analysis, forgetting check
└── README.md            # task, data sources and licenses, results, limitations
```

**Checklist**

- [ ] A task where the base model measurably fails, with a number.
- [ ] A held-out test set that includes a **different style** of input than the training data.
- [ ] Deduplication, and a leakage check between train and test.
- [ ] One tokenized example printed, showing the template, the masked prompt, and the end-of-turn token.
- [ ] You overfit 8 examples first as a pipeline check.
- [ ] Before and after on the **same** test set, with counts out of n.
- [ ] A forgetting check (perplexity on general text and a few generic prompts).
- [ ] Failure analysis: five wrong outputs and why.
- [ ] Seeds and hyperparameters recorded.

**Stretch:** an ablation on the number of training examples (Week 34 does this with LoRA). A replay experiment mixing in general data. Train the same task on a 0.5B to 1.5B model on a free GPU.

### Appendix: the data generator

<details>
<summary><b>Show the code</b></summary>

```python
import random

FIRST = ["Lena", "Marcus", "Priya", "Tom", "Aiko", "Sofia", "Ben", "Nia", "Omar", "Elena", "Raj", "Hana", "Luca", "Maya", "Kofi", "Ines", "Yuki", "Dana", "Felix", "Zara"]
LAST = ["Ortiz", "Bell", "Nair", "Hardy", "Tanaka", "Rossi", "Carter", "Okafor", "Haddad", "Petrov", "Singh", "Kim", "Moreau", "Silva", "Mensah", "Costa", "Sato", "Fox", "Baumann", "Khan"]
CITIES = ["Vorlund", "Ashkel", "Tebrin", "Mowry", "Sandelo", "Quenta", "Ibrava", "Lorne", "Gadvik", "Palmero", "Rexton", "Yarrow", "Noxley", "Belmar", "Cassian", "Dunmore"]
PREFIX = ["Zorvex", "Quillon", "Brannet", "Meldrin", "Tavoro", "Kestrin", "Ombra", "Fennick", "Dravia", "Lumora"]
FIELDS = ["order_id", "quantity", "product", "customer", "city", "date"]
TEMPLATES = {
    "T1": "Order #{order_id}: {quantity} units of {product} shipped to {customer} in {city} on {date}.",
    "T2": "On {date}, {customer} from {city} bought {quantity} x {product} (order {order_id}).",
    "T3": "{customer} ({city}) ordered {quantity} {product} on {date}. Reference: {order_id}.",
    "T4": "Shipment {order_id} - {product}, qty {quantity} - for {customer}, {city}, dated {date}.",   # never used for training
}
INSTR = "Extract the order details as JSON with keys order_id, quantity, product, customer, city, date. Reply with JSON only."

def make_orders(n, seed, templates):
    rnd = random.Random(seed); out = []
    for i in range(n):
        g = dict(order_id=f"A{rnd.randint(100, 999)}", quantity=rnd.randint(1, 9), product=f"{rnd.choice(PREFIX)} {rnd.choice('TXKRS')}{rnd.randint(100, 999)}",
                 customer=f"{rnd.choice(FIRST)} {rnd.choice(LAST)}", city=rnd.choice(CITIES), date=f"2025-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d}")
        t = templates[i % len(templates)]; out.append(dict(text=TEMPLATES[t].format(**g), gold=g, tmpl=t))
    return out

TRAIN = make_orders(400, 1, ["T1", "T2", "T3"])
TEST = make_orders(20, 2, ["T1", "T2", "T3"]) + make_orders(20, 3, ["T4"])
```

</details>

---

## 15. Exercises

1. In pretraining, the loss is computed on every token. In SFT, which tokens does it usually cover, and why?
2. A tokenized example has 70 prompt tokens and 45 answer tokens. How many labels are `-100`, and how many tokens are trained on?
3. Why do we shift the labels by one position?
4. What happens if you forget to add the end-of-turn token to the training answers?
5. Why is the fine-tuning learning rate much lower than the pretraining learning rate?
6. 460 examples contain 30 exact copies and 30 copies that differ only in case and spacing. How many remain after normalized-hash deduplication?
7. Name two ways a test set can leak into training data.
8. Why hold out a fourth template, and what would a perfect score on T1 to T3 but a poor score on T4 tell you?
9. A full fine-tune of a 3B-parameter model with AdamW in fp32 needs how much memory for weights, gradients and optimizer states?
10. After SFT your model writes perfect JSON but gives nonsense for general questions. Name two fixes.
11. Why pad on the right for training but on the left for batched generation?
12. When is SFT the wrong tool, and what do you use instead?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | The assistant's answer (and its end-of-turn token). The prompt is given, so there is nothing to learn from predicting it. Training on it can also teach the model to imitate the user |
| 2 | 70 are `-100`, and 45 are trained on |
| 3 | The model's output at position `t` is its prediction for the token at `t + 1`. Labels must be aligned with that |
| 4 | The model never learns to stop, so it keeps generating after the answer (unless generation has another stop rule) |
| 5 | The model already holds a lot of useful knowledge. Large updates overwrite it. SFT only needs small adjustments |
| 6 | **400** (the 60 copies normalize to the same strings as originals) |
| 7 | Exact or near-duplicate examples that appear in both sets, and test data scraped from the same source as training data (for public benchmarks, the benchmark text appearing in the training corpus) |
| 8 | To test **generalization to an unseen phrasing**. A perfect T1 to T3 and poor T4 means the model memorized the three patterns instead of learning the task |
| 9 | About `3e9 × 16 bytes = 48 GB` (4 for weights, 4 for gradients, 8 for the two Adam states), without activations |
| 10 | Lower the learning rate and number of epochs, mix in general data (replay), or use LoRA so the base weights stay unchanged |
| 11 | Right padding keeps real tokens at the start for training with an attention mask. For generation, the next token is produced at the **end** of each row, so the real text must end at the right edge: pad on the left |
| 12 | When the model needs **new facts** (use RAG or continued pretraining), or when the problem is a bad prompt (fix the prompt first), or when you have too little data to be representative |

---

## 16. Common mistakes

| Mistake | Fix |
|---|---|
| Training on the prompt tokens too | Mask them with `-100` |
| Different template in training and inference | `apply_chat_template` in both |
| No end-of-turn token in the labels | Append `tok.eos_token`, and set it as the stop token in `generate` |
| Right padding at generation | `padding_side="left"` |
| Labels not shifted | Compare `logits[:, :-1]` with `labels[:, 1:]` |
| Test data in the training set | Deduplicate across splits |
| A test set that looks just like the training data | Include a held-out style or source |
| Learning rate copied from pretraining | Use 1e-5 to 5e-5 or lower |
| Judging by training loss | Evaluate on held-out data with a task metric |
| Not checking general ability | Perplexity and a few generic prompts, before and after |
| No baseline | Measure the base model first |
| One run on small data | Seeds matter. Repeat when differences are small |

---

## 17. Self-check

- [ ] I can describe the stages of building an assistant and what each one teaches.
- [ ] I can list pretraining objectives and what SFT changes and does not change.
- [ ] I can explain chat templates and why a mismatch fails silently.
- [ ] I implemented loss masking and the label shift, and printed a tokenized example.
- [ ] I deduplicated a dataset and checked train/test leakage.
- [ ] I wrote an SFT loop with warmup, decay and clipping.
- [ ] I measured before and after on a held-out test set that includes an unseen style.
- [ ] I checked for forgetting.
- [ ] I can map my loop to `Trainer` and `trl`.
- [ ] My SFT notebook is on GitHub.

### Quick quiz

1. What does `-100` mean in a label tensor? **Ignore this position in the loss.**
2. What does SFT mainly teach? **Behavior and format. Facts come mostly from pretraining.**
3. Why an end-of-turn token in the answers? **So the model learns to stop.**
4. What is catastrophic forgetting? **Loss of general abilities after fine-tuning on a narrow task.**
5. Why hold out an unseen template? **To test generalization, not memorization.**

### 🎥 Parallel learning

- Hugging Face course on fine-tuning, and the `trl` documentation on `SFTTrainer`.
- Andrej Karpathy, *State of GPT* (talk) and *Let's build GPT* (revisit the loop).
- Papers: *Training language models to follow instructions with human feedback* (InstructGPT, 2022), *LIMA: Less Is More for Alignment* (2023), *Finetuned Language Models Are Zero-Shot Learners* (FLAN, 2021).
- Stanford CS336 lectures on post-training.

[⬅ Week 32](../month-08/week-32-tools-and-agents.md) · [Month 9 index](README.md) · [Week 34 ➡](week-34-lora-and-qlora.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)
