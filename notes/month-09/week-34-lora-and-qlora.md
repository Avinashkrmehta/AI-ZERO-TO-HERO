# Week 34: LoRA and QLoRA

[⬅ Week 33](week-33-supervised-fine-tuning.md) · [Month 9 index](README.md) · [Week 35 ➡](week-35-alignment-and-efficiency.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)

> **Goal of this week:** fine-tune a model while training **about 1% of its parameters**. You implement **LoRA** from scratch and verify its math (merging, rank, gradients), use the `peft` library on a real model, run ablations on rank and data size, and learn the memory arithmetic that explains why QLoRA lets you fine-tune a 7B model on a single consumer GPU.
> **Time:** 10–14 hours · **Deliverable:** a fine-tune with a before/after evaluation on a held-out test set.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [Why parameter-efficient fine-tuning](#1-why-parameter-efficient-fine-tuning-)
2. [The memory arithmetic](#2-the-memory-arithmetic-)
3. [LoRA: the idea](#3-lora-the-idea-)
4. [LoRA from scratch](#4-lora-from-scratch-)
5. [LoRA with `peft`](#5-lora-with-peft-)
6. [Measured: SFT vs LoRA on the same task](#6-measured-sft-vs-lora-on-the-same-task-)
7. [Choosing rank, alpha and target modules](#7-choosing-rank-alpha-and-target-modules-)
8. [Ablations: rank and data size](#8-ablations-rank-and-data-size-)
9. [Adapters, merging and serving](#9-adapters-merging-and-serving-)
10. [QLoRA](#10-qlora-)
11. [Other adapters and PEFT methods](#11-other-adapters-and-peft-methods-)
12. [Scaling training: FSDP, ZeRO and parallelism](#12-scaling-training-fsdp-zero-and-parallelism-)
13. [Before/after evaluation](#13-beforeafter-evaluation-)
14. [Deliverable](#14-deliverable)
15. [Exercises](#15-exercises)
16. [Common mistakes](#16-common-mistakes)
17. [Self-check](#17-self-check)

```bash
pip install peft
```

> **What was run.** On a CPU, with `SmolLM2-135M-Instruct` and the order-extraction task from Week 33 (same 400 training examples, same 40 test cases including the unseen template T4). The LoRA math and `peft` were run. **QLoRA was not run**: it needs `bitsandbytes` and a CUDA GPU. Section 10 covers it with arithmetic and the quantization error measured in Week 35.

---

## 1. Why parameter-efficient fine-tuning 🔴

Full fine-tuning updates every weight. For a large model that means:

| Problem | Why it hurts |
|---|---|
| **Memory** | Gradients and optimizer states are as large as the model, three to four times over (section 2) |
| **Storage** | One full copy of the model per task or per customer |
| **Forgetting** | Every weight moves, so general ability can degrade (Week 33) |
| **Serving** | Hosting many fine-tuned variants means hosting many copies |

**Parameter-efficient fine-tuning (PEFT)** freezes the base model and trains a **small number of added parameters**. LoRA is the most popular method. The result is a small **adapter file** (megabytes) that sits on top of a shared base model.

---

## 2. The memory arithmetic 🔴

During training you hold in memory: the **weights**, the **gradients**, the **optimizer states** (AdamW keeps two numbers per parameter), and **activations**. Without activations:

| Mode | Weights | Gradients | Optimizer | Per parameter |
|---|:-:|:-:|:-:|:-:|
| Full fine-tuning, fp32, AdamW | 4 B | 4 B | 8 B | **16 bytes** |
| LoRA (base in bf16, about 1% trainable) | 2 B | ≈ 0.02 B | ≈ 0.08 B | **about 2.2 bytes** |
| QLoRA (base in 4-bit, about 1% trainable) | 0.5 B | ≈ 0.02 B | ≈ 0.08 B | **about 0.7 bytes** |

Computed for several model sizes (weights, gradients and optimizer states only, in GB; the 1% adapter estimate uses 16 bytes per adapter parameter):

| Model | Full fine-tuning (fp32, AdamW) | LoRA (bf16 base, about 1% adapters) | QLoRA (4-bit base) | Inference fp16 | Inference 4-bit |
|---|:-:|:-:|:-:|:-:|:-:|
| SmolLM2-135M | 2.16 | 0.29 | 0.09 | 0.27 | 0.07 |
| Qwen2.5-0.5B | 8.0 | 1.08 | 0.33 | 1.0 | 0.25 |
| 1.5B | 24 | 3.24 | 0.99 | 3.0 | 0.75 |
| **7B** | **112** | **15.1** | **4.6** | 14 | 3.5 |
| 70B | 1,120 | 151 | 46 | 140 | 35 |

Read the 7B row: full fine-tuning needs **112 GB**, which means several data-center GPUs. LoRA needs about 15 GB for the model and states. QLoRA about 4.6 GB. That is why a 7B model can be fine-tuned on a single 24 GB gaming GPU with QLoRA (activations and the sequence length add more, so leave headroom).

---

## 3. LoRA: the idea 🔴

A linear layer computes `y = W x`, where `W` is `out × in`. Full fine-tuning learns an update `ΔW` of the same shape. The **LoRA** observation (Hu et al., 2021): the useful update is often **low-rank**. So write it as the product of two thin matrices:

```text
ΔW = (alpha / r) · B A        A: r × in      B: out × r      r is small (for example 8 or 16)

y = W x + (alpha / r) · B (A x)
```

| Piece | Detail |
|---|---|
| `W` | The pretrained weight. **Frozen** |
| `A` | Initialized randomly (Kaiming). Shape `r × in` |
| `B` | Initialized to **zero**. Shape `out × r`. So `ΔW = 0` at the start: the model begins **exactly** as the base model |
| `alpha / r` | A scale. Changing `r` then does not require retuning the learning rate much |
| Trainable parameters | `r × (in + out)` per adapted layer, instead of `in × out` |

For a `4096 × 4096` layer and `r = 8`: `8 × 8192 = 65,536` parameters instead of 16.8 million: **0.4%**.

---

## 4. LoRA from scratch 🔴

```python
import torch, torch.nn as nn, math

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base; self.r = r; self.scale = alpha / r
        for p in self.base.parameters():
            p.requires_grad = False                                   # freeze the pretrained layer
        self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))      # zero: no change at the start

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def merged_weight(self):
        return self.base.weight + (self.B @ self.A) * self.scale      # fold the update into W
```

**Checked** on a `Linear(64, 32)` layer with `r = 4`, `alpha = 8`:

| Check | Result |
|---|---|
| LoRA output equals the base output at initialization | **True** (max difference 0.0) |
| Base layer parameters | 2,080 (64 × 32 weights + 32 biases) |
| LoRA parameters (`A` + `B`) | **384**, equal to `r × (in + out) = 4 × 96` |
| After `B` is made non-zero: merged layer against the LoRA layer, max output difference | **5.96e-07** (rounding error) |
| Rank of the update `B @ A` | **4** (a 32 × 64 matrix with only 4 independent directions) |
| Base weight received a gradient | **No** (`grad is None`) |
| `A` and `B` received gradients | **Yes** |

Why each check matters:

| Check | What it proves |
|---|---|
| Output equals the base at initialization | Starting a LoRA run does not disturb the model |
| Parameter count equals `r × (in + out)` | You can predict adapter size |
| Merged layer equals the LoRA layer | After training you can **fold** the adapter into `W`, so inference costs nothing extra |
| Rank of `B A` is at most `r` | The update is restricted to a low-dimensional subspace: that is the **assumption** LoRA makes |
| No gradient on the base weight | The base model is truly frozen |

---

## 5. LoRA with `peft` 🔴

```python
from peft import LoraConfig, get_peft_model

cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(base_model, cfg)             # wraps the matching layers, freezes everything else
model.print_trainable_parameters()
```

The training loop is **the same** as in Week 33: the optimizer just receives the parameters with `requires_grad=True`.

**Measured** on `SmolLM2-135M-Instruct` with `r = 16`, `alpha = 32`, all seven linear layer types in all 30 blocks:

| Check | Result |
|---|---|
| Base model parameters | 134,515,008 |
| **Trainable (adapter) parameters** | **4,884,480** (3.5% of the 139.4 M total, 3.6% of the base) |
| Hand formula `r × (in + out)` summed over every adapted layer | 4,884,480 (identical) |
| Untrained adapter: logits against the base model | max difference **0.0** |
| `with model.disable_adapter()` after training: logits against the original | max difference **0.0** (the base behavior is fully recoverable) |
| Saved adapter files | `adapter_config.json`, `adapter_model.safetensors`, `README.md`: **19.6 MB** in total |
| Full model in fp32 | 557.6 MB (the adapter is **3.5%** of it) |
| `merge_and_unload()`: logits against the unmerged model | max difference **1.2e-04** (rounding) |
| Parameters after merging | 134,515,008 (the original architecture, with no extra inference cost) |
| Eval of the merged model | identical to the unmerged one (21 / 40 exact) |

Note the "about 1%" rule of thumb: that is for large models. A **small** model has small hidden sizes, and the adapter size `r × (in + out)` is relatively larger, so 135M with `r = 16` trains 3.5%. For a 7B model, `r = 16` on all linear layers is about 0.5 to 1%.

LoRA also **was not faster per step here**: 577 s against 420 s for the full fine-tune, on a CPU with a small model (the extra low-rank matrix products add work, and backpropagation still goes through all the frozen layers). LoRA's benefits are **memory, storage and swapping adapters**, not speed.

---

## 6. Measured: SFT vs LoRA on the same task 🔴

Same model (135M), same 400 examples, same 40 test cases (20 in the seen templates, 20 in the unseen template T4). A reply is **valid** if it is JSON with the six keys, **exact** if every field is correct.

| | Trainable parameters | Train time | Valid | **Exact** | Seen templates (T1 to T3) | **Unseen T4** | Perplexity (general text) | "Capital of France?" |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|---|
| Base model | 0 | none | 18 / 40 | **6 / 40** | 6 / 20 | 0 / 20 | 21.94 | `The capital of France is Paris.` |
| Full SFT (Week 33), lr 5e-5 | 134.5 M | 420 s | 39 / 40 | **30 / 40** | **20 / 20** | **10 / 20** | 22.04 | `"The capital of France is Paris."` |
| **LoRA** `r = 16`, lr 1e-3 | **4.9 M** | 577 s | 40 / 40 | **21 / 40** | **20 / 20** | **1 / 20** | 23.75 | `{"capital" "Français"}` |

What this says, without over-reading it:

1. **The format was learned equally well.** On the three templates seen in training, LoRA and full fine-tuning both scored 20 out of 20, while training only 3.6% of the weights and saving a 19.6 MB file instead of a 558 MB model.
2. **On the unseen template, full fine-tuning did far better** (10 of 20 against 1 of 20). The LoRA model made the same *kind* of mistake (for example `"city": "Tavoro S327"`, a product name in the city field) but much more often.
3. **LoRA forgot more here.** Perplexity rose from 21.94 to 23.75, and a general question now produced a JSON-looking answer (`{"capital" "Français"}`). The adapter changes the model's behavior everywhere, since it is always on, and at this learning rate it changed it too much.
4. **This is not a verdict on LoRA.** The comparison is one run per method with 20 cases in the unseen group, and it is **not matched**: the learning rate for LoRA (1e-3) was a standard value for small LoRA runs and was not tuned, and the two methods differ in capacity too. A fair comparison sweeps the learning rate for both. Published results on larger models find LoRA close to full fine-tuning on many tasks, while also finding it can **learn less and forget less** on others. What you should take away is the procedure: measure on held-out styles, measure forgetting, and do not assume that "parameter-efficient" means "equally good".

---

## 7. Choosing rank, alpha and target modules 🟡

| Choice | Guidance |
|---|---|
| **Rank `r`** | 8 to 64 is typical. Small ranks (2 to 8) often suffice for style and format. Larger ranks for harder tasks. Returns diminish |
| **`alpha`** | Commonly `alpha = 2r` or `alpha = r`. The scale is `alpha / r` |
| **Target modules** | Attention only (`q_proj`, `v_proj`) is the original recipe and cheapest. Adding the MLP layers (`gate_proj`, `up_proj`, `down_proj`) usually helps and is a common default now. Check the layer names of your model with `print(model)` |
| **Learning rate** | Much higher than for full fine-tuning: `1e-4` to `1e-3` (we used `1e-3` for this small model without tuning it, and the forgetting we measured in section 6 suggests it was too high; 7B models often use `1e-4` to `2e-4`) |
| **Dropout** | 0 to 0.1 |
| **Modules to save** | Sometimes embeddings or the output layer are trained fully when you add new tokens (`modules_to_save`) |

---

## 8. Ablations: rank and data size 🔴

All runs: same test set, same learning rate, the number of passes over the data matched (so each run does a comparable amount of work).

Measured (one run each, lr 1e-3, same 40 test cases; "seen" = templates T1–T3, 20 cases; "T4" = unseen template, 20 cases):

| Setup | Trainable params | Epochs / steps | Valid JSON | Exact | Seen | T4 (unseen) | Train time |
|---|---|---|---|---|---|---|---|
| Base model, no training | 0 | – | 18/40 | 6/40 | 6/20 | 0/20 | – |
| Full SFT (Week 33) | 134.5M | 2 / – | 39/40 | 30/40 | 20/20 | 10/20 | 420 s |
| LoRA r=16, 400 examples | 4,884,480 | 2 / 100 | 40/40 | 21/40 | 20/20 | 1/20 | 577 s |
| LoRA r=2, 400 examples | 610,560 | 2 / 100 | 40/40 | 23/40 | 20/20 | 3/20 | 600 s |
| LoRA r=16, 25 examples | 4,884,480 | 16 / 64 | 40/40 | 23/40 | 20/20 | 3/20 | 384 s |

What this shows:

- **Rank did not matter here.** r=2 (610k parameters) matches r=16 (4.9M) on the seen templates (20/20) and is no worse on the unseen one (3/20 vs 1/20). The task is simple, so a tiny update is enough.
- **25 examples were enough to learn the seen templates.** The loss reached 0.0002 and all 20 seen cases were exact. More data did not buy anything on this task.
- **The unseen template is where all of them fail.** Every LoRA run stays at 1–3 out of 20 on T4, while full SFT got 10/20. The differences between 1, 3 and 3 are within what one run's noise can produce, so do not rank them.
- **Loss near zero means the training data is memorized, nothing more.** The final losses (0.0001–0.0003) are far below anything that generalizes. The test set is what tells the story.
- **Caveat.** One seed, one learning rate (1e-3), no tuning. Full SFT used a different learning rate (5e-5) and was also a single run. This table says "LoRA with these settings generalized less than full SFT on this task". It does not say LoRA is worse in general.

---

## 9. Adapters, merging and serving 🔴

| Operation | What it does |
|---|---|
| `model.save_pretrained(dir)` | Saves **only the adapter** (config plus weights) |
| `PeftModel.from_pretrained(base, dir)` | Loads an adapter onto a base model |
| `model.merge_and_unload()` | Folds the adapter into the base weights and returns a plain model: no extra inference cost, but you can no longer swap adapters |
| `with model.disable_adapter():` | Runs the **base** behavior (useful for before/after comparisons in one process) |

Serving options: (1) merge and ship one model per task, (2) keep **one base model** and load many small adapters on demand (servers such as vLLM can serve several LoRA adapters on one base model). Option 2 is why LoRA is attractive for multi-tenant products.

---

## 10. QLoRA 🔴

**QLoRA** (Dettmers et al., 2023) = LoRA on top of a **4-bit quantized** frozen base model:

| Component | What it does |
|---|---|
| **4-bit NormalFloat (NF4)** | A 4-bit data type designed for normally distributed weights, with a scale per block of weights |
| **Double quantization** | Quantizes the scale factors too, saving a little more memory |
| **Paged optimizers** | Moves optimizer states to CPU memory when the GPU runs out |
| **LoRA adapters in bf16** | The only trained parameters. Gradients flow **through** the dequantized base weights |

The base weights are dequantized on the fly for each matrix multiplication. Training is somewhat slower than LoRA on a bf16 base (extra dequantization work), but memory drops to about a quarter.

```python
# not run for these notes: needs bitsandbytes and a CUDA GPU. Check the current documentation.
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", quantization_config=bnb, device_map="auto")
base = prepare_model_for_kbit_training(base)
model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
```

How much quality does 4-bit quantization of the base lose? Week 35 measures this directly on a 0.5B model (perplexity against bits per weight). On CPU-only machines, QLoRA is not an option, so plain LoRA on a small model (as in this week) is the practical way to learn.

---

## 11. Other adapters and PEFT methods 🟢

| Method | Idea |
|---|---|
| **Adapters** (Houlsby) | Small bottleneck layers inserted inside each transformer block |
| **Prefix tuning, prompt tuning** | Learn virtual token embeddings that are prepended to the input |
| **(IA)³** | Learn small vectors that rescale activations |
| **DoRA** | Splits each weight into magnitude and direction and applies LoRA to the direction |
| **LoRA variants** (rsLoRA, LoRA+ and others) | Better scaling or learning rates for A and B |

`peft` implements several of these behind the same interface. LoRA remains the default.

---

## 12. Scaling training: FSDP, ZeRO and parallelism 🟢

When even LoRA or one GPU is not enough, or you train a model from scratch:

| Technique | What is split across GPUs |
|---|---|
| **Data parallelism (DDP)** | The **batch**. Each GPU holds a full copy of the model |
| **ZeRO / FSDP** | Optimizer states (stage 1), gradients (stage 2), and parameters (stage 3) are **sharded**, so each GPU holds a slice. Memory per GPU shrinks with the number of GPUs |
| **Tensor parallelism** | Individual matrices are split across GPUs (each GPU computes a slice of each layer) |
| **Pipeline parallelism** | Different layers live on different GPUs, with micro-batches flowing through |
| **Gradient checkpointing** | Recompute activations in the backward pass instead of storing them (about 30% more compute for far less memory) |
| **Mixed precision** | bf16 compute with fp32 master weights |

Libraries: PyTorch FSDP, DeepSpeed (ZeRO), Hugging Face `accelerate`, Megatron-LM. These were **not run** here (they need multiple GPUs). The rule of thumb is: fit one copy on one GPU if you can (LoRA/QLoRA), shard when you cannot.

---

## 13. Before/after evaluation 🔴

A fine-tune is only worth keeping if you can show it is better than the base on **held-out** data, with the right comparison:

| Practice | Why |
|---|---|
| Evaluate base and tuned on the **same** test set | A fair paired comparison |
| Include a **held-out style** of input (here template T4) | Tests generalization, not memorization |
| Report counts out of n and an interval | 40 cases is small (Week 31 section 10) |
| Check **general ability** (perplexity on ordinary text, a few generic prompts) | Detects forgetting |
| Compare against a **cheap alternative**: a better prompt or few-shot examples with the base model | A fine-tune that does not beat a good prompt is wasted effort |
| Read the failures | The numbers say how many. The failures say why |

---

## 14. Deliverable

A fine-tune plus a before/after evaluation:

```text
lora-finetune/
├── data/            # train.jsonl, test.jsonl (with a held-out style), a data card (source, license, size)
├── train.py         # peft LoRA (or QLoRA on a GPU), seeds, hyperparameters in a config file
├── evaluate.py      # base vs tuned on the same test set, counts, interval, per-style breakdown
├── adapter/         # the saved adapter (small)
├── report.md        # before/after table, ablation (rank or data size), forgetting check, failures
└── README.md
```

**Checklist**

- [ ] A task and a measured baseline with the base model, and a good-prompt baseline.
- [ ] The LoRA fine-tune runs. You report trainable parameters and adapter size.
- [ ] A test set with an **unseen style**.
- [ ] At least one ablation (rank, data size, or target modules).
- [ ] A forgetting check.
- [ ] A merged-model check: logits equal before and after merging.
- [ ] A paired comparison with an interval, or an honest statement that the set is too small.

**Stretch:** QLoRA on a free Colab or Kaggle GPU with a 1B to 3B model. Compare several tasks sharing one base model with swapped adapters.

---

## 15. Exercises

1. A layer has `in = 2048`, `out = 2048`. How many parameters does a LoRA adapter with `r = 8` add? What fraction of the layer is that?
2. Why is `B` initialized to zero and `A` to random values, rather than both random?
3. What is the scale factor for `r = 16` and `alpha = 32`?
4. Why is the LoRA learning rate usually higher than the full fine-tuning learning rate?
5. What does `merge_and_unload()` do, and what do you lose by using it?
6. Full fine-tuning of a 7B model needs about 112 GB for weights, gradients and Adam states in fp32. Where does the number come from?
7. Why does QLoRA keep the adapters in bf16 and not 4-bit?
8. Your LoRA run gets 90% on seen templates and 30% on an unseen one. Name two causes and two fixes.
9. What does "rank of `BA` is at most `r`" imply about the kind of updates LoRA can learn?
10. When would you prefer FSDP or ZeRO over LoRA?
11. How do you serve ten customers who each have their own fine-tune, with minimal GPU memory?
12. Your tuned model beats the base but not the base with a good few-shot prompt. What should you conclude?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | `8 × (2048 + 2048) = 32,768`. The layer has `2048 × 2048 = 4,194,304`, so the adapter is about **0.78%** |
| 2 | With `B = 0` the product `BA` is zero, so the model starts exactly as the base. `A` is random so that gradients to `B` are non-zero and learning begins (if both were zero, neither would ever get a gradient) |
| 3 | `alpha / r = 32 / 16 = 2` |
| 4 | Only a few small matrices are trained from a zero-update start, so they need larger steps. The frozen base would be damaged by large steps, while the adapter's effect is bounded and starts at zero |
| 5 | It folds `(alpha/r)·BA` into the base weights and removes the adapter modules: no extra inference cost, but you cannot swap or remove that adapter anymore |
| 6 | 7e9 parameters × 16 bytes (4 for weights, 4 for gradients, 8 for the two Adam moments) = 112 GB |
| 7 | The adapter weights are trained with gradient descent, which needs enough precision for small updates. Only the **frozen** base is stored at 4 bits |
| 8 | Overfitting to the three seen patterns (too little variety, too many epochs), and a data/test mismatch. Fixes: more varied training data (including more phrasings), fewer epochs or more regularization (dropout), and add the new style to training |
| 9 | The change to each weight matrix lies in a low-dimensional subspace. Tasks that need broad changes to many directions may need a higher rank or full fine-tuning |
| 10 | When the model is too big to fit on one GPU even with LoRA/QLoRA, when you train from scratch, or when you need full fine-tuning quality across all weights |
| 11 | One shared base model with ten small adapters loaded on demand (adapter-aware servers such as vLLM can batch requests across adapters) |
| 12 | That the fine-tune is not yet justified: prompt engineering or few-shot is cheaper and just as good. Fine-tune when prompts cannot reach the quality, cost or latency you need |

---

## 16. Common mistakes

| Mistake | Fix |
|---|---|
| Reusing the full fine-tuning learning rate for LoRA | Use 1e-4 to 1e-3 and tune |
| Targeting module names that do not exist in the model | `print(model)` and check the names |
| Forgetting that `peft` freezes everything else | The head or embeddings are frozen unless in `modules_to_save` |
| Comparing LoRA and full fine-tuning at different numbers of steps | Match the budget |
| Training on the prompt tokens | Mask them (Week 33) |
| Merging and then trying to swap adapters | Keep the adapter file before merging |
| Evaluating only on the training style | Hold out a different style |
| Judging by loss | Use a task metric |
| Not comparing with a good prompt | Always include that baseline |
| Calling QLoRA "free": 4-bit quantization loses some quality | Measure it (Week 35) |
| Ignoring activation memory | Long sequences and big batches need gradient checkpointing |

---

## 17. Self-check

- [ ] I can compute the memory for full fine-tuning, LoRA and QLoRA from the parameter count.
- [ ] I can explain LoRA with `ΔW = (alpha/r)·BA` and why `B` starts at zero.
- [ ] I implemented LoRA from scratch and verified merging, rank and gradients.
- [ ] I fine-tuned with `peft`, reported trainable parameters, and saved a small adapter.
- [ ] I can explain rank, alpha, target modules and the learning rate.
- [ ] I ran at least one ablation and read it with the test-set noise in mind.
- [ ] I can explain QLoRA (NF4, double quantization, paged optimizers).
- [ ] I can name FSDP, ZeRO and the kinds of parallelism.
- [ ] I compared the tuned model with the base **and** with a good prompt.
- [ ] My fine-tune and evaluation are on GitHub.

### Quick quiz

1. How many weights does LoRA train in a layer `out × in`? **`r × (in + out)`.**
2. Why does the LoRA model equal the base at the start? **`B` is initialized to zero.**
3. What does QLoRA add to LoRA? **A 4-bit quantized frozen base, to cut memory.**
4. What is the one thing to check before fine-tuning at all? **That a good prompt or few-shot cannot already do the job.**
5. Name one way to serve many fine-tunes cheaply. **One base model, many small adapters.**

### 🎥 Parallel learning

- Hugging Face `peft` documentation (LoRA, QLoRA guides).
- Sebastian Raschka's and Tim Dettmers' write-ups on LoRA and QLoRA.
- Papers: *LoRA: Low-Rank Adaptation of Large Language Models* (2021), *QLoRA: Efficient Finetuning of Quantized LLMs* (2023), *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning* (2020).
- Unsloth and Axolotl projects (practical fine-tuning toolkits, not run here).

[⬅ Week 33](week-33-supervised-fine-tuning.md) · [Month 9 index](README.md) · [Week 35 ➡](week-35-alignment-and-efficiency.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)
