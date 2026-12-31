# Week 35: Alignment and Efficiency

[⬅ Week 34](week-34-lora-and-qlora.md) · [Month 9 index](README.md) · [Week 36 ➡](week-36-evaluation-and-security.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)

> **Goal of this week:** learn how models are tuned toward human preferences (RLHF, **DPO**, verifiable-reward RL), how big models are compressed into small ones (**distillation**), and how they are made cheaper to run (**quantization**: INT8, 4-bit, GGUF, GPTQ, AWQ). You implement the DPO loss and train with it, implement quantization from scratch, and benchmark size, speed and quality.
> **Time:** 12–16 hours · **Deliverable:** a quantization benchmark notebook (size, speed, quality).

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

**Part A: Alignment**

1. [Why preference tuning](#1-why-preference-tuning-)
2. [RLHF in outline](#2-rlhf-in-outline-)
3. [DPO](#3-dpo-)
4. [DPO from scratch, measured](#4-dpo-from-scratch-measured-)
5. [RL with verifiable rewards (RLVR) and GRPO](#5-rl-with-verifiable-rewards-rlvr-and-grpo-)
6. [Distillation and synthetic data](#6-distillation-and-synthetic-data-)

**Part B: Efficiency**

7. [Why quantize](#7-why-quantize-)
8. [Quantization from scratch](#8-quantization-from-scratch-)
9. [Granularity: per-tensor, per-row, per-group](#9-granularity-per-tensor-per-row-per-group-)
10. [Measured: quality against bits](#10-measured-quality-against-bits-)
11. [PTQ methods: GPTQ, AWQ, bitsandbytes, GGUF](#11-ptq-methods-gptq-awq-bitsandbytes-gguf-)
12. [Measured: speed and size on a CPU](#12-measured-speed-and-size-on-a-cpu-)
13. [Running models locally: Ollama, llama.cpp, vLLM](#13-running-models-locally-ollama-llamacpp-vllm-)
14. [How to benchmark honestly](#14-how-to-benchmark-honestly-)

**Part C: Practice**

15. [Deliverable: quantization benchmark notebook](#15-deliverable-quantization-benchmark-notebook)
16. [Exercises](#16-exercises)
17. [Common mistakes](#17-common-mistakes)
18. [Self-check](#18-self-check)

> **What was run.** On a CPU: `Qwen2.5-0.5B-Instruct` for the quantization experiments, and `SmolLM2-135M-Instruct` for the DPO training. **Not run:** RLHF/PPO, GRPO, GPTQ, AWQ, bitsandbytes, GGUF, Ollama, llama.cpp, vLLM (they need a GPU, large downloads or separate tools). They are described, and anything quoted for them is marked as coming from documentation and not measured here.

---

# Part A: Alignment

## 1. Why preference tuning 🔴

After SFT a model imitates good answers, but it has no notion of **which of two plausible answers is better**. Preference tuning uses **comparisons** ("answer A is better than answer B") to push the model toward answers people prefer: more helpful, more honest about uncertainty, safer, better formatted, and so on.

Comparisons are easier to collect than perfect written answers: a person can often tell which answer is better without being able to write the best one.

```text
{"prompt": "What is 3 plus 4?", "chosen": "The answer is 7.", "rejected": "Hmm, well, let me think about that for a while. I guess it could be 7, but I am not sure."}
```

---

## 2. RLHF in outline 🟡

**Reinforcement learning from human feedback** (InstructGPT, 2022) has three steps:

| Step | What happens |
|---|---|
| 1. SFT | Start from an instruction-tuned model (the **reference** model) |
| 2. Reward model | Train a model `r(prompt, answer)` to give higher scores to chosen answers. Loss on each pair: `−log σ(r(chosen) − r(rejected))` (the Bradley–Terry model) |
| 3. RL (PPO) | Generate answers, score them with the reward model, and update the policy to increase the reward, with a **KL penalty** that keeps it close to the reference model |

The KL penalty matters: without it the policy finds ways to **exploit** the reward model ("reward hacking"), producing text that scores high but is nonsense. RLHF works, but needs several models in memory (policy, reference, reward model, value model) and is finicky to tune.

---

## 3. DPO 🔴

**Direct Preference Optimization** (Rafailov et al., 2023) skips the reward model and the RL loop. It optimizes the policy directly on preference pairs with a simple classification-style loss, using the frozen **reference** model:

```text
loss = − log σ( β · [ (log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x)) ] )

y_w = chosen answer      y_l = rejected answer      π = policy (being trained)      π_ref = frozen copy of the starting model
```

Read it as: "make the chosen answer **more likely than it was under the reference**, and the rejected answer **less likely than it was under the reference**." The quantity inside the brackets is the **implicit reward margin**.

| Term | Meaning |
|---|---|
| `log π(y|x)` | The sum of log-probabilities of the answer tokens given the prompt |
| `β` | How strongly to stay near the reference. Typical 0.1 to 0.5. Larger `β` means a more conservative update |
| Reference model | A frozen copy of the model **before** DPO. Its log-probs are computed once (or cached) |

Cost: two forward passes per pair for the policy (chosen and rejected), plus the reference passes. Memory is about that of SFT plus a frozen copy, which is much simpler than PPO. DPO and its relatives (IPO, KTO, ORPO, SimPO) are the usual first choice for preference tuning.

---

## 4. DPO from scratch, measured 🔴

The loss in code:

```python
import torch.nn.functional as F

def dpo_loss(pc, pr, rc, rr, beta=0.1):
    """pc, pr: policy log-probs of chosen / rejected. rc, rr: reference log-probs of chosen / rejected."""
    return -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
```

and the sequence log-probability of an answer given a prompt:

```python
def seq_logp(model, tok, prompts, responses, grad=False):
    items = []
    for p, r in zip(prompts, responses):
        pi = tok(prompt_chat(tok, p), add_special_tokens=False)["input_ids"]
        ri = tok(r + tok.eos_token, add_special_tokens=False)["input_ids"]
        items.append((pi + ri, len(pi)))
    L = max(len(x[0]) for x, _ in items)
    ids = torch.full((len(items), L), tok.pad_token_id); att = torch.zeros((len(items), L), dtype=torch.long); mask = torch.zeros((len(items), L))
    for i, (x, lp) in enumerate(items):
        ids[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1; mask[i, lp:len(x)] = 1          # 1 on the answer tokens only
    with torch.set_grad_enabled(grad):
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
        lp = torch.log_softmax(logits.float(), -1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        return (lp * mask[:, 1:]).sum(-1)
```

**Hand check.** On a test input where the β-scaled margin is 0.15, `dpo_loss` returned 0.620957, and `-ln(sigmoid(0.15))` computed by hand is also 0.620957, so the formula is implemented correctly.

**The experiment.** `SmolLM2-135M-Instruct`, 48 training pairs and 48 test pairs of simple addition questions. *Chosen* = "The answer is 54." *Rejected* = a chatty, longer answer. Goal: the model should start answering in the "The answer is N." style. Three runs, β=0.1, full fine-tuning:

| Run | lr | Epochs / steps | Final loss | Test margin (β-scaled) | Margin > 0 | Replies starting "The answer is" | Correct sums |
|---|---|---|---|---|---|---|---|
| Before training | – | – | 0.693 | 0 | – | 0/20 | – |
| A | 3e-5 | 10 / 60 | 0.0000 | +33.8 | 100% | **0/20** | 0/20 |
| B (gentler) | 3e-6 | 6 / 36 | 0.0000 | +12.1 | 100% | **0/20** | 0/20 |
| C | 3e-5 | 4 / 24 | 0.0000 | +32.0 | 100% | **0/20** | 0/20 |

**Result: DPO "succeeded" by every number it reports and failed at the goal.** The loss fell to zero within about 20 steps, every test pair had a positive margin, and yet *none* of the generated replies used the target style. Before training the model said `19 plus 35 is 56.` (correct). After training it said `To find the answer, we need to follow these steps: First, we need to add the nu…`: longer, more chatty and, on the 20 test questions, **never containing the right sum** (0/20). A general question ("capital of France") also drifted into rambling text. So the "aligned" model is worse than the one we started with.

**Why: look at the log-probabilities, not at the loss.** Mean log-probability of the answers on test pairs (run B, the same pattern in run C):

| | Chosen answer | Rejected answer |
|---|---|---|
| Before | −10.39 | −73.26 |
| After (B) | −9.21 | −193.18 |
| After (C) | −8.22 | −391.23 |

The loss only looks at the **difference**. The cheapest way to widen it is to push the rejected answer's probability down enormously (−73 → −391) while the chosen answer barely moves (−10.4 → −8.2). The model did not learn "say the chosen text". It learned "make the rejected text very unlikely" and the freed probability went to *other* sequences, here the long step-by-step style. The learning rate is not the main cause: even 10× gentler (run B) gave the same failure, and reached a zero loss.

**A second trap: the length confound.** Before any training, "policy prefers chosen by raw log-probability" was already 100%, only because the chosen answer is short and a sum of log-probs over fewer tokens is higher. A preference-accuracy number that starts at 100% tells you nothing. The reliable measure was the generation test (do the outputs change?), and the implicit-reward margin (which starts at 0 by construction).

**What a practitioner does about this:**

- **Evaluate by generating**, on held-out prompts, with a task metric. Never trust the training loss or the margin alone.
- **Monitor chosen log-probs.** If they fall or stay flat while the margin grows, the training is pushing mass to unknown places. Add an SFT term on the chosen answers (the "RPO" / DPO + NLL idea), or use a method designed to keep chosen likelihood up.
- **SFT on the chosen answers first** (this is why the usual recipe is SFT → DPO). Here the starting model never produces the chosen style, so DPO has nothing on-policy to sharpen. Preference pairs should come from the model's own samples.
- **Use more diverse data**, early stopping (loss ≈ 0 after 20 steps is a warning, not a success), a larger β, and fewer epochs.
- We did not test these fixes. What we measured is only the failure and its diagnostic.

Compute: 24–60 steps took 314–505 s on this CPU.

---

## 5. RL with verifiable rewards (RLVR) and GRPO 🟡

For tasks where correctness can be **checked automatically** (math with a known answer, code that must pass unit tests, a JSON schema), you do not need a learned reward model or human labels: the **reward is a program**. This is **RL with verifiable rewards (RLVR)**, used to train reasoning models.

**GRPO** (group relative policy optimization) is a popular recipe: for each prompt, sample a **group** of answers, score each with the verifier, and use each answer's reward **relative to the group** as its advantage:

```text
advantage_i = (reward_i − mean(rewards)) / std(rewards)
```

Example: four sampled answers to one math question get rewards `[1, 0, 0, 1]` (correct or not). The mean is 0.5 and the standard deviation 0.5, so the advantages are `[+1, −1, −1, +1]`: raise the probability of the correct samples, lower the wrong ones. No separate value model is needed.

| Strength | Weakness |
|---|---|
| Real signal, no human labels, scales | Only for checkable tasks |
| Can improve reasoning beyond the SFT data | The model may learn to exploit gaps in the verifier (for example a test suite that is too weak) |
| | Needs many samples per prompt, so it is compute-hungry |

Not run for these notes (needs a GPU and a verifier pipeline; libraries such as `trl` provide GRPO trainers).

---

## 6. Distillation and synthetic data 🟡

**Knowledge distillation** trains a small **student** to imitate a big **teacher**.

| Kind | How |
|---|---|
| **Logit (soft-label) distillation** | The student matches the teacher's output **distribution**, not just the top answer. Loss: `T² · KL(softmax(teacher/T) ‖ softmax(student/T))`, with temperature `T > 1` to expose the teacher's "dark knowledge" about which wrong answers are plausible |
| **Sequence-level / synthetic-data distillation** | The teacher **writes** training data (answers, reasoning traces) and the student does ordinary SFT on it. Simple, works through an API, and is how most small open models are improved |

**Checked numerically** (random logits for 4 examples and 10 classes, temperature 2):

| Quantity | Value |
|---|:-:|
| KL(teacher ‖ student) written out by hand | 0.220034 |
| `F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")` | **0.220034** (identical) |
| Multiplied by `T²` (keeps gradient size comparable across temperatures) | 0.880138 |

What temperature does to the teacher's distribution, for logits `[3, 1, 0]`:

| `T` | Probabilities |
|:-:|---|
| 1 | 0.844, 0.114, 0.042 |
| 2 | 0.629, 0.231, 0.140 |
| 4 | 0.481, 0.292, 0.227 |

At `T = 1` the teacher is nearly certain and says little about the wrong answers. At higher temperatures the *ranking among the wrong answers* becomes visible ("the second class is more plausible than the third"), and that is the extra information a student can learn from. A common loss is `α · CE(student, true labels) + (1 − α) · T² · KL(teacher ‖ student)`.

**Cautions for synthetic data:** the student inherits the teacher's **errors and biases**; check quality (filter with a verifier, deduplicate, sample and read it); check the **license and terms of use** of the teacher (some forbid training competing models); and avoid training on your own test data's paraphrases.

---

# Part B: Efficiency

## 7. Why quantize 🔴

A 7B model in 16-bit precision needs 14 GB just for weights. Most inference is **memory-bandwidth bound**: for each generated token the hardware must read all the weights. **Fewer bits per weight means less memory and less to read, so it is faster and cheaper** (if the hardware has fast kernels for that format).

| Format | Bytes per weight | 7B model weights |
|---|:-:|:-:|
| fp32 | 4 | 28 GB |
| fp16 / bf16 | 2 | 14 GB |
| int8 | 1 | 7 GB |
| 4-bit | 0.5 (plus scales) | about 3.5 to 4.5 GB |

The price is **error**: weights are rounded, so outputs change a little. The question is always: how much quality do you lose for the savings?

---

## 8. Quantization from scratch 🔴

**Symmetric quantization** maps real weights to small integers with one **scale**:

```text
scale = max|w| / qmax          qmax = 2^(bits−1) − 1   (127 for int8, 7 for int4)
q = round(w / scale), clamped to [−qmax − 1, qmax]
w_hat = q · scale               (this is the "dequantized" value used at compute time)
```

A worked example with 4 bits (qmax = 7): weights `[0.9, −0.3, 0.05, −1.2]`.

```text
scale = 1.2 / 7 = 0.1714          (the largest magnitude, 1.2, maps to the integer 7)
w / scale   = [ 5.25, -1.75,  0.29, -7.00 ]
rounded q   = [ 5,    -2,     0,    -7    ]
dequantized = [ 0.857, -0.343, 0.0, -1.2  ]       (originals: 0.9, -0.3, 0.05, -1.2)
```

The error is at most half a step (0.086). The small weight `0.05` became exactly `0`: small weights are lost first. This worked example was checked with the code below.

```python
def fake_quant(W, bits, group=None):
    out, inn = W.shape
    g = group if (group and inn % group == 0) else inn          # one scale per row, or per group of `group` weights
    Wg = W.reshape(out, inn // g, g)
    qmax = 2 ** (bits - 1) - 1
    scale = Wg.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qmax
    return (torch.round(Wg / scale).clamp(-qmax - 1, qmax) * scale).reshape(out, inn)
```

"Fake quantization" rounds the weights but keeps them in float, which is the right tool to **measure the quality impact** before you write or use a real low-bit kernel.

---

## 9. Granularity: per-tensor, per-row, per-group 🔴

One scale for a whole matrix is dominated by its **largest** weight. If one weight is an outlier, every other weight gets coarse steps. Finer granularity gives each block its own scale:

| Granularity | One scale per | Cost of scales | Robustness to outliers |
|---|---|---|---|
| Per-tensor | The whole matrix | Negligible | Poor |
| Per-row (per output channel) | Row | 1 per row | Better |
| **Per-group** | Group of 32 to 128 weights in a row | `16 bits / group size` per weight (0.25 bit for group 64) | Best of the three |

**Measured** on a real weight matrix (`up_proj` of layer 0 of `Qwen2.5-0.5B-Instruct`, shape 4864 × 896, mean absolute weight 0.0144, maximum 0.279). *Relative error* is `‖W − Ŵ‖ / ‖W‖`. *SQNR* is the signal-to-quantization-noise ratio in decibels (higher is better).

| Bits | Granularity | Relative error | SQNR (dB) |
|:-:|---|:-:|:-:|
| 8 | per-tensor | 0.0348 | 29.2 |
| 8 | per-row | 0.0085 | 41.4 |
| 8 | group of 64 | 0.0062 | 44.2 |
| 4 | per-tensor | **0.620** | 4.2 |
| 4 | per-row | 0.155 | 16.2 |
| 4 | group of 64 | **0.112** | 19.0 |

At 4 bits, a single scale for the whole matrix destroys it (62% error), while per-row and per-group scales keep it usable.

**The outlier test.** We multiplied one weight so it is 20× the largest weight, and quantized to 4 bits again:

| 4 bits | Without the outlier | With one outlier |
|---|:-:|:-:|
| per-tensor | 0.620 | **0.989** (essentially all information gone) |
| per-row | 0.155 | 0.154 |
| group of 64 | 0.112 | 0.111 |

One bad weight ruins per-tensor quantization and barely touches the per-row and per-group scales, because the outlier only affects the scale of its own row or group. Real LLMs do have outlier channels, which is why block-wise scales are standard.

Group quantization is the standard for 4-bit LLM weights (GPTQ, AWQ, GGUF k-quants and bitsandbytes all use blocks).

---

## 10. Measured: quality against bits 🔴

We fake-quantize **all linear layers inside the 24 transformer blocks** of `Qwen2.5-0.5B-Instruct` (the embeddings stay in fp16) at several bit widths, and measure **perplexity** on a fixed English text (lower is better). *Effective bits* include the cost of the group scales (a 16-bit scale per group).

Measured (the model has 494M parameters, 358M of them in the block linears; fp32 perplexity 20.515 on a 202-token text; "None" = one scale per row):

| Bits | Group size | Perplexity | × fp32 | Effective bits/weight | Block weights |
|---|---|---|---|---|---|
| 8 | 64 | 20.47 | 1.00 | 8.25 | 369 MB |
| 6 | 64 | 20.81 | 1.01 | 6.25 | 280 MB |
| 5 | 64 | 22.71 | 1.11 | 5.25 | 235 MB |
| 4 | 64 | 22.83 | 1.11 | 4.25 | 190 MB |
| 4 | None (per row) | 42.29 | 2.06 | 4.02 | 180 MB |
| 3 | 64 | 129.31 | 6.30 | 3.25 | 145 MB |
| 2 | 64 | 1,752,010 | 85,403 | 2.25 | 101 MB |

(The embeddings, 272 MB in fp16, are not quantized. After the sweep the original weights were restored and perplexity returned to 20.515.)

How to read it:

1. Down to 6 bits per weight the model is essentially unchanged (within 1%). 8 bits is lossless within noise (20.47 is even slightly below 20.52).
2. The damage starts at 5 bits (+11%) and grows quickly: 3 bits is 6 times worse, and 2 bits destroys the model. With group scales, 4 bits (+11%) is still usable on this small model. The 5-bit and 4-bit rows are almost the same, which is a sign of noise from a 202-token text, not of a real tie.
3. Group size matters more than the bit count here: per-row 4-bit (2.06×) is far worse than group-64 4-bit (1.11×) for only 0.23 more bits per weight. Finer scales are worth their small cost.
4. Perplexity on one short text is a **crude** quality signal. A real benchmark uses a larger text sample and task evaluations (your own eval set, Week 36), because a model can keep its perplexity and still lose accuracy on a specific task.

---

## 11. PTQ methods: GPTQ, AWQ, bitsandbytes, GGUF 🟡

Simple rounding (above) is called **round-to-nearest (RTN)**. Better **post-training quantization (PTQ)** methods use a small **calibration** dataset to lose less quality at the same bit width. None of these were run for these notes (GPU tools, large downloads):

| Method | Idea | Typical use |
|---|---|---|
| **GPTQ** | Quantizes weights column by column and **adjusts the remaining weights** to compensate for the error, using second-order information from calibration data | 4-bit GPU inference |
| **AWQ** | Finds the **salient** weight channels (by looking at activations) and **scales them up** before quantizing, so the important weights keep precision | 4-bit GPU inference, often fast and accurate |
| **bitsandbytes** | LLM.int8() (handles outlier features in higher precision) and NF4 (used by QLoRA) | Fine-tuning (QLoRA) and easy 8-bit/4-bit loading |
| **GGUF** | The **file format** of llama.cpp: one file with weights, tokenizer and metadata. Supports many block-wise formats (Q8_0, Q6_K, Q5_K_M, Q4_K_M, and others) | CPU and consumer-GPU inference (Ollama, LM Studio, llama.cpp) |
| **Quantization-aware training (QAT)** | Train (or fine-tune) with the rounding in the loop | Best quality at very low bits, costs training |

Approximate **bits per weight** of some GGUF formats, as given in the llama.cpp documentation and community tables (*not measured here, approximate*): Q8_0 about 8.5, Q6_K about 6.6, Q5_K_M about 5.7, Q4_K_M about 4.9, Q3_K_M about 3.9, Q2_K about 3.4. So a 7B model in Q4_K_M is about 4 GB.

Rule of thumb from community experience (verify on your own task): **Q8 is almost lossless, 5 to 6 bits is a safe default, 4 bits is a good size/quality trade-off for larger models, below 4 bits quality drops noticeably, especially for small models.**

---

## 12. Measured: speed and size on a CPU 🔴

On this machine (CPU only), generating 40 tokens greedily from `Qwen2.5-0.5B-Instruct`, best of two runs, and perplexity on the same text:

| Format | Tokens/s (best of 2) | Perplexity | Size |
|---|---|---|---|
| fp32 | 8.7 | 20.515 | 1976 MB |
| bf16 | 9.1 | 20.535 | 988 MB |
| Dynamic int8 (`torch.ao.quantization.quantize_dynamic`) | 10.7 | **113.69** | 1039 MB (state dict) |

Findings:

- **bf16 halves the memory at no measurable quality cost** (20.515 → 20.535), and speed is about the same on this CPU.
- **Dynamic int8 was a bad deal here.** It was only 23% faster (8.7 → 10.7 tokens/s), the perplexity jumped from 20.5 to 113.7, and its generated text diverged from the other two. The saved file is 1039 MB, about the size of bf16 and not smaller than it, because the embeddings were left in fp32. Plain `quantize_dynamic` quantizes activations per tensor, and LLM activations have outliers (the same effect as the "one outlier" row in section 2). Methods such as LLM.int8(), GPTQ and AWQ exist to handle exactly this.
- **Our fake quantization earlier (section 10) only simulates the precision loss.** It does not make anything faster or smaller on its own. Real speedups need kernels that compute with the low-bit weights (llama.cpp, GPU libraries), which were not run here.
- Single machine, 40 tokens, two repeats: the speed differences of under 10% (fp32 vs bf16) are within noise.

---

## 13. Running models locally: Ollama, llama.cpp, vLLM 🟡

Not run for these notes. For orientation (check each project's documentation for current commands):

| Tool | What it is | Good for |
|---|---|---|
| **llama.cpp** | A C/C++ inference engine for GGUF models. Runs on CPUs, Apple silicon and many GPUs | Maximum control, embedded use, CPU inference |
| **Ollama** | A friendly wrapper around llama.cpp: `ollama run <model>` downloads and runs a model, with a local HTTP API (including an OpenAI-compatible one) | The easiest way to run a local model for development |
| **LM Studio** | A desktop app for downloading and chatting with GGUF models, with a local server | Non-programmers, quick tests |
| **vLLM** | A high-throughput GPU server with **PagedAttention** (efficient KV cache), continuous batching, and multi-adapter LoRA serving | Production serving of many concurrent requests |
| **Hugging Face TGI, TensorRT-LLM, SGLang** | Other production inference servers | Production on GPUs |

Because many expose an **OpenAI-compatible endpoint**, the client code from Week 29 works against them by changing `base_url`.

---

## 14. How to benchmark honestly 🔴

| Practice | Why |
|---|---|
| **Warm up** first (a throwaway run) | The first call includes one-time costs |
| Repeat and report the **best, median or spread** | Single timings are noisy (other programs, thermal limits) |
| Fix the prompt, the number of new tokens and the sampling (greedy) | Otherwise you compare different work |
| Measure **time to first token** and **tokens per second** separately | Prefill and decoding behave differently |
| Report **hardware** (CPU model, GPU, RAM), software versions and thread counts | Results do not transfer without it |
| Measure **memory** of the loaded model | Not just the file size |
| Measure **quality** on a task, not only perplexity | A fast model that is wrong is not useful |
| Compare at **equal quality**, or show the quality cost next to the speed gain | Speed numbers alone mislead |
| Do not assume fewer bits is faster | A format without a fast kernel on your hardware may be **slower** (we see this below on CPU) |

---

# Part C: Practice

## 15. Deliverable: quantization benchmark notebook

```text
quantization-benchmark/
├── bench.ipynb       # loads a model, applies fake quantization at several bit widths and group sizes
│                     # (and real formats if you have the hardware), measures size, speed, perplexity
├── task_eval.py      # your own task accuracy on a small test set, for each variant
├── results.csv       # one row per variant: bits, effective bits, MB, tokens/s, ppl, task accuracy
└── README.md         # table, a plot of quality against size, recommendation, hardware, limitations
```

**Checklist**

- [ ] Your own symmetric quantizer, with a hand-checked example.
- [ ] Per-tensor against per-row against per-group on a real weight matrix, with one injected outlier.
- [ ] A quality-against-bits table on a real model, with effective bits including scales.
- [ ] Speed and memory for at least three variants, with warm-up and repetitions.
- [ ] A task-level accuracy check (not only perplexity).
- [ ] Hardware and versions recorded.
- [ ] A recommendation: which variant you would deploy, and why.

**Stretch:** run a real 4-bit model with `llama.cpp` or Ollama and compare with your fake-quantized results. Try GPTQ or AWQ on a GPU. Quantize a model you fine-tuned in Week 34 and check that the task accuracy survives.

---

## 16. Exercises

1. With 4-bit symmetric quantization, what are `qmax` and the representable integer range?
2. Weights `[0.5, −0.25, 0.1, −0.7]`, 4-bit symmetric, one scale. Compute the scale and the quantized integers.
3. Why does one outlier weight hurt per-tensor quantization so much?
4. A 7B model, 4-bit weights with group size 64 and a 16-bit scale per group. What are the effective bits per weight and the weight size in GB?
5. Why can an int8 model be *slower* than fp32 on some hardware?
6. DPO: policy log-probs of chosen/rejected are −10 and −12, reference log-probs −11 and −11.5, `β = 0.1`. Compute the loss.
7. What does the KL penalty (RLHF) or the reference model (DPO) prevent?
8. Why does GRPO normalize rewards within a group?
9. Why do many people distill from a stronger model's **outputs** instead of its logits?
10. A quantized model has the same perplexity as the original but is worse on your task. Is that possible, and what do you do?
11. When would you choose DPO over RLHF with PPO?
12. Why is a calibration dataset used in GPTQ and AWQ, but not in round-to-nearest?

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | `qmax = 2³ − 1 = 7`. The integers go from −8 to 7 |
| 2 | `scale = 0.7 / 7 = 0.1`. Integers: `0.5/0.1 = 5`, `−0.25/0.1 = −2.5 → −2` (round half to even) or `−3` (round half away from zero), `0.1/0.1 = 1`, `−0.7/0.1 = −7`. So `[5, −2 or −3, 1, −7]` |
| 3 | The scale is set by the largest weight, so the step size becomes large. All the ordinary weights then round to few distinct levels (many round to 0) |
| 4 | `4 + 16/64 = 4.25` bits. `7e9 × 4.25 / 8 = 3.7 GB` |
| 5 | The hardware or library may not have an optimized int8 kernel, or the quantize/dequantize steps cost more than the memory saved. Measure on **your** hardware |
| 6 | `z = 0.1 × ((−10 − (−11)) − (−12 − (−11.5))) = 0.1 × (1 − (−0.5)) = 0.15`. Loss `= −ln σ(0.15) = −ln(0.5374) = 0.6208` |
| 7 | The policy drifting far from the starting model, which would exploit the reward and lose fluency and general ability |
| 8 | A group-relative baseline tells you which samples are **better than average for this prompt**, so easy and hard prompts give comparable signals, and no value model is needed |
| 9 | APIs usually return text, not logits. Text-level distillation works with any teacher, and is simple SFT |
| 10 | Yes. Perplexity measures average next-token quality, while a task can depend on a few precise tokens (like digits). Evaluate on the task. If it drops, use more bits or a better method (GPTQ/AWQ), or keep sensitive layers at higher precision |
| 11 | When you want a simple, stable, cheap pipeline with a fixed preference dataset. PPO is for online learning against a reward signal when you can afford the complexity |
| 12 | Calibration data lets these methods see which weights and activations matter most for real inputs, so they can reduce the error where it counts. Round-to-nearest looks only at each weight |

---

## 17. Common mistakes

| Mistake | Fix |
|---|---|
| Judging quantization by file size alone | Measure quality and speed |
| Using only perplexity | Add a task evaluation |
| Ignoring the scales in the bit count | Report effective bits |
| Quantizing embeddings and the output layer to 2 to 4 bits without checking | They are often more sensitive. Check them separately |
| Assuming fewer bits is faster | Benchmark on your hardware |
| One timing run | Warm up and repeat |
| DPO without a frozen reference copy | Keep the reference fixed (or cache its log-probs) |
| `β` too small | The policy drifts. Raise `β` |
| Preference pairs that differ in length or style only | The model learns the shortcut (longer wins). Check for confounds |
| Training on synthetic data without reading it | Sample and check. Verify license terms |
| Reward hacking (RL) | Hold out a separate evaluation, and inspect samples |
| Comparing quantization methods at different bit counts | Compare at equal effective bits |

---

## 18. Self-check

- [ ] I can explain RLHF (reward model, KL penalty) and DPO, and write the DPO loss.
- [ ] I trained with DPO and measured whether preferences changed.
- [ ] I can explain RLVR and GRPO, and compute group-relative advantages.
- [ ] I can explain distillation (logits and synthetic data) and its risks.
- [ ] I implemented symmetric quantization and hand-checked an example.
- [ ] I can explain per-tensor, per-row and per-group scales and the outlier problem.
- [ ] I measured quality against bits and speed/size for real variants.
- [ ] I can say what GPTQ, AWQ, bitsandbytes and GGUF are, and what Ollama, llama.cpp and vLLM do.
- [ ] I benchmark with warm-up, repetitions and recorded hardware.
- [ ] My quantization benchmark notebook is on GitHub.

### Quick quiz

1. What does the DPO loss increase? **The margin by which the policy prefers the chosen answer over the rejected one, relative to the reference model.**
2. What does a group scale buy you? **Robustness to outliers in other groups, for a small extra cost per weight.**
3. What is RLVR's reward? **A program that checks the answer (tests pass, the number matches).**
4. Why is distillation through text popular? **It needs only the teacher's outputs, and the student does ordinary SFT.**
5. Why measure on your own task after quantizing? **Perplexity can hide a loss on specific tokens or skills.**

### 🎥 Parallel learning

- Hugging Face `trl` documentation (DPO, GRPO trainers) and the Hugging Face blog on RLHF.
- Maarten Grootendorst, *A Visual Guide to Quantization*. Tim Dettmers' blog on 8-bit and 4-bit methods.
- llama.cpp and Ollama documentation. vLLM documentation.
- Papers: InstructGPT (2022), *Direct Preference Optimization* (2023), *DeepSeekMath / GRPO* (2024), *Distilling the Knowledge in a Neural Network* (Hinton et al., 2015), GPTQ (2022), AWQ (2023), *LLM.int8()* (2022).

[⬅ Week 34](week-34-lora-and-qlora.md) · [Month 9 index](README.md) · [Week 36 ➡](week-36-evaluation-and-security.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)
