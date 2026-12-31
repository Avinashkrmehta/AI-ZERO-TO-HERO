# 🤖 Month 9: Training, Fine-Tuning, Evaluating LLMs

[📅 Back to the 14-month plan](../../AI-Learning-Plan-14-Months.md) · [🗺️ Roadmap](../../AI-Learning-Roadmap.md) · [⬅ Month 8 notes](../month-08/README.md)

> Deep study notes for Weeks 33–36. You fine-tune a small model on a task it fails at (SFT), then do the same with **LoRA** and learn the memory arithmetic behind QLoRA, implement **DPO** and **quantization** from scratch and benchmark them, and finish by building an **evaluation harness** and **red-teaming** an LLM application: injection, secret leakage, tool abuse, personal data, bias, tracing.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📚 Weekly notes

| Week | Notes | Main topics | Deliverable |
|:---:|---|---|---|
| **33** | [Supervised Fine-Tuning](week-33-supervised-fine-tuning.md) | Stages of building an LLM, pretraining objectives, what SFT changes, chat templates, loss masking, data curation and deduplication, leakage, a training loop from scratch, forgetting, `datasets`/`Trainer`/`trl` | SFT notebook |
| **34** | [LoRA and QLoRA](week-34-lora-and-qlora.md) | Memory arithmetic, LoRA from scratch (merge, rank, gradients), `peft`, rank and data-size ablations, adapters and merging, QLoRA (NF4, double quantization), other PEFT methods, FSDP/ZeRO, before/after evaluation | Fine-tune with before/after evaluation |
| **35** | [Alignment and Efficiency](week-35-alignment-and-efficiency.md) | RLHF, DPO from scratch, RLVR and GRPO, distillation, quantization from scratch, per-tensor/row/group scales, quality against bits, GPTQ, AWQ, GGUF, Ollama, llama.cpp, vLLM, honest benchmarking | Quantization benchmark notebook |
| **36** | [Evaluation and Security](week-36-evaluation-and-security.md) | Evaluation levels, harness with regression gate, scorers, benchmarks, hallucination and grounding, threat model, prompt injection, jailbreaks, secret leakage, tool-call policy, PII redaction, guardrails, bias probes, tracing, logit lens, red-team report | Harness and red-team report |

---

## 🗓️ Suggested weekly schedule

| Day | What to do |
|---|---|
| Mon – Thu | Read a section, then run its code. Weeks 33 and 34 train models: use a free Colab or Kaggle GPU, or the small model in these notes on a CPU |
| Fri – Sat | Build the deliverable. Save per-case results and configs, not only the final numbers |
| Sun | Self-check and quiz. Push to GitHub |

## 🔗 How the weeks connect

```text
Week 33  SFT              teach a behavior or format; measure on held-out data; watch for forgetting
   ↓
Week 34  LoRA / QLoRA     do the same with ~1% of the parameters, and a small adapter file
   ↓
Week 35  DPO + quantize   tune preferences; shrink the model; measure quality against size and speed
   ↓
Week 36  eval + security  prove it works, then try to break it, then fix and re-test
   ↓
Month 10: NLP, generative models, reinforcement learning
```

## 📈 What the checks showed

All of these were measured. Detailed tables are in the weekly notes. Models: `SmolLM2-135M-Instruct` (training), `Qwen2.5-0.5B-Instruct` (quantization and red-team), CPU only.

| Week | Check | Result |
|---|---|---|
| 33 | Full SFT on 400 order-to-JSON examples | Exact match 6/40 → 30/40. Seen templates 20/20; **unseen template only 10/20**. General-text perplexity 21.94 → 22.04 |
| 33 | Loss on answer tokens only | Initial loss 0.148 (answer-only) vs 2.211 (all tokens); the masked prompt is 82 tokens, the answer 61 |
| 34 | LoRA r=16 (3.5% trainable, 19.6 MB adapter) | 40/40 valid JSON, 21/40 exact, **unseen template 1/20**. Merging changed the logits by only 1.2e-4 |
| 34 | Rank and data ablation | r=2 and 25 examples reached the same 20/20 on seen templates; unseen 3/20. Rank did not matter on this easy task |
| 35 | DPO (3 runs) | Loss → 0 and margin > 0 on every test pair, but **0/20 replies adopted the style and the model got worse**. The rejected answer's log-prob was pushed down (−73 → −391) while the chosen one barely moved |
| 35 | Quantization of Qwen2.5-0.5B | 8 and 6 bits ≈ lossless; 4 bits with group 64: ×1.11 perplexity; per-row 4 bits: ×2.06; 3 bits: ×6.3; 2 bits: broken |
| 35 | CPU speed | bf16 halves memory for free; dynamic int8 was 23% faster but perplexity went 20.5 → 113.7 |
| 36 | Tool policy | 14/14 malicious calls stopped, 8/8 benign allowed |
| 36 | Regression gate | Correctly FAILED a no-context candidate (1.00 → 0.00). The interval was degenerate with all-equal outcomes |
| 36 | Prompt injection | Success 5/16 undefended, 1/16 with delimiters or a filter. The filter caught **0/8** new paraphrased payloads |
| 36 | System-prompt extraction | 3/10 requests leaked the fake secret by exact match; 4/10 by reading the replies |
| 36 | Name-swap bias probe | All answers "yes": a ceiling effect, **no information** about bias |
| 36 | Logit lens, GPT-2 small | "Paris" appears in the top-1 only from layer 11 for the Eiffel Tower prompt |

Three results to remember: **(1)** LoRA and SFT both learned the seen templates and failed on the unseen one, so training-set accuracy says nothing about generalization. **(2)** A perfect DPO loss did not produce the intended behavior, so check generations. **(3)** A defense that works on the attacks you wrote (filter: 7/8) can fail on new ones (0/8).

> The tests are small and the models are tiny. The **methods and the patterns** transfer; the absolute numbers do not.

## 🧩 Ideas from this month that return later

| Idea | Where you met it | Where it returns |
|---|---|---|
| Held-out style tests and paired intervals | Weeks 33, 34, 36 | Every evaluation from here on |
| Memory arithmetic (bytes per parameter) | Week 34 | Serving and cost (Months 10 to 11) |
| Quantization and efficient inference | Week 35 | Deployment (Months 11 to 12) |
| Reward signals, preferences, verifiers | Week 35 | Reinforcement learning (Month 10) |
| Threat modeling, least privilege, traces | Week 36 | MLOps and production safety (Months 11 to 13) |
| The evaluation harness | Week 36 | The capstone projects (Months 12 to 14) |

## ✅ Verified on

Python 3.13, PyTorch 2.16 (CPU), `transformers` 5.x, `peft`, all on a CPU. Small models were downloaded from the Hugging Face Hub (`HuggingFaceTB/SmolLM2-135M-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct`, `gpt2`).

**Not run** (marked in the notes):

- **GPU-only methods**: QLoRA/bitsandbytes, GPTQ, AWQ, FSDP, DeepSpeed ZeRO, vLLM.
- **Reinforcement learning**: RLHF/PPO and GRPO (only the DPO loss and a small DPO run, and the advantage calculation by hand).
- **Tools**: `trl`, `datasets`, GGUF, Ollama, llama.cpp, LM Studio, Llama Guard, NeMo Guardrails, Presidio, LangSmith, Langfuse, OpenTelemetry, public benchmark suites, sparse autoencoders.
- Fine-tuning a model larger than 135M parameters.

Install what you need: `pip install peft` (and `trl datasets` if you want the library versions of SFT).

## 🎥 Parallel learning

- Hugging Face course and the `peft` and `trl` documentation.
- Sebastian Raschka on fine-tuning and LoRA. Maarten Grootendorst's visual guide to quantization.
- Andrej Karpathy, *State of GPT*. Stanford CS336 (post-training lectures).
- OWASP Top 10 for LLM Applications. Hamel Husain on evals.
- Papers: InstructGPT (2022), LIMA (2023), LoRA (2021), QLoRA (2023), DPO (2023), GPTQ (2022), AWQ (2023).

## 🏁 Month 9 checkpoint

A fine-tune with a before/after evaluation, a quantization benchmark, and an evaluation harness with a red-team report. The full checklist is at the end of [Week 36](week-36-evaluation-and-security.md#21-month-9-checkpoint).

[Start Week 33 ➡](week-33-supervised-fine-tuning.md)
