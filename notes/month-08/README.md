# 🤖 Month 8: Building with LLMs

[📅 Back to the 14-month plan](../../AI-Learning-Plan-14-Months.md) · [🗺️ Roadmap](../../AI-Learning-Roadmap.md) · [⬅ Month 7 notes](../month-07/README.md)

> Deep study notes for Weeks 29–32. The highest practical return of the plan: you call LLM APIs properly (streaming, retries, cost), write and test prompts, build retrieval-augmented generation from scratch, improve it with hybrid search and reranking while **measuring** every change, and build an agent with safe tools, limits and traces.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📚 Weekly notes

| Week | Notes | Main topics | Deliverable |
|:---:|---|---|---|
| **29** | [LLM APIs and Prompting](week-29-apis-and-prompting.md) | Messages and roles, stateless APIs, `usage` and `finish_reason`, streaming, errors and retries with backoff, rate limits and token buckets, tokens and cost, history trimming, secrets, zero-shot vs few-shot, structured JSON with validation, step-by-step reasoning, prompt injection | CLI assistant with streaming, retries and cost logging |
| **30** | [RAG Basics](week-30-rag-basics.md) | Why RAG, embeddings and cosine, semantic search by hand, why dense search misses identifiers, recall@k and MRR, flat/IVF/HNSW indexes, FAISS, Chroma, pgvector, chunking measured, prompts with citations and refusals, debugging, security | RAG v1 repo (no framework) |
| **31** | [Advanced RAG and Evaluation](week-31-advanced-rag-and-evaluation.md) | BM25 from scratch, hybrid search with RRF, cross-encoder reranking, query rewriting, building a 50-question eval set, metrics, bootstrap confidence intervals, LLM-as-judge, improvement loop, before/after report, LangChain and LlamaIndex | RAG v2 and a before/after evaluation report |
| **32** | [Tools and Agents](week-32-tools-and-agents.md) | Function calling, safe tools (calculator without `eval`, sandboxed files), agent loop, step limits, loop detection, scripted-model tests, ReAct, memory, guardrails, evaluating agents, MCP, multi-agent, LangGraph, vision and Whisper | Research-assistant agent with traces |

---

## 🗓️ Suggested weekly schedule

| Day | What to do |
|---|---|
| Mon – Thu | Read a section, then type and run its code. Use your own documents from Week 30 on |
| Fri – Sat | Build the deliverable. Commit the **evaluation scripts and traces**, not just the code |
| Sun | Self-check and quiz. Push to GitHub |

You need an LLM to follow along. Any of these works with the notes' code: a hosted API key (set it as an environment variable), or a free local model server (Ollama, LM Studio, llama.cpp server, vLLM) that offers an OpenAI-compatible endpoint (only `base_url` changes).

## 🔗 How the weeks connect

```text
Week 29  call an LLM reliably          streaming, retries, cost, validated JSON, prompt tests
   ↓
Week 30  RAG v1                        embeddings + search + prompt with citations
   ↓
Week 31  RAG v2 + evaluation           BM25 + dense + rerank, 50-question eval, confidence intervals
   ↓
Week 32  agents                        tools in a loop with limits, guardrails and traces
   ↓
Month 9: training, fine-tuning and evaluating LLMs
```

## 📈 What the checks showed

All of these were measured. Detailed tables are in the weekly notes.

| Topic | Result |
|---|---|
| SDK behavior | With the real `openai` Python SDK against a local server: streaming chunks, `usage`, retries on 429/5xx, no retry on 400, all behaved as described |
| Retry wrapper | 2 × `429` and 1 × `500` then success took 4 attempts with growing, jittered waits (0.09, 0.18, 0.28 s) |
| Tokenizers | The same Hindi phrase used 13 tokens with `cl100k_base` and 5 with `o200k_base` |
| Prompting (0.5B model) | Sentiment: 0.667 with no format rule, 0.958 with a format rule, 1.00 with 4 examples. JSON with invented keys: 0 of 20 valid. With schema and an example: 20 of 20 valid |
| Reasoning (0.5B model) | Word problems: **0 of 20** with a direct answer, **20 of 20** with step-by-step working. (A first run showed 0 of 20 for both because of a bug in the answer parser. The notes explain how it was found.) |
| Prompt injection (0.5B model) | A delimiter plus a system rule did **not** help: 3 of 5 followed the planted instruction either way |
| Dense search | Perfect on paraphrased questions, 25% on exact model codes |
| BM25 | Perfect on model codes, 71% on paraphrased policy questions |
| Hybrid + cross-encoder reranker | Recall@1 of **1.00** on the synthetic set (dense alone: 0.804). Paired improvement +0.196, 95% interval [+0.087, +0.304] |
| Chunk size | Respecting the natural document unit (hit@1 0.804) beat every fixed size tested (best 0.696) |
| RAG answers | 0.5B model, 46 questions: closed-book 1 correct. With documents and a weak prompt, 7. Same documents, a better prompt: **27**. Hybrid + rerank with the better prompt: **34** (+15 points over dense, interval [+6.5, +26]). A prompt change gave +63 points; better retrieval alone gave nothing until the prompt was fixed. A scoring bug that counted citations as answers was found and fixed |
| Agent loop | All 10 scripted guardrail tests passed (loop detection, step limit, tool errors, bad format, path traversal, injected text). The 0.5B model completed **0 of 10** real tasks, but every run **ended safely** within 6 steps. Native function calling: 6 of 6 valid tool calls |

> The corpus is small, synthetic and easy, and the generation model is tiny. The **patterns** transfer; the absolute numbers do not.

## 🧩 Ideas from this month that return later

| Idea | Where you met it | Where it returns |
|---|---|---|
| Evaluation sets, paired comparisons, confidence intervals | Weeks 29 and 31 | Evaluating fine-tuned models (Month 9), production monitoring (Month 11) |
| Prompt injection and least privilege | Weeks 29 and 32 | LLM security and guardrails (Months 10 to 11) |
| Cost and token accounting | Week 29 | Serving cost and optimization (Months 10 to 11) |
| Retrieval as a component | Weeks 30 and 31 | Capstone projects (Months 12 to 14) |
| Structured output and validation | Week 29 | Tool calling, data extraction pipelines |
| Tracing and logging | Weeks 29 and 32 | MLOps and observability |

## ✅ Verified on

Python 3.13, `openai` 2.44.0, `sentence-transformers` (all-MiniLM-L6-v2 and a MiniLM cross-encoder), `faiss-cpu`, `rank-bm25`, `tiktoken`, `pydantic`, PyTorch (CPU) and `transformers`, with `Qwen2.5-0.5B-Instruct` as the only language model, all on a CPU.

**Not run** (marked in the notes):

- Any **paid hosted API**. The SDK code ran against a local OpenAI-compatible server. Prices in the notes are illustrative.
- **Provider-specific features**: structured-output modes, prompt caching, the Anthropic and Gemini SDKs.
- **Chroma and pgvector**, **LangChain, LlamaIndex, LangGraph**, **MCP**, multi-agent frameworks, **vision and Whisper**.
- Query rewriting techniques (multi-query, HyDE).
- Large-model behavior: a 0.5B model is far weaker than hosted models at following instructions, calling tools and judging answers.

Install what you need: `pip install openai tiktoken pydantic sentence-transformers faiss-cpu rank-bm25`.

## 🎥 Parallel learning

- Anthropic, *Building effective agents*, and the prompt engineering guides of OpenAI and Anthropic.
- DeepLearning.AI short courses on prompt engineering, RAG and agents.
- Hamel Husain on evals and error analysis. Eugene Yan's writing on LLM patterns.
- Hugging Face course (sentence-transformers and retrieval sections), the FAISS wiki.
- OWASP, *Top 10 for LLM Applications*. Simon Willison on prompt injection.
- Papers: RAG (Lewis et al., 2020), ReAct (Yao et al., 2022), *Lost in the Middle* (2023), RRF (Cormack et al., 2009).

## 🏁 Month 8 checkpoint

Three shipped projects: a CLI assistant, a RAG system with a before/after evaluation report, and a tool-using agent with traces. The full checklist is at the end of [Week 32](week-32-tools-and-agents.md#17-month-8-checkpoint).

[Start Week 29 ➡](week-29-apis-and-prompting.md)
