# Week 31: Advanced RAG and Evaluation

[⬅ Week 30](week-30-rag-basics.md) · [Month 8 index](README.md) · [Week 32 ➡](week-32-tools-and-agents.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)

> **Goal of this week:** improve RAG with **hybrid search** (keywords plus embeddings) and **reranking**, and learn to **measure** whether a change helped: build a 50-question evaluation set, compute retrieval and answer metrics, add confidence intervals, and judge answers with an LLM carefully.
> **Time:** 12–16 hours · **Deliverable:** RAG v2 plus a before/after evaluation report.

Tags: 🔴 master it · 🟡 know how to use it · 🟢 be aware.

---

## 📑 Contents

1. [What went wrong in v1](#1-what-went-wrong-in-v1-)
2. [BM25: keyword search that works](#2-bm25-keyword-search-that-works-)
3. [BM25 from scratch](#3-bm25-from-scratch-)
4. [Hybrid search and reciprocal rank fusion](#4-hybrid-search-and-reciprocal-rank-fusion-)
5. [Rerankers: bi-encoders vs cross-encoders](#5-rerankers-bi-encoders-vs-cross-encoders-)
6. [Measured: five retrieval strategies](#6-measured-five-retrieval-strategies-)
7. [Query rewriting and other tricks](#7-query-rewriting-and-other-tricks-)
8. [Building an evaluation set](#8-building-an-evaluation-set-)
9. [Metrics for retrieval and for answers](#9-metrics-for-retrieval-and-for-answers-)
10. [Confidence intervals: is the difference real?](#10-confidence-intervals-is-the-difference-real-)
11. [LLM-as-judge](#11-llm-as-judge-)
12. [The improvement loop and a before/after report](#12-the-improvement-loop-and-a-beforeafter-report-)
13. [Measured: RAG v1 vs RAG v2](#13-measured-rag-v1-vs-rag-v2-)
14. [LangChain, LlamaIndex and friends](#14-langchain-llamaindex-and-friends-)
15. [Production concerns](#15-production-concerns-)
16. [Deliverable: RAG v2 and the evaluation report](#16-deliverable-rag-v2-and-the-evaluation-report)
17. [Exercises](#17-exercises)
18. [Common mistakes](#18-common-mistakes)
19. [Self-check](#19-self-check)

```bash
pip install rank-bm25 sentence-transformers numpy
```

This week reuses the corpus and the 50-question evaluation set from Week 30 (code in that note's appendix). Numbers below are from that data.

---

## 1. What went wrong in v1 🔴

Week 30's dense search scored recall@1 = 0.804. **All 9 misses were exact model-code lookups**: "Which product has the model code NQ-5337?". Dense embeddings are strong on meaning and weak on identifiers. The opposite is true of keyword search. So the first improvement is not a better prompt or a bigger model. It is a retrieval fix, found by **looking at the failures**.

Habit for this week: before changing anything, group your failures by kind, and pick the change that targets the biggest group.

---

## 2. BM25: keyword search that works 🔴

**BM25** is the classic ranking function behind search engines (and Elasticsearch, OpenSearch, Lucene). It scores a document for a query by the words they share, giving more weight to:

| Idea | Effect |
|---|---|
| **Rare words** (inverse document frequency, IDF) | "NX-4471" counts a lot. "the" counts little (measured on our corpus: 0.76, against 3.37 for a rare word) |
| **Repeated words**, with diminishing returns (term frequency saturation) | Mentioning a word 10 times is not 10 times better than twice |
| **Short documents** (length normalization) | A match in a short page counts more than in a long page |

```text
score(q, d) = Σ over query words w:   IDF(w) · tf(w, d) · (k1 + 1) / ( tf(w, d) + k1 · (1 − b + b · |d| / avgdl) )

IDF(w) = ln( (N − n(w) + 0.5) / (n(w) + 0.5) )         N = number of documents, n(w) = documents containing w
k1 ≈ 1.5 (how fast repeats saturate)     b ≈ 0.75 (how strongly length matters)
```

BM25 needs **no model and no training**, runs in milliseconds, and is easy to explain. Its weakness is the mirror image of dense search: it only matches **the same words**. "Is there a reduction for people in school?" shares no key word with "Students with a valid ID receive 15 percent off".

**Tokenization matters.** For BM25 we lower-case and keep hyphens inside tokens, so `NX-4471` stays one token:

```python
def tokenize(s):
    return re.findall(r"[a-z0-9\-\$]+", s.lower())
```

If you split on hyphens, `NX` and `4471` become separate tokens, and `NX` appears in many documents, which dilutes the match.

```python
from rank_bm25 import BM25Okapi
bm25 = BM25Okapi([tokenize(d["text"]) for d in docs])
scores = bm25.get_scores(tokenize("Which product has the model code NQ-1950?"))
ranked_ids = [docs[i]["id"] for i in np.argsort(-scores)]
```

---

## 3. BM25 from scratch 🟡

Writing it once makes the formula concrete:

```python
import math
from collections import Counter

class BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75, epsilon=0.25):
        self.k1, self.b = k1, b
        self.N = len(docs_tokens)
        self.dl = [len(d) for d in docs_tokens]
        self.avgdl = sum(self.dl) / self.N
        self.tf = [Counter(d) for d in docs_tokens]
        df = Counter()
        for d in docs_tokens:
            df.update(set(d))                                  # in how many documents does each word appear?
        idf = {w: math.log((self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        floor = epsilon * (sum(idf.values()) / len(idf))      # words in over half the documents would get a negative IDF
        self.idf = {w: (v if v >= 0 else floor) for w, v in idf.items()}

    def scores(self, query_tokens):
        out = []
        for tf, dl in zip(self.tf, self.dl):
            s = 0.0
            for w in query_tokens:
                f = tf.get(w, 0)
                s += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out
```

Checked against `rank_bm25.BM25Okapi` on all 46 answerable questions over the 44 documents:

| Check | Result |
|---|:-:|
| Largest absolute difference in any score | **1.8e-14** (rounding error only) |
| Same top-1 document as the library | **46 / 46** |

Some measured IDF weights (this corpus has 44 documents):

| Word | IDF | Why |
|---|:-:|---|
| `vorlund` (a rare city name) | **3.367** | Appears in one document |
| `the` | 0.757 | Appears in more than half of the documents |
| `warranty` | 0.757 | Same: more than half |

Words that appear in over half of the documents would get a **negative** IDF from the formula, so the library replaces it with a small positive floor (`epsilon × average IDF`, where the default `epsilon` is 0.25). That is the `floor` line in the code. So frequent words are not ignored, just worth about **4.4× less** than a rare word (0.757 against 3.367). On a large corpus, the IDF of "the" is close to 0 anyway.

Tokenizer check: `Which product has the model code NX-4471?` becomes `['which', 'product', 'has', 'the', 'model', 'code', 'nx-4471']`. The code stays one token. A tokenizer that splits on hyphens would give `['nx', '4471']`.

---

## 4. Hybrid search and reciprocal rank fusion 🔴

Run **both** searches and merge the rankings. The scores are on different scales (BM25 scores are unbounded, cosine is 0–1), so the most popular merge ignores scores and uses **ranks**: **reciprocal rank fusion (RRF)**.

```text
RRF_score(d) = Σ over rankings:   1 / (k + rank(d))          rank starts at 1, k = 60 is the usual constant
```

```python
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:                     # each ranking is a list of doc ids, best first
        for pos, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + pos + 1)
    return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])]

hybrid = rrf([bm25_ranking, dense_ranking])
```

A document ranked high in **both** lists wins. A document that is first in only one list can still reach the top, which is the point for exact codes.

Alternative: a **weighted sum of normalized scores** (`α · dense + (1 − α) · bm25`, after min-max scaling per query). It needs a tuned `α`, and normalization is fragile, which is why RRF is the common default. Many vector databases offer hybrid search as a built-in option.

> **RRF is not magic.** In the measurements below, RRF's recall@1 (0.826) was **lower** than BM25 alone (0.913). RRF treats the two rankings as equally trustworthy. When one retriever is confidently wrong on a question (dense on the model codes, BM25 on paraphrases), it pulls the wrong document up. Fusion mainly raises recall@5 to @10, which is what a reranker needs, as the next section shows.

---

## 5. Rerankers: bi-encoders vs cross-encoders 🔴

| | **Bi-encoder** (the embedding model) | **Cross-encoder** (a reranker) |
|---|---|---|
| Input | The query and each document are encoded **separately** | The query and one document are encoded **together** |
| Output | Two vectors, compared by dot product | One relevance score |
| Document vectors | Precomputed once | Cannot be precomputed |
| Cost per query | Very cheap, even for millions of documents | One model run **per candidate** |
| Accuracy | Good | Better: the model sees both texts and can compare words directly |

So the standard recipe is **two stages**:

```text
stage 1 (cheap, recall):    hybrid search ─► top 20 to 100 candidates
stage 2 (accurate, precision): cross-encoder scores each (query, candidate) ─► keep the top 3 to 5
```

```python
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")

def rerank(query, candidate_ids, id2text, keep=3):
    scores = reranker.predict([(query, id2text[i]) for i in candidate_ids], show_progress_bar=False)
    order = sorted(zip(candidate_ids, scores), key=lambda x: -x[1])
    return [i for i, _ in order[:keep]]
```

Cost: reranking **10 candidates took 0.22 seconds per query** on a CPU with this small model (a GPU is much faster). That is the price of the extra accuracy, so keep the candidate list short, and cache when queries repeat.

**The ceiling rule:** a reranker only **reorders** its candidates. If the gold document is not among them, reranking cannot recover it. Stage 1 must have high recall at the candidate depth (for example recall@10 or @20).

---

## 6. Measured: five retrieval strategies 🔴

Same 46 answerable questions. Whole documents are the chunks. Each cell is the fraction of questions where the gold document is at that position or better.

| Strategy | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|:-:|:-:|:-:|:-:|
| Dense only (embeddings) | 0.804 | 0.870 | 0.891 | 0.851 |
| BM25 only | 0.913 | 0.935 | 0.935 | 0.928 |
| Hybrid (RRF of the two) | 0.826 | 0.891 | **0.957** | 0.880 |
| Dense top 10, then cross-encoder rerank | 0.935 | 0.935 | 0.935 | 0.935 |
| **Hybrid top 10, then cross-encoder rerank** | **1.000** | **1.000** | **1.000** | **1.000** |

By question kind (recall@1):

| Strategy | `attr` (20) | `code` (12) | `policy` (14) |
|---|:-:|:-:|:-:|
| Dense | 1.00 | **0.25** | 1.00 |
| BM25 | 1.00 | **1.00** | **0.71** |
| Hybrid RRF | 1.00 | 0.67 | 0.71 |
| Dense + rerank | 1.00 | 0.75 | 1.00 |
| Hybrid + rerank | 1.00 | 1.00 | 1.00 |

How to read this:

1. **The two retrievers fail on opposite kinds of questions.** Dense: perfect on paraphrases, 25% on codes. BM25: perfect on codes, 71% on paraphrases.
2. **Hybrid alone did not beat BM25 at rank 1**, but it fixed the *recall* problem: the gold document reached the top 5 for 95.7% of questions.
3. **Dense + rerank stops at 0.935**: the gold document for 3 of the 12 code questions was not among dense search's top 10 (recall@10 for codes is 0.75), so the reranker never saw it. The ceiling rule in action.
4. **Hybrid + rerank reached 1.0** on this set: the hybrid candidate list contained every gold document, and the cross-encoder put each at rank 1.

**Be careful with that last number.** The corpus is tiny (44 short documents) and synthetic, so 100% is expected to be easy here. A real corpus will not reach it. What transfers is the **pattern**: use two different retrievers for recall, then a reranker for precision, and check where the ceiling is.

---

## 7. Query rewriting and other tricks 🟡

Real questions are messier than evaluation questions. Common fixes, each costing one extra LLM call (or more):

| Technique | What it does | Use when |
|---|---|---|
| **Conversation condensing** | Rewrite "and what about the red one?" into a standalone question using the chat history | Multi-turn chat |
| **Multi-query** | The LLM writes 3 to 5 paraphrases. Retrieve for each and fuse (RRF) | Vague or short queries |
| **HyDE** | The LLM writes a hypothetical answer. Embed **that** and search with it | Questions phrased very differently from the documents |
| **Step-back** | Ask a more general question first, then the specific one | Needs background context |
| **Query decomposition** | Split a compound question into sub-questions | "Compare X and Y" |
| **Metadata filters from the query** | Extract "2024", "German", "only manuals" and apply them as filters | Structured corpora |
| **Parent–child retrieval** | Match on small chunks, return the larger section | Precise match but broad context needed |

None of these were run for these notes. They multiply cost and latency, so adopt one **only when your failure analysis shows the problem it solves**, and measure it like any other change.

---

## 8. Building an evaluation set 🔴

An evaluation set (an "eval") is a fixed list of questions with known good answers and sources. It is the most valuable asset in a RAG project: without it, every change is a guess.

**How to get questions**

| Source | Notes |
|---|---|
| Real user questions (logs, support tickets, interviews) | Best. Messy and realistic |
| Written by domain experts | Good coverage, slower |
| Generated by an LLM from your chunks | Fast for a first set, but the questions tend to reuse the chunk's own words (too easy for keyword search). Review them by hand |
| Adversarial and edge cases | Paraphrases, exact identifiers, negation, numbers, multi-hop, typos |

**What each item holds**

```json
{"id": "q017", "question": "How long is the warranty on the Kestrin X504?",
 "gold_sources": ["prod:Kestrin X504"], "reference_answer": "36-month", "kind": "attr", "answerable": true}
```

**Design rules**

| Rule | Why |
|---|---|
| About 50 questions to start, 100 to 300 for decisions that matter | Under 50 the noise is large (section 10) |
| Several **kinds** of question, labeled | You see which kind a change helps or hurts |
| Include **unanswerable** questions (about 5 to 10%) | The only way to measure hallucination and refusal |
| Gold **sources**, not just answers | Lets you score retrieval separately from generation |
| Freeze it, and version it | Compare runs fairly. Add new questions as `v2`, do not edit old ones silently |
| Keep a **held-out** part you do not tune on | Otherwise you overfit to the eval, and the final score is too optimistic |
| Do not paste eval questions into prompts or few-shot examples | That leaks the answers |

Our 50-question set: 20 `attr`, 12 `code`, 14 `policy` and 4 `unanswerable`.

---

## 9. Metrics for retrieval and for answers 🔴

| Level | Metric | How |
|---|---|---|
| Retrieval | Recall@k, MRR | Is the gold source in the top `k`? (Week 30) |
| Answer | **Correctness** | Does the answer contain the reference answer (string match), or does a judge say it is right? |
| Answer | **Refusal on unanswerable** | Fraction of unanswerable questions where the system says "I don't know" |
| Answer | **Wrong refusal** | Fraction of answerable questions where it wrongly refuses |
| Answer | **Citation**: does the answer cite the gold source? Are all cited ids real? | Parse `[id]` markers |
| Answer | **Faithfulness** | Is every claim supported by the retrieved text? (needs a judge or human review) |
| System | Latency (p50, p95), tokens per question, cost per question | Log every call |

String-match correctness is simple and repeatable, but **strict**: "the guarantee lasts 36 months" fails against the reference "36-month" in a naive match. Our matcher compares word stems (every reference word must appear as a prefix of some output word) to soften this, and it still underestimates quality. Judges (next section) are more flexible and less reliable. A common practice is to use both, and to read a sample by hand.

---

## 10. Confidence intervals: is the difference real? 🔴

With 46 questions, one question is worth 2.2 percentage points. Scores can move by several points for no real reason. Use the **bootstrap**: resample the questions with replacement many times, recompute the score each time, and look at the middle 95% of results.

```python
rng = np.random.default_rng(0)
hits = np.array([e["gold"] == r[0] for e, r in zip(items, rankings)], float)    # 1 if recall@1 hit
boot = [hits[rng.integers(0, len(hits), len(hits))].mean() for _ in range(2000)]
print(hits.mean(), np.percentile(boot, [2.5, 97.5]))
```

For a **comparison**, bootstrap the **paired difference** on the same questions:

```python
diff = hits_new - hits_old                                   # per question: +1, 0 or −1
boot = [diff[ix].mean() for ix in (rng.integers(0, len(diff), len(diff)) for _ in range(2000))]
print(diff.mean(), np.percentile(boot, [2.5, 97.5]))
```

Measured on our set:

| Quantity | Value | 95% interval |
|---|:-:|:-:|
| Dense recall@1 | 0.804 | **[0.674, 0.913]** (n = 46) |
| Hybrid + rerank minus dense, recall@1 | **+0.196** | **[+0.087, +0.304]** |

The first interval is wide: a score of 0.80 on 46 questions could really be anywhere from 0.67 to 0.91. The second interval **does not include 0**, so the improvement is real, not noise. If the interval for a difference includes 0, you have not shown that the change helps. Get more questions, or accept that the effect is small.

---

## 11. LLM-as-judge 🟡

For open-ended answers, a language model can grade another model's output. You give it the question, the reference answer (if any), the candidate answer, and a rubric.

```python
JUDGE_SYSTEM = "You are a strict grader. Reply with exactly one word: CORRECT or INCORRECT."
def judge(llm, question, reference, candidate):
    prompt = f"Question: {question}\nReference answer: {reference}\nCandidate answer: {candidate}\nIs the candidate answer correct?"
    out = llm([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}])
    return "incorrect" not in out.lower() and "correct" in out.lower()
```

| Known problem | Mitigation |
|---|---|
| **Position bias**: in pairwise comparisons, judges often prefer the first answer | Run both orders, count only consistent verdicts |
| **Verbosity bias**: longer answers score higher | State "length does not matter", or control for length |
| **Self-preference**: models favor text written by themselves | Use a different model as judge |
| **Weak judges are unreliable** | Use a stronger model than the one you evaluate, and **validate the judge against human labels** |
| Non-determinism | Temperature 0, and several runs |
| Judge sees the reference, but the reference is wrong | Review disagreements by hand |

**Measured: a weak judge.** The same 0.5B model was used as judge on 23 of the prompt-B v2 answers, and its verdicts were compared with the string-matching score:

| | Value |
|---|:-:|
| Judge and string match agree | **19 of 23 (0.826)** |
| Judge said "correct" | 17 / 23 |
| String match said "correct" | 13 / 23 |

The judge was **more generous** than string matching (17 against 13). Agreement of 83% sounds fine, but it hides that the judge says "correct" to most answers, so it would also approve many wrong ones. Neither measure is the truth: string matching is strict, the small judge is lenient. This is why you validate a judge against **human labels** before relying on it, and why a judge should be at least as capable as the system it grades.

Use judges for **relative** comparisons (is v2 better than v1?) on the same set, keep a human-labeled sample (even 30 items), and report how often the judge agrees with the humans.

---

## 12. The improvement loop and a before/after report 🔴

```text
1. Freeze the eval set (and a held-out part).
2. Measure the baseline. Save per-question results, not just the average.
3. Read the failures. Group them by cause.
4. Change ONE thing that targets the biggest group.
5. Re-measure on the same set. Compute the paired difference and its interval.
6. Keep the change only if it helps (and does not hurt another kind). Log it.
7. Repeat. Finally, check on the held-out part.
```

**Report template** (put this in the repo README or a `report.md`):

| Section | Content |
|---|---|
| Setup | Data, model names and versions, chunking, `k`, prompt (link), eval set version and size |
| Baseline | The metric table for v1, with intervals |
| Failure analysis | Counts per failure kind, three example failures |
| Changes | What you changed and why, one row per change |
| Results | Metric table before and after, paired differences with intervals, per-kind breakdown |
| Costs | Latency and tokens per question before and after |
| Limitations | Small set, synthetic data, judge reliability |
| Next steps | The next biggest failure group |

---

## 13. Measured: RAG v1 vs RAG v2 🔴

Same 50 questions, same small local generation model (Qwen2.5-0.5B-Instruct), same prompt. The only differences are retrieval (v1 = dense top 3, v2 = hybrid + rerank, top 3).

Retrieval: v1 put the gold document in the top 3 for **40 of 46** questions, v2 for **46 of 46**. Citations are removed before the answer is matched (see the scoring bug in Week 30). Counts are out of 46 answerable questions.

| System | Correct | Refused 4 unanswerable | Wrongly refused | Gold source cited |
|---|:-:|:-:|:-:|:-:|
| v1, dense top-3, prompt A | 7 (0.152) | 4 / 4 | 15 | 0.196 |
| v2, hybrid + rerank top-3, prompt A | 5 (0.109) | 4 / 4 | 18 | 0.152 |
| v1, dense top-3, **prompt B** | 27 (0.587) | 4 / 4 | 5 | 0.435 |
| **v2, hybrid + rerank top-3, prompt B** | **34 (0.739)** | 4 / 4 | 5 | **0.500** |

Paired comparisons on the same 46 questions (bootstrap, 2,000 resamples):

| Comparison | Difference in accuracy | 95% interval | Questions won / lost |
|---|:-:|:-:|:-:|
| v2 minus v1, **prompt A** | −0.043 | [−0.109, 0.000] | 0 / 2 |
| v2 minus v1, **prompt B** | **+0.152** | **[+0.065, +0.261]** | 7 / 0 |
| prompt B minus prompt A, both on v2 | **+0.630** | **[+0.500, +0.761]** | 29 / 0 |

This is the most useful table of the month:

1. **Better retrieval did nothing for answers while the prompt was weak.** v2 found the gold document for every question (40 → 46 of 46 in the top 3), yet with prompt A accuracy did not rise (5 against 7, within noise). The bottleneck was the **generator and its prompt**, not retrieval. Improving the part that was already working would have been wasted effort. This is why you **measure each stage separately**.
2. **Once the prompt was fixed, the retrieval gain showed up.** With prompt B, v2 beat v1 by **+15 points, and the interval excludes 0** (7 questions won, none lost).
3. **The prompt change was the biggest single improvement: +63 points**, and it won on 29 questions and lost on none. Prompt changes are cheap, so try them before heavier machinery.
4. The order of work matters. Reading the failures (replies that were only a citation) pointed to the prompt, which no retrieval metric would reveal.

All of this is from a **0.5-billion-parameter model**. A stronger model will need less prompt help, and the size of each effect will differ. The method (look at failures, change one thing, compare paired) is what carries over.

---

## 14. LangChain, LlamaIndex and friends 🟡

| Framework | What it gives you | Cost |
|---|---|---|
| **LangChain** | Connectors, chains, prompt templates, retrievers, agents (LangGraph) | Many abstractions, frequent API changes, harder to debug |
| **LlamaIndex** | Document loaders, indexing, query engines, evaluation tools | Same trade-offs, more focused on RAG |
| **Haystack** | Pipeline-based search and RAG | Another set of abstractions |
| Direct libraries (this month's approach) | Full control, easy to debug, few dependencies | You write the glue |

Advice: build v1 and v2 without a framework first (you did). Then use a framework when you need what it already has, such as dozens of document loaders (PDF, HTML, Notion), and read its source for the parts that matter. The concepts are the same: chunk, embed, retrieve, rerank, prompt, evaluate. None of these frameworks were run for these notes.

---

## 15. Production concerns 🟡

| Topic | Practice |
|---|---|
| Latency budget | Time each stage: retrieval (milliseconds), rerank (0.22 s for 10 candidates on a CPU here), generation (usually the largest) |
| Caching | Cache embeddings, retrieval results for repeated queries, and sometimes whole answers |
| Freshness | Re-index changed documents only. Keep `updated_at`. Delete removed documents |
| Monitoring | Log question, retrieved ids, answer, citations, user feedback (thumbs up or down) |
| Feedback loop | Turn thumbs-down questions into new eval items |
| Guardrails | Refuse when retrieval scores are low, validate citations, block sensitive content |
| Cost | Fewer, shorter chunks. A smaller model for easy questions. Route by difficulty |
| Evaluation in CI | Run the eval on every change to prompts, models or chunking. Fail the build on a regression |

---

## 16. Deliverable: RAG v2 and the evaluation report

```text
rag-v2/
├── (everything from rag-v1)
├── bm25.py                 # BM25 (library or from scratch) with a tested tokenizer
├── hybrid.py               # RRF, candidate depth as a parameter
├── rerank.py               # cross-encoder reranking
├── eval/
│   ├── questions.jsonl     # 50 questions: kinds, gold sources, reference answers, unanswerable
│   ├── run_eval.py         # retrieval + answer metrics, bootstrap intervals, per-question output
│   └── results/            # v1.json, v2.json (per-question results)
└── report.md               # the before/after report (template in section 12)
```

**Checklist**

- [ ] 50 or more questions on **your** documents, with at least 4 kinds and 5 or more unanswerable.
- [ ] Gold sources for every answerable question, and retrieval metrics scored separately.
- [ ] v1 baseline measured, with failures grouped by kind.
- [ ] At least two improvements, each measured alone (for example hybrid, then reranking).
- [ ] A paired bootstrap interval for the key before/after difference.
- [ ] If you use an LLM judge: its agreement with your own labels on at least 20 items.
- [ ] Latency and token cost reported before and after.
- [ ] A held-out part of the questions, evaluated once at the end.

**Stretch:** query rewriting (multi-query) measured the same way. Weighted fusion with a tuned `α`. A reranker candidate-depth sweep (5, 10, 20, 50).

---

## 17. Exercises

1. Two rankings of documents A, B, C, D: ranking 1 = A, B, C, D; ranking 2 = C, A, D, B. Compute the RRF score (k = 60) for A, B and C.
2. Why does BM25 give "the" so little weight?
3. A query is "reduction for students". The document says "Students receive 15 percent off". Which retriever finds it more reliably, BM25 or dense? Why?
4. A reranker takes the top 10 candidates. The gold document is at rank 14 in stage 1. What is the reranker's best possible result?
5. A cross-encoder takes 20 ms per (query, document) pair. What is the cost of reranking 50 candidates, and why not rerank the whole corpus?
6. On 40 questions, system B beats system A on 6 questions and loses on 3 (31 ties). Why is "B is 7.5 points better" not yet a safe claim?
7. Why must the eval set contain unanswerable questions?
8. Name two biases of an LLM judge and one mitigation each.
9. You tune your prompt on the 50 eval questions until the score reaches 92%. What is wrong with reporting 92%?
10. Why does a hybrid search that is *worse* than BM25 at recall@1 still help when it feeds a reranker?
11. Which is cheaper per query for a corpus of a million documents: a bi-encoder or a cross-encoder? Explain.
12. List three things to log for every RAG request.

### Answers to check yourself

| # | Answer |
|:-:|---|
| 1 | A: `1/61 + 1/62 = 0.016393 + 0.016129 = 0.032522`. B: `1/62 + 1/64 = 0.016129 + 0.015625 = 0.031754`. C: `1/63 + 1/61 = 0.015873 + 0.016393 = 0.032266`. Order: A, C, B |
| 2 | It appears in almost every document, so its IDF is near 0 on a large corpus. (The library floors negative IDFs at a small positive value: 0.757 here, against 3.367 for a rare word) |
| 3 | **Dense.** The two texts share only "student(s)" and "reduction" and "off" are paraphrases. BM25 depends on shared words, and the shared word is a minor part of the match |
| 4 | It never sees the gold document, so it cannot return it: the ceiling is set by stage 1. Increase the candidate depth to 20 or more |
| 5 | `50 × 20 ms = 1 second` per query. Reranking a million documents would take 20,000 seconds. A cross-encoder cannot precompute anything, so use it only on a short candidate list |
| 6 | The difference comes from 9 questions out of 40. A paired bootstrap on these 9 non-ties would give a wide interval that likely includes 0. Collect more questions |
| 7 | Without them you cannot measure hallucination or whether the system refuses properly |
| 8 | Position bias (swap the order and keep consistent verdicts). Verbosity bias (instruct that length is irrelevant). Self-preference (use another model as judge) |
| 9 | You overfit the prompt to those questions. Report the score on a **held-out** set you did not tune on |
| 10 | The reranker only needs the gold document somewhere in the candidate list. Hybrid raised recall@5 to 0.957 and made that more likely |
| 11 | The **bi-encoder**. Document vectors are precomputed and one query embedding plus a vector search covers the corpus. A cross-encoder would need a model call per document |
| 12 | Any three of: the question, retrieved ids and scores, the full prompt, the answer, citations, token counts, latency, model and version, user feedback |

---

## 18. Common mistakes

| Mistake | Fix |
|---|---|
| Changing several things at once | One change at a time, measured |
| Comparing averages without intervals | Bootstrap the paired difference |
| Tuning on the eval set and reporting the same score | Keep a held-out set |
| An eval set with only easy or only answerable questions | Mix kinds, include unanswerable |
| Generated questions that copy the chunk's wording | Review them. Add paraphrases and identifiers |
| Hybrid fusion without checking it helps | Compare to each retriever alone |
| Reranking a candidate list that is too short | Measure recall at the candidate depth |
| Trusting a small model as a judge | Validate against human labels |
| Tokenizing identifiers away for BM25 | Keep codes as single tokens |
| Ignoring latency and cost while chasing accuracy | Report both |
| Treating a perfect score on a toy set as proof | Use realistic, larger, messier data |
| Not saving per-question results | You cannot find which questions changed |

---

## 19. Self-check

- [ ] I can explain BM25 (IDF, saturation, length normalization) and implement it.
- [ ] I can explain why dense and BM25 fail on opposite kinds of questions.
- [ ] I implemented RRF and I know when fusion helps and when it does not.
- [ ] I can explain bi-encoder vs cross-encoder, and the two-stage recipe.
- [ ] I understand the reranker ceiling rule.
- [ ] I built a 50-question eval set with kinds, gold sources and unanswerable items.
- [ ] I measure retrieval and answers separately.
- [ ] I can compute and interpret a bootstrap confidence interval.
- [ ] I know the biases of LLM judges and how to validate one.
- [ ] I followed the improvement loop and wrote a before/after report.
- [ ] I know what LangChain and LlamaIndex add, and what they cost.
- [ ] My RAG v2 repo and report are on GitHub.

### Quick quiz

1. What does RRF combine? **The ranks from several rankings (not their scores).**
2. Why is a cross-encoder more accurate than a bi-encoder? **It reads the query and the document together.**
3. What limits a reranker? **The candidates it is given. It cannot find documents stage 1 missed.**
4. Why bootstrap? **To see how much a score could change just from which questions you happened to have.**
5. Why include unanswerable questions? **To measure hallucination and refusal.**

### 🎥 Parallel learning

- Sentence-Transformers documentation: *Retrieve and Re-Rank*.
- Elastic and OpenSearch articles on BM25 and hybrid search. Cohere and Pinecone articles on reranking (vendors, read critically).
- Hamel Husain, *Your AI product needs evals* (and his posts on error analysis).
- Ragas and DeepEval documentation (RAG evaluation libraries, not run for these notes).
- Papers: *BM25 and beyond* (Robertson and Zaragoza), *Reciprocal Rank Fusion* (Cormack et al., 2009), *Judging LLM-as-a-Judge with MT-Bench* (Zheng et al., 2023), HyDE (Gao et al., 2022).

[⬅ Week 30](week-30-rag-basics.md) · [Month 8 index](README.md) · [Week 32 ➡](week-32-tools-and-agents.md) · [📅 Plan](../../AI-Learning-Plan-14-Months.md)
