# rag-with-evals

A retrieval-augmented generation pipeline where **the evaluation is the product**.
Chunking, embeddings, hybrid retrieval, reranking and cited answers — each one measured
on a labelled set, with confidence intervals, so a change can be shown to help instead
of merely claimed to.

[![CI](https://github.com/Orazalyoa/rag-with-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/Orazalyoa/rag-with-evals/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Coverage](https://img.shields.io/badge/coverage-93%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

```console
$ ragevals ask "What does error FW-104 mean?"

Failures with error `FW-104` mean the downloaded image did not match its checksum;
clear the update cache under Settings → System → Storage and retry on a different
network. [1] Shipping charges are refunded only when the return is caused by our
error, for example a wrong or defective item. [2]

Sources:
 * [1] device-troubleshooting - Firmware update fails
 * [2] refund-policy - Non-refundable items
   [3] api-reference - Error format
   [4] warranty - What is covered
   [5] warranty - What is not covered

grounded: yes

retrieval: 1.8 ms first stage + 0.4 ms rerank
```

Verbatim output, second sentence included. The extractor pads a correct answer with a
loosely related one, which the `answer_contains` metric cannot see — discussed under
[what did not work](#what-i-tried-that-did-not-work).

---

## The headline finding

Most RAG write-ups report a single number and a win. This one reports error bars, and
the error bars say something uncomfortable:

> On a 51-question test set, **none of the retrieval configurations are distinguishable
> from one another**. BM25 alone, dense retrieval alone, hybrid fusion and hybrid plus
> reranking all land inside each other's 95% confidence intervals.

That is not a negative result about retrieval. It is a measurement about the benchmark,
and it is the single most useful thing this repo has to say: a 78-question evaluation
set cannot resolve the differences people routinely claim from one. `scripts/power_analysis.py`
quantifies exactly how under-powered it is — see [Is the benchmark big enough?](#is-the-benchmark-big-enough)

The answer stage is where a measurable improvement did show up: **+7.8 points of answer
accuracy** from two changes, though even that sits at p = 0.06.

---

## Quickstart

```bash
git clone https://github.com/Orazalyoa/rag-with-evals.git
cd rag-with-evals
pip install -e ".[dev]"

ragevals ask "How long is the warranty on a device?"   # answer with citations
ragevals eval                                          # score retrieval on the test split
ragevals ablation                                      # every configuration, into results/
```

No API key, no model download, no GPU. The default embedding backend is scikit-learn
only, so the whole evaluation runs in a few seconds on a cold CI runner.

With Docker:

```bash
docker build -t rag-with-evals .
docker run --rm rag-with-evals ablation
```

---

## How it works

```mermaid
flowchart LR
    subgraph Index["Build (once)"]
        A[11 markdown docs] --> B[Section-aware<br/>chunking]
        B --> C[121 chunks]
        C --> D[TF-IDF + SVD<br/>embeddings]
        C --> E[BM25<br/>index]
        D --> F[(Vector index)]
    end

    subgraph Query["Per question"]
        Q([question]) --> G[Dense search]
        Q --> H[Lexical search]
        F -.-> G
        E -.-> H
        G --> I[Reciprocal<br/>rank fusion]
        H --> I
        I --> J[20 candidates]
        J --> K[Reranker]
        K --> L[Top 5]
        L --> M[Expand to<br/>full section]
        M --> N[Cited answer<br/>+ groundedness check]
    end

    subgraph Eval["Measured"]
        N --> O[recall@k · MRR · nDCG<br/>answer accuracy · latency]
        O --> P[Bootstrap CIs<br/>paired significance]
    end
```

Five decisions worth naming:

**Section-aware chunking.** A knowledge base already carries structure in its headings.
Splitting on `##` first and windowing only inside a section means a chunk never straddles
two topics, and every chunk carries a human-written summary of itself — which the
reranker then uses as a feature.

**Hybrid retrieval with RRF.** Dense retrieval finds paraphrases and drifts on rare
literal tokens (`FW-104`, `99.95`). BM25 is the reverse. Reciprocal rank fusion combines
the two orderings without needing their score scales to be comparable.

**Small-to-big.** Index 45-token chunks so the retriever has a sharp target; answer from
the whole section, because a 45-token window routinely cuts the answer sentence in half.

**Question-type-aware extraction.** The dominant extractive failure is that the
highest-overlap sentence *restates the question* while the answer sits in the next one.
Detecting that "how long" wants a duration lets the extractor prefer
*"Inspection takes up to 3 business days"* over *"Once we receive and inspect the
returned device..."*. This is tested directly in `tests/test_answer.py`.

**Dev/test split.** Every hyper-parameter was chosen by a sweep on 27 dev questions.
The 51 test questions were never used for tuning, which is why the dev gains below do
not all survive into the test numbers.

---

## Results

Measured on the **test** split (51 questions, 11 documents, 121 chunks).
Regenerate with `make ablation`; full output in [`results/`](results/).

### Retrieval

| Configuration | r@1 | r@3 | recall@5 (95% CI) | MRR@10 | nDCG@10 | answer acc. | p50 | p vs dense |
|---|---|---|---|---|---|---|---|---|
| BM25 only | 0.667 | 0.863 | 0.882 [0.78, 0.96] | 0.770 | 0.689 | 0.745 | 0.1 ms | 0.448 (n.s.) |
| Dense only | 0.627 | 0.843 | 0.863 [0.76, 0.94] | 0.733 | 0.666 | 0.745 | 1.2 ms | baseline |
| Hybrid (RRF) | 0.686 | 0.863 | 0.863 [0.76, 0.94] | 0.771 | 0.687 | 0.725 | 1.7 ms | 1.000 (n.s.) |
| Hybrid + rerank | 0.627 | 0.863 | 0.882 [0.78, 0.96] | 0.748 | 0.684 | 0.725 | 2.0 ms | 0.441 (n.s.) |

Latency is single-threaded CPU on a laptop and is the one column that will not
reproduce exactly. Hybrid has the best MRR@10 and the best recall@1, which is what you would expect from
fusion — but the p-values say so weakly that reporting it as a win would be dishonest.

### Answer stage

| Answer stage | answer accuracy (95% CI) | mean words | p vs first row |
|---|---|---|---|
| chunk only, plain extraction | 0.647 [0.51, 0.78] | 43 | baseline |
| + expand to full section | 0.686 [0.55, 0.80] | 45 | 0.266 (n.s.) |
| + question-type extraction | **0.725** [0.61, 0.84] | 48 | 0.060 (n.s.) |
| + weak-sentence cutoff | 0.706 [0.57, 0.82] | 44 | 0.247 (n.s.) |

### recall@5 by question type

| Configuration | distractor | lexical | multi-hop | paraphrase |
|---|---|---|---|---|
| BM25 only | 1.000 | 0.889 | 0.500 | 0.893 |
| Dense only | 1.000 | 0.889 | 0.500 | 0.857 |
| Hybrid (RRF) | 1.000 | 0.889 | 0.500 | 0.857 |
| Hybrid + rerank | 1.000 | 0.889 | 0.500 | 0.893 |

Multi-hop questions sit at 0.5 across every configuration. Those are the questions whose
answer requires combining two sections, and single-vector retrieval is the wrong tool
for them regardless of how the first stage is tuned.

### Is the benchmark big enough?

`python scripts/power_analysis.py`, simulating paired runs at a base recall@5 of 0.86:

| questions | +2% | +5% | +10% |
|---|---|---|---|
| 50 | 0.05 | 0.11 | 0.41 |
| 100 | 0.08 | 0.22 | 0.72 |
| 200 | 0.09 | 0.35 | 0.96 |
| 400 | 0.14 | 0.61 | 1.00 |
| 800 | 0.24 | 0.89 | 1.00 |

Each cell is the probability of detecting that improvement at p < 0.05; 0.80 is the
usual target. At the current size, even a **ten-point** improvement would be missed more
often than it is found. Any RAG benchmark of this size that reports a 2–3 point win is
reporting noise.

---

## What I tried that did not work

Kept here because the negative results were the informative ones.

- **Reranking on features alone.** The first version scored candidates purely on
  query-chunk overlap and discarded the retriever's own ranking. It lost 8 points of
  recall@1: a chunk that happens to repeat three question words outranks the chunk the
  retriever was confident about. Fixed by blending the first-stage rank back in as a
  prior (`prior_weight`), and the class docstring records why.
- **"The answer is in the next sentence."** Giving a bonus to the sentence after the best
  topical match sounded right and measured worse — dev answer accuracy 0.81 → 0.74. The
  parameter survives as `neighbour_bonus`, defaulting to 0.
- **Tuning that did not transfer.** The reranker sweep gained +3.7 points of recall@5 on
  dev and gained ~2 on test while *losing* 6 points of recall@1. With 27 dev questions,
  that is exactly what overfitting looks like.
- **The answer metric rewards padding.** `answer_contains` asks whether the expected
  string appears anywhere in the answer, so emitting three sentences instead of one can
  only help it. That is visible in the table above: each improvement also made answers
  longer. Trimming sentences scoring below half the best one (`min_score_ratio=0.5`) cut
  answers from 48 to 44 words and cost 1.9 points of accuracy — a real trade the metric
  scores as a loss. It ships off by default, with the length reported next to the
  accuracy so the trade stays visible.
- **nDCG above 1.0.** The first implementation assumed one relevant chunk per question.
  When a gold section is split across two chunks, DCG exceeds the ideal and nDCG came out
  at 0.99+. `tests/test_metrics.py::test_ndcg_never_exceeds_one_with_several_relevant_chunks`
  locks the fix in.

---

## The evaluation set

[`data/qa.jsonl`](data/qa.jsonl) — 78 hand-written questions over 11 documents, each
labelled with the document and section that answers it, plus the string the answer must
contain.

```json
{"qid": "q004", "question": "How long does inspection of a returned device take?",
 "gold_doc": "refund-policy", "gold_section": "Processing time",
 "answer_contains": ["3 business days"], "kind": "lexical", "split": "test"}
```

Questions are tagged by type so failures can be attributed rather than averaged away:

| kind | n | what it tests |
|---|---|---|
| `lexical` | 27 | the question reuses the document's own wording |
| `paraphrase` | 42 | same fact, different words — where dense retrieval should earn its place |
| `distractor` | 5 | the keyword appears in several documents; only one is right |
| `multi-hop` | 4 | the answer needs two sections |

The corpus is a fictional company's support knowledge base, written for this repo, so
there is no licensing question and no chance the content leaked into a pretrained model.

---

## Project layout

```
src/ragevals/
├── chunking.py      section-aware splitting, overlap windows, section rebuild
├── embeddings.py    LSA (default) and MiniLM backends behind one interface
├── index.py         exact cosine search over normalised vectors
├── bm25.py          BM25 Okapi, written out so the scoring is inspectable
├── retriever.py     dense / lexical / RRF fusion
├── rerank.py        feature reranker with a first-stage prior; cross-encoder optional
├── answer.py        question-type-aware extraction, citations, groundedness check
├── evaluate.py      recall@k, MRR, nDCG, answer accuracy, latency
├── stats.py         bootstrap CIs and paired significance
└── experiments.py   the ablations that generate results/

scripts/
├── tune_reranker.py    dev-split sweep
├── tune_answerer.py    dev-split sweep
└── power_analysis.py   how many questions this benchmark would need
```

## Swapping in neural models

The default backend is deterministic on purpose: CI reproduces the published numbers
byte for byte in seconds. Real embeddings and a real cross-encoder are one extra away.

```bash
pip install -e ".[minilm]"
ragevals eval --embedder minilm --reranker cross-encoder
```

An LLM answerer is behind `".[llm]"` and `ANTHROPIC_API_KEY`; it is held to the same
groundedness check as the extractive one, and an answer citing a source number that was
never offered is flagged rather than returned quietly.

```bash
ragevals ask "How long is the warranty?" --llm
```

## Development

```bash
make test       # 78 tests, 93% coverage
make lint       # ruff check + format
make eval       # fails the build if recall@5 drops below 0.80
make ablation   # regenerate results/
make tune       # dev-split sweeps
make power      # power analysis
```

CI runs the suite on Python 3.10/3.11/3.12, enforces the retrieval gate as a build step,
and builds the Docker image. **Retrieval quality is a test, not a vibe** — a change that
drops recall@5 below 0.80 fails the pipeline the same way a broken unit test would.

## What I would do next

1. **Grow the evaluation set to ~400 questions.** The power table says this is the only
   change that makes the other comparisons meaningful. Everything else is premature.
2. **Multi-hop retrieval.** Stuck at 0.5 recall. Needs query decomposition or an
   iterative retrieve-read loop, not a better single-vector ranker.
3. **A reranker worth its latency.** The cross-encoder path exists but is untested at
   scale here; with a bigger eval set it would be the first thing to measure properly.
4. **Per-question cost accounting.** Latency is tracked; tokens and currency are not.

## License

MIT — see [LICENSE](LICENSE).
