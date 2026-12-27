# RAG Pipeline Optimizer — Consolidated Experiment Log

Primary metric **nDCG@10** throughout (BEIR standard). Retriever backbone after Phase 2 is **E5-base-v2** (numpy matmul / exact). One header table per phase; full per-config numbers live in the per-phase CSVs under `results/`.

Phases 5 to 7 tested HyDE×N on 40 sampled questions per corpus. [Phase 5b](#phase-5b), at the end, repeats it on the full test sets and corrects it for FiQA.

---

## Phase 1 — Chunking strategy (NFCorpus, baselines)
*Question: which chunking strategy maximizes retrieval quality, and what's the floor?*

| Approach | nDCG@10 | Note |
|----------|--------:|------|
| BM25 (lexical baseline) | 0.3071 | sparse floor |
| MiniLM-L6 whole-doc | 0.3189 | dense floor |
| Best chunker (sentence, max-pool) | 0.3303 | +3.6% over whole-doc, but encoder-dependent |

**Finding:** chunking helps, but the lift is small and conditional on the encoder's context window — set up "the law" tested in Phase 2.

## Phase 2 — Embedding model + the chunking-vs-window law
*Question: which encoder, and does chunking still matter with a better one?*

| Model (whole-doc) | nDCG@10 SciFact | nDCG@10 NFCorpus |
|-------------------|----------------:|-----------------:|
| **E5-base-v2** | **0.7274** | **0.3529** |
| Nomic-v1.5 (8192-ctx) | 0.7076 | 0.3471 |
| BGE-small (512) | 0.7057 | 0.3444 |
| MiniLM-L6 (256) | 0.6484 | 0.3189 |
| BM25 | 0.6523 | 0.3071 |

**Findings:** (1) the encoder is a bigger lever than chunking — swapping MiniLM→E5 beat the best chunker by ~3×. (2) **THE LAW:** chunking lift over whole-doc falls monotonically with encoder window (+2.9%@256 → +2.1%@512 → +0.4%@8192). (3) Hybrid BM25+dense RRF *hurt* when the dense ranker is far stronger than BM25.

## Phase 3 — FAISS index structure & the ANN crossover
*Question: which index, and at what corpus size does ANN stop being a liability?*

| Corpus | N | exact nDCG@10 | single-q latency | best ANN |
|--------|--:|--------------:|-----------------:|----------|
| SciFact | 5,183 | 0.7274 | 0.25 ms | Flat (ANN not worth it) |
| NFCorpus | 3,633 | 0.3525 | 0.17 ms | Flat (ANN not worth it) |
| FiQA | 57,638 | 0.3987 | 2.08 ms | HNSW ef=128 (0.37 ms, 5.6×) |

**Findings:** below ~10k vectors an ANN index is pure overhead (IVF threw away 47% nDCG@10 to save 0.23 ms); HNSW only *pays* past ~40k vectors. IVF had no useful setting: it was slower than Flat or lost about 5% of nDCG@10 or more. Also falsified the Phase-2 "Nomic long-doc dilution" intuition.

## Phase 4 — Re-ranking (the lever that made retrieval worse)
*Question: does a cross-encoder re-ranker improve nDCG@10 over E5?*

| Approach | FiQA nDCG@10 | Δ vs E5 | Verdict |
|----------|-------------:|--------:|---------|
| E5 (no rerank) | 0.3987 | — | baseline |
| Oracle@100 (ceiling) | 0.7706 | +0.372 | ordering is the gap, candidates are fine |
| MiniLM-L6 (22M) @100 | 0.3862 | −0.012 | hurts |
| BGE-base (278M) @100 | 0.3134 | −0.085 | **worst of the four** |
| GPT-5.x listwise (n=30 subset) | 0.7203 | beats E5 | wins quality, $50/1k, 15 s/q |

**Findings:** 10 of 12 cross-encoder runs *reduced* nDCG@10 on a strong retriever, by up to 21%, and the other two tied within 0.001. The biggest cross-encoder was the worst on all three corpora. Reranking deeper was worse at every step. Re-rankers are *equalisers* (lift BM25 +0.10, drag E5 −0.01), helping only a weak first stage.

## Phase 5 — Query transformation (HyDE / multi-query / step-back / PRF)
*Question: does LLM query expansion beat a free no-LLM PRF on a strong retriever?*
*(LLM techniques on a stratified 40-query/corpus sample; ΔnDCG@10 vs sample-naive. PRF on full set.)*

| Technique | LLM? | SciFact Δ | NFCorpus Δ | FiQA Δ |
|-----------|:---:|----------:|-----------:|-------:|
| PRF / Rocchio (full set) | no | −0.001 | +0.013 | +0.005 |
| HyDE (single) | yes | **+0.123** | −0.003 | −0.075 |
| **HyDE×N (mean)** | yes | +0.116 | **+0.031** | **+0.040** |
| Multi-query (RRF) | yes | +0.018 | −0.006 | +0.035 |
| Step-back | yes | −0.032 | −0.089 | −0.045 |
| HyDE generator: Haiku→Opus (FiQA) | yes | — | — | −0.075 → −0.039 (both < naive) |

**Findings:** (1) **HyDE×N is the only transform that helps on all three corpora.** (2) Domain decides HyDE's sign (+0.12 on scientific abstracts, −0.075 on financial Q&A). (3) Step-back is actively harmful for dense retrieval. (4) A bigger generator narrows but doesn't flip a bad technique. (5) Free PRF buys *recall* (R@100 up on all three), not ranking. (6) Some transforms raise R@100 while lowering nDCG@10 — the input a re-ranker actually needs, reframing Phase 4.

---

## Phase 6 — Generation faithfulness (RAGAS) + the backward link + frontier generators
*Question: does any of the retrieval tuning change the generated answer, and does HyDE×N's recall finally make a re-ranker pay?*
*(Generation: Haiku over FiQA, n=24, 5 context conditions, fixed Haiku judge. Exp A/E on n=40 × 3 corpora.)*

**Exp B/C/D — FiQA generation by context condition (mean):**
| Context | Correctness | Faithfulness | Citation grounding | Refused |
|---------|------------:|-------------:|-------------------:|--------:|
| oracle (gold) | 0.604 | 0.944 | 1.00 | 0.13 |
| **HyDE×N top-5** | **0.604** | 0.993 | 1.00 | 0.21 |
| strong (E5 top-5) | 0.542 | 0.967 | 1.00 | 0.21 |
| closed-book | 0.396 | 0.000 | — | 0.04 |
| adversarial (E5 r40–60) | **0.250** | 0.831 | 1.00 | 0.58 |

**Exp E — backward link, cross-encoder over naive vs HyDE×N candidates (nDCG@10):**
| Corpus | E5 naive | HyDE×N raw | CE(naive) | CE(HyDE×N) |
|--------|---------:|----------:|----------:|-----------:|
| SciFact | 0.428 | **0.544** | 0.453 | 0.471 |
| NFCorpus | 0.362 | **0.393** | 0.372 | 0.384 |
| FiQA | 0.338 | **0.378** | 0.316 | 0.324 |

**Exp F — frontier generators, same E5 context, fixed Haiku judge (n=12 hard tail, mean naive nDCG@10=0.07):**
| Generator | Correctness | Faithfulness | Cost/1k |
|-----------|------------:|-------------:|--------:|
| Haiku | 0.250 | 0.917 | **$0.60** |
| Opus | 0.375 | 0.988 | $9.00 |
| Codex (GPT) | 0.375 | 0.967 | $50.00 |

**Findings:** (1) **Retrieval quality past "good enough" barely moves the answer** — strong→oracle raises context precision 0.234→1.0 for +6 pts correctness; HyDE×N ties oracle (within n=24 noise). (2) **Context poisoning:** wrong retrieval cuts correctness 54% (below closed-book) while the model stays 0.83 faithful to the garbage. (3) **No retrieval beats bad retrieval** (closed-book 0.40 > adversarial 0.25). (4) **Backward link half-works:** on these 40-question samples CE beat plain E5 on 2/3 corpora with either candidate list, but raw HyDE×N still wins everywhere → re-ranker redundant, not rescued. (5) **Frontier generators win the hard tail only** (+50% correctness at 15–83× cost); per-query router headroom ≤0.046 → not worth building.

---

## Phase 7 — End-to-end optimal pipeline + production + UI + tests
*Question: does the optimal pipeline beat naive RAG end to end (retrieval AND answer), and can it be productionised?*
*(Retrieval: naive E5 vs HyDE×N recomputed live from cached E5 vectors, n=40×3 corpora. Generation: Phase-6 FiQA judge cache replayed deterministically, n=24. One live smoke run.)*

**Exp 7.1 — retrieval, naive vs optimal (nDCG@10):**
| Corpus | Naive E5 | Optimal (HyDE×N) | Δ |
|--------|---------:|-----------------:|--:|
| SciFact | 0.4279 | **0.5436** | +0.116 |
| NFCorpus | 0.3624 | **0.3929** | +0.031 |
| FiQA | 0.3377 | **0.3779** | +0.040 |

**Exp 7.2 — FiQA generation by context condition (mean, n=24):**
| Context | Correctness | Faithfulness | Citation |
|---------|------------:|-------------:|---------:|
| Oracle (gold) | 0.604 | 0.94 | 1.00 |
| **Optimal (HyDE×N)** | **0.604** | 0.99 | 1.00 |
| Naive (E5) | 0.542 | 0.97 | 1.00 |
| Closed-book | 0.396 | 0.00 | — |
| Adversarial | 0.250 | 0.83 | 1.00 |

**Exp 7.3 — live end-to-end smoke:** free-text FiQA query → 4 HyDE hypotheticals → 5 retrieved passages → cited Haiku answer at **citation grounding 1.00**, 36.8 s (CLI overhead).

**Findings:** (1) **The optimal pipeline ties the gold oracle on answer correctness (0.604)** and beats naive E5 (+0.063) — a cheap generator on a reliable retriever ≈ perfect retrieval. (2) Retrieval lift (+0.03-0.12 nDCG@10) converts to only +0.06 answer correctness — diminishing downstream returns. (3) Context poisoning (adversarial 0.250 < closed-book 0.396 at 0.83 faithful) is the deployment risk → spend on reliability. Shipped in June as `src/pipeline.py` with 45 offline tests and a Streamlit UI. A plain web page has since replaced the Streamlit UI, and there are now 80+ tests.

---

### FINAL production recommendation (all 7 phases)
**E5-base-v2, whole-doc, exact (Flat) search below ~40k vectors / HNSW ef=128 above; skip the cross-encoder re-ranker entirely (redundant even on HyDE×N's better candidates); apply HyDE×N when an LLM-budget exists (especially on abstract-like corpora), else free PRF for a recall bump; generate with a cheap model (Haiku) + citation enforcement for the easy/mid majority and reserve a frontier generator for the hard tail.** End-to-end (Phase 7), this pipeline ties the unreachable gold-oracle on answer correctness (0.604) while beating naive RAG (0.542). Retrieval gains past "good enough" barely move the answer, but a *wrong* retrieval actively poisons it (correctness below closed-book at 0.83 faithfulness) — so spend the budget on retrieval **reliability**, not extra ranking precision. Production code: `src/pipeline.py` · `src/predict.py` · `src/evaluate.py`; demo: `app.py`. **Project complete (7/7).**

---

<a id="phase-5b"></a>
## Phase 5b: the question's share of the HyDE vector (2026-12-27)

*(Full BEIR test sets, 4 hypotheticals per question from `claude-haiku-5-5`, `python -m src.hyde_weight`. 70% scores best on FiQA's 500 validation questions.)*

| nDCG@10 | Questions | Question only | Equal average | Question at 70% |
|---|--:|--:|--:|--:|
| FiQA | 648 | 0.399 | 0.368 | **0.433** |
| FiQA, second set of hypotheticals | 648 | 0.399 | 0.356 | **0.434** |
| SciFact | 296 | 0.726 | **0.773** | 0.762 |
| NFCorpus | 322 | 0.353 | **0.377** | 0.370 |

**Findings:** (1) The Phase 5 result that an equal average helps on all three corpora does not hold for FiQA on the full test set. (2) With the question at 70%, HyDE×4 beats the plain question on all three. On SciFact and NFCorpus the equal average scores slightly higher; the app uses 70% because it searches FiQA. (3) The best Phase 4 re-ranker still hurts the new search on FiQA (0.433 to 0.393). (4) The recommendation above stands, with HyDE×N weighted 70/30 instead of averaged equally. The 0.604 answer score was measured with the old search and has not been re-run. (5) BM25 with stemming, a stop list and the BEIR paper's settings (k1=0.9, b=0.4) scores 0.239 on the same 648 FiQA questions, so the app's search is 81% higher. The script prints both. With b=0.75 BM25 scores 0.253 (k1=1.2) and 0.254 (k1=1.5).
