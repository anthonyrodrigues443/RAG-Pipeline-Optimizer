# RAG Pipeline Optimizer

Most RAG advice is folk remedies. This project isolates each lever (chunking, embeddings, index, re-ranker, query transform, generator) and measures it on three BEIR corpora, with an eval harness validated against published BM25 numbers.

[![CI](https://github.com/anthonyrodrigues443/RAG-Pipeline-Optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/anthonyrodrigues443/RAG-Pipeline-Optimizer/actions/workflows/ci.yml)

**Headline: none of the four cross-encoder re-rankers tested gave a meaningful gain over dense retrieval on any of the three corpora.** Reranking E5's top 100 lowered nDCG@10 on SciFact and FiQA for all four; on NFCorpus two lowered it and the two MiniLMs tied (within 0.001). Re-rankers are equalisers. They lift a weak BM25 first stage and drag a strong dense one down onto the same band. The most-recommended RAG lever does not pay for itself here.

| Configuration | Metric | Score |
|---------------|--------|------:|
| BM25 baseline | SciFact nDCG@10 | 0.652 |
| Dense MiniLM-L6 | SciFact nDCG@10 | 0.648 |
| E5-base-v2, whole docs | SciFact nDCG@10 | **0.727** |
| E5 + best cross-encoder re-ranker (MiniLM-L12) | SciFact nDCG@10 | 0.694 |
| **The app's search: E5 + HyDE×4, question at 70%, no re-ranker** | FiQA nDCG@10, all 648 questions | **0.433** (E5 alone 0.399, BM25 0.239) |
| E5 + HyDE×2 at equal weight, no re-ranker, Haiku + citation enforcement | FiQA answer correctness, 24 questions | **0.604** (ties the 0.604 gold-oracle ceiling) |
| Adversarial (plausible-but-wrong) context | FiQA answer correctness | 0.250, below 0.396 closed-book |

Run it:

```bash
git clone https://github.com/anthonyrodrigues443/RAG-Pipeline-Optimizer.git && cd RAG-Pipeline-Optimizer
pip install -r requirements.txt
pytest -q                                                # offline test suite: no data, models, or network
python -m src.predict "How is freelance income taxed?"   # end-to-end cited answer (first run builds the index)
python -m src.evaluate --phase7                          # replay the Phase 7 comparison (2 hypotheticals, equal average)
python -m src.hyde_weight                                # reproduce the full-test-set HyDE table (Phase 5b)
python app.py                                            # web demo at http://localhost:8502
```

**Live answers need an LLM.** `src.predict` and the app use whichever of these you have:

```bash
echo "ANTHROPIC_API_KEY=..." >> .env   # Anthropic API (bills your account), or
ollama pull gemma4:12b                 # a free local model through Ollama
```

If both are available the API key wins. Set `LLM_PROVIDER=ollama` or `LLM_PROVIDER=anthropic` to choose, and
`OLLAMA_MODEL` or `ANTHROPIC_MODEL` to change the model. These can all go in `.env`, which git ignores.
Restart the app after changing it.

**The first live question builds the search index.** It downloads FiQA and embeds all 57,638 posts, which took
about 10 minutes on an M5 GPU and 40 on CPU. It happens once and resumes if interrupted. Set
`EMBED_DEVICE=cpu` if your GPU misbehaves. GPU builds use half precision: full-corpus scores are unchanged to about
0.0005, but the 40-query samples can move by about 0.01, so build on CPU to reproduce those exactly
(delete `data/processed/emb_cache` first if you already have an index).
The app's example questions use saved results and need none of this.

## Why I built this

I kept reading contradictory RAG advice: chunk at 512 tokens, always add a re-ranker, HyDE helps, put everything in HNSW. None of it came with measurements at the corpus sizes most RAG systems actually run at. So I built an eval harness, validated it against published BEIR BM25 numbers (SciFact 0.652 vs about 0.665), and measured each lever in isolation on SciFact, NFCorpus, and FiQA. Four of the most repeated recommendations came out wrong, conditional, or actively harmful at this scale. Every number in this repo comes from an executed notebook or a deterministic eval script.

## The full research log

This is the project's research log, built one phase at a time (Mon–Sun), with Phase 5b added in December 2026 to re-test
one of its claims on the full test sets. Every number below is produced by an executed notebook or a deterministic eval script, not asserted.

---

### ✅ The optimal pipeline (the 7-phase verdict)

Every box below is a *finding*, not a default. The arrows are the data path; the annotations are why each choice won.

```mermaid
flowchart LR
    Q[User query] --> B{LLM budget?}
    B -- yes --> HY["HyDE×4<br/>LLM writes 4 hypothetical answers<br/>search vector = 70% question, 30% answers"]
    B -- no --> QE["E5 query embed<br/>(free PRF for a recall bump)"]
    DOCS[("BEIR corpus<br/>E5-base-v2, whole-doc<br/>(no chunking)")] --> R
    HY --> R["Exact cosine top-k<br/>NumPy matmul over every post"]
    QE --> R
    R --> X["❌ no re-ranker<br/>no cross-encoder tested gave a real gain"]
    X --> C["top-5 context"]
    C --> G["Haiku generator<br/>cite ONLY the passages"]
    G --> A["Grounded, cited answer"]
```

`app.py` runs the HyDE path. The free PRF branch, HNSW for larger corpora and a frontier model for hard questions were
only measured.

> **Recommendation:** E5-base-v2 over **whole documents**; **exact** NumPy top-k (Flat below ~40k vectors, HNSW
> `ef=128` above); **skip the cross-encoder re-ranker entirely**; apply **HyDE×N with the question at 70% of the
> vector** when an LLM budget exists (free PRF otherwise); generate with a **cheap model + citation enforcement** for the easy/mid majority and reserve a
> frontier generator for the hard tail. **Spend the budget on retrieval *reliability*, not extra ranking precision** —
> gains past "good enough" barely move the answer, but a *wrong* retrieval actively poisons it.

#### End-to-end: the optimal pipeline vs naive RAG

**Retrieval** (nDCG@10 on the full test sets, 4 hypotheticals per question, from [Phase 5b](#phase-5b)):

| Corpus | Questions | E5, question only | HyDE×4, equal average | HyDE×4, question at 70% |
|--------|----------:|------------------:|----------------------:|------------------------:|
| FiQA     | 648 | 0.399 | 0.368 | **0.433** |
| SciFact  | 296 | 0.726 | **0.773** | 0.762 |
| NFCorpus | 322 | 0.353 | **0.377** | 0.370 |

On SciFact and NFCorpus the equal average scores slightly higher. The app uses 70% because it searches FiQA, and 70%
beats the plain question on all three.

An earlier version of this page reported an equal average as a win on all three (+0.116, +0.031, +0.040). That was
measured with 2 hypotheticals on 40 sampled questions per corpus. Averaged over all 648 FiQA questions, with the app's
4, it is a loss.

**Generation** (FiQA, n=24, Haiku generator + fixed Haiku judge — same cheap model. Closed-book answers
from memory; every other row may use only its context). Faithfulness is averaged over the answers that
made at least one checkable claim, not all 24: adversarial 13, naive 20, optimal 21, oracle 22, closed-book 24:

| Context condition | Answer correctness | Faithfulness | Citation grounding |
|-------------------|-------------------:|-------------:|-------------------:|
| Oracle (gold ceiling) | 0.604 | 0.94 | 1.00 |
| **HyDE×2, equal average, top-5** | **0.604** | 0.99 | 1.00 |
| Naive (E5 top-5) | 0.542 | 0.97 | 1.00 |
| Closed-book (no retrieval) | 0.396 | 0.00 | — |
| **Adversarial (plausible-wrong)** | **0.250** | 0.83 | 1.00 |

These answers were scored with the June search (2 hypotheticals, equal average). They have not been re-scored with the
70% search.

**The headline:** a cheap Haiku generator on the June search **ties the unreachable gold oracle (0.604)** and
beats naive E5 (+0.063). But feed it plausible-but-wrong passages and correctness collapses to **0.250 — *below*
closed-book (0.396)** — while the model stays **0.83 "faithful"** to the garbage. Told to use only those
passages, it mostly says the answer is not there (14 of 24 questions), so it scores below answering from memory.

![end-to-end](results/phase7_end_to_end.png)

#### Try it — the interactive demo

A small web app answers personal finance questions from the FiQA posts and shows its sources, with one chart of how
answer quality falls when retrieval goes wrong. ([`app.py`](app.py) · `python app.py`)

![RAG Pipeline Optimizer UI](results/ui_screenshot.png)

*The demo page: a saved FiQA answer with every claim linked back to the post it came from, and the same 24
questions scored under four context conditions. Wrong posts (25) lands below no posts at all (40).*

#### What each phase decided

| Phase | Component | Verdict | Evidence |
|------:|-----------|---------|----------|
| 1 | **Chunking** | Whole-doc; chunking is *encoder-bounded*, not free lift | Best chunker +3.6% on NFCorpus, but fixed 256/512/1024 span just 0.004 nDCG@10 with a 256-tok encoder |
| 2 | **Embedding** | **E5-base-v2** — the dominant lever | MiniLM→E5 = +12.2%/+10.7% nDCG@10, ~3× any chunking gain; hybrid BM25+dense RRF *hurt* |
| 3 | **Index** | Exact Flat below ~40k vectors; HNSW above | IVF is Pareto-dominated at every N; ANN *loses* nDCG to save sub-ms below the crossover |
| 4 | **Re-ranker** | **None** | No cross-encoder gave a meaningful gain over a strong E5 stage, and most hurt it; the 278M model was worse than the 22M one |
| 5 | **Query transform** | **HyDE×N** | Best of five transforms on 40 sampled questions per corpus; single-HyDE flipped sign by domain (+0.12 / −0.075). Re-tested in Phase 5b |
| 5b | **HyDE weight** | Question at 70%, hypotheticals share 30% | On the full test sets an equal average costs FiQA 0.031 nDCG@10; at 70% HyDE×4 beats the plain question on all 3 corpora (+0.034 / +0.036 / +0.016) |
| 6 | **Generation** | Cheap model + citation enforcement; frontier only on the hard tail | Retrieval past "good enough" barely moves the answer; wrong retrieval poisons it below closed-book |
| 7 | **End-to-end** | Optimal pipeline ties the gold oracle; spend budget on retrieval *reliability* | HyDE×2 correctness 0.604 = oracle; live pipeline ships a cited answer (grounding 1.00) |

📦 Production code: [`src/pipeline.py`](src/pipeline.py) · [`src/predict.py`](src/predict.py) ·
[`src/evaluate.py`](src/evaluate.py) · [`src/hyde_weight.py`](src/hyde_weight.py) · [`src/llm.py`](src/llm.py) — 82 offline tests.

---

### Phase 1 — Foundation, eval harness & the chunking question ✅ (2026-06-01)

**Question:** Which chunking strategy maximizes retrieval quality — fixed 256/512/1024 vs recursive vs sentence
vs whole-document?

#### Headline finding
> **78.6% of NFCorpus documents overflow the embedding model's 256-token window — yet chunking buys only
> +3.6% nDCG@10, and only via *finer granularity*. Chunks larger than the encoder window (512/1024 tokens) are
> statistically identical to not chunking at all (spread = 0.004 nDCG@10).**
> The widely-repeated "use 512–1024 token chunks" advice is contingent on a long-context embedder — not a law.

#### Harness validation (so the rest of the project is trustworthy)
| Dataset | Our BM25 nDCG@10 | Published (BEIR) | Δ |
|---------|-----------------:|-----------------:|---:|
| SciFact | 0.6523 | ≈0.665 | −0.013 |
| NFCorpus | 0.3071 | ≈0.325 | −0.018 |

#### Chunking ablation (NFCorpus, ranked by nDCG@10)
| Strategy | #chunks | nDCG@10 | MRR@10 | Δ vs whole-doc |
|----------|--------:|--------:|-------:|---------------:|
| sentence | 37,372 | **0.3303** | 0.5296 | **+3.6%** |
| fixed_128 | 13,100 | 0.3282 | 0.5138 | +2.9% |
| fixed_256 | 7,099 | 0.3208 | 0.5106 | +0.6% |
| fixed_1024 | 3,644 | 0.3193 | 0.5104 | +0.2% |
| doc (control) | 3,633 | 0.3188 | 0.5068 | — |
| recursive_256 | 7,056 | 0.3175 | 0.5115 | −0.4% |
| fixed_512 | 3,980 | 0.3164 | 0.5071 | −0.7% |

![chunking comparison](results/chunking_comparison.png)

**Takeaways:** (1) gains come from granularity *below* the window, not from recovering truncated text;
(2) `recursive_256` and `fixed_512` actually *underperformed* doing nothing — a caution against cargo-culting
"recursive is the safe default."

📓 [`notebooks/phase1_foundation_chunking.ipynb`](notebooks/phase1_foundation_chunking.ipynb) ·
📄 [`reports/day1_phase1_report.md`](reports/day1_phase1_report.md)

---

### Iteration Summary

#### Phase 1: Foundation, Eval Harness & the Chunking Question — 2026-06-01

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** A 7-way chunking ablation (fixed 128/256/512/1024, recursive, sentence, whole-doc) on NFCorpus, after validating the eval harness against published BEIR BM25 numbers (SciFact 0.6523 vs ≈0.665; NFCorpus 0.3071 vs ≈0.325). Best chunker `sentence` hit **nDCG@10 0.3303**.<br><br>
**What worked best:** `sentence` chunking (+3.6% vs whole-doc) — it wins by granularity *below* the encoder window, ranking the first relevant passage higher (MRR@10 0.530 vs 0.507), not by recovering truncated text.

</td>
<td align="center" width="24%">

<img src="results/chunking_comparison.png" width="220">

</td>
<td valign="top" width="38%">

**Key Insight:** Chunking is encoder-bounded, not free lift — fixed 256/512/1024 span just 0.004 nDCG@10. "Use 512–1024 token chunks" is contingent on a long-context embedder, not a law.<br><br>
**Surprise:** 78.6% of NFCorpus docs overflow the 256-token window, yet chunking buys only +3.6% — and `recursive_256` (−0.4%) and `fixed_512` (−0.7%) actually *underperformed* doing nothing.<br><br>
**Research:** Chroma Research, 2024 — reported a ~9% recall spread across chunkers, so we expected chunking to matter a lot (it didn't, with a 256-tok encoder). NVIDIA, 2024 — page-level chunking won, framing the granularity ablation.<br><br>
**Best Model So Far:** Dense MiniLM + `sentence` chunking — NFCorpus nDCG@10 **0.3303** (SciFact BM25 0.6523 validates the harness).

</td>
</tr>
</table>

#### Phase 2: Embedding Head-to-Head & the Chunking-vs-Context-Window Law — 2026-06-02

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** A 4-encoder leaderboard (MiniLM/BGE-small/E5-base-v2/Nomic-v1.5) on the same validated harness, then a chunking-law sweep across 256→512→8192-token windows. Winner **E5-base-v2** hit nDCG@10 **0.7274 (SciFact) / 0.3529 (NFCorpus)** — the MiniLM→E5 jump is +12.2% / +10.7%, ~3× any chunking gain.<br><br>
**What worked best:** E5-base-v2 (whole-doc, 512-window, 768d) won both datasets. The encoder is the dominant lever — pick it before tuning chunk size.

</td>
<td align="center" width="24%">

<img src="results/phase2_chunk_law.png" width="220">

</td>
<td valign="top" width="38%">

**Key Insight:** THE LAW — best-chunker lift over whole-doc falls monotonically as the encoder window grows: +2.9% @256 → +2.1% @512 → +0.4% @8192. Chunking is a crutch for short-context encoders, not a universal win. Phase-1's falsifiable prediction confirmed.<br><br>
**Surprise:** Hybrid RRF (BM25+E5) *lowered* nDCG@10 on both datasets — fusing a far-weaker lexical ranker pollutes the top ranks. It only helped deep recall (NFCorpus R@100 0.3197→0.3255). RRF pays only when both retrievers are comparably strong.<br><br>
**Research:** Nussbaum et al., 2024 (Nomic Embed) — open 8192-token embedder, so we used it as the long-context data point that breaks the chunking law. Cormack et al., 2009 (RRF) — score-free fusion, so we tried it for hybrid (and found its precondition).<br><br>
**Best Model So Far:** E5-base-v2 (whole-doc) — SciFact nDCG@10 **0.7274**, NFCorpus **0.3529**; carried forward as the default encoder.

</td>
</tr>
</table>

#### Phase 3: Retrieval Index Structure & the ANN Crossover — 2026-06-03

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** Which FAISS index (Flat/IVF/HNSW/IVFPQ) to put E5 embeddings in, and at what corpus size an approximate index stops being a liability — traced across 3.6k→57k vectors after embedding a third BEIR corpus, FiQA-2018 (57,638 docs). Headline: at 57k, HNSW `ef=128` is **5.6× faster than exact Flat** (0.37 ms vs 2.08 ms) for just −0.004 nDCG@10.<br><br>
**What worked best:** Below ~10k vectors, a 2-line NumPy/Flat matmul wins on quality, latency, build time AND RAM. HNSW only earns its keep past the crossover (~40k+).

</td>
<td align="center" width="24%">

<img src="results/phase3_crossover.png" width="220">

</td>
<td valign="top" width="38%">

**Key Insight:** The decision crossover is ~tens of thousands of vectors. HNSW technically passes Flat at N≈1k but the gap only clears a meaningful 1 ms at ~40k. Most RAG knowledge bases (10³–10⁵ vectors) are below the point where an ANN index helps.<br><br>
**Surprise:** IVF is Pareto-dominated by HNSW at *every* N — exact-quality IVF (`nprobe=nlist`) is **slower than brute force even at 57k** (3.12 ms vs Flat's 2.08 ms), and IVF `nprobe=1` throws away 47% nDCG@10 to save 0.36 ms.<br><br>
**Research:** Johnson, Douze & Jégou, 2019 (FAISS) — the IVF/PQ knobs and `nlist≈4·√N` heuristic. Couchbase/BigData Boutique, 2025 — the cited "HNSW 70× faster" claim measured at **10M** vectors, which this phase stress-tested at RAG scale and found doesn't transfer. Bonus: Nomic long-doc *dilution* hypothesis falsified (Spearman +0.009).<br><br>
**Best Model So Far:** E5-base-v2 (whole-doc) — SciFact nDCG@10 **0.7274**, NFCorpus **0.3525**, FiQA-2018 **0.3987**; served Flat below ~10k, HNSW `ef=128` above ~40k.

</td>
</tr>
</table>

#### Phase 4: Re-ranking — the #1 RAG quality lever made retrieval *worse* — 2026-06-04

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** A cross-encoder re-ranker zoo (TinyBERT-L2 4M → MiniLM-L6/L12 → BGE-base 278M) re-scoring E5's top-100 across SciFact/NFCorpus/FiQA, plus an LLM listwise re-ranker (GPT-5.x / Claude Opus & Haiku) on the top 10 of 30 FiQA questions. Hypothesis: bigger re-ranker → higher nDCG@10. **Result: no cross-encoder meaningfully beat the E5 baseline on any corpus; 10 of 12 runs were worse and the two MiniLMs tied it on NFCorpus** (mean −0.014 to −0.071), and the 278M BGE was the *worst* on all 3.<br><br>
**What worked best:** Not re-ranking at all. The only cross-encoder configs to beat E5 by more than 0.001 were MiniLM-L6 at **depth 10 and 25** on FiQA (0.4037 and 0.4024 vs 0.3987), so re-rank shallow or skip.

</td>
<td align="center" width="24%">

<img src="results/phase4_reranker_zoo.png" width="220">

</td>
<td valign="top" width="38%">

**Key Insight:** Re-rankers are *equalisers, not amplifiers* — Exp 4.4 shows the same MiniLM-L6 lifts BM25 **+0.10** and drags E5 **−0.01** onto its own ~0.35 band. "Re-rankers always help" is an artifact of benchmarking them on a weak BM25 first stage; re-rank a retriever that already clears the re-ranker's ceiling and you buy latency to *lose* accuracy.<br><br>
**Surprise:** Bigger = worse, in both families — 278M BGE was the worst cross-encoder, and **Claude Opus re-ranking (0.644) lost to doing nothing (0.651)** while smaller Haiku helped. Deeper is also monotonically worse (FiQA 0.404 @10 → 0.379 @200). On 30 FiQA questions that already had a right post in the top 10, GPT-5.x beat E5 by the most (0.720 vs 0.651), at $50/1k and 15 s/query. A 22M cross-encoder got 0.681 there at $0.001/1k and 49 ms, but its best gain over all 648 questions was 0.005.<br><br>
**Research:** Nogueira & Cho, 2019 (BERT re-ranking) — the cross-encoder paradigm we stress-tested. Sun et al., 2023 (RankGPT) — listwise LLM re-ranking, the protocol for the frontier head-to-head. BEIR (Thakur, 2021) already hinted MS-MARCO cross-encoders transfer unevenly out-of-domain — the thread this phase pulled.<br><br>
**Best Model So Far:** E5-base-v2 (whole-doc, **no re-ranker**) — SciFact nDCG@10 **0.7274**, NFCorpus **0.3532**, FiQA-2018 **0.3987**. Re-ranking ruled out as a default lever; revisited only on a weak (BM25) first-stage path.

</td>
</tr>
</table>

#### Phase 5: Query Transformation — the only safe LLM trick is HyDE×N — 2026-06-05

> **Corrected in [Phase 5b](#phase-5b), December 2026.** The HyDE×N gain below comes from 40 sampled questions per
> corpus, a third of them picked because E5 had failed them. On all 648 FiQA questions, an equal average with the app's
> 4 hypotheticals scores below the plain question.

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** Does expensive LLM query expansion (HyDE, multi-query, step-back) beat a free, no-LLM embedding-space PRF on a *strong* E5 retriever? Five transforms scored on a hard-query stratified sample across SciFact/NFCorpus/FiQA, plus a full-set PRF sweep and a Haiku-vs-Opus HyDE generator ablation. Headline: **HyDE×N is the only transform positive on all three corpora** (+0.116 / +0.031 / +0.040 ΔnDCG@10).<br><br>
**What worked best:** HyDE×N (mean of 2 hypothetical passages + the original query; the app uses 4; the Phase 5 to 7 scores were measured at 2) — folding the real query back in converts single-HyDE's volatility into a consistent win, turning FiQA's −0.075 loss into a +0.040 gain.

</td>
<td align="center" width="24%">

<img src="results/phase5_query_techniques.png" width="220">

</td>
<td valign="top" width="38%">

**Key Insight:** Domain decides HyDE's sign — +0.123 on scientific abstracts (corpus is literally written in the form HyDE hallucinates), −0.075 on messy financial Q&A. The corpus writing style, not the LLM, determines whether a hallucinated ideal answer helps or misleads.<br><br>
**Surprise:** A bigger generator narrows but does **not** flip a bad technique — Opus-HyDE (−0.039) still loses to the raw query on FiQA, same as Haiku-HyDE (−0.075). Step-back prompting is actively harmful for dense retrieval (−0.03 to −0.09): a reasoning-QA trick that doesn't transfer. Echo of Phase 4's "bigger re-ranker was worse."<br><br>
**Research:** Gao et al., 2022 (HyDE) — gains largest on *weak* encoders, a warning flag for strong E5, so we added a free PRF bar any LLM trick must clear. Zheng et al., 2023 (step-back) — built for reasoning QA, tested whether it transfers (it doesn't). Rocchio, 1971 (PRF) — run free in embedding space on cached vectors.<br><br>
**Best Model So Far:** E5-base-v2 (whole-doc, no re-ranker) + **HyDE×N** where domain suits — SciFact nDCG@10 **0.7274**, NFCorpus **0.3532**, FiQA-2018 **0.3987**; HyDE×N adds a robust query-side lift, free PRF buys Recall@100 on all three.

</td>
</tr>
</table>

---

#### Phase 6: Generation & Faithfulness — does any of the retrieval work change the answer? — 2026-06-06

<table>
<tr>
<td valign="top" width="38%">

**What was tested:** Five phases moved one retrieval number (nDCG@10). Phase 6 closes the loop: build a real RAG generator (Haiku over FiQA), sweep context quality **oracle → strong (E5) → HyDE×N → adversarial → none**, and score RAGAS **faithfulness / answer-relevancy / correctness-vs-gold / citation-grounding** with a *fixed* Haiku judge. Plus the Phase-4/5 carry-overs: the cross-encoder **backward link** and the per-query **router** ceiling.<br><br>
**What worked best:** **HyDE×N top-5 ties the gold oracle on answer correctness (0.604)** at a quarter of the context precision — the LLM only needs one relevant passage in the window.

</td>
<td align="center" width="24%">

<img src="results/phase6_generation_headline.png" width="240">

</td>
<td valign="top" width="38%">

**Key Insight (close the loop):** retrieval quality *past "good enough"* barely moves the answer — going from strong E5 to a perfect oracle (context-precision 0.234→1.0) lifts correctness just 6 points (0.542→0.604). The five-phase nDCG@10 chase has steeply diminishing **downstream** returns.<br><br>
**Surprise (context poisoning):** feeding plausible-but-wrong passages **cut correctness by 54% (0.54→0.25), *below* closed-book**, while the model stayed **0.83 faithful** to the garbage — told to use only those passages, it mostly says the answer is not there (14 of 24 questions). And **no retrieval beats bad retrieval** (closed-book 0.40 > adversarial 0.25).<br><br>
**Backward link (closes Phase 4/5):** re-ranking HyDE×N's higher-recall candidates flips the cross-encoder from harmful to *helpful-vs-naive* on 2/3 corpora — but **raw HyDE×N still beats CE-on-HyDE×N everywhere**: better retrieval makes the re-ranker *redundant*, not rescued.<br><br>
**Frontier (same context, fixed judge):** on the hard tail, Opus & Codex(GPT) convert **+50% more answers correct** (0.375 vs 0.250) at **15–83× the cost** — cheap model + good retrieval suffices for the majority; pay for the frontier generator only on the hard tail.<br><br>
**Research:** Es et al., 2023 (RAGAS) re-implemented with a Claude judge + E5; HyDE candidates reused from Phase 5. Self-reviewed adversarially — all numeric claims re-derived from the CSVs; confounds documented in the report.

</td>
</tr>
</table>

---

#### Phase 7: End-to-End Optimal Pipeline + Production + UI — 2026-06-07

> **Corrected in [Phase 5b](#phase-5b), December 2026.** The retrieval gains below are from the same 40-question samples.
> The pipeline now gives the question 70% of the search vector.

<table>
<tr>
<td valign="top" width="38%">

**What was built:** The consolidated pipeline as importable production code — [`src/pipeline.py`](src/pipeline.py) (E5 whole-doc + exact NumPy top-k + HyDE×N, **no re-ranker** + Haiku generator with citation enforcement), [`src/predict.py`](src/predict.py), [`src/evaluate.py`](src/evaluate.py), a web demo, and 77 offline tests. Then the end-to-end question: does the optimal pipeline beat naive RAG on *both* retrieval and the answer?<br><br>
**What worked best:** Optimal HyDE×N lifts retrieval nDCG@10 on all 3 corpora (+0.116/+0.031/+0.040) **and** ties the gold oracle on FiQA answer correctness (0.604 vs naive 0.542).

</td>
<td align="center" width="24%">

<img src="results/phase7_end_to_end.png" width="240">

</td>
<td valign="top" width="38%">

**Key Insight:** A cheap generator on a *reliable* retriever matches an unreachable perfect oracle. The 6-phase nDCG@10 chase pays off downstream only up to "good enough" — beyond that, reliability beats precision.<br><br>
**Surprise (live):** the production pipeline answered an unseen FiQA query end-to-end — 4 HyDE hypotheticals → 5 retrieved passages → a cited answer at **citation-grounding 1.00** — in one CPU pass (36.8 s incl. CLI overhead; 5-10× faster via direct API).<br><br>
**Honest reporting:** answer-correctness numbers replay the Phase-6 fixed-judge cache deterministically (zero new LLM calls); retrieval is recomputed live from the cached E5 vectors. Latency includes CLI startup.<br><br>
**Ships:** E5-base-v2 whole-doc + HyDE×N + no re-ranker + Haiku w/ citations. See the top-of-README diagram.

</td>
</tr>
</table>

---

<a id="phase-5b"></a>
#### Phase 5b: HyDE re-tested on the full test sets (2026-12-27)

Phase 5 averaged the question with its hypothetical answers and called it a win on all three corpora, from 40 sampled
questions each. This phase re-ran it on the full test sets, with the 4 hypotheticals the app really uses
(`claude-haiku-5-5`, the app's own prompt).

**The equal average hurts the corpus the app runs on.** With 4 hypotheticals the question is only a fifth of the search
vector, so four guesses outvote it. FiQA drops from 0.399 to 0.368 (95% range of the change: -0.052 to -0.009).

**Giving the question 70% fixes it.** FiQA's 500 validation questions, which share none with the test questions,
score best at 70%. On the 648 test questions the curve is almost flat from 65% to 80% (0.431 to 0.433).

| nDCG@10 | Questions | Question only | Equal average | Question at 70% | Gain over question only (95% range) |
|---------|----------:|--------------:|--------------:|----------------:|:------------------------------------|
| FiQA validation | 500 | 0.425 | 0.380 | **0.469** | used to pick the weight |
| **FiQA** | 648 | 0.399 | 0.368 | **0.433** | +0.034 (+0.023 to +0.045) |
| FiQA, second set of hypotheticals | 648 | 0.399 | 0.356 | **0.434** | +0.035 (+0.024 to +0.047) |
| SciFact | 296 | 0.726 | **0.773** | 0.762 | +0.036 (+0.020 to +0.053) |
| NFCorpus | 322 | 0.353 | **0.377** | 0.370 | +0.016 (+0.009 to +0.024) |

<img src="results/phase5b_hyde_weight.png" width="560">

In plain terms, a relevant FiQA post reaches the top 5 for 65 of 100 questions, against 60 for the question alone, 56
for the equal average and 40 for keyword search. That keyword search is BM25 with stemming and a stop list (0.239
nDCG@10, close to the published 0.236), which is stronger than the plain BM25 used in Phases 1 to 4 (0.218).

**The re-ranker still does not pay.** The best of the four from Phase 4 (MiniLM-L12) takes the new search from 0.433
down to 0.393 on FiQA (95% range of the change: -0.060 to -0.020). `python -m src.hyde_weight --rerank` repeats it.

**What this does not show:** whether the written answers improve, or how hypotheticals from another model behave. On
SciFact and NFCorpus the equal average scored slightly higher than 70%, but both ranges include zero (-0.028 to +0.006
and -0.018 to +0.004). The model declined to write hypotheticals for 4 SciFact questions and 1 NFCorpus question, so
those are left out. For 4 more SciFact questions and 1 FiQA question it wrote a refusal as text. Those stay in, because
the app would search with that text too.

---

### Roadmap
| Phase | Focus | Status |
|------:|-------|--------|
| 1 | Chunking — fixed/recursive/semantic/sentence/doc; build + validate eval harness | ✅ |
| 2 | Embeddings head-to-head (MiniLM vs BGE vs E5 vs GTE vs long-context) + hybrid BM25+dense | ✅ |
| 3 | Retrieval — dense vs sparse vs hybrid fusion; index structures | ✅ |
| 4 | Re-ranking — cross-encoder / ColBERT; tuning + error analysis | ✅ |
| 5 | Query techniques (HyDE, multi-query, step-back) + **LLM head-to-head** | ✅ |
| 6 | Generation faithfulness (RAGAS) + backward-link rerank + **frontier generators** | ✅ |
| 7 | End-to-end optimal pipeline + web demo + tests | ✅ |
| 5b | HyDE weight re-tested on the full test sets; app switched to 70% question | ✅ |

### Datasets
Three **BEIR** tasks, loaded at runtime from the HF Hub (nothing committed): **SciFact** (clean, sparse-binary —
harness validation), **NFCorpus** (graded relevance, longer medical docs — the chunking arena), and **FiQA-2018**
(57,638 docs — the ANN-crossover stress test and the generation/RAGAS arena). See [`data/README.md`](data/README.md).

### Primary metric
**`nDCG@10`** — the BEIR leaderboard metric, rank/grade-aware, and the best-correlated retrieval proxy for
end-to-end RAG quality. Secondary: Recall@10, Recall@100, MRR@10.

### Setup
The "Run it" block at the top covers install, tests, inference, and the demo. Two extras:

```bash
python -m src.predict --qid 2498 --condition adversarial   # watch context poisoning live

# re-execute the underlying research, phase by phase
jupyter nbconvert --to notebook --execute notebooks/phase1_foundation_chunking.ipynb
```

> **Apple-Silicon note:** torch MPS segfaulted during the original runs (it works on torch 2.16.0) and faiss-cpu deadlocks against torch's libomp in this stack, so
> questions are encoded on CPU and top-k uses an exact numpy matmul (Phase 3 showed this *wins* below ~40k vectors anyway).
> See `src/retrieval_eval.topk_search`.

### Repo layout
```
src/
  pipeline.py        the optimal RAG pipeline (E5 whole-doc + HyDE×N + no rerank + cited gen)
  predict.py         single-query inference CLI
  evaluate.py        eval suite + the Phase-7 end-to-end comparison (--phase7)
  hyde_weight.py     Phase 5b: the question's share of the search vector
  index.py           builds the E5 search index on first use
  llm.py             Anthropic API / Ollama generator + RAGAS judge/citation parsers
  retrieval_eval.py  TREC/BEIR metrics (validated vs published BM25) + exact top-k
  chunking.py        the Phase-1 chunker registry
app.py             web demo server
web/               the demo page
notebooks/         the research, phase by phase (executed, with outputs)
tests/             82 offline pytest tests (no data/models/network)
results/           metrics.json, per-phase CSVs, plots, UI screenshot, demo JSON
reports/           detailed per-phase research reports + final_report.md
models/            model_card.md (the pipeline has no trained weights — it's a recipe)
config/            config.yaml
```
