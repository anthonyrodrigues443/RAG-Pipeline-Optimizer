"""Phase 5b: how much of the search vector should the question keep?

``python -m src.hyde_weight`` replays the committed hypothetical answers over the full BEIR test
sets with no new LLM calls and writes ``results/phase5b_hyde_weight.csv``,
``results/phase5b_weight_sweep.csv`` and ``results/phase5b_hyde_weight.png``.

The weight is the best one on FiQA's 500 validation questions, which share none with the test set.
Questions the model declined to write hypotheticals for are left out. The first run also builds the E5
index, which takes a while for FiQA's 57,638 posts. BM25 here stems and drops stop words, so it is a stronger
baseline than the plain one in Phase 4. ``--rerank`` also re-ranks the FiQA top 100 with Phase 4's
best cross-encoder (a 133 MB download, about 6 minutes on an M5 GPU) and writes
``results/phase5b_rerank.csv``.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .evaluate import EMB_DIR, HERE, RES
from .index import EMB_TAG, ensure_embeddings, load_encoder
from .pipeline import HYDE_QUESTION_WEIGHT, mix_vectors
from .retrieval_eval import dcg, topk_search

DRAFTS = os.path.join(RES, "phase5b_llm_cache")
RERANKER = "cross-encoder/ms-marco-MiniLM-L12-v2"
WEIGHTS = tuple(round(0.05 * i, 2) for i in range(4, 21))
EQUAL = 0.2  # the question's share when it and 4 hypotheticals count the same
# file of hypothetical answers -> (BEIR dataset, split, label)
RUNS = {
    "fiqa_validation": ("fiqa", "validation", "FiQA validation (picks the weight)"),
    "fiqa": ("fiqa", "test", "FiQA"),
    "fiqa_second_run": ("fiqa", "test", "FiQA, second set of hypotheticals"),
    "scifact": ("scifact", "test", "SciFact"),
    "nfcorpus": ("nfcorpus", "test", "NFCorpus"),
}
STOP_WORDS = frozenset("a an and are as at be but by for if in into is it no not of on or such that the their "
                       "then there these they this to was will with".split())


def query_scores(ranked: Sequence[str], gold: Dict[str, int]) -> Tuple[float, float]:
    """nDCG@10 and whether a relevant document is in the top 5, for one question."""
    gains = [gold.get(d, 0) for d in ranked[:10]]
    ideal = dcg(sorted(gold.values(), reverse=True)[:10])
    return (dcg(gains) / ideal if ideal else 0.0), float(any(g > 0 for g in gains[:5]))


def paired_range(diff: np.ndarray, n_boot: int = 10_000, seed: int = 42) -> Tuple[float, float]:
    """95% bootstrap range for the mean of per-question differences."""
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _load_split(name: str, split: str):
    import datasets
    from datasets import load_dataset
    datasets.disable_progress_bars()

    qrels: Dict[str, Dict[str, int]] = {}
    for r in load_dataset(f"BeIR/{name}-qrels", split=split):
        qrels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
    queries = {str(r["_id"]): r["text"] for r in load_dataset(f"BeIR/{name}", "queries", split="queries")}
    docs = {str(r["_id"]): ((r["title"] + ". " + r["text"]).strip() if r["title"] else r["text"])
            for r in load_dataset(f"BeIR/{name}", "corpus", split="corpus")}
    return docs, queries, qrels


def _tokens(text: str, stem, cache: Dict[str, str]) -> List[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w not in STOP_WORDS:
            if w not in cache:
                cache[w] = stem(w)
            out.append(cache[w])
    return out


def keyword_ranking(docs: Dict[str, str], questions: List[str], k1: float = 0.9, b: float = 0.4) -> List[List[str]]:
    """Top 10 documents per question for BM25 with Porter stemming and a stop list."""
    import scipy.sparse as sp
    from nltk.stem import PorterStemmer

    stem, cache, vocab = PorterStemmer().stem, {}, {}
    ids, rows, cols = list(docs), [], []
    for i, d in enumerate(ids):
        for w in _tokens(docs[d], stem, cache):
            rows.append(i)
            cols.append(vocab.setdefault(w, len(vocab)))
    tf = sp.csr_matrix((np.ones(len(rows), dtype="float32"), (rows, cols)), shape=(len(ids), len(vocab)))
    length = np.asarray(tf.sum(axis=1)).ravel()
    df = np.asarray((tf > 0).sum(axis=0)).ravel()
    norm = np.repeat(k1 * (1 - b + b * length / length.mean()), np.diff(tf.indptr))
    tf.data = tf.data * (k1 + 1) / (tf.data + norm)
    weights = tf.multiply(np.log(1 + (len(ids) - df + 0.5) / (df + 0.5))).tocsc()

    out = []
    for q in questions:
        terms = [vocab[w] for w in _tokens(q, stem, cache) if w in vocab]
        scores = np.asarray(weights[:, terms].sum(axis=1)).ravel() if terms else np.zeros(len(ids))
        top = np.argpartition(-scores, 9)[:10]
        out.append([ids[j] for j in top[np.argsort(-scores[top])]])
    return out


def _vectors(run: str, encoder):
    """Everything one set of hypotheticals needs: documents, questions, judgments and vectors."""
    name, split, _ = RUNS[run]
    drafts = json.load(open(f"{DRAFTS}/{run}.json"))["drafts"]
    docs, queries, qrels = _load_split(name, split)
    qids = [q for q in sorted(qrels, key=lambda x: (len(x), x)) if q in drafts and any(qrels[q].values())]
    ids_file = os.path.join(HERE, "data/processed/meta", f"{name}_doc_ids.json")
    doc_ids = [str(x) for x in json.load(open(ids_file))] if os.path.exists(ids_file) else list(docs)
    doc_emb = ensure_embeddings(f"{EMB_DIR}/{EMB_TAG}__{name}_docs.npy", [docs[d] for d in doc_ids], "passage: ",
                                lambda done, total: print(f"  {name}: indexed {done}/{total}", flush=True))

    def encode(texts, prefix):
        return encoder.encode([prefix + t for t in texts], normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False).astype("float32")

    qv = encode([queries[q] for q in qids], "query: ")
    hv = encode([d for q in qids for d in drafts[q]], "passage: ")
    ends = np.cumsum([len(drafts[q]) for q in qids])
    return docs, queries, qrels, qids, doc_ids, doc_emb, qv, np.split(hv, ends[:-1])


def sweep(run: str, encoder) -> dict:
    """Per-question scores for one set of hypotheticals at every weight in ``WEIGHTS``."""
    docs, queries, qrels, qids, doc_ids, doc_emb, qv, hyps = _vectors(run, encoder)
    ndcg, hits = [], []
    for w in WEIGHTS:
        mixed = np.stack([mix_vectors(q, h, w) for q, h in zip(qv, hyps)])
        _, idx = topk_search(doc_emb, mixed, 10)
        scored = [query_scores([doc_ids[j] for j in row], qrels[q]) for row, q in zip(idx, qids)]
        ndcg.append([s[0] for s in scored])
        hits.append([s[1] for s in scored])
    out = dict(run=run, dataset=RUNS[run][2], qids=qids, ndcg=np.array(ndcg), hits=np.array(hits))
    if run == "fiqa":
        ranked = keyword_ranking(docs, [queries[q] for q in qids])
        out["bm25"] = np.array([query_scores(r, qrels[q]) for r, q in zip(ranked, qids)])
    return out


def rerank_check(encoder):
    """nDCG@10 on FiQA before and after re-ranking the top 100, for the question alone and the app's mix."""
    import pandas as pd
    from sentence_transformers import CrossEncoder

    docs, queries, qrels, qids, doc_ids, doc_emb, qv, hyps = _vectors("fiqa", encoder)
    top = {}
    for label, w in (("question only", 1.0), ("question at 70%", HYDE_QUESTION_WEIGHT)):
        _, idx = topk_search(doc_emb, np.stack([mix_vectors(q, h, w) for q, h in zip(qv, hyps)]), 100)
        top[label] = [[doc_ids[j] for j in row] for row in idx]
    pairs = sorted({(q, d) for ranked in top.values() for q, row in zip(qids, ranked) for d in row})
    model = CrossEncoder(RERANKER, max_length=256)
    score = dict(zip(pairs, model.predict([(queries[q], docs[d]) for q, d in pairs], batch_size=64)))
    rows = []
    for label, ranked in top.items():
        before = np.array([query_scores(row, qrels[q])[0] for q, row in zip(qids, ranked)])
        after = np.array([query_scores(sorted(row, key=lambda d: -score[(q, d)]), qrels[q])[0]
                          for q, row in zip(qids, ranked)])
        low, high = paired_range(after - before)
        rows.append(dict(search=label, ndcg10=before.mean(), reranked=after.mean(),
                         change=(after - before).mean(), change_low=low, change_high=high))
    table = pd.DataFrame(rows).round(5)
    table.to_csv(f"{RES}/phase5b_rerank.csv", index=False)
    print(table.to_string(index=False))


def main():
    import argparse

    import pandas as pd

    ap = argparse.ArgumentParser(description="Phase 5b: the question's share of the search vector")
    ap.add_argument("--rerank", action="store_true", help="only check whether a re-ranker helps the new search")
    args = ap.parse_args()
    encoder = load_encoder()
    if args.rerank:
        rerank_check(encoder)
        return
    results = {run: sweep(run, encoder) for run in RUNS}
    best = WEIGHTS[int(results["fiqa_validation"]["ndcg"].mean(axis=1).argmax())]
    print(f"weight chosen on FiQA validation: {best:.2f} | weight in src/pipeline.py: {HYDE_QUESTION_WEIGHT:.2f}")

    rows, curve = [], []
    for r in results.values():
        plain, equal, mixed = (r["ndcg"][WEIGHTS.index(w)] for w in (1.0, EQUAL, HYDE_QUESTION_WEIGHT))
        changes = {}
        for key, diff in (("gain", mixed - plain), ("equal_vs_plain", equal - plain), ("70_vs_equal", mixed - equal)):
            changes[key] = diff.mean()
            changes[f"{key}_low"], changes[f"{key}_high"] = paired_range(diff)
        rows.append(dict(dataset=r["dataset"], questions=len(r["qids"]), question_only=plain.mean(),
                         equal_mix=equal.mean(), question_70=mixed.mean(), **changes,
                         **{f"top5_{k}": r["hits"][WEIGHTS.index(w)].mean() for k, w in
                            (("question_only", 1.0), ("equal_mix", EQUAL), ("question_70", HYDE_QUESTION_WEIGHT))}))
        curve += [dict(dataset=r["dataset"], question_weight=w, ndcg10=m) for w, m in
                  zip(WEIGHTS, r["ndcg"].mean(axis=1))]
    table, curve = pd.DataFrame(rows).round(5), pd.DataFrame(curve).round(5)
    table.to_csv(f"{RES}/phase5b_hyde_weight.csv", index=False)
    curve.to_csv(f"{RES}/phase5b_weight_sweep.csv", index=False)
    print(table.to_string(index=False))
    bm25, app = results["fiqa"]["bm25"].mean(axis=0), results["fiqa"]
    at = WEIGHTS.index(HYDE_QUESTION_WEIGHT)
    print(f"FiQA test, BM25 with stemming: nDCG@10 {bm25[0]:.4f}, a relevant post in the top 5 for {bm25[1]:.1%}; "
          f"the app is {app['ndcg'][at].mean() / bm25[0] - 1:.0%} higher")
    _plot(curve)


def _plot(curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, color in (("FiQA", "#2c7a57"), ("SciFact", "#7f918a"), ("NFCorpus", "#b9c8c0")):
        c = curve[curve.dataset == name]
        ax.plot(100 * c.question_weight, c.ndcg10 - c.ndcg10.iloc[-1], color=color, lw=2.4, label=name)
    ax.axhline(0, color="#1d2422", lw=1)
    ax.axvline(100 * HYDE_QUESTION_WEIGHT, color="#1d2422", lw=1, ls=":")
    ax.set_xlabel("Question's share of the search vector (%)")
    ax.set_ylabel("nDCG@10 against the question alone")
    ax.set_title("70% question helps all three corpora")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{RES}/phase5b_hyde_weight.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
