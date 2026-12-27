"""Phase 5b: the pieces that decide how the question and its hypothetical answers are mixed."""
import json
import os

import numpy as np
import pytest

from src.hyde_weight import DRAFTS, EQUAL, RUNS, keyword_ranking, paired_range, query_scores
from src.pipeline import mix_vectors


def test_query_scores_rewards_the_top_of_the_list():
    gold = {"a": 1}
    assert query_scores(["a", "b"], gold) == (1.0, 1.0)
    second, in_top5 = query_scores(["b", "a"], gold)
    assert abs(second - 0.6309) < 1e-4 and in_top5 == 1.0
    assert query_scores(["b"] * 5 + ["a"], gold)[1] == 0.0
    assert query_scores(["b"], gold) == (0.0, 0.0)


def test_equal_weight_is_the_old_average_of_five_vectors():
    rng = np.random.default_rng(0)
    question, hyps = rng.normal(size=8), rng.normal(size=(4, 8))
    old = np.vstack([question, hyps]).mean(axis=0)
    assert np.allclose(mix_vectors(question, hyps, EQUAL), old / np.linalg.norm(old), atol=1e-6)
    assert np.allclose(mix_vectors(question, hyps, 1.0), question / np.linalg.norm(question), atol=1e-6)


def test_paired_range_of_a_constant_gain_is_that_gain():
    low, high = paired_range(np.full(50, 0.03), n_boot=200)
    assert abs(low - 0.03) < 1e-9 and abs(high - 0.03) < 1e-9


def test_validation_and_test_questions_do_not_overlap():
    drafts = {run: json.load(open(os.path.join(DRAFTS, f"{run}.json")))["drafts"] for run in RUNS}
    assert not set(drafts["fiqa_validation"]) & set(drafts["fiqa"])
    assert set(drafts["fiqa"]) == set(drafts["fiqa_second_run"])
    assert {k: len(v) for k, v in drafts.items()} == {
        "fiqa_validation": 500, "fiqa": 648, "fiqa_second_run": 648, "scifact": 296, "nfcorpus": 322}


def test_keyword_ranking_matches_word_stems():
    pytest.importorskip("nltk")
    pytest.importorskip("scipy")
    docs = {str(i): f"filler text number {i}" for i in range(12)}
    docs["tax"] = "taxes on dividends are paid yearly"
    assert keyword_ranking(docs, ["how is a dividend taxed"])[0][0] == "tax"
