"""Unit tests for cache round-trip, secret-safe env loader, metrics, grading, and significance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_prep.multilingual import detect_text_language
from eval.grading import cohens_kappa, exact_match, gold_span_match, hybrid_grade, token_f1
from eval.metrics import (
    compute_abstention_f1,
    compute_aurc,
    compute_brier,
    compute_cross_lingual_parity_gap,
    compute_ece,
    empirical_risk_violation,
    selective_accuracy_at_coverage,
    summarize_cost,
)
from eval.significance import (
    aggregate_seeds,
    paired_bootstrap_test,
    wilcoxon_signed_rank_test,
)
from scoring.baselines import (
    always_answer_risk,
    max_logit_perplexity_risk,
    p_true_risk,
    retriever_threshold_risk,
    semantic_entropy_risk,
    single_axis_sufficiency_risk,
    verbalized_confidence_risk,
)
from truthmeter.cache import RecordCache, make_cache_key
from truthmeter.env import get_api_key, has_api_key
from truthmeter.schemas import GenerationRecord


def test_cache_key_determinism_and_parquet_roundtrip(tmp_path):
    k1 = make_cache_key("squad2", "cal", "gemini_35_flash_lite", "q12", 42, "clean")
    k2 = make_cache_key("squad2", "cal", "gemini_35_flash_lite", "q12", 42, "clean")
    k3 = make_cache_key("squad2", "cal", "gemini_35_flash_lite", "q12", 101, "clean")
    assert k1 == k2
    assert k1 != k3

    jsonl = tmp_path / "cache.jsonl"
    pq = tmp_path / "cache.parquet"
    cache = RecordCache(jsonl)
    rec = GenerationRecord(
        cache_key=k1,
        dataset="squad2",
        split="cal",
        model="gemini_35_flash_lite",
        query_id="q12",
        seed=42,
        draft_answer="42",
        sampled_answers=["42", "42"],
        retrieval_scores=[0.9, 0.2],
        entailment_probs=[0.95, 0.1],
        prompt_tokens=100,
        completion_tokens=10,
        latency_ms=120.5,
    )
    cache.put(k1, rec)
    assert cache.contains(k1)

    reloaded = RecordCache(jsonl)
    assert len(reloaded) == 1
    assert reloaded.get(k1)["draft_answer"] == "42"

    reloaded.export_parquet(pq)
    df = pd.read_parquet(pq)
    assert len(df) == 1
    assert df.loc[0, "cache_key"] == k1


def test_env_loader_secret_safety(monkeypatch):
    monkeypatch.delenv("TRUTHMETER_FAKE_KEY", raising=False)
    assert not has_api_key("TRUTHMETER_FAKE_KEY")
    with pytest.raises(RuntimeError, match="TRUTHMETER_FAKE_KEY"):
        get_api_key("TRUTHMETER_FAKE_KEY", required=True)
    monkeypatch.setenv("TRUTHMETER_FAKE_KEY", "dummy-value-for-test")
    assert has_api_key("TRUTHMETER_FAKE_KEY")
    assert get_api_key("TRUTHMETER_FAKE_KEY") == "dummy-value-for-test"


def test_metrics_baselines_and_significance():
    # Perfect ranker scores errors strictly higher than correct answers
    scores_good = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0])
    scores_bad = 1.0 - scores_good
    is_err = np.array([0, 0, 0, 1, 1, 1])

    aurc_good = compute_aurc(scores_good, is_err)
    aurc_bad = compute_aurc(scores_bad, is_err)
    assert aurc_good < aurc_bad

    sel_acc = selective_accuracy_at_coverage(scores_good, is_err, coverages=(0.5, 1.0))
    assert np.isclose(sel_acc[0.5], 1.0)
    assert np.isclose(sel_acc[1.0], 0.5)

    assert empirical_risk_violation([False, True, False, True], [1, 1, 0, 0], alpha=0.10) == pytest.approx(0.15)
    assert compute_ece([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0], n_bins=10) == pytest.approx(0.10)
    assert compute_brier([1.0, 0.0], [1, 0]) == 0.0
    assert compute_abstention_f1([True, False, True], [True, False, False])["precision"] == pytest.approx(0.5)
    assert compute_cross_lingual_parity_gap({"EN": 0.08, "HI": 0.12, "TA": 0.19}) == pytest.approx(0.11)
    cost = summarize_cost([100, 500], [50.0, 250.0], [False, True])
    assert cost["mean_tokens"] == 300.0 and cost["escalation_rate"] == 0.5

    # All 7 baseline extractors
    assert always_answer_risk() == 0.0
    assert np.isclose(verbalized_confidence_risk(80.0), 0.2)
    assert 0.0 <= max_logit_perplexity_risk(-0.5) <= 1.0
    assert np.isclose(p_true_risk(0.7), 0.3)
    assert 0.0 <= retriever_threshold_risk([0.8, 0.2], mode="entropy") <= 1.0
    assert np.isclose(semantic_entropy_risk(0.4), 0.4)
    assert 0.0 <= single_axis_sufficiency_risk([0.9], [0.9]) <= 1.0

    # Significance helpers
    boot = paired_bootstrap_test(compute_aurc, scores_good, scores_bad, is_err, n_resamples=300, seed=42)
    assert boot["diff"] < 0.0
    wil = wilcoxon_signed_rank_test([0.1, 0.2, 0.3, 0.4, 0.5], [0.1, 0.2, 0.3, 0.4, 0.5])
    assert wil["p_value"] == 1.0
    agg = aggregate_seeds([0.10, 0.12, 0.14])
    assert np.isclose(agg["mean"], 0.12) and agg["n"] == 3.0


def test_grading_and_multilingual_detection():
    assert exact_match("The Paris", ["paris!"])
    assert token_f1("big red fox", ["red fox"]) == pytest.approx(0.8)
    assert hybrid_grade("", [], is_unanswerable=True, abstained=True) is True
    assert hybrid_grade("guess", [], is_unanswerable=True, abstained=False) is False
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0

    # Verbose full-sentence grading & refusal filtering
    assert gold_span_match("The Democratic Republic of Afghanistan collapsed in **1992**.", ["1992"])
    assert hybrid_grade("The Democratic Republic of Afghanistan collapsed in **1992**.", ["1992"], False)
    assert hybrid_grade("Based on the image, the title of the book is *Dog Years*.", ["dog years"], False)
    assert hybrid_grade("BSkyB named its interactive service **Sky Active**【sq_4】.", ["Sky Active"], False)
    assert not gold_span_match("The evidence does not specify 1992.", ["1992"])
    assert not hybrid_grade("The evidence does not specify 1992.", ["1992"], False)

    assert detect_text_language("What is the accuracy?")["lang"] == "EN"
    assert detect_text_language("यह चित्र क्या दर्शाता है?")["lang"] == "HI"
    assert detect_text_language("இந்த படம் என்ன காட்டுகிறது?")["lang"] == "TA"
    assert detect_text_language("yeh chart kya dikhata hai")["variant"] == "hinglish"
    assert detect_text_language("indha padam enna sollunga")["variant"] == "tanglish"
