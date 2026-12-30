"""Unit tests for R_suff, R_conf, and bidirectional-NLI semantic clustering R_unc."""

from __future__ import annotations

import numpy as np
import pytest

from data_prep.conflict_injector import inject_conflicts
from scoring.nli import CallableNLIScorer, NLIScores
from scoring.r_conf import compute_r_conf
from scoring.r_suff import compute_r_suff, normalized_retrieval_entropy
from scoring.r_unc import (
    cluster_semantic_equivalences,
    compute_r_unc,
    compute_r_unc_from_clusters,
)
from truthmeter.schemas import EvidenceItem, QuerySample


def test_r_suff_bounds_and_entropy_edge_cases():
    assert normalized_retrieval_entropy([]) == 1.0
    assert normalized_retrieval_entropy([0.9]) == 0.0
    assert np.isclose(normalized_retrieval_entropy([1.0, 1.0, 1.0, 1.0]), 1.0)
    assert normalized_retrieval_entropy([100.0, 0.0, 0.0]) < 0.01

    assert compute_r_suff([], [0.9, 0.8]) == 1.0
    assert compute_r_suff([0.9], []) == 1.0
    low = compute_r_suff([0.95, 0.2], [10.0, 0.0], gamma=0.7)
    high = compute_r_suff([0.05, 0.1], [1.0, 1.0], gamma=0.7)
    assert 0.0 <= low < high <= 1.0


def test_r_conf_symmetry_single_item_and_cross_modal():
    calls: list[tuple[str, str]] = []

    def nli_fn(p: str, h: str) -> NLIScores:
        calls.append((p, h))
        if "90%" in p and "10%" in h:
            return NLIScores(entailment=0.02, neutral=0.08, contradiction=0.90)
        return NLIScores(entailment=0.1, neutral=0.8, contradiction=0.1)

    scorer = CallableNLIScorer(nli_fn)
    e1 = EvidenceItem(evidence_id="e1", text="Accuracy reached 90%.", modality="text")
    e2 = EvidenceItem(evidence_id="e2", text="Accuracy reached 10%.", modality="text")

    r_single, pair_single, recs_single = compute_r_conf([e1], scorer)
    assert r_single == 0.0 and pair_single is None and recs_single == []

    r12, pair12, _ = compute_r_conf([e1, e2], scorer)
    r21, pair21, _ = compute_r_conf([e2, e1], scorer)
    assert np.isclose(r12, 0.90)
    assert np.isclose(r12, r21)
    assert pair12 == ("e1", "e2")
    assert pair21 == ("e2", "e1")

    fig = EvidenceItem(
        evidence_id="fig1", text="Bar chart showing trend", modality="chart", image_path="chart.png"
    )
    txt = EvidenceItem(evidence_id="t1", text="Sales doubled in Q4.", modality="text")
    r_mm, pair_mm, recs_mm = compute_r_conf(
        [fig, txt],
        scorer,
        query="Did sales double?",
        vlm_conflict_fn=lambda f, t, q: 0.88,
    )
    assert np.isclose(r_mm, 0.88)
    assert pair_mm == ("fig1", "t1")
    assert recs_mm[0]["mode"] == "cross_modal_vlm"


def test_r_unc_bidirectional_clustering_and_dedup():
    nli_calls = {"count": 0}

    def nli_fn(p: str, h: str) -> NLIScores:
        nli_calls["count"] += 1
        # Unidirectional: "dog" -> "animal" entails, reverse does NOT
        if p == "dog" and h == "animal":
            return NLIScores(entailment=0.95, neutral=0.05, contradiction=0.0)
        if p == "animal" and h == "dog":
            return NLIScores(entailment=0.20, neutral=0.80, contradiction=0.0)
        # Bidirectional equivalence: "NYC" <-> "New York City"
        if {p, h} == {"NYC", "New York City"}:
            return NLIScores(entailment=0.92, neutral=0.08, contradiction=0.0)
        return NLIScores(entailment=0.05, neutral=0.90, contradiction=0.05)

    scorer = CallableNLIScorer(nli_fn)

    # Identical normalized strings skip NLI completely
    r_same, c_same = compute_r_unc(["Paris", "paris!", "  PARIS  "], scorer)
    assert nli_calls["count"] == 0
    assert r_same == 0.0
    assert c_same == [0, 0, 0]

    # Single sample -> 0.0
    assert compute_r_unc_from_clusters([0]) == 0.0

    # Unidirectional entailment must NOT merge
    c_uni = cluster_semantic_equivalences(["dog", "animal"], scorer, entailment_threshold=0.5)
    assert c_uni[0] != c_uni[1]

    # Bidirectional entailment MUST merge
    c_bi = cluster_semantic_equivalences(["NYC", "New York City", "Boston"], scorer, 0.5)
    assert c_bi[0] == c_bi[1]
    assert c_bi[0] != c_bi[2]

    # All distinct -> R_unc == 1.0
    r_dist, _ = compute_r_unc(["alpha", "beta", "gamma", "delta"], scorer)
    assert np.isclose(r_dist, 1.0)


def test_conflict_injector_rates():
    samples = [
        QuerySample(
            query_id=f"s{i}",
            dataset="hotpotqa",
            question="Which outperformed?",
            evidence=[EvidenceItem(evidence_id=f"e{i}", text="Model A outperforms B at 0.85.")],
        )
        for i in range(10)
    ]
    c0 = inject_conflicts(samples, rate=0.0, seed=42)
    c20 = inject_conflicts(samples, rate=0.2, seed=42)
    c50 = inject_conflicts(samples, rate=0.5, seed=42)
    assert sum(1 for s in c0 if s.metadata["conflict_injected"]) == 0
    assert sum(1 for s in c20 if s.metadata["conflict_injected"]) == 2
    assert sum(1 for s in c50 if s.metadata["conflict_injected"]) == 5
    assert all(s.perturbation == "conflict_50" for s in c50)


def test_inject_conflicts_chart_creates_cross_modal_text_pair():
    sample = QuerySample(
        query_id="chart_test_1",
        dataset="chartqa_unanswerable",
        question="Did accuracy improve?",
        evidence=[
            EvidenceItem(
                evidence_id="chart_0",
                text="Accuracy rises from 0.45 to 0.85 across epochs.",
                modality="chart",
                image_path="chart_0.png",
            )
        ],
    )
    perturbed = inject_conflicts([sample], rate=1.0, seed=42)[0]
    assert perturbed.metadata["conflict_injected"] is True
    assert len(perturbed.evidence) == 2
    orig, contra = perturbed.evidence
    assert orig.modality == "chart"
    assert contra.modality == "text"
    assert contra.image_path is None
    assert contra.metadata["perturbed_contradiction"] is True
    assert contra.metadata["source_modality"] == "chart"
    assert (orig.modality in ("figure", "chart")) ^ (contra.modality in ("figure", "chart"))
