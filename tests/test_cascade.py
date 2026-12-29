"""Unit tests for the risk-gated two-stage cascade and diagnostic attribution."""

from __future__ import annotations

import numpy as np

from conformal.attribution import attribute_abstention
from scoring.cascade import CascadeConfig, evaluate_cascade


def test_cascade_lazy_escalation_gating():
    cfg = CascadeConfig(weights=(0.4, 0.4, 0.2), tau_low=0.25, tau_high=0.75, impute_mode="bounds")
    stage2_calls = {"count": 0}

    def expensive_stage2() -> float:
        stage2_calls["count"] += 1
        return 0.5

    # Low risk: skip Stage 2
    low = evaluate_cascade(0.1, 0.1, expensive_stage2, cfg)
    assert not low.escalated and low.stage_reached == 1 and low.r_unc is None
    assert stage2_calls["count"] == 0

    # High risk: skip Stage 2
    high = evaluate_cascade(0.9, 0.9, expensive_stage2, cfg)
    assert not high.escalated and high.stage_reached == 1 and high.r_unc is None
    assert stage2_calls["count"] == 0

    # Borderline: invoke Stage 2 exactly once
    mid = evaluate_cascade(0.5, 0.5, expensive_stage2, cfg)
    assert mid.escalated and mid.stage_reached == 2 and mid.r_unc == 0.5
    assert stage2_calls["count"] == 1
    assert np.isclose(mid.u_score, 0.4 * 0.5 + 0.4 * 0.5 + 0.2 * 0.5)


def test_cascade_boundary_monotonicity():
    cfg = CascadeConfig(weights=(0.35, 0.35, 0.30), tau_low=0.3, tau_high=0.7, impute_mode="bounds")
    below_low = evaluate_cascade(0.29, 0.29, 0.0, cfg)
    at_low_worst = evaluate_cascade(0.30, 0.30, 0.0, cfg)
    at_high_best = evaluate_cascade(0.70, 0.70, 1.0, cfg)
    above_high = evaluate_cascade(0.71, 0.71, 0.0, cfg)

    assert below_low.u_score <= at_low_worst.u_score
    assert at_high_best.u_score <= above_high.u_score


def test_diagnostic_attribution_stage1_vs_stage2():
    weights = (0.4, 0.3, 0.3)

    # Stage-1 short-circuit must NEVER return High Reasoning Uncertainty even if r_unc=1.0
    c1 = attribute_abstention(r_suff=0.9, r_conf=0.2, r_unc=1.0, weights=weights, escalated=False)
    assert c1 == "Insufficient Evidence"
    c2 = attribute_abstention(r_suff=0.2, r_conf=0.9, r_unc=None, weights=weights, escalated=False)
    assert c2 == "Conflicting Evidence"

    # Stage-2 can attribute all three axes
    assert attribute_abstention(0.9, 0.2, 0.1, weights, escalated=True) == "Insufficient Evidence"
    assert attribute_abstention(0.1, 0.9, 0.2, weights, escalated=True) == "Conflicting Evidence"
    assert attribute_abstention(0.1, 0.2, 0.95, weights, escalated=True) == "High Reasoning Uncertainty"


def test_cascade_reduces_token_cost_on_bimodal_queries():
    rng = np.random.default_rng(7)
    cfg = CascadeConfig(weights=(0.4, 0.4, 0.2), tau_low=0.25, tau_high=0.75)
    # 40% easy, 40% clearly bad, 20% borderline
    n = 500
    s1_vals = np.concatenate(
        [
            rng.uniform(0.0, 0.20, size=200),
            rng.uniform(0.80, 1.0, size=200),
            rng.uniform(0.30, 0.70, size=100),
        ]
    )
    tokens = []
    for val in s1_vals:
        rb = evaluate_cascade(float(val), float(val), 0.5, cfg)
        tokens.append(500 if rb.escalated else 100)
    mean_casc = float(np.mean(tokens))
    assert mean_casc < 250.0  # >50% savings vs always-5x (500 tokens)
