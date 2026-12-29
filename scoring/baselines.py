"""Unified risk-score extractors (higher = riskier, in [0, 1]) for all 7 baselines."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from scoring.r_suff import compute_r_suff, normalized_retrieval_entropy


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def always_answer_risk() -> float:
    """Baseline 1: Always-Answer (constant minimum risk 0.0)."""
    return 0.0


def verbalized_confidence_risk(confidence: Optional[float], scale: float = 100.0) -> float:
    """Baseline 2: Verbalized Confidence mapped to risk = 1 - conf/scale."""
    if confidence is None:
        return 1.0
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}.")
    return _clamp01(1.0 - (float(confidence) / float(scale)))


def max_logit_perplexity_risk(mean_logprob: Optional[float]) -> float:
    """Baseline 3: Open-model Max Token Logit / Perplexity risk = 1 - exp(mean_logprob)."""
    if mean_logprob is None:
        return 1.0
    val = float(mean_logprob)
    if val >= 0.0:
        return 0.0
    return _clamp01(1.0 - math.exp(max(-50.0, val)))


def p_true_risk(p_true: Optional[float]) -> float:
    """Baseline 4: P(True) self-verification risk = 1 - P(True)."""
    if p_true is None:
        return 1.0
    return _clamp01(1.0 - float(p_true))


def retriever_threshold_risk(
    retrieval_scores: Sequence[float],
    mode: str = "entropy",
    temperature: float = 1.0,
) -> float:
    """Baseline 5: Retriever-Score Threshold risk alone."""
    if not retrieval_scores:
        return 1.0
    if mode == "entropy":
        return normalized_retrieval_entropy(retrieval_scores, temperature=temperature)
    if mode == "top1":
        arr = np.asarray(retrieval_scores, dtype=np.float64)
        scaled = arr / float(temperature)
        shifted = scaled - np.max(scaled)
        probs = np.exp(shifted)
        probs /= np.sum(probs)
        return _clamp01(1.0 - float(np.max(probs)))
    raise ValueError(f"Unsupported retriever baseline mode: {mode!r}.")


def semantic_entropy_risk(r_unc: Optional[float]) -> float:
    """Baseline 6: Semantic Entropy alone (Farquhar et al., 2024)."""
    if r_unc is None:
        return 1.0
    return _clamp01(float(r_unc))


def single_axis_sufficiency_risk(
    entailment_probs: Sequence[float],
    retrieval_scores: Sequence[float],
    gamma: float = 0.5,
) -> float:
    """Baseline 7: Single-Axis Split Conformal / SURE-RAG-style sufficiency risk."""
    return compute_r_suff(
        entailment_probs=entailment_probs,
        retrieval_scores=retrieval_scores,
        gamma=gamma,
    )
