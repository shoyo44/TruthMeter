"""Axis 1: Evidence Sufficiency Risk (R_suff) normalized to [0, 1].

R_suff(q, E, y_hat) = gamma * (1 - max_e P_entail(e => y_hat)) + (1 - gamma) * H_norm(p_ret)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def normalized_retrieval_entropy(
    scores: Sequence[float],
    temperature: float = 1.0,
) -> float:
    """Compute normalized Shannon entropy H_norm(p_ret) in [0, 1].

    - Empty retrieval list -> 1.0 (maximum uncertainty / missing evidence)
    - Single document (k = 1) -> 0.0 (no rank dispersion)
    - Otherwise stable softmax over ``scores / temperature`` divided by log(k).
    """
    k = len(scores)
    if k == 0:
        return 1.0
    if k == 1:
        return 0.0
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")

    arr = np.asarray(scores, dtype=np.float64)
    scaled = arr / float(temperature)
    shifted = scaled - np.max(scaled)
    exp_vals = np.exp(shifted)
    denom = float(np.sum(exp_vals))
    if denom <= 0.0 or not np.isfinite(denom):
        return 1.0
    probs = exp_vals / denom
    # Filter exact zeros before log for numerical stability
    nz = probs[probs > 0.0]
    entropy = float(-np.sum(nz * np.log(nz)))
    return _clamp01(entropy / float(np.log(k)))


def compute_r_suff(
    entailment_probs: Sequence[float],
    retrieval_scores: Sequence[float],
    gamma: float = 0.5,
    temperature: float = 1.0,
) -> float:
    """Compute normalized Evidence Sufficiency Risk R_suff in [0, 1]."""
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}.")
    if len(entailment_probs) == 0 or len(retrieval_scores) == 0:
        return 1.0

    max_entail = max(_clamp01(float(p)) for p in entailment_probs)
    h_norm = normalized_retrieval_entropy(retrieval_scores, temperature=temperature)
    val = gamma * (1.0 - max_entail) + (1.0 - gamma) * h_norm
    return _clamp01(val)
