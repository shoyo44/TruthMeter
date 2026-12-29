"""Diagnostic abstention cause attribution (Section 2.4)."""

from __future__ import annotations

from typing import Optional, Tuple

from truthmeter.schemas import AbstentionCause


def attribute_abstention(
    r_suff: float,
    r_conf: float,
    r_unc: Optional[float],
    weights: Tuple[float, float, float],
    escalated: bool = True,
) -> AbstentionCause:
    """Attribute an abstention decision to the dominant weighted risk axis.

    When Stage 1 short-circuits (``escalated=False`` or ``r_unc is None``),
    attribution is restricted strictly to Stage-1 axes:
    ``Insufficient Evidence`` vs. ``Conflicting Evidence``.
    """
    w1, w2, w3 = weights
    c_suff = float(w1) * float(r_suff)
    c_conf = float(w2) * float(r_conf)

    if escalated and r_unc is not None:
        c_unc = float(w3) * float(r_unc)
        candidates: list[Tuple[float, AbstentionCause]] = [
            (c_suff, "Insufficient Evidence"),
            (c_conf, "Conflicting Evidence"),
            (c_unc, "High Reasoning Uncertainty"),
        ]
    else:
        candidates = [
            (c_suff, "Insufficient Evidence"),
            (c_conf, "Conflicting Evidence"),
        ]

    # Deterministic tie-breaking in axis order (Insufficient > Conflicting > Reasoning)
    best_score = -1.0
    best_cause: AbstentionCause = "Insufficient Evidence"
    for val, cause in candidates:
        if val > best_score:
            best_score = val
            best_cause = cause
    return best_cause
