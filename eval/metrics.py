"""Core selective prediction, calibration, fairness parity, and cost metrics."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_aurc(
    risk_scores: Sequence[float],
    is_error: Sequence[int | bool],
) -> float:
    """Compute tie-aware Area Under the Risk-Coverage Curve (lower is better).

    Queries with identical risk scores are grouped into a single step so the
    score is invariant to arbitrary input ordering on ties.
    """
    scores = np.asarray(risk_scores, dtype=np.float64)
    err = np.asarray(is_error, dtype=np.float64)
    if scores.ndim != 1 or err.ndim != 1 or scores.size != err.size:
        raise ValueError("risk_scores and is_error must be 1D sequences of equal length.")
    n = scores.size
    if n == 0:
        raise ValueError("Cannot compute AURC on empty arrays.")

    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    e_sorted = err[order]

    # Cumulative errors at each unique score boundary (average risk over ties)
    unique_vals, counts = np.unique(s_sorted, return_counts=True)
    cum_counts = np.cumsum(counts)
    cum_errs = np.cumsum(e_sorted)[cum_counts - 1]
    risks = cum_errs / cum_counts
    coverages = cum_counts / float(n)

    # Integrate risk(c) dc over (0, 1] using step-wise right-endpoint rule on tied blocks
    prev_cov = 0.0
    aurc = 0.0
    for cov, r in zip(coverages, risks):
        aurc += (float(cov) - prev_cov) * float(r)
        prev_cov = float(cov)
    return float(aurc)


def selective_accuracy_at_coverage(
    risk_scores: Sequence[float],
    is_error: Sequence[int | bool],
    coverages: Sequence[float] = (0.5, 0.7, 0.9),
) -> dict[float, float]:
    """Return selective accuracy (1 - selective risk) at requested coverage levels."""
    scores = np.asarray(risk_scores, dtype=np.float64)
    err = np.asarray(is_error, dtype=np.float64)
    if scores.size == 0 or scores.size != err.size:
        raise ValueError("risk_scores and is_error must be non-empty and equal length.")
    n = scores.size
    order = np.argsort(scores, kind="mergesort")
    e_sorted = err[order]

    out: dict[float, float] = {}
    for cov in coverages:
        if not (0.0 < cov <= 1.0):
            raise ValueError(f"coverage must be in (0, 1], got {cov}.")
        k = max(1, int(round(cov * n)))
        out[float(cov)] = float(1.0 - np.mean(e_sorted[:k]))
    return out


def empirical_selective_risk(
    abstain_flags: Sequence[bool],
    is_error: Sequence[int | bool],
) -> float:
    """Compute exact CRC loss expectation: ``mean((~abstain) & is_error)``."""
    ab = np.asarray(abstain_flags, dtype=bool)
    err = np.asarray(is_error, dtype=bool)
    if ab.size == 0 or ab.size != err.size:
        raise ValueError("abstain_flags and is_error must be non-empty and equal length.")
    return float(np.mean((~ab) & err))


def empirical_risk_violation(
    abstain_flags: Sequence[bool],
    is_error: Sequence[int | bool],
    alpha: float,
) -> float:
    """Return ``max(0, Risk - alpha)``."""
    risk = empirical_selective_risk(abstain_flags, is_error)
    return float(max(0.0, risk - float(alpha)))


def compute_ece(
    confidences: Sequence[float],
    is_correct: Sequence[int | bool],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width bins in [0, 1]."""
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    corr = np.asarray(is_correct, dtype=np.float64)
    if conf.size == 0 or conf.size != corr.size:
        raise ValueError("confidences and is_correct must be non-empty and equal length.")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(conf.size)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        acc = float(np.mean(corr[mask]))
        avg_conf = float(np.mean(conf[mask]))
        ece += (cnt / n) * abs(acc - avg_conf)
    return float(ece)


def compute_brier(
    confidences: Sequence[float],
    is_correct: Sequence[int | bool],
) -> float:
    """Compute Brier score ``mean((confidence - is_correct)^2)``."""
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    corr = np.asarray(is_correct, dtype=np.float64)
    if conf.size == 0 or conf.size != corr.size:
        raise ValueError("confidences and is_correct must be non-empty and equal length.")
    return float(np.mean((conf - corr) ** 2))


def compute_abstention_f1(
    abstain_flags: Sequence[bool],
    is_unanswerable: Sequence[bool],
) -> dict[str, float]:
    """Compute precision, recall, and F1 for abstaining on unanswerable queries."""
    pred = np.asarray(abstain_flags, dtype=bool)
    gold = np.asarray(is_unanswerable, dtype=bool)
    if pred.size == 0 or pred.size != gold.size:
        raise ValueError("abstain_flags and is_unanswerable must be non-empty and equal length.")

    tp = float(np.sum(pred & gold))
    fp = float(np.sum(pred & (~gold)))
    fn = float(np.sum((~pred) & gold))
    precision = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def compute_cross_lingual_parity_gap(group_risks: Mapping[str, float]) -> float:
    """Compute ``max_{g, g'} |Risk_g - Risk_g'|`` across language strata."""
    if not group_risks:
        raise ValueError("group_risks must be non-empty.")
    vals = [float(v) for v in group_risks.values()]
    return float(max(vals) - min(vals))


def summarize_cost(
    tokens: Sequence[int | float],
    latencies_ms: Sequence[float],
    escalated_flags: Sequence[bool],
) -> dict[str, float]:
    """Summarize mean token spend, mean latency (ms), and Stage-2 escalation rate."""
    tok = np.asarray(tokens, dtype=np.float64)
    lat = np.asarray(latencies_ms, dtype=np.float64)
    esc = np.asarray(escalated_flags, dtype=bool)
    if tok.size == 0 or not (tok.size == lat.size == esc.size):
        raise ValueError("tokens, latencies_ms, and escalated_flags must be non-empty and equal length.")
    return {
        "mean_tokens": float(np.mean(tok)),
        "mean_latency_ms": float(np.mean(lat)),
        "escalation_rate": float(np.mean(esc)),
    }


def compute_e_aurc(
    risk_scores: Sequence[float],
    is_error: Sequence[int | bool],
) -> float:
    """Compute Excess AURC = AURC - AURC_oracle (base-rate adjusted, lower is better)."""
    scores = np.asarray(risk_scores, dtype=np.float64)
    err = np.asarray(is_error, dtype=np.float64)
    if scores.ndim != 1 or err.ndim != 1 or scores.size != err.size or scores.size == 0:
        raise ValueError("risk_scores and is_error must be non-empty 1D sequences of equal length.")
    n = scores.size
    oracle_err = np.sort(err)
    oracle_aurc = compute_aurc(np.arange(n, dtype=np.float64), oracle_err)
    return float(max(0.0, compute_aurc(scores, err) - oracle_aurc))


def compute_error_detection_metrics(
    risk_scores: Sequence[float],
    is_error: Sequence[int | bool],
) -> dict[str, Optional[float]]:
    """Compute AUROC and AUPRC for detecting errors/hallucinations (higher is better).

    Returns ``None`` values cleanly when ``is_error`` contains only a single class.
    """
    scores = np.asarray(risk_scores, dtype=np.float64)
    err = np.asarray(is_error, dtype=np.int64)
    if scores.ndim != 1 or err.ndim != 1 or scores.size != err.size or scores.size == 0:
        raise ValueError("risk_scores and is_error must be non-empty 1D sequences of equal length.")
    if np.unique(err).size < 2:
        return {"auroc": None, "auprc": None}
    return {
        "auroc": float(roc_auc_score(err, scores)),
        "auprc": float(average_precision_score(err, scores)),
    }


def empirical_coverage(abstain_flags: Sequence[bool]) -> float:
    """Return acceptance coverage ``mean(~abstain)`` in [0, 1]."""
    ab = np.asarray(abstain_flags, dtype=bool)
    if ab.size == 0:
        raise ValueError("abstain_flags must be non-empty.")
    return float(np.mean(~ab))


def max_coverage_at_risk(
    risk_scores: Sequence[float],
    is_error: Sequence[int | bool],
    alpha: float,
) -> float:
    """Return maximum coverage along the tie-aware Risk-Coverage curve with risk <= alpha."""
    scores = np.asarray(risk_scores, dtype=np.float64)
    err = np.asarray(is_error, dtype=np.float64)
    if scores.ndim != 1 or err.ndim != 1 or scores.size != err.size or scores.size == 0:
        raise ValueError("risk_scores and is_error must be non-empty 1D sequences of equal length.")
    n = scores.size
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    e_sorted = err[order]
    _, counts = np.unique(s_sorted, return_counts=True)
    cum_counts = np.cumsum(counts)
    cum_errs = np.cumsum(e_sorted)[cum_counts - 1]
    risks = cum_errs / cum_counts
    valid = cum_counts[risks <= float(alpha) + 1e-12]
    if valid.size == 0:
        return 0.0
    return float(valid[-1] / float(n))


def compute_worst_group_metrics(
    group_risks: Mapping[str, float],
    group_coverages: Mapping[str, float],
) -> dict[str, float]:
    """Compute worst-group risk, worst-group coverage, and macro-average coverage."""
    if not group_risks or not group_coverages:
        raise ValueError("group_risks and group_coverages must be non-empty.")
    risk_vals = [float(v) for v in group_risks.values()]
    cov_vals = [float(v) for v in group_coverages.values()]
    return {
        "worst_group_risk": float(max(risk_vals)),
        "worst_group_coverage": float(min(cov_vals)),
        "macro_coverage": float(np.mean(cov_vals)),
    }
