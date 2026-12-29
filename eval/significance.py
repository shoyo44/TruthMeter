"""Statistical rigor: 5-seed aggregation, paired bootstrap, and Wilcoxon signed-rank tests."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.stats import wilcoxon

MetricFn = Callable[[np.ndarray, np.ndarray], float]


def aggregate_seeds(seed_values: Sequence[float]) -> dict[str, float]:
    """Return mean, std (sample std if n>1 else 0), and count across random seeds."""
    arr = np.asarray(seed_values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("seed_values must be non-empty.")
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "n": float(arr.size),
    }


def paired_bootstrap_test(
    metric_fn: MetricFn,
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    is_error: Sequence[int | bool],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap test for ``metric(a) - metric(b)``."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    err = np.asarray(is_error, dtype=np.int64)
    if a.size == 0 or not (a.size == b.size == err.size):
        raise ValueError("scores_a, scores_b, and is_error must be non-empty and equal length.")

    obs_diff = float(metric_fn(a, err) - metric_fn(b, err))
    rng = np.random.default_rng(seed)
    n = a.size
    diffs = np.empty(n_resamples, dtype=np.float64)
    for r in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[r] = float(metric_fn(a[idx], err[idx]) - metric_fn(b[idx], err[idx]))

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_value = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "diff": obs_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
    }


def wilcoxon_signed_rank_test(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> dict[str, float]:
    """Two-sided Wilcoxon signed-rank test handling identical paired arrays cleanly."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.size == 0 or a.size != b.size:
        raise ValueError("values_a and values_b must be non-empty and equal length.")
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0}
    stat, pval = wilcoxon(a, b)
    return {"statistic": float(stat), "p_value": float(pval)}
