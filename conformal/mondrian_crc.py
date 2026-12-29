"""Per-stratum Mondrian Conformal Risk Control (Theorem 1).

Calibrates lambda_hat_g(alpha) using the exact finite-sample rule:
    (n_g * R_hat_g(lambda) + 1) / (n_g + 1) <= alpha
with monotone bounded loss L_i(lambda) = 1[error_i == 1 and U_w(q_i) <= lambda].
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Tuple

import numpy as np

from data_prep.splits import assert_allowed_splits


def _extract_group(rec: Any, group_attr: str) -> str:
    if isinstance(rec, Mapping):
        val = rec.get(group_attr)
    else:
        val = getattr(rec, group_attr, None)
    if val is None:
        raise ValueError(f"Record is missing group attribute {group_attr!r}: {rec!r}")
    return str(val)


def calibrate_crc_threshold(
    scores: Sequence[float],
    is_error: Sequence[int | bool],
    alpha: float,
) -> float:
    """Compute exact finite-sample CRC threshold ``lambda_hat`` in ``{-inf} ∪ [0, 1]``."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha}.")
    s = np.asarray(scores, dtype=np.float64)
    err = np.asarray(is_error, dtype=np.int64)
    if s.ndim != 1 or err.ndim != 1 or s.size != err.size:
        raise ValueError("scores and is_error must be 1D sequences of equal length.")
    n = int(s.size)
    if n == 0:
        raise ValueError("Cannot calibrate CRC threshold on empty calibration set.")
    if not np.all((err == 0) | (err == 1)):
        raise ValueError("is_error must contain only binary values (0/1 or bool).")

    # Even accepting zero items gives finite-sample corrected risk 1/(n+1)
    if 1.0 / (n + 1.0) > alpha:
        return -float("inf")

    def _corrected_risk(lam: float) -> float:
        emp_risk = float(np.mean((s <= lam) & (err == 1)))
        return (n * emp_risk + 1.0) / (n + 1.0)

    if _corrected_risk(1.0) <= alpha:
        return 1.0

    # Risk only jumps upward at unique error score values (tie-safe)
    err_scores = np.sort(np.unique(s[err == 1]))
    lam_hat = 1.0
    for e in err_scores:
        if _corrected_risk(float(e)) > alpha:
            if e <= 0.0:
                return -float("inf")
            lam_hat = float(np.nextafter(float(e), -np.inf))
            break

    # Final invariant guard (step downward if floating rounding hit boundary)
    if _corrected_risk(lam_hat) > alpha:
        return -float("inf")
    return lam_hat


class MondrianCRC:
    """Group-conditional (Mondrian) Conformal Risk Control calibrator."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be strictly in (0, 1), got {alpha}.")
        self.alpha = float(alpha)
        self.thresholds: dict[str, float] = {}
        self.group_sizes: dict[str, int] = {}

    def fit(
        self,
        records: Sequence[Any],
        scores: Sequence[float],
        is_error: Sequence[int | bool],
        alpha: float | None = None,
        group_attr: str = "group",
        require_cal_split: bool = True,
    ) -> "MondrianCRC":
        """Fit per-stratum thresholds strictly on ``D_cal^(g)``."""
        if require_cal_split:
            assert_allowed_splits(records, {"cal"}, "MondrianCRC.fit")

        target_alpha = float(self.alpha if alpha is None else alpha)
        if not (0.0 < target_alpha < 1.0):
            raise ValueError(f"alpha must be strictly in (0, 1), got {target_alpha}.")
        self.alpha = target_alpha

        s = np.asarray(scores, dtype=np.float64)
        err = np.asarray(is_error, dtype=np.int64)
        if len(records) != s.size or s.size != err.size:
            raise ValueError("records, scores, and is_error must have equal length.")

        groups = np.asarray([_extract_group(r, group_attr) for r in records], dtype=object)
        self.thresholds = {}
        self.group_sizes = {}
        for g in sorted(set(groups.tolist())):
            mask = groups == g
            self.group_sizes[g] = int(np.sum(mask))
            self.thresholds[g] = calibrate_crc_threshold(
                scores=s[mask],
                is_error=err[mask],
                alpha=target_alpha,
            )
        return self

    def predict_abstain(self, score: float, group: str) -> Tuple[bool, float]:
        """Return ``(abstain, threshold)`` for a test query in stratum ``group``."""
        if group not in self.thresholds:
            raise KeyError(f"No calibrated threshold for group {group!r}.")
        lam = self.thresholds[group]
        return bool(float(score) > lam), lam

    def predict_batch(
        self,
        scores: Sequence[float],
        groups: Sequence[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized abstention prediction across a batch of queries."""
        if len(scores) != len(groups):
            raise ValueError("scores and groups must have equal length.")
        abstains = np.zeros(len(scores), dtype=bool)
        lams = np.zeros(len(scores), dtype=np.float64)
        for i, (sc, g) in enumerate(zip(scores, groups)):
            ab, lam = self.predict_abstain(float(sc), str(g))
            abstains[i] = ab
            lams[i] = lam
        return abstains, lams
