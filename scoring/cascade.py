"""Risk-gated two-stage adaptive cascade for TruthMeter-MM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Optional, Tuple, Union

import numpy as np

from truthmeter.schemas import RiskBreakdown

ImputeMode = Literal["bounds", "s1"]
RUncSource = Union[float, Callable[[], float]]


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


@dataclass(frozen=True)
class CascadeConfig:
    """Configuration for the risk-gated two-stage cascade."""

    weights: Tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    tau_low: float = 0.2
    tau_high: float = 0.8
    impute_mode: ImputeMode = "bounds"

    def __post_init__(self) -> None:
        w1, w2, w3 = self.weights
        if any(w < 0.0 for w in (w1, w2, w3)):
            raise ValueError(f"Weights must be non-negative, got {self.weights}.")
        if not np.isclose(w1 + w2 + w3, 1.0, atol=1e-6):
            raise ValueError(f"Weights must sum to 1.0 (simplex Δ²), got sum={w1 + w2 + w3}.")
        if not (0.0 <= self.tau_low <= self.tau_high <= 1.0):
            raise ValueError(
                f"Cascade thresholds must satisfy 0 <= tau_low <= tau_high <= 1, "
                f"got [{self.tau_low}, {self.tau_high}]."
            )
        if self.impute_mode not in ("bounds", "s1"):
            raise ValueError(f"Unsupported impute_mode: {self.impute_mode!r}.")


def stage1_proxy(
    r_suff: float,
    r_conf: float,
    weights: Tuple[float, float, float],
) -> float:
    """Compute Stage-1 cheap proxy S_1(q) = w1_tilde * R_suff + w2_tilde * R_conf."""
    w1, w2, _ = weights
    denom = w1 + w2
    if denom <= 0.0:
        w1_t, w2_t = 0.5, 0.5
    else:
        w1_t, w2_t = w1 / denom, w2 / denom
    return _clamp01(w1_t * _clamp01(r_suff) + w2_t * _clamp01(r_conf))


def evaluate_cascade(
    r_suff: float,
    r_conf: float,
    r_unc_source: RUncSource,
    config: CascadeConfig,
    conflict_pair: Optional[Tuple[str, str]] = None,
) -> RiskBreakdown:
    """Evaluate the deterministic two-stage cascaded score U_w(q).

    If ``r_unc_source`` is a lazy callable, it is invoked ONLY when
    ``tau_low <= S_1(q) <= tau_high``, guaranteeing Stage-2 compute is skipped
    outside the uncertain band.
    """
    rs = _clamp01(float(r_suff))
    rc = _clamp01(float(r_conf))
    w1, w2, w3 = config.weights
    s1 = stage1_proxy(rs, rc, config.weights)

    if s1 < config.tau_low:
        u = w1 * rs + w2 * rc if config.impute_mode == "bounds" else s1
        return RiskBreakdown(
            r_suff=rs,
            r_conf=rc,
            r_unc=None,
            s1_proxy=s1,
            u_score=_clamp01(u),
            escalated=False,
            stage_reached=1,
            conflict_pair=conflict_pair,
        )

    if s1 > config.tau_high:
        u = (w1 * rs + w2 * rc + w3 * 1.0) if config.impute_mode == "bounds" else s1
        return RiskBreakdown(
            r_suff=rs,
            r_conf=rc,
            r_unc=None,
            s1_proxy=s1,
            u_score=_clamp01(u),
            escalated=False,
            stage_reached=1,
            conflict_pair=conflict_pair,
        )

    # Borderline band: escalate to Stage 2
    ru_raw = r_unc_source() if callable(r_unc_source) else r_unc_source
    ru = _clamp01(float(ru_raw))
    u = w1 * rs + w2 * rc + w3 * ru
    return RiskBreakdown(
        r_suff=rs,
        r_conf=rc,
        r_unc=ru,
        s1_proxy=s1,
        u_score=_clamp01(u),
        escalated=True,
        stage_reached=2,
        conflict_pair=conflict_pair,
    )
