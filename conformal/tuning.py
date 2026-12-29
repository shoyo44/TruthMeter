"""D_tune-only optimization of fusion weights w ∈ Δ², gamma, and cascade band [τ_low, τ_high]."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple

import numpy as np

from data_prep.splits import assert_allowed_splits
from eval.metrics import compute_aurc
from scoring.cascade import CascadeConfig, stage1_proxy


@dataclass(frozen=True)
class TunedParams:
    """Optimal hyperparameters learned strictly on ``D_tune``."""

    gamma: float
    weights: Tuple[float, float, float]
    tau_low: float
    tau_high: float
    full_aurc: float
    cascaded_aurc: float
    escalation_rate: float

    def to_cascade_config(self, impute_mode: str = "bounds") -> CascadeConfig:
        return CascadeConfig(
            weights=self.weights,
            tau_low=self.tau_low,
            tau_high=self.tau_high,
            impute_mode=impute_mode,  # type: ignore[arg-type]
        )


def _simplex_grid(step: float) -> list[Tuple[float, float, float]]:
    if step <= 0.0 or step > 1.0:
        raise ValueError(f"weight_step must be in (0, 1], got {step}.")
    n_steps = int(round(1.0 / step))
    if not np.isclose(n_steps * step, 1.0, atol=1e-6):
        raise ValueError(f"weight_step={step} must evenly divide 1.0.")
    pts: list[Tuple[float, float, float]] = []
    for i in range(n_steps + 1):
        for j in range(n_steps + 1 - i):
            k = n_steps - i - j
            pts.append((i / n_steps, j / n_steps, k / n_steps))
    return pts


def _weight_entropy(w: Tuple[float, float, float]) -> float:
    return float(-sum(p * np.log(p) for p in w if p > 0.0))


def tune_risk_weights_and_cascade(
    tune_records: Sequence[Any],
    r_suff_by_gamma: Mapping[float, Sequence[float]],
    r_conf: Sequence[float],
    r_unc: Sequence[float],
    is_error: Sequence[int | bool],
    weight_step: float = 0.1,
    tau_grid: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    max_aurc_degradation: float = 0.005,
    impute_mode: str = "bounds",
    require_tune_split: bool = True,
) -> TunedParams:
    """Grid-search ``(gamma, w)`` minimizing AURC, then ``[tau_low, tau_high]`` minimizing cost.

    Refuses records outside ``split == "tune"`` when ``require_tune_split=True``.
    """
    if require_tune_split:
        assert_allowed_splits(tune_records, {"tune"}, "tune_risk_weights_and_cascade")

    if not r_suff_by_gamma:
        raise ValueError("r_suff_by_gamma must contain at least one gamma entry.")

    rc = np.asarray(r_conf, dtype=np.float64)
    ru = np.asarray(r_unc, dtype=np.float64)
    err = np.asarray(is_error, dtype=np.int64)
    n = len(tune_records)
    if not (rc.size == n and ru.size == n and err.size == n):
        raise ValueError("All input arrays must match len(tune_records).")

    weights_grid = _simplex_grid(weight_step)
    best_aurc = float("inf")
    best_ent = -1.0
    best_gamma = 0.5
    best_weights: Tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    best_rs = np.zeros(n, dtype=np.float64)

    for gamma in sorted(r_suff_by_gamma.keys()):
        rs = np.asarray(r_suff_by_gamma[gamma], dtype=np.float64)
        if rs.size != n:
            raise ValueError(f"r_suff_by_gamma[{gamma}] length {rs.size} != {n}.")
        for w in weights_grid:
            u = w[0] * rs + w[1] * rc + w[2] * ru
            aurc = compute_aurc(u, err)
            ent = _weight_entropy(w)
            if (aurc < best_aurc - 1e-9) or (
                abs(aurc - best_aurc) <= 1e-9 and ent > best_ent + 1e-9
            ):
                best_aurc = aurc
                best_ent = ent
                best_gamma = float(gamma)
                best_weights = w
                best_rs = rs

    w1, w2, w3 = best_weights
    s1 = np.asarray(
        [stage1_proxy(float(best_rs[i]), float(rc[i]), best_weights) for i in range(n)],
        dtype=np.float64,
    )

    sorted_taus = sorted(float(t) for t in tau_grid)
    best_tau_low, best_tau_high = 0.0, 1.0
    best_esc_rate = 1.0
    best_casc_aurc = best_aurc

    for idx_lo, t_lo in enumerate(sorted_taus):
        for t_hi in sorted_taus[idx_lo:]:
            low_mask = s1 < t_lo
            high_mask = s1 > t_hi
            mid_mask = ~(low_mask | high_mask)

            if impute_mode == "bounds":
                u_casc = np.where(
                    low_mask,
                    w1 * best_rs + w2 * rc,
                    np.where(
                        high_mask,
                        w1 * best_rs + w2 * rc + w3,
                        w1 * best_rs + w2 * rc + w3 * ru,
                    ),
                )
            elif impute_mode == "s1":
                u_casc = np.where(
                    mid_mask,
                    w1 * best_rs + w2 * rc + w3 * ru,
                    s1,
                )
            else:
                raise ValueError(f"Unsupported impute_mode: {impute_mode!r}.")

            casc_aurc = compute_aurc(u_casc, err)
            esc_rate = float(np.mean(mid_mask))
            if casc_aurc <= best_aurc + max_aurc_degradation:
                if (esc_rate < best_esc_rate - 1e-12) or (
                    np.isclose(esc_rate, best_esc_rate, atol=1e-12)
                    and casc_aurc < best_casc_aurc
                ):
                    best_esc_rate = esc_rate
                    best_tau_low = t_lo
                    best_tau_high = t_hi
                    best_casc_aurc = casc_aurc

    return TunedParams(
        gamma=best_gamma,
        weights=best_weights,
        tau_low=best_tau_low,
        tau_high=best_tau_high,
        full_aurc=float(best_aurc),
        cascaded_aurc=float(best_casc_aurc),
        escalation_rate=float(best_esc_rate),
    )
