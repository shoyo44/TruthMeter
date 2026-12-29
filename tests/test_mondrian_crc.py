"""Unit tests for Mondrian CRC finite-sample bound, parity, and Proposition 1."""

from __future__ import annotations

import numpy as np

from conformal.mondrian_crc import MondrianCRC, calibrate_crc_threshold
from eval.metrics import (
    compute_aurc,
    compute_cross_lingual_parity_gap,
    empirical_selective_risk,
)
from truthmeter.schemas import QuerySample


def test_crc_exact_finite_sample_small_n_and_ties():
    # n = 5 -> min corrected risk = 1/6 = 0.1667 > alpha=0.10 -> must return -inf
    lam_small = calibrate_crc_threshold([0.1, 0.2, 0.3, 0.4, 0.5], [0, 0, 0, 0, 0], alpha=0.10)
    assert lam_small == -float("inf")

    # Ties at score 0.5: n=20, alpha=0.10 allows at most 1 error since (1+1)/21 <= 0.10, (2+1)/21 > 0.10
    scores = np.array([0.1] * 10 + [0.5] * 4 + [0.9] * 6)
    errs = np.array([0] * 10 + [1, 1, 0, 0] + [1] * 6)
    lam = calibrate_crc_threshold(scores, errs, alpha=0.10)
    assert lam < 0.5
    emp_risk = float(np.mean((scores <= lam) & (errs == 1)))
    assert (len(scores) * emp_risk + 1.0) / (len(scores) + 1.0) <= 0.10


def test_mondrian_crc_monte_carlo_and_en_shift_fix():
    """Verify EN->HI/TA naive transfer violates alpha while Mondrian CRC satisfies Theorem 1."""
    rng = np.random.default_rng(123)
    alpha = 0.10
    n_trials = 250
    n_cal = 150
    n_test = 150

    # Group error/score distributions: HI and TA have shifted lower scores on errors
    params = {
        "EN": (0.80, 0.25),  # (err_score_loc, corr_score_loc)
        "HI": (0.55, 0.35),
        "TA": (0.45, 0.35),
    }

    def sample_group(group: str, n: int):
        err_loc, corr_loc = params[group]
        is_err = (rng.random(n) < 0.40).astype(int)
        raw = np.where(
            is_err == 1,
            rng.normal(err_loc, 0.15, size=n),
            rng.normal(corr_loc, 0.15, size=n),
        )
        scores = np.clip(raw, 0.0, 1.0)
        return scores, is_err

    naive_risks = {g: [] for g in params}
    mondrian_risks = {g: [] for g in params}

    for _ in range(n_trials):
        cal_records = []
        cal_scores = []
        cal_errs = []
        test_data = {}
        for g in params:
            cs, ce = sample_group(g, n_cal)
            ts, te = sample_group(g, n_test)
            cal_records.extend(
                [
                    QuerySample(
                        query_id=f"{g}_{i}", dataset="mc", question="q", group=g, split="cal"
                    )
                    for i in range(n_cal)
                ]
            )
            cal_scores.append(cs)
            cal_errs.append(ce)
            test_data[g] = (ts, te)

        all_cs = np.concatenate(cal_scores)
        all_ce = np.concatenate(cal_errs)

        crc = MondrianCRC(alpha=alpha).fit(cal_records, all_cs, all_ce)
        en_lam = crc.thresholds["EN"]

        for g in params:
            ts, te = test_data[g]
            naive_ab = ts > en_lam
            mond_ab, _ = crc.predict_batch(ts, [g] * n_test)
            naive_risks[g].append(empirical_selective_risk(naive_ab, te))
            mondrian_risks[g].append(empirical_selective_risk(mond_ab, te))

    mean_naive = {g: float(np.mean(v)) for g, v in naive_risks.items()}
    mean_mond = {g: float(np.mean(v)) for g, v in mondrian_risks.items()}

    # Raw English threshold breaches alpha substantially on HI and TA
    assert mean_naive["TA"] > alpha + 0.05
    assert mean_naive["HI"] > alpha + 0.02

    # Mondrian CRC controls risk <= alpha on every stratum and cuts parity gap
    for g in params:
        assert mean_mond[g] <= alpha + 0.005, f"Group {g} risk {mean_mond[g]} > {alpha}"
    assert compute_cross_lingual_parity_gap(mean_mond) < compute_cross_lingual_parity_gap(mean_naive)


def test_proposition_1_decomposed_beats_r_unc_alone_on_distractor_conflict():
    rng = np.random.default_rng(99)
    n = 400
    # Half are coherent-but-wrong distractor/conflict items (low R_unc, high R_conf/R_suff)
    is_err = np.array([1] * 200 + [0] * 200)
    r_unc = np.clip(rng.normal(0.15, 0.08, size=n), 0.0, 1.0)
    r_conf = np.clip(
        np.where(is_err == 1, rng.normal(0.80, 0.10, size=n), rng.normal(0.15, 0.10, size=n)),
        0.0,
        1.0,
    )
    r_suff = np.clip(
        np.where(is_err == 1, rng.normal(0.75, 0.10, size=n), rng.normal(0.20, 0.10, size=n)),
        0.0,
        1.0,
    )
    u_3axis = 0.4 * r_suff + 0.4 * r_conf + 0.2 * r_unc
    assert compute_aurc(u_3axis, is_err) < compute_aurc(r_unc, is_err)
