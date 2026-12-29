"""Unit tests for strict 3-way disjoint splitting and zero-leakage guards."""

from __future__ import annotations

import numpy as np
import pytest

from conformal.mondrian_crc import MondrianCRC
from conformal.tuning import tune_risk_weights_and_cascade
from data_prep.splits import (
    SplitLeakageError,
    assert_allowed_splits,
    assert_disjoint_splits,
    stratified_three_way_split,
)
from truthmeter.schemas import QuerySample


def _make_samples(n_per_stratum: int = 20) -> list[QuerySample]:
    samples: list[QuerySample] = []
    idx = 0
    for grp in ("EN", "HI", "TA"):
        for unans in (False, True):
            for _ in range(n_per_stratum):
                samples.append(
                    QuerySample(
                        query_id=f"q_{idx}",
                        dataset="synthetic",
                        question=f"Question {idx}?",
                        ground_truth_answers=[] if unans else ["42"],
                        is_unanswerable=unans,
                        group=grp,
                    )
                )
                idx += 1
    return samples


def test_disjoint_and_stratified_across_five_seeds():
    samples = _make_samples(n_per_stratum=20)
    for seed in (42, 101, 202, 303, 404):
        tune, cal, test = stratified_three_way_split(
            samples, tune_frac=0.20, cal_frac=0.40, test_frac=0.40, seed=seed
        )
        assert_disjoint_splits(tune, cal, test)
        assert len(tune) == 24
        assert len(cal) == 48
        assert len(test) == 48
        assert all(s.split == "tune" and s.seed == seed for s in tune)
        assert all(s.split == "cal" and s.seed == seed for s in cal)
        assert all(s.split == "test" and s.seed == seed for s in test)
        for grp in ("EN", "HI", "TA"):
            assert sum(1 for s in tune if s.group == grp) == 8
            assert sum(1 for s in cal if s.group == grp) == 16
            assert sum(1 for s in test if s.group == grp) == 16


def test_split_reproducibility_and_overlap_detection():
    samples = _make_samples(n_per_stratum=10)
    t1, c1, e1 = stratified_three_way_split(samples, seed=42)
    t2, c2, e2 = stratified_three_way_split(samples, seed=42)
    assert [s.query_id for s in t1] == [s.query_id for s in t2]
    assert [s.query_id for s in c1] == [s.query_id for s in c2]
    assert [s.query_id for s in e1] == [s.query_id for s in e2]

    with pytest.raises(SplitLeakageError):
        assert_disjoint_splits(t1, c1 + [t1[0]], e1)

    with pytest.raises(SplitLeakageError):
        assert_allowed_splits(t1 + [c1[0]], {"tune"}, "unit_test")


def test_tuning_and_crc_reject_leaked_splits():
    samples = _make_samples(n_per_stratum=5)
    tune, cal, test = stratified_three_way_split(samples, seed=42)
    n_t = len(tune)
    n_c = len(cal)

    # Tuning refuses cal or test records
    with pytest.raises(SplitLeakageError):
        tune_risk_weights_and_cascade(
            tune_records=cal,
            r_suff_by_gamma={0.5: np.zeros(n_c)},
            r_conf=np.zeros(n_c),
            r_unc=np.zeros(n_c),
            is_error=np.zeros(n_c, dtype=int),
        )
    with pytest.raises(SplitLeakageError):
        tune_risk_weights_and_cascade(
            tune_records=tune[:-1] + [test[0]],
            r_suff_by_gamma={0.5: np.zeros(n_t)},
            r_conf=np.zeros(n_t),
            r_unc=np.zeros(n_t),
            is_error=np.zeros(n_t, dtype=int),
        )

    # MondrianCRC refuses tune or test records
    crc = MondrianCRC(alpha=0.10)
    with pytest.raises(SplitLeakageError):
        crc.fit(tune, np.zeros(n_t), np.zeros(n_t, dtype=int))
    with pytest.raises(SplitLeakageError):
        crc.fit(cal[:-1] + [test[0]], np.zeros(n_c), np.zeros(n_c, dtype=int))
