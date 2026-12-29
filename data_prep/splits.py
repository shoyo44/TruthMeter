"""Leakage-proof stratified 3-way splitting (D_tune ⊥ D_cal^(g) ⊥ D_test^(g))."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Sequence, Tuple, TypeVar

import numpy as np

from truthmeter.schemas import QuerySample

T = TypeVar("T")


class SplitLeakageError(ValueError):
    """Raised whenever split disjointness or role isolation is violated."""


def _extract_attr(item: Any, attr: str) -> Any:
    if isinstance(item, dict):
        return item.get(attr)
    return getattr(item, attr, None)


def _extract_query_id(item: Any) -> str:
    qid = _extract_attr(item, "query_id")
    if qid is None:
        raise ValueError(f"Record is missing query_id: {item!r}")
    return str(qid)


def assert_disjoint_splits(
    tune: Sequence[Any],
    cal: Sequence[Any],
    test: Sequence[Any],
) -> None:
    """Assert zero ``query_id`` overlap across ``tune``, ``cal``, and ``test``."""
    tune_ids = {_extract_query_id(x) for x in tune}
    cal_ids = {_extract_query_id(x) for x in cal}
    test_ids = {_extract_query_id(x) for x in test}

    tc = sorted(tune_ids & cal_ids)
    tt = sorted(tune_ids & test_ids)
    ct = sorted(cal_ids & test_ids)

    if tc or tt or ct:
        parts = []
        if tc:
            parts.append(f"tune∩cal={tc[:5]}")
        if tt:
            parts.append(f"tune∩test={tt[:5]}")
        if ct:
            parts.append(f"cal∩test={ct[:5]}")
        raise SplitLeakageError(
            "Split disjointness violated! Overlapping query_ids: " + ", ".join(parts)
        )


def assert_allowed_splits(
    records: Iterable[Any],
    allowed: set[str],
    context: str,
) -> None:
    """Verify every record's ``split`` field belongs to ``allowed``."""
    bad: list[tuple[str, Any]] = []
    for rec in records:
        sp = _extract_attr(rec, "split")
        if sp not in allowed:
            qid = _extract_attr(rec, "query_id")
            bad.append((str(qid), sp))
    if bad:
        preview = bad[:5]
        raise SplitLeakageError(
            f"Split leakage in {context}: allowed={sorted(allowed)}, "
            f"found invalid records={preview} (total={len(bad)})."
        )


def _allocate_counts(n: int, fracs: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """Allocate integer counts summing to ``n`` using largest-remainder rounding."""
    raw = [n * f for f in fracs]
    floors = [int(np.floor(x)) for x in raw]
    rem = n - sum(floors)
    order = sorted(range(3), key=lambda i: (raw[i] - floors[i], -i), reverse=True)
    for i in range(rem):
        floors[order[i]] += 1
    return floors[0], floors[1], floors[2]


def stratified_three_way_split(
    samples: Sequence[QuerySample],
    tune_frac: float = 0.20,
    cal_frac: float = 0.40,
    test_frac: float = 0.40,
    seed: int = 42,
    stratify_attrs: Sequence[str] = ("group", "is_unanswerable"),
) -> Tuple[list[QuerySample], list[QuerySample], list[QuerySample]]:
    """Deterministically split ``samples`` into disjoint tune/cal/test lists.

    Clones every ``QuerySample`` with ``split`` and ``seed`` populated, preserving
    per-stratum proportions. Raises ``SplitLeakageError`` if input contains
    duplicate ``query_id`` values or any overlap occurs.
    """
    total_frac = tune_frac + cal_frac + test_frac
    if not np.isclose(total_frac, 1.0, atol=1e-6):
        raise ValueError(f"Split fractions must sum to 1.0, got {total_frac}.")
    if any(f < 0.0 for f in (tune_frac, cal_frac, test_frac)):
        raise ValueError("Split fractions must be non-negative.")

    seen_ids: set[str] = set()
    for s in samples:
        if s.query_id in seen_ids:
            raise SplitLeakageError(f"Duplicate query_id in input samples: {s.query_id}")
        seen_ids.add(s.query_id)

    strata: dict[Tuple[Any, ...], list[QuerySample]] = defaultdict(list)
    for s in samples:
        key = tuple(_extract_attr(s, attr) for attr in stratify_attrs)
        strata[key].append(s)

    rng = np.random.default_rng(seed)
    tune_out: list[QuerySample] = []
    cal_out: list[QuerySample] = []
    test_out: list[QuerySample] = []

    for key in sorted(strata.keys(), key=lambda k: tuple(str(x) for x in k)):
        group_items = list(strata[key])
        perm = rng.permutation(len(group_items))
        shuffled = [group_items[i] for i in perm]
        n_tune, n_cal, n_test = _allocate_counts(len(shuffled), (tune_frac, cal_frac, test_frac))

        for item in shuffled[:n_tune]:
            tune_out.append(item.model_copy(update={"split": "tune", "seed": seed}))
        for item in shuffled[n_tune : n_tune + n_cal]:
            cal_out.append(item.model_copy(update={"split": "cal", "seed": seed}))
        for item in shuffled[n_tune + n_cal : n_tune + n_cal + n_test]:
            test_out.append(item.model_copy(update={"split": "test", "seed": seed}))

    assert_disjoint_splits(tune_out, cal_out, test_out)
    return tune_out, cal_out, test_out
