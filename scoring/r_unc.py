"""Axis 3: Generator Semantic Uncertainty (R_unc) via bidirectional-NLI clustering.

R_unc(q, E) = -(1 / log m) * sum_{c in C} p_hat(c) * log p_hat(c)
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Optional, Sequence, Tuple

import numpy as np

from scoring.nli import NLIScorer

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_WS_RE = re.compile(r"\s+")


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for fast dedup."""
    low = (text or "").lower().translate(_PUNCT_TABLE)
    return _WS_RE.sub(" ", low).strip()


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def cluster_semantic_equivalences(
    answers: Sequence[str],
    nli_scorer: NLIScorer,
    entailment_threshold: float = 0.5,
    question: Optional[str] = None,
) -> list[int]:
    """Cluster sampled answers by bidirectional NLI entailment equivalence.

    Identical normalized answers share a cluster without invoking NLI. Distinct
    answers merge iff BOTH ``P_entail(u => v) >= threshold`` AND
    ``P_entail(v => u) >= threshold``.
    """
    if not answers:
        return []

    unique_norm: list[str] = []
    unique_raw: list[str] = []
    norm_to_uid: dict[str, int] = {}
    ans_to_uid: list[int] = []

    for ans in answers:
        norm = normalize_answer(ans)
        if norm not in norm_to_uid:
            norm_to_uid[norm] = len(unique_norm)
            unique_norm.append(norm)
            unique_raw.append(ans)
        ans_to_uid.append(norm_to_uid[norm])

    n_unique = len(unique_raw)
    uf = _UnionFind(n_unique)

    q_prefix = f"{question.strip()} " if question and question.strip() else ""
    for i in range(n_unique):
        for j in range(i + 1, n_unique):
            a_txt = f"{q_prefix}{unique_raw[i]}"
            b_txt = f"{q_prefix}{unique_raw[j]}"
            s_ab = nli_scorer.score_pair(a_txt, b_txt)
            if float(s_ab.entailment) < entailment_threshold:
                continue
            s_ba = nli_scorer.score_pair(b_txt, a_txt)
            if float(s_ba.entailment) >= entailment_threshold:
                uf.union(i, j)

    # Relabel cluster roots contiguously 0..C-1
    root_to_cid: dict[int, int] = {}
    cluster_ids: list[int] = []
    for uid in ans_to_uid:
        root = uf.find(uid)
        if root not in root_to_cid:
            root_to_cid[root] = len(root_to_cid)
        cluster_ids.append(root_to_cid[root])
    return cluster_ids


def compute_r_unc_from_clusters(cluster_ids: Sequence[int]) -> float:
    """Compute normalized semantic entropy R_unc in [0, 1] from cluster IDs."""
    m = len(cluster_ids)
    if m <= 1:
        return 0.0
    counts = Counter(cluster_ids)
    probs = np.asarray([c / float(m) for c in counts.values()], dtype=np.float64)
    nz = probs[probs > 0.0]
    entropy = float(-np.sum(nz * np.log(nz)))
    return _clamp01(entropy / float(np.log(m)))


def compute_r_unc(
    answers: Sequence[str],
    nli_scorer: NLIScorer,
    entailment_threshold: float = 0.5,
    question: Optional[str] = None,
) -> Tuple[float, list[int]]:
    """Cluster ``answers`` with bidirectional NLI and return ``(R_unc, cluster_ids)``."""
    cluster_ids = cluster_semantic_equivalences(
        answers=answers,
        nli_scorer=nli_scorer,
        entailment_threshold=entailment_threshold,
        question=question,
    )
    return compute_r_unc_from_clusters(cluster_ids), cluster_ids
