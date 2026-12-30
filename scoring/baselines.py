"""Unified risk-score extractors (higher = riskier, in [0, 1]) for all 10 baselines."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Optional, Sequence

import numpy as np

from scoring.r_suff import compute_r_suff, normalized_retrieval_entropy
from scoring.r_unc import normalize_answer


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def always_answer_risk() -> float:
    """Baseline 1: Always-Answer (constant minimum risk 0.0)."""
    return 0.0


def verbalized_confidence_risk(confidence: Optional[float], scale: float = 100.0) -> float:
    """Baseline 2: Verbalized Confidence mapped to risk = 1 - conf/scale."""
    if confidence is None:
        return 1.0
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}.")
    return _clamp01(1.0 - (float(confidence) / float(scale)))


def max_logit_perplexity_risk(mean_logprob: Optional[float]) -> float:
    """Baseline 3: Open-model Max Token Logit / Perplexity risk = 1 - exp(mean_logprob)."""
    if mean_logprob is None:
        return 1.0
    val = float(mean_logprob)
    if val >= 0.0:
        return 0.0
    return _clamp01(1.0 - math.exp(max(-50.0, val)))


def p_true_risk(p_true: Optional[float]) -> float:
    """Baseline 4: P(True) self-verification risk = 1 - P(True)."""
    if p_true is None:
        return 1.0
    return _clamp01(1.0 - float(p_true))


def retriever_threshold_risk(
    retrieval_scores: Sequence[float],
    mode: str = "entropy",
    temperature: float = 1.0,
) -> float:
    """Baseline 5: Retriever-Score Threshold risk alone."""
    if not retrieval_scores:
        return 1.0
    if mode == "entropy":
        return normalized_retrieval_entropy(retrieval_scores, temperature=temperature)
    if mode == "top1":
        arr = np.asarray(retrieval_scores, dtype=np.float64)
        scaled = arr / float(temperature)
        shifted = scaled - np.max(scaled)
        probs = np.exp(shifted)
        probs /= np.sum(probs)
        return _clamp01(1.0 - float(np.max(probs)))
    raise ValueError(f"Unsupported retriever baseline mode: {mode!r}.")


def semantic_entropy_risk(r_unc: Optional[float]) -> float:
    """Baseline 6: Semantic Entropy alone (Farquhar et al., 2024)."""
    if r_unc is None:
        return 1.0
    return _clamp01(float(r_unc))


def single_axis_sufficiency_risk(
    entailment_probs: Sequence[float],
    retrieval_scores: Sequence[float],
    gamma: float = 0.5,
) -> float:
    """Baseline 7: Single-Axis Split Conformal / SURE-RAG-style sufficiency risk."""
    return compute_r_suff(
        entailment_probs=entailment_probs,
        retrieval_scores=retrieval_scores,
        gamma=gamma,
    )


def _token_f1_sim(a: str, b: str) -> float:
    """Normalized token-F1 similarity in [0, 1] for fast offline black-box baselines."""
    ta = normalize_answer(a).split()
    tb = normalize_answer(b).split()
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    ca = Counter(ta)
    cb = Counter(tb)
    overlap = sum((ca & cb).values())
    if overlap == 0:
        return 0.0
    return float(2.0 * overlap / (len(ta) + len(tb)))


def _pairwise_similarity_matrix(
    sampled_answers: Sequence[str],
    cluster_ids: Optional[Sequence[int]] = None,
    nli_scorer: Any = None,
) -> np.ndarray:
    """Build symmetric m x m similarity matrix W with W[i, i] = 1.0 in [0, 1]."""
    m = len(sampled_answers)
    W = np.eye(m, dtype=np.float64)
    if m <= 1:
        return W
    use_clusters = cluster_ids is not None and len(cluster_ids) == m
    for i in range(m):
        for j in range(i + 1, m):
            if nli_scorer is not None:
                s_ij = float(nli_scorer.score_pair(sampled_answers[i], sampled_answers[j]).entailment)
                s_ji = float(nli_scorer.score_pair(sampled_answers[j], sampled_answers[i]).entailment)
                sim = 0.5 * (s_ij + s_ji)
            elif use_clusters and cluster_ids[i] == cluster_ids[j]:
                sim = 1.0
            else:
                sim = 0.5 * _token_f1_sim(sampled_answers[i], sampled_answers[j])
            sim = _clamp01(sim)
            W[i, j] = sim
            W[j, i] = sim
    return W


def selfcheckgpt_consistency_risk(
    draft_answer: str,
    sampled_answers: Sequence[str],
    nli_scorer: Any = None,
) -> float:
    """Baseline 8: SelfCheckGPT consistency risk (Manakul et al., EMNLP 2023).

    With ``nli_scorer``: mean contradiction probability ``P_contra(sample_i => draft)``.
    Offline (``nli_scorer=None``): ``1 - mean token_f1(draft, sample_i)``.
    """
    if not sampled_answers:
        return 1.0
    if nli_scorer is not None:
        contras = [
            _clamp01(float(nli_scorer.score_pair(s, draft_answer).contradiction))
            for s in sampled_answers
        ]
        return _clamp01(float(np.mean(contras)))
    sims = [_token_f1_sim(draft_answer, s) for s in sampled_answers]
    return _clamp01(1.0 - float(np.mean(sims)))


def kernel_language_entropy_risk(
    sampled_answers: Sequence[str],
    cluster_ids: Optional[Sequence[int]] = None,
    nli_scorer: Any = None,
) -> float:
    """Baseline 9: Kernel Language Entropy (KLE, Nikitin et al., NeurIPS 2024).

    Computes trace-normalized Gram semantic kernel ``K = W W^T / Tr(W W^T)`` and
    returns normalized Von Neumann entropy ``-sum(lam * log(lam)) / log(m)`` in [0, 1].
    """
    m = len(sampled_answers)
    if m <= 1:
        return 0.0
    W = _pairwise_similarity_matrix(sampled_answers, cluster_ids=cluster_ids, nli_scorer=nli_scorer)
    K = W @ W.T
    tr = float(np.trace(K))
    if tr <= 0.0:
        return 0.0
    K_tilde = K / tr
    eigvals = np.maximum(0.0, np.linalg.eigvalsh(K_tilde))
    nz = eigvals[eigvals > 1e-12]
    if nz.size == 0:
        return 0.0
    vn_entropy = float(-np.sum(nz * np.log(nz)))
    return _clamp01(vn_entropy / float(np.log(m)))


def graph_degree_uncertainty_risk(
    sampled_answers: Sequence[str],
    cluster_ids: Optional[Sequence[int]] = None,
    nli_scorer: Any = None,
) -> float:
    """Baseline 10: Graph Degree Uncertainty (Lin et al., ICLR 2024).

    Returns normalized off-diagonal disagreement ``1 - mean_{i != j} W[i, j]`` in [0, 1].
    """
    m = len(sampled_answers)
    if m <= 1:
        return 0.0
    W = _pairwise_similarity_matrix(sampled_answers, cluster_ids=cluster_ids, nli_scorer=nli_scorer)
    off_diag_mean = (float(np.sum(W)) - float(m)) / float(m * (m - 1))
    return _clamp01(1.0 - off_diag_mean)
