"""3-axis decomposed risk scoring, two-stage adaptive cascade, and 7 baselines."""

from scoring.cascade import CascadeConfig, evaluate_cascade, stage1_proxy
from scoring.nli import CallableNLIScorer, DeBERTaNLIScorer, NLIScorer, NLIScores
from scoring.r_conf import compute_r_conf
from scoring.r_suff import compute_r_suff, normalized_retrieval_entropy
from scoring.r_unc import (
    cluster_semantic_equivalences,
    compute_r_unc,
    compute_r_unc_from_clusters,
    normalize_answer,
)

__all__ = [
    "CallableNLIScorer",
    "CascadeConfig",
    "DeBERTaNLIScorer",
    "NLIScorer",
    "NLIScores",
    "cluster_semantic_equivalences",
    "compute_r_conf",
    "compute_r_suff",
    "compute_r_unc",
    "compute_r_unc_from_clusters",
    "evaluate_cascade",
    "normalize_answer",
    "normalized_retrieval_entropy",
    "stage1_proxy",
]
