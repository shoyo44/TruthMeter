"""Evaluation metrics, hybrid grading, significance tests, and ablation/plotting modules."""

from eval.grading import cohens_kappa, exact_match, gold_span_match, hybrid_grade, token_f1
from eval.metrics import (
    compute_abstention_f1,
    compute_aurc,
    compute_brier,
    compute_cross_lingual_parity_gap,
    compute_ece,
    empirical_risk_violation,
    empirical_selective_risk,
    selective_accuracy_at_coverage,
    summarize_cost,
)
from eval.significance import (
    aggregate_seeds,
    paired_bootstrap_test,
    wilcoxon_signed_rank_test,
)

__all__ = [
    "aggregate_seeds",
    "cohens_kappa",
    "compute_abstention_f1",
    "compute_aurc",
    "compute_brier",
    "compute_cross_lingual_parity_gap",
    "compute_ece",
    "empirical_risk_violation",
    "empirical_selective_risk",
    "exact_match",
    "gold_span_match",
    "hybrid_grade",
    "paired_bootstrap_test",
    "selective_accuracy_at_coverage",
    "summarize_cost",
    "token_f1",
    "wilcoxon_signed_rank_test",
]
