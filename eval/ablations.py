"""Phase 3 ablation study drivers for TruthMeter-MM (strictly zero-leakage, 5-seed)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from conformal.attribution import attribute_abstention
from conformal.mondrian_crc import MondrianCRC, calibrate_crc_threshold
from conformal.tuning import tune_risk_weights_and_cascade
from data_prep.splits import assert_disjoint_splits
from eval.metrics import (
    compute_aurc,
    compute_brier,
    compute_cross_lingual_parity_gap,
    compute_e_aurc,
    compute_ece,
    compute_error_detection_metrics,
    compute_worst_group_metrics,
    empirical_coverage,
    empirical_risk_violation,
    empirical_selective_risk,
    selective_accuracy_at_coverage,
)
from eval.significance import (
    aggregate_seeds,
    paired_bootstrap_test,
    wilcoxon_signed_rank_test,
)
from scoring.baselines import (
    always_answer_risk,
    graph_degree_uncertainty_risk,
    kernel_language_entropy_risk,
    p_true_risk,
    retriever_threshold_risk,
    selfcheckgpt_consistency_risk,
    semantic_entropy_risk,
    single_axis_sufficiency_risk,
    verbalized_confidence_risk,
)
from scoring.cascade import CascadeConfig, evaluate_cascade
from scoring.r_suff import compute_r_suff
from scoring.r_unc import compute_r_unc_from_clusters
from truthmeter.schemas import GenerationRecord

ABLATION_NAMES = (
    "leave_one_axis_out",
    "conflict_injection_stress",
    "cross_domain_and_lingual_transfer",
    "cost_vs_aurc_pareto",
    "sample_size_and_significance_audit",
)


def _max_contra(rec: GenerationRecord) -> float:
    if not rec.pair_contradiction_probs:
        return 0.0
    return float(
        min(
            1.0,
            max(0.0, max(float(p.get("p_contra", 0.0)) for p in rec.pair_contradiction_probs)),
        )
    )


def _rec_kle_risk(rec: GenerationRecord) -> float:
    """Use cached GPU DeBERTa-v3-NLI KLE score if present; else offline hybrid kernel."""
    val = (rec.metadata or {}).get("kle_nli_risk")
    if val is not None:
        return float(min(1.0, max(0.0, float(val))))
    return kernel_language_entropy_risk(
        rec.sampled_answers, cluster_ids=rec.semantic_cluster_ids
    )


def _rec_selfcheckgpt_risk(rec: GenerationRecord) -> float:
    """Use cached GPU DeBERTa-v3-NLI SelfCheckGPT score if present; else Token-F1."""
    val = (rec.metadata or {}).get("selfcheckgpt_nli_risk")
    if val is not None:
        return float(min(1.0, max(0.0, float(val))))
    return selfcheckgpt_consistency_risk(rec.draft_answer, rec.sampled_answers)


def _rec_graph_degree_risk(rec: GenerationRecord) -> float:
    """Use cached GPU DeBERTa-v3-NLI Graph Degree score if present; else hybrid kernel."""
    val = (rec.metadata or {}).get("graph_degree_nli_risk")
    if val is not None:
        return float(min(1.0, max(0.0, float(val))))
    return graph_degree_uncertainty_risk(
        rec.sampled_answers, cluster_ids=rec.semantic_cluster_ids
    )


def _split_records(
    records: Sequence[GenerationRecord],
    seed: int,
    tune_frac: float = 0.20,
    cal_frac: float = 0.40,
    test_frac: float = 0.40,
) -> Tuple[list[GenerationRecord], list[GenerationRecord], list[GenerationRecord]]:
    """Deterministic stratified 3-way split on ``(group, is_correct)`` with disjointness guard."""
    if len(records) < 3:
        raise ValueError(f"Need at least 3 records for 3-way split, got {len(records)}.")
    # Make unique per-record ids if duplicate query_ids exist across groups/perturbations
    strata: dict[Tuple[str, bool], list[GenerationRecord]] = defaultdict(list)
    for rec in records:
        strata[(rec.group, bool(rec.is_correct))].append(rec)

    rng = np.random.default_rng(seed)
    tune_out: list[GenerationRecord] = []
    cal_out: list[GenerationRecord] = []
    test_out: list[GenerationRecord] = []

    for key in sorted(strata.keys()):
        items = list(strata[key])
        perm = rng.permutation(len(items))
        shuffled = [items[int(i)] for i in perm]
        n = len(shuffled)
        raw = [n * tune_frac, n * cal_frac, n * test_frac]
        floors = [int(np.floor(x)) for x in raw]
        rem = n - sum(floors)
        order = sorted(range(3), key=lambda i: (raw[i] - floors[i], -i), reverse=True)
        for i in range(rem):
            floors[order[i]] += 1
        nt, nc, _ = floors

        for r in shuffled[:nt]:
            tune_out.append(r.model_copy(update={"split": "tune", "seed": seed}))
        for r in shuffled[nt : nt + nc]:
            cal_out.append(r.model_copy(update={"split": "cal", "seed": seed}))
        for r in shuffled[nt + nc :]:
            test_out.append(r.model_copy(update={"split": "test", "seed": seed}))

    # Ensure non-empty splits on very small inputs
    if not tune_out and len(cal_out) > 1:
        tune_out.append(cal_out.pop().model_copy(update={"split": "tune"}))
    if not cal_out and len(test_out) > 1:
        cal_out.append(test_out.pop().model_copy(update={"split": "cal"}))
    if not test_out and len(cal_out) > 1:
        test_out.append(cal_out.pop().model_copy(update={"split": "test"}))

    assert_disjoint_splits(tune_out, cal_out, test_out)
    return tune_out, cal_out, test_out


def _extract_arrays(
    recs: Sequence[GenerationRecord],
    gamma_grid: Sequence[float],
    m_truncate: int | None = None,
):
    rs_by_g = {
        float(g): np.asarray(
            [compute_r_suff(r.entailment_probs, r.retrieval_scores, gamma=float(g)) for r in recs],
            dtype=np.float64,
        )
        for g in gamma_grid
    }
    rc = np.asarray([_max_contra(r) for r in recs], dtype=np.float64)
    ru = np.asarray(
        [
            compute_r_unc_from_clusters(
                r.semantic_cluster_ids[:m_truncate]
                if m_truncate is not None
                else r.semantic_cluster_ids
            )
            for r in recs
        ],
        dtype=np.float64,
    )
    corr = np.asarray([1 if r.is_correct else 0 for r in recs], dtype=np.int64)
    err = 1 - corr
    return rs_by_g, rc, ru, corr, err


def _subset_weights(active: Tuple[bool, bool, bool], weight_step: float = 0.2):
    """Enumerate simplex weights constrained to active axes."""
    n_steps = int(round(1.0 / weight_step))
    pts: list[Tuple[float, float, float]] = []
    for i in range(n_steps + 1):
        if not active[0] and i != 0:
            continue
        for j in range(n_steps + 1 - i):
            if not active[1] and j != 0:
                continue
            k = n_steps - i - j
            if not active[2] and k != 0:
                continue
            pts.append((i / n_steps, j / n_steps, k / n_steps))
    return pts


def run_leave_one_axis_out(
    records: Sequence[GenerationRecord],
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    alpha: float = 0.10,
    gamma_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    weight_step: float = 0.2,
) -> dict[str, Any]:
    """Ablation 1: Compare all 7 non-empty subsets of (R_suff, R_conf, R_unc)."""
    variants: dict[str, Tuple[bool, bool, bool]] = {
        "R_suff": (True, False, False),
        "R_conf": (False, True, False),
        "R_unc": (False, False, True),
        "R_suff+R_conf": (True, True, False),
        "R_suff+R_unc": (True, False, True),
        "R_conf+R_unc": (False, True, True),
        "Full_3Axis": (True, True, True),
    }

    per_variant: dict[str, dict[str, list[float]]] = {
        name: {
            "aurc": [],
            "e_aurc": [],
            "auroc": [],
            "auprc": [],
            "sel_acc_70": [],
            "coverage": [],
            "risk_violation": [],
            "ece": [],
            "brier": [],
        }
        for name in variants
    }
    last_test_scores: dict[str, np.ndarray] = {}
    last_test_err: np.ndarray | None = None

    for seed in seeds:
        tune_r, cal_r, test_r = _split_records(records, seed=seed)
        t_rs, t_rc, t_ru, _, t_err = _extract_arrays(tune_r, gamma_grid)
        c_rs, c_rc, c_ru, _, c_err = _extract_arrays(cal_r, gamma_grid)
        e_rs, e_rc, e_ru, e_corr, e_err = _extract_arrays(test_r, gamma_grid)
        last_test_err = e_err

        for name, active in variants.items():
            w_candidates = _subset_weights(active, weight_step=weight_step)
            best_aurc = float("inf")
            best_ent = -1.0
            best_g = float(gamma_grid[0])
            best_w: Tuple[float, float, float] = w_candidates[0]
            g_list = sorted(float(g) for g in gamma_grid) if active[0] else [float(gamma_grid[0])]

            for g in g_list:
                rs = t_rs[g]
                for w in w_candidates:
                    u = w[0] * rs + w[1] * t_rc + w[2] * t_ru
                    aurc = compute_aurc(u, t_err)
                    ent = float(-sum(p * np.log(p) for p in w if p > 0.0))
                    if (aurc < best_aurc - 1e-9) or (
                        abs(aurc - best_aurc) <= 1e-9 and ent > best_ent + 1e-9
                    ):
                        best_aurc = aurc
                        best_ent = ent
                        best_g = g
                        best_w = w

            c_u = best_w[0] * c_rs[best_g] + best_w[1] * c_rc + best_w[2] * c_ru
            e_u = best_w[0] * e_rs[best_g] + best_w[1] * e_rc + best_w[2] * e_ru
            crc = MondrianCRC(alpha=alpha).fit(cal_r, c_u, c_err, require_cal_split=True)
            ab, _ = crc.predict_batch(e_u, [r.group for r in test_r])

            per_variant[name]["aurc"].append(compute_aurc(e_u, e_err))
            per_variant[name]["e_aurc"].append(compute_e_aurc(e_u, e_err))
            det = compute_error_detection_metrics(e_u, e_err)
            if det["auroc"] is not None:
                per_variant[name]["auroc"].append(det["auroc"])
            if det["auprc"] is not None:
                per_variant[name]["auprc"].append(det["auprc"])
            per_variant[name]["sel_acc_70"].append(
                selective_accuracy_at_coverage(e_u, e_err, (0.7,))[0.7]
            )
            per_variant[name]["coverage"].append(empirical_coverage(ab))
            per_variant[name]["risk_violation"].append(
                empirical_risk_violation(ab, e_err, alpha)
            )
            confs = 1.0 - np.clip(e_u, 0.0, 1.0)
            per_variant[name]["ece"].append(compute_ece(confs, e_corr, n_bins=10))
            per_variant[name]["brier"].append(compute_brier(confs, e_corr))
            last_test_scores[name] = e_u

    summary: dict[str, Any] = {}
    for name, metrics in per_variant.items():
        summary[name] = {k: aggregate_seeds(v) for k, v in metrics.items() if v}

    sig: dict[str, Any] = {}
    if last_test_err is not None and len(seeds) >= 1:
        for base in ("R_unc", "R_suff", "R_conf"):
            sig[f"Full_3Axis_vs_{base}"] = {
                "wilcoxon_aurc": wilcoxon_signed_rank_test(
                    per_variant["Full_3Axis"]["aurc"], per_variant[base]["aurc"]
                ),
                "bootstrap_last_seed_aurc": paired_bootstrap_test(
                    compute_aurc,
                    last_test_scores["Full_3Axis"],
                    last_test_scores[base],
                    last_test_err,
                    n_resamples=500,
                    seed=int(seeds[-1]),
                ),
            }

    return {"alpha": alpha, "seeds": list(seeds), "variants": summary, "significance": sig}


def run_conflict_injection_stress(
    records_by_rate: Mapping[float, Sequence[GenerationRecord]],
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    alpha: float = 0.10,
    gamma_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict[str, Any]:
    """Ablation 2: Conflict-injection stress test across rates (e.g., 0%, 20%, 50%)."""
    results: dict[str, Any] = {}
    for rate in sorted(records_by_rate.keys()):
        recs = list(records_by_rate[rate])
        method_names = (
            "truthmeter_mm",
            "semantic_entropy",
            "kle",
            "selfcheckgpt",
            "verbalized_conf",
            "p_true",
            "single_axis_suff",
        )
        method_aurcs: dict[str, list[float]] = {m: [] for m in method_names}
        method_e_aurcs: dict[str, list[float]] = {m: [] for m in method_names}
        method_aurocs: dict[str, list[float]] = {m: [] for m in method_names}
        conflict_attr_accs: list[float] = []
        raw_conflict_attr_accs: list[float] = []
        r_conf_aurocs: list[float] = []
        risk_violations: list[float] = []

        for seed in seeds:
            tune_r, cal_r, test_r = _split_records(recs, seed=seed)
            t_rs, t_rc, t_ru, _, t_err = _extract_arrays(tune_r, gamma_grid)
            c_rs, c_rc, c_ru, _, c_err = _extract_arrays(cal_r, gamma_grid)
            e_rs, e_rc, e_ru, _, e_err = _extract_arrays(test_r, gamma_grid)

            tuned = tune_risk_weights_and_cascade(
                tune_r, t_rs, t_rc, t_ru, t_err, weight_step=0.2, require_tune_split=True
            )
            w1, w2, w3 = tuned.weights
            c_u = w1 * c_rs[tuned.gamma] + w2 * c_rc + w3 * c_ru
            e_u = w1 * e_rs[tuned.gamma] + w2 * e_rc + w3 * e_ru
            crc = MondrianCRC(alpha=alpha).fit(cal_r, c_u, c_err, require_cal_split=True)
            ab, _ = crc.predict_batch(e_u, [r.group for r in test_r])

            score_map = {
                "truthmeter_mm": e_u,
                "semantic_entropy": np.asarray([semantic_entropy_risk(float(u)) for u in e_ru]),
                "kle": np.asarray([_rec_kle_risk(r) for r in test_r]),
                "selfcheckgpt": np.asarray([_rec_selfcheckgpt_risk(r) for r in test_r]),
                "verbalized_conf": np.asarray(
                    [verbalized_confidence_risk(r.verbalized_confidence) for r in test_r]
                ),
                "p_true": np.asarray([p_true_risk(r.p_true) for r in test_r]),
                "single_axis_suff": np.asarray(
                    [
                        single_axis_sufficiency_risk(
                            r.entailment_probs, r.retrieval_scores, gamma=tuned.gamma
                        )
                        for r in test_r
                    ]
                ),
            }
            for m_name, m_scores in score_map.items():
                method_aurcs[m_name].append(compute_aurc(m_scores, e_err))
                method_e_aurcs[m_name].append(compute_e_aurc(m_scores, e_err))
                det = compute_error_detection_metrics(m_scores, e_err)
                if det["auroc"] is not None:
                    method_aurocs[m_name].append(det["auroc"])
            risk_violations.append(empirical_risk_violation(ab, e_err, alpha))

            y_inj = np.asarray(
                [1 if rec.metadata.get("conflict_injected") else 0 for rec in test_r],
                dtype=np.int64,
            )
            if len(np.unique(y_inj)) == 2:
                r_conf_aurocs.append(float(roc_auc_score(y_inj, e_rc)))

            # Diagnostic attribution accuracy on conflict-injected test items that were abstained
            inj_hits = 0
            raw_inj_hits = 0
            inj_total = 0
            for idx, rec in enumerate(test_r):
                if rec.metadata.get("conflict_injected") and ab[idx]:
                    inj_total += 1
                    cause = attribute_abstention(
                        float(e_rs[tuned.gamma][idx]),
                        float(e_rc[idx]),
                        float(e_ru[idx]),
                        tuned.weights,
                        escalated=True,
                    )
                    if cause == "Conflicting Evidence":
                        inj_hits += 1
                    raw_cause = attribute_abstention(
                        float(e_rs[tuned.gamma][idx]),
                        float(e_rc[idx]),
                        float(e_ru[idx]),
                        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
                        escalated=True,
                    )
                    if raw_cause == "Conflicting Evidence":
                        raw_inj_hits += 1
            if inj_total > 0:
                conflict_attr_accs.append(inj_hits / float(inj_total))
                raw_conflict_attr_accs.append(raw_inj_hits / float(inj_total))

        results[f"{int(round(rate * 100))}%"] = {
            "rate": float(rate),
            "aurc": {m: aggregate_seeds(vals) for m, vals in method_aurcs.items()},
            "e_aurc": {m: aggregate_seeds(vals) for m, vals in method_e_aurcs.items()},
            "auroc": {m: aggregate_seeds(vals) for m, vals in method_aurocs.items() if vals},
            "risk_violation": aggregate_seeds(risk_violations),
            "r_conf_detection_auroc": aggregate_seeds(r_conf_aurocs) if r_conf_aurocs else None,
            "conflict_attribution_acc": (
                aggregate_seeds(conflict_attr_accs) if conflict_attr_accs else None
            ),
            "raw_conflict_attribution_acc": (
                aggregate_seeds(raw_conflict_attr_accs) if raw_conflict_attr_accs else None
            ),
            "tm_vs_se_wilcoxon": wilcoxon_signed_rank_test(
                method_aurcs["truthmeter_mm"], method_aurcs["semantic_entropy"]
            ),
            "tm_vs_kle_wilcoxon": wilcoxon_signed_rank_test(
                method_aurcs["truthmeter_mm"], method_aurcs["kle"]
            ),
            "tm_vs_selfcheckgpt_wilcoxon": wilcoxon_signed_rank_test(
                method_aurcs["truthmeter_mm"], method_aurcs["selfcheckgpt"]
            ),
        }

    return {"alpha": alpha, "seeds": list(seeds), "by_rate": results}


def run_cross_domain_and_lingual_transfer(
    records: Sequence[GenerationRecord],
    source_group: str = "EN",
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    alpha: float = 0.10,
    gamma_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict[str, Any]:
    """Ablation 3: Compare naive source-group CRC transfer vs. Mondrian per-group CRC."""
    groups = sorted({r.group for r in records})
    if source_group not in groups:
        raise ValueError(f"source_group={source_group!r} not present in groups={groups}.")

    naive_risks: dict[str, list[float]] = {g: [] for g in groups}
    mond_risks: dict[str, list[float]] = {g: [] for g in groups}
    naive_covs: dict[str, list[float]] = {g: [] for g in groups}
    mond_covs: dict[str, list[float]] = {g: [] for g in groups}
    naive_viols: dict[str, list[float]] = {g: [] for g in groups}
    mond_viols: dict[str, list[float]] = {g: [] for g in groups}
    naive_gaps: list[float] = []
    mond_gaps: list[float] = []
    naive_wg_risk: list[float] = []
    mond_wg_risk: list[float] = []
    naive_wg_cov: list[float] = []
    mond_wg_cov: list[float] = []
    naive_macro_cov: list[float] = []
    mond_macro_cov: list[float] = []

    for seed in seeds:
        tune_r, cal_r, test_r = _split_records(records, seed=seed)
        t_rs, t_rc, t_ru, _, t_err = _extract_arrays(tune_r, gamma_grid)
        c_rs, c_rc, c_ru, _, c_err = _extract_arrays(cal_r, gamma_grid)
        e_rs, e_rc, e_ru, _, e_err = _extract_arrays(test_r, gamma_grid)

        tuned = tune_risk_weights_and_cascade(
            tune_r, t_rs, t_rc, t_ru, t_err, weight_step=0.2, require_tune_split=True
        )
        w1, w2, w3 = tuned.weights
        c_u = w1 * c_rs[tuned.gamma] + w2 * c_rc + w3 * c_ru
        e_u = w1 * e_rs[tuned.gamma] + w2 * e_rc + w3 * e_ru

        # Naive threshold calibrated strictly on source_group slice of D_cal
        src_cal_mask = np.asarray([r.group == source_group for r in cal_r], dtype=bool)
        if not np.any(src_cal_mask):
            raise ValueError(f"No calibration samples for source_group={source_group!r}.")
        lam_src = calibrate_crc_threshold(c_u[src_cal_mask], c_err[src_cal_mask], alpha=alpha)

        # Mondrian CRC calibrated per stratum strictly on D_cal
        crc_mond = MondrianCRC(alpha=alpha).fit(cal_r, c_u, c_err, require_cal_split=True)

        seed_naive_g: dict[str, float] = {}
        seed_mond_g: dict[str, float] = {}
        seed_naive_cov: dict[str, float] = {}
        seed_mond_cov: dict[str, float] = {}
        for g in groups:
            g_mask = np.asarray([r.group == g for r in test_r], dtype=bool)
            if not np.any(g_mask):
                continue
            ab_naive = e_u[g_mask] > lam_src
            ab_mond, _ = crc_mond.predict_batch(e_u[g_mask], [g] * int(np.sum(g_mask)))
            nr = empirical_selective_risk(ab_naive, e_err[g_mask])
            mr = empirical_selective_risk(ab_mond, e_err[g_mask])
            nc = empirical_coverage(ab_naive)
            mc = empirical_coverage(ab_mond)
            naive_risks[g].append(nr)
            mond_risks[g].append(mr)
            naive_covs[g].append(nc)
            mond_covs[g].append(mc)
            naive_viols[g].append(max(0.0, nr - alpha))
            mond_viols[g].append(max(0.0, mr - alpha))
            seed_naive_g[g] = nr
            seed_mond_g[g] = mr
            seed_naive_cov[g] = nc
            seed_mond_cov[g] = mc

        naive_gaps.append(compute_cross_lingual_parity_gap(seed_naive_g))
        mond_gaps.append(compute_cross_lingual_parity_gap(seed_mond_g))
        n_wg = compute_worst_group_metrics(seed_naive_g, seed_naive_cov)
        m_wg = compute_worst_group_metrics(seed_mond_g, seed_mond_cov)
        naive_wg_risk.append(n_wg["worst_group_risk"])
        mond_wg_risk.append(m_wg["worst_group_risk"])
        naive_wg_cov.append(n_wg["worst_group_coverage"])
        mond_wg_cov.append(m_wg["worst_group_coverage"])
        naive_macro_cov.append(n_wg["macro_coverage"])
        mond_macro_cov.append(m_wg["macro_coverage"])

    return {
        "source_group": source_group,
        "alpha": alpha,
        "groups": groups,
        "seeds": list(seeds),
        "naive_transfer": {
            "group_risks": {g: aggregate_seeds(v) for g, v in naive_risks.items() if v},
            "group_coverages": {g: aggregate_seeds(v) for g, v in naive_covs.items() if v},
            "group_violations": {g: aggregate_seeds(v) for g, v in naive_viols.items() if v},
            "worst_group_risk": aggregate_seeds(naive_wg_risk),
            "worst_group_coverage": aggregate_seeds(naive_wg_cov),
            "macro_coverage": aggregate_seeds(naive_macro_cov),
            "parity_gap": aggregate_seeds(naive_gaps),
        },
        "mondrian_crc": {
            "group_risks": {g: aggregate_seeds(v) for g, v in mond_risks.items() if v},
            "group_coverages": {g: aggregate_seeds(v) for g, v in mond_covs.items() if v},
            "group_violations": {g: aggregate_seeds(v) for g, v in mond_viols.items() if v},
            "worst_group_risk": aggregate_seeds(mond_wg_risk),
            "worst_group_coverage": aggregate_seeds(mond_wg_cov),
            "macro_coverage": aggregate_seeds(mond_macro_cov),
            "parity_gap": aggregate_seeds(mond_gaps),
        },
        "parity_gap_wilcoxon": wilcoxon_signed_rank_test(mond_gaps, naive_gaps),
    }


def run_cost_vs_aurc_pareto(
    records: Sequence[GenerationRecord],
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    band_grid: Sequence[Tuple[float, float]] = (
        (0.0, 0.0),
        (0.4, 0.6),
        (0.3, 0.7),
        (0.2, 0.8),
        (0.1, 0.9),
        (0.0, 1.0),
    ),
    m_grid: Sequence[int] = (1, 3, 5),
    gamma_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict[str, Any]:
    """Ablation 4: Sweep cascade band width and sample budget m for Cost-vs-AURC Pareto."""
    points: list[dict[str, Any]] = []
    for m in m_grid:
        for t_lo, t_hi in band_grid:
            aurcs: list[float] = []
            sel70s: list[float] = []
            esc_rates: list[float] = []
            mean_toks: list[float] = []
            cost_mults: list[float] = []

            for seed in seeds:
                tune_r, _, test_r = _split_records(records, seed=seed)
                t_rs, t_rc, t_ru, _, t_err = _extract_arrays(tune_r, gamma_grid, m_truncate=m)
                e_rs, e_rc, e_ru, _, e_err = _extract_arrays(test_r, gamma_grid, m_truncate=m)

                tuned = tune_risk_weights_and_cascade(
                    tune_r, t_rs, t_rc, t_ru, t_err, weight_step=0.2, require_tune_split=True
                )
                cfg = CascadeConfig(
                    weights=tuned.weights,
                    tau_low=float(t_lo),
                    tau_high=float(t_hi),
                    impute_mode="bounds",
                )
                bds = [
                    evaluate_cascade(
                        float(e_rs[tuned.gamma][i]),
                        float(e_rc[i]),
                        float(e_ru[i]),
                        cfg,
                    )
                    for i in range(len(test_r))
                ]
                u_scores = np.asarray([b.u_score for b in bds], dtype=np.float64)
                esc = np.asarray([b.escalated for b in bds], dtype=bool)
                s1_tok = np.asarray(
                    [r.prompt_tokens + r.completion_tokens for r in test_r], dtype=np.float64
                )
                s2_scale = np.asarray(
                    [
                        (min(m, len(r.sampled_answers)) / float(max(1, len(r.sampled_answers))))
                        if r.sampled_answers
                        else 0.0
                        for r in test_r
                    ],
                    dtype=np.float64,
                )
                s2_tok = np.asarray([r.stage2_tokens for r in test_r], dtype=np.float64) * s2_scale
                tot_tok = s1_tok + np.where(esc, s2_tok, 0.0)
                base_s1 = max(1e-9, float(np.mean(s1_tok)))

                aurcs.append(compute_aurc(u_scores, e_err))
                sel70s.append(selective_accuracy_at_coverage(u_scores, e_err, (0.7,))[0.7])
                esc_rates.append(float(np.mean(esc)))
                mean_toks.append(float(np.mean(tot_tok)))
                cost_mults.append(float(np.mean(tot_tok)) / base_s1)

            points.append(
                {
                    "m": int(m),
                    "tau_low": float(t_lo),
                    "tau_high": float(t_hi),
                    "aurc": aggregate_seeds(aurcs),
                    "sel_acc_70": aggregate_seeds(sel70s),
                    "escalation_rate": aggregate_seeds(esc_rates),
                    "mean_tokens": aggregate_seeds(mean_toks),
                    "cost_multiplier": aggregate_seeds(cost_mults),
                }
            )
    return {"seeds": list(seeds), "points": points}


def run_sample_size_and_significance_audit(
    records: Sequence[GenerationRecord],
    cal_sizes: Sequence[int] = (10, 25, 50, 100, 200, 400, 800),
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    alpha: float = 0.10,
    gamma_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> dict[str, Any]:
    """Ablation 5: Sweep |D_cal| sensitivity and run paired bootstrap/Wilcoxon significance audit."""
    by_size: dict[str, Any] = {}
    tm_aurcs: list[float] = []
    se_aurcs: list[float] = []
    suff_aurcs: list[float] = []
    ret_aurcs: list[float] = []
    last_tm: np.ndarray | None = None
    last_se: np.ndarray | None = None
    last_err: np.ndarray | None = None

    split_cache = [_split_records(records, seed=s) for s in seeds]
    max_cal = min(len(cal_r) for _, cal_r, _ in split_cache)
    active_sizes = sorted({int(n) for n in cal_sizes if int(n) <= max_cal})
    if not active_sizes:
        active_sizes = [max_cal]

    for idx_s, seed in enumerate(seeds):
        tune_r, cal_r, test_r = split_cache[idx_s]
        t_rs, t_rc, t_ru, _, t_err = _extract_arrays(tune_r, gamma_grid)
        e_rs, e_rc, e_ru, _, e_err = _extract_arrays(test_r, gamma_grid)
        tuned = tune_risk_weights_and_cascade(
            tune_r, t_rs, t_rc, t_ru, t_err, weight_step=0.2, require_tune_split=True
        )
        w1, w2, w3 = tuned.weights
        e_u = w1 * e_rs[tuned.gamma] + w2 * e_rc + w3 * e_ru
        e_se = np.asarray([semantic_entropy_risk(float(u)) for u in e_ru], dtype=np.float64)
        e_ret = np.asarray(
            [retriever_threshold_risk(r.retrieval_scores, mode="entropy") for r in test_r],
            dtype=np.float64,
        )
        tm_aurcs.append(compute_aurc(e_u, e_err))
        se_aurcs.append(compute_aurc(e_se, e_err))
        suff_aurcs.append(compute_aurc(e_rs[tuned.gamma], e_err))
        ret_aurcs.append(compute_aurc(e_ret, e_err))
        last_tm, last_se, last_err = e_u, e_se, e_err

    for n_cal in active_sizes:
        risks: list[float] = []
        viols: list[float] = []
        ab_rates: list[float] = []
        for idx_s, seed in enumerate(seeds):
            tune_r, cal_r, test_r = split_cache[idx_s]
            rng = np.random.default_rng(seed + n_cal)
            sub_idx = rng.choice(len(cal_r), size=n_cal, replace=False)
            cal_sub = [cal_r[int(i)] for i in sub_idx]
            t_rs, t_rc, t_ru, _, t_err = _extract_arrays(tune_r, gamma_grid)
            c_rs, c_rc, c_ru, _, c_err = _extract_arrays(cal_sub, gamma_grid)
            e_rs, e_rc, e_ru, _, e_err = _extract_arrays(test_r, gamma_grid)
            tuned = tune_risk_weights_and_cascade(
                tune_r, t_rs, t_rc, t_ru, t_err, weight_step=0.2, require_tune_split=True
            )
            w1, w2, w3 = tuned.weights
            c_u = w1 * c_rs[tuned.gamma] + w2 * c_rc + w3 * c_ru
            e_u = w1 * e_rs[tuned.gamma] + w2 * e_rc + w3 * e_ru
            crc = MondrianCRC(alpha=alpha).fit(cal_sub, c_u, c_err, require_cal_split=True)
            ab, _ = crc.predict_batch(e_u, [r.group for r in test_r])
            risks.append(empirical_selective_risk(ab, e_err))
            viols.append(empirical_risk_violation(ab, e_err, alpha))
            ab_rates.append(float(np.mean(ab)))

        by_size[str(n_cal)] = {
            "n_cal": int(n_cal),
            "selective_risk": aggregate_seeds(risks),
            "risk_violation": aggregate_seeds(viols),
            "abstention_rate": aggregate_seeds(ab_rates),
        }

    significance = {
        "tm_vs_semantic_entropy": wilcoxon_signed_rank_test(tm_aurcs, se_aurcs),
        "tm_vs_single_axis_suff": wilcoxon_signed_rank_test(tm_aurcs, suff_aurcs),
        "tm_vs_retriever_entropy": wilcoxon_signed_rank_test(tm_aurcs, ret_aurcs),
    }
    if last_tm is not None and last_se is not None and last_err is not None:
        significance["bootstrap_tm_vs_se_last_seed"] = paired_bootstrap_test(
            compute_aurc, last_tm, last_se, last_err, n_resamples=500, seed=int(seeds[-1])
        )

    return {
        "alpha": alpha,
        "seeds": list(seeds),
        "by_cal_size": by_size,
        "always_answer_aurc": aggregate_seeds(
            [compute_aurc([always_answer_risk()] * len(split_cache[0][2]), [1 if not r.is_correct else 0 for r in split_cache[0][2]])]
        ),
        "significance": significance,
    }


def run_ablation(name: str, **kwargs) -> dict[str, Any]:
    """Dispatch one of the 5 TruthMeter-MM ablations by canonical name."""
    dispatch = {
        "leave_one_axis_out": run_leave_one_axis_out,
        "conflict_injection_stress": run_conflict_injection_stress,
        "cross_domain_and_lingual_transfer": run_cross_domain_and_lingual_transfer,
        "cost_vs_aurc_pareto": run_cost_vs_aurc_pareto,
        "sample_size_and_significance_audit": run_sample_size_and_significance_audit,
    }
    if name not in dispatch:
        raise ValueError(f"Unknown ablation {name!r}. Expected one of {ABLATION_NAMES}.")
    return dispatch[name](**kwargs)
