"""Reusable cached end-to-end collection and strict 3-split evaluation pipeline."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Optional, Sequence

import numpy as np

from conformal.attribution import attribute_abstention
from conformal.mondrian_crc import MondrianCRC
from conformal.tuning import tune_risk_weights_and_cascade
from data_prep.splits import assert_disjoint_splits
from eval.grading import hybrid_grade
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
from inference.base import BackboneClient
from inference.prompts import (
    build_grounded_qa_prompt,
    build_p_true_prompt,
    build_stage1_combined_prompt,
    build_verbalized_confidence_prompt,
    parse_p_true,
    parse_stage1_combined,
    parse_verbalized_confidence,
)
from scoring.baselines import (
    always_answer_risk,
    max_logit_perplexity_risk,
    p_true_risk,
    retriever_threshold_risk,
    semantic_entropy_risk,
    single_axis_sufficiency_risk,
    verbalized_confidence_risk,
)
from scoring.cascade import evaluate_cascade
from scoring.nli import NLIScorer
from scoring.r_conf import compute_r_conf
from scoring.r_suff import compute_r_suff
from scoring.r_unc import cluster_semantic_equivalences, compute_r_unc_from_clusters
from truthmeter.cache import RecordCache, make_cache_key
from truthmeter.schemas import GenerationRecord, QuerySample


def regrade_records_offline(
    records: Sequence[GenerationRecord],
    samples: Sequence[QuerySample],
    nli_scorer: Optional[NLIScorer] = None,
) -> list[GenerationRecord]:
    """Recompute ``is_correct`` locally for cached records (0 API calls)."""
    by_qid = {s.query_id: s for s in samples}
    updated: list[GenerationRecord] = []
    for rec in records:
        sample = by_qid.get(rec.query_id)
        if sample is None:
            updated.append(rec)
            continue
        new_corr = hybrid_grade(
            prediction=rec.draft_answer,
            gold_answers=sample.ground_truth_answers,
            is_unanswerable=sample.is_unanswerable,
            abstained=False,
            nli_scorer=nli_scorer,
        )
        updated.append(rec.model_copy(update={"is_correct": new_corr}))
    return updated


def collect_and_cache_records(
    samples: Sequence[QuerySample],
    model_name: str,
    client: BackboneClient,
    nli_scorer: NLIScorer,
    cache: RecordCache,
    *,
    m: int = 5,
    sample_temperature: float = 0.7,
    max_tokens: int = 128,
    vlm_conflict_probe: Optional[Callable[..., float]] = None,
    seed: int = 42,
    progress_every: int = 5,
    regrade_cached: bool = False,
    batch_stage1: bool = False,
) -> tuple[list[GenerationRecord], int, int]:
    """Collect model outputs + NLI signals with immediate per-query JSONL caching.

    Returns ``(records, cache_hits, cache_misses)``.
    """
    records: list[GenerationRecord] = []
    hits = 0
    misses = 0
    total = len(samples)

    for idx, sample in enumerate(samples, start=1):
        split = sample.split or "test"
        s_seed = sample.seed if sample.seed is not None else seed
        key = make_cache_key(
            sample.dataset,
            split,
            model_name,
            sample.query_id,
            s_seed,
            sample.perturbation,
        )
        if cache.contains(key):
            cached = cache.get(key)
            assert cached is not None
            rec = GenerationRecord.model_validate(cached)
            if regrade_cached:
                new_corr = hybrid_grade(
                    prediction=rec.draft_answer,
                    gold_answers=sample.ground_truth_answers,
                    is_unanswerable=sample.is_unanswerable,
                    abstained=False,
                    nli_scorer=nli_scorer,
                )
                rec = rec.model_copy(update={"is_correct": new_corr})
            records.append(rec)
            hits += 1
        else:
            qa_prompt = build_grounded_qa_prompt(sample.question, sample.evidence)
            baseline_probe_tokens = 0
            if batch_stage1:
                s1_prompt = build_stage1_combined_prompt(sample.question, sample.evidence)
                draft_resp = client.generate(
                    s1_prompt,
                    image_path=sample.image_path,
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                draft_answer, verb_conf, p_true = parse_stage1_combined(draft_resp.text)
                if not draft_answer:
                    draft_answer = draft_resp.text.strip()
            else:
                draft_resp = client.generate(
                    qa_prompt,
                    image_path=sample.image_path,
                    temperature=0.0,
                    max_tokens=max_tokens,
                )
                draft_answer = draft_resp.text.strip()

                vc_prompt = build_verbalized_confidence_prompt(
                    sample.question, sample.evidence, draft_answer
                )
                vc_resp = client.generate(
                    vc_prompt,
                    image_path=sample.image_path,
                    temperature=0.0,
                    max_tokens=128,
                )
                verb_conf = parse_verbalized_confidence(vc_resp.text)

                pt_prompt = build_p_true_prompt(sample.question, sample.evidence, draft_answer)
                pt_resp = client.generate(
                    pt_prompt,
                    image_path=sample.image_path,
                    temperature=0.0,
                    max_tokens=128,
                )
                p_true = parse_p_true(pt_resp.text)
                baseline_probe_tokens = (
                    vc_resp.prompt_tokens
                    + vc_resp.completion_tokens
                    + pt_resp.prompt_tokens
                    + pt_resp.completion_tokens
                )

            # Stage-2 stochastic samples (always cached so ablations/cascades never re-pay)
            s2_resps = client.generate_samples(
                qa_prompt,
                n=m,
                image_path=sample.image_path,
                temperature=sample_temperature,
                max_tokens=max_tokens,
            )
            sampled_answers = [r.text.strip() for r in s2_resps]
            stage2_tokens = sum(r.prompt_tokens + r.completion_tokens for r in s2_resps)
            stage2_latency = sum(r.latency_ms for r in s2_resps)

            # NLI Axis 1: entailment of draft_answer by each evidence item
            ent_pairs = [(e.text, draft_answer) for e in sample.evidence]
            ent_scores = nli_scorer.score_batch(ent_pairs) if ent_pairs else []
            entailment_probs = [float(sc.entailment) for sc in ent_scores]
            retrieval_scores = [float(e.retrieval_score) for e in sample.evidence]

            # NLI/VLM Axis 2: pairwise contradiction across evidence items
            _, _, pair_records = compute_r_conf(
                sample.evidence,
                nli_scorer,
                query=sample.question,
                vlm_conflict_fn=vlm_conflict_probe,
            )

            # NLI Axis 3: bidirectional semantic clustering over m sampled answers
            cluster_ids = cluster_semantic_equivalences(
                sampled_answers,
                nli_scorer,
                entailment_threshold=0.5,
                question=sample.question,
            )

            # Hybrid correctness of answering (unanswerable => answering is incorrect)
            is_correct = hybrid_grade(
                prediction=draft_answer,
                gold_answers=sample.ground_truth_answers,
                is_unanswerable=sample.is_unanswerable,
                abstained=False,
                nli_scorer=nli_scorer,
            )

            rec = GenerationRecord(
                cache_key=key,
                dataset=sample.dataset,
                split=split,
                model=model_name,
                query_id=sample.query_id,
                seed=s_seed,
                perturbation=sample.perturbation,
                group=sample.group,
                draft_answer=draft_answer,
                sampled_answers=sampled_answers,
                retrieval_scores=retrieval_scores,
                entailment_probs=entailment_probs,
                pair_contradiction_probs=pair_records,
                semantic_cluster_ids=cluster_ids,
                verbalized_confidence=verb_conf,
                p_true=p_true,
                mean_logprob=draft_resp.mean_logprob,
                prompt_tokens=draft_resp.prompt_tokens,
                completion_tokens=draft_resp.completion_tokens,
                latency_ms=draft_resp.latency_ms,
                stage2_tokens=stage2_tokens,
                stage2_latency_ms=stage2_latency,
                is_correct=is_correct,
                metadata={
                    "is_unanswerable": sample.is_unanswerable,
                    "gold_count": len(sample.ground_truth_answers),
                    "baseline_probe_tokens": baseline_probe_tokens,
                    "batch_stage1": batch_stage1,
                },
            )
            cache.put(key, rec)
            records.append(rec)
            misses += 1

        if progress_every > 0 and (idx % progress_every == 0 or idx == total):
            print(
                f"[{sample.dataset}/{model_name}] {idx}/{total} "
                f"(hits={hits}, misses={misses})",
                flush=True,
            )

    return records, hits, misses


def _max_pair_contra(rec: GenerationRecord) -> float:
    if not rec.pair_contradiction_probs:
        return 0.0
    return float(
        min(1.0, max(0.0, max(float(p.get("p_contra", 0.0)) for p in rec.pair_contradiction_probs)))
    )


def evaluate_split_records(
    tune_recs: Sequence[GenerationRecord],
    cal_recs: Sequence[GenerationRecord],
    test_recs: Sequence[GenerationRecord],
    *,
    alphas: Sequence[float] = (0.10, 0.15, 0.20),
    gamma_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    weight_step: float = 0.2,
    max_aurc_degradation: float = 0.005,
) -> dict[str, Any]:
    """Run leakage-free tuning on ``tune``, Mondrian CRC on ``cal``, and report on ``test``."""
    assert_disjoint_splits(tune_recs, cal_recs, test_recs)

    def _arrays(recs: Sequence[GenerationRecord]):
        r_suff_by_g = {
            float(g): np.asarray(
                [compute_r_suff(r.entailment_probs, r.retrieval_scores, gamma=float(g)) for r in recs],
                dtype=np.float64,
            )
            for g in gamma_grid
        }
        r_conf = np.asarray([_max_pair_contra(r) for r in recs], dtype=np.float64)
        r_unc = np.asarray(
            [compute_r_unc_from_clusters(r.semantic_cluster_ids) for r in recs],
            dtype=np.float64,
        )
        is_corr = np.asarray([1 if r.is_correct else 0 for r in recs], dtype=np.int64)
        is_err = 1 - is_corr
        is_unans = np.asarray(
            [bool(r.metadata.get("is_unanswerable", False)) for r in recs],
            dtype=bool,
        )
        return r_suff_by_g, r_conf, r_unc, is_corr, is_err, is_unans

    t_rs_g, t_rc, t_ru, _, t_err, _ = _arrays(tune_recs)
    c_rs_g, c_rc, c_ru, _, c_err, _ = _arrays(cal_recs)
    e_rs_g, e_rc, e_ru, e_corr, e_err, e_unans = _arrays(test_recs)

    tuned = tune_risk_weights_and_cascade(
        tune_records=tune_recs,
        r_suff_by_gamma=t_rs_g,
        r_conf=t_rc,
        r_unc=t_ru,
        is_error=t_err,
        weight_step=weight_step,
        max_aurc_degradation=max_aurc_degradation,
        require_tune_split=True,
    )
    cfg = tuned.to_cascade_config(impute_mode="bounds")

    def _score_cascade(rs: np.ndarray, rc: np.ndarray, ru: np.ndarray):
        breakdowns = [
            evaluate_cascade(float(rs[i]), float(rc[i]), float(ru[i]), cfg)
            for i in range(len(rs))
        ]
        u_casc = np.asarray([b.u_score for b in breakdowns], dtype=np.float64)
        esc = np.asarray([b.escalated for b in breakdowns], dtype=bool)
        return breakdowns, u_casc, esc

    t_rs = t_rs_g[tuned.gamma]
    c_rs = c_rs_g[tuned.gamma]
    e_rs = e_rs_g[tuned.gamma]
    w1, w2, w3 = tuned.weights

    c_u_full = w1 * c_rs + w2 * c_rc + w3 * c_ru
    e_u_full = w1 * e_rs + w2 * e_rc + w3 * e_ru
    _, c_u_casc, _ = _score_cascade(c_rs, c_rc, c_ru)
    e_breakdowns, e_u_casc, e_esc = _score_cascade(e_rs, e_rc, e_ru)

    # Cost accounting (always m=5 vs cascaded)
    s1_tokens = np.asarray([r.prompt_tokens + r.completion_tokens for r in test_recs], dtype=np.float64)
    s2_tokens = np.asarray([r.stage2_tokens for r in test_recs], dtype=np.float64)
    s1_lat = np.asarray([r.latency_ms for r in test_recs], dtype=np.float64)
    s2_lat = np.asarray([r.stage2_latency_ms for r in test_recs], dtype=np.float64)
    always_tok = s1_tokens + s2_tokens
    casc_tok = s1_tokens + np.where(e_esc, s2_tokens, 0.0)
    casc_lat = s1_lat + np.where(e_esc, s2_lat, 0.0)
    always_cost = summarize_cost(always_tok, s1_lat + s2_lat, np.ones(len(test_recs), dtype=bool))
    casc_cost = summarize_cost(casc_tok, casc_lat, e_esc)

    # Baselines on test set
    baseline_scores: dict[str, np.ndarray] = {
        "always_answer": np.asarray([always_answer_risk() for _ in test_recs], dtype=np.float64),
        "verbalized_conf": np.asarray(
            [verbalized_confidence_risk(r.verbalized_confidence) for r in test_recs],
            dtype=np.float64,
        ),
        "p_true": np.asarray([p_true_risk(r.p_true) for r in test_recs], dtype=np.float64),
        "retriever_entropy": np.asarray(
            [retriever_threshold_risk(r.retrieval_scores, mode="entropy") for r in test_recs],
            dtype=np.float64,
        ),
        "semantic_entropy": np.asarray([semantic_entropy_risk(float(u)) for u in e_ru], dtype=np.float64),
        "single_axis_suff": np.asarray(
            [single_axis_sufficiency_risk(r.entailment_probs, r.retrieval_scores, gamma=tuned.gamma) for r in test_recs],
            dtype=np.float64,
        ),
    }
    if any(r.mean_logprob is not None for r in test_recs):
        baseline_scores["max_logit_ppl"] = np.asarray(
            [max_logit_perplexity_risk(r.mean_logprob) for r in test_recs],
            dtype=np.float64,
        )

    def _ranking_summary(scores: np.ndarray) -> dict[str, Any]:
        confs = 1.0 - np.clip(scores, 0.0, 1.0)
        return {
            "aurc": round(compute_aurc(scores, e_err), 4),
            "sel_acc": {
                str(k): round(v, 4)
                for k, v in selective_accuracy_at_coverage(scores, e_err, (0.5, 0.7, 0.9)).items()
            },
            "ece": round(compute_ece(confs, e_corr, n_bins=10), 4),
            "brier": round(compute_brier(confs, e_corr), 4),
        }

    # Conformal risk control per alpha (strictly fit on D_cal)
    crc_results: dict[str, Any] = {}
    test_groups = [r.group for r in test_recs]
    for alpha in alphas:
        crc_casc = MondrianCRC(alpha=float(alpha)).fit(cal_recs, c_u_casc, c_err, require_cal_split=True)
        ab_flags, _ = crc_casc.predict_batch(e_u_casc, test_groups)
        group_risks = {}
        for g in sorted(set(test_groups)):
            mask = np.asarray([tg == g for tg in test_groups], dtype=bool)
            group_risks[g] = round(empirical_selective_risk(ab_flags[mask], e_err[mask]), 4)
        causes = Counter(
            attribute_abstention(
                b.r_suff, b.r_conf, b.r_unc, tuned.weights, escalated=b.escalated
            )
            for b, ab in zip(e_breakdowns, ab_flags)
            if ab
        )
        crc_results[str(alpha)] = {
            "thresholds": {g: (None if not np.isfinite(v) else round(v, 4)) for g, v in crc_casc.thresholds.items()},
            "group_sizes_cal": crc_casc.group_sizes,
            "selective_risk": round(empirical_selective_risk(ab_flags, e_err), 4),
            "risk_violation": round(empirical_risk_violation(ab_flags, e_err, float(alpha)), 4),
            "abstention_rate": round(float(np.mean(ab_flags)), 4),
            "parity_gap": round(compute_cross_lingual_parity_gap(group_risks), 4),
            "group_risks": group_risks,
            "abstention_f1": {
                k: round(v, 4) for k, v in compute_abstention_f1(ab_flags, e_unans).items()
            },
            "cause_counts": dict(causes),
        }

    return {
        "split_sizes": {
            "tune": len(tune_recs),
            "cal": len(cal_recs),
            "test": len(test_recs),
        },
        "test_base_accuracy": round(float(np.mean(e_corr)), 4),
        "test_unanswerable_frac": round(float(np.mean(e_unans)), 4),
        "tuned_params": {
            "gamma": tuned.gamma,
            "weights": list(tuned.weights),
            "tau_low": tuned.tau_low,
            "tau_high": tuned.tau_high,
            "tune_full_aurc": round(tuned.full_aurc, 4),
            "tune_cascaded_aurc": round(tuned.cascaded_aurc, 4),
            "tune_escalation_rate": round(tuned.escalation_rate, 4),
        },
        "truthmeter_full": _ranking_summary(e_u_full),
        "truthmeter_cascade": _ranking_summary(e_u_casc),
        "baselines": {name: _ranking_summary(sc) for name, sc in baseline_scores.items()},
        "cost": {
            "always_m5": {k: round(v, 2) for k, v in always_cost.items()},
            "cascade": {k: round(v, 2) for k, v in casc_cost.items()},
            "token_savings_pct": round(
                100.0 * (1.0 - casc_cost["mean_tokens"] / max(1e-9, always_cost["mean_tokens"])),
                2,
            ),
        },
        "mondrian_crc": crc_results,
    }
