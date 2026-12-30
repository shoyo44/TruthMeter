"""Phase 3 tests: tie-breaking, Sarvam cache, batched Stage-1, 5 ablations, plots, LaTeX, notebook."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from conformal.tuning import tune_risk_weights_and_cascade
from data_prep.loaders import load_en_hi_ta_parity
from data_prep.multilingual import SarvamTranslator
from eval.ablations import (
    ABLATION_NAMES,
    run_ablation,
    run_conflict_injection_stress,
    run_cost_vs_aurc_pareto,
    run_cross_domain_and_lingual_transfer,
    run_leave_one_axis_out,
    run_sample_size_and_significance_audit,
)
from eval.latex_tables import (
    export_cross_lingual_parity_tex,
    export_leave_one_axis_tex,
    export_main_comparison_tex,
    export_pareto_cost_tex,
)
from eval.plotting import (
    plot_cal_size_and_reliability,
    plot_conflict_stress_bars,
    plot_cost_aurc_pareto,
    plot_cross_lingual_parity,
    plot_risk_coverage_curves,
)
from inference.prompts import build_stage1_combined_prompt, parse_stage1_combined
from truthmeter.schemas import EvidenceItem, GenerationRecord, QuerySample


def _make_multigroup_records(n_per_group: int = 40, conflict_rate: float = 0.0, seed: int = 42) -> list[GenerationRecord]:
    rng = np.random.default_rng(seed)
    recs: list[GenerationRecord] = []
    idx = 0
    for g, shift in (("EN", 0.0), ("HI", -0.18), ("TA", -0.28)):
        for _ in range(n_per_group):
            is_err = bool(rng.random() < 0.45)
            is_conflict = bool(rng.random() < conflict_rate)
            ent = float(np.clip((0.20 if is_err else 0.85) + (-shift * 0.4 if is_err else 0.0) + rng.normal(0, 0.08), 0.0, 1.0))
            p_contra = float(np.clip((0.88 if is_conflict and is_err else 0.12) + rng.normal(0, 0.06), 0.0, 1.0))
            clusters = [0, 1, 2, 3, 4] if (is_err and not is_conflict) else [0, 0, 0, 0, 0]
            recs.append(
                GenerationRecord(
                    cache_key=f"k_{idx}_{conflict_rate}",
                    dataset="syn_mm",
                    split="test",
                    model="syn_model",
                    query_id=f"q_{idx}",
                    seed=seed,
                    perturbation=f"conflict_{int(conflict_rate*100)}",
                    group=g,
                    draft_answer="ans",
                    sampled_answers=["a", "b", "c", "d", "e"],
                    retrieval_scores=[0.9, 0.1],
                    entailment_probs=[ent, 0.1],
                    pair_contradiction_probs=[{"id_i": "e0", "id_j": "e1", "p_contra": p_contra}],
                    semantic_cluster_ids=clusters,
                    verbalized_confidence=80.0 if not is_err else 65.0,
                    p_true=1.0 if not is_err else 0.0,
                    prompt_tokens=100,
                    completion_tokens=20,
                    latency_ms=50.0,
                    stage2_tokens=500,
                    stage2_latency_ms=250.0,
                    is_correct=not is_err,
                    metadata={"conflict_injected": is_conflict, "is_unanswerable": is_err and not is_conflict},
                )
            )
            idx += 1
    return recs


def test_tuning_prefers_interior_weights_on_exact_tie():
    recs = [
        QuerySample(query_id=f"q{i}", dataset="t", question="q", split="tune")
        for i in range(6)
    ]
    # All three axes give identical rankings => exact AURC tie across simplex
    vals = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    errs = [0, 0, 0, 1, 1, 1]
    tuned = tune_risk_weights_and_cascade(
        tune_records=recs,
        r_suff_by_gamma={0.5: vals},
        r_conf=vals,
        r_unc=vals,
        is_error=errs,
        weight_step=0.2,
    )
    assert all(w > 0.0 for w in tuned.weights)


def test_sarvam_persistent_cache_and_parity_loader(tmp_path):
    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"translated_text": "translated"}

    calls = {"n": 0}

    class _FakeClient:
        def __init__(self, timeout=30.0):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **kw):
            calls["n"] += 1
            return _FakeResp()

    import data_prep.multilingual as ml

    orig_client = ml.httpx.Client
    orig_key = ml.get_api_key
    try:
        ml.httpx.Client = _FakeClient  # type: ignore[assignment]
        ml.get_api_key = lambda *a, **kw: "fake"  # type: ignore[assignment]
        cache_file = tmp_path / "sarvam_cache.jsonl"
        tr1 = SarvamTranslator(cache_path=cache_file)
        assert tr1.translate("Hello", "EN", "HI") == "translated"
        assert calls["n"] == 1
        # Reload from disk cache -> zero new HTTP calls
        tr2 = SarvamTranslator(cache_path=cache_file)
        assert tr2.translate("Hello", "EN", "HI") == "translated"
        assert calls["n"] == 1
    finally:
        ml.httpx.Client = orig_client  # type: ignore[assignment]
        ml.get_api_key = orig_key  # type: ignore[assignment]

    class _MockTranslator:
        def translate(self, text, src, tgt):
            return f"[{tgt}] {text}"

    base = [
        QuerySample(
            query_id=f"s{i}",
            dataset="squad_v2",
            question=f"Question {i}?",
            evidence=[EvidenceItem(evidence_id="e0", text="ctx")],
        )
        for i in range(4)
    ]
    parity = load_en_hi_ta_parity(base_samples=base, per_language=4, translator=_MockTranslator())
    assert len(parity) == 12
    assert {g: sum(1 for s in parity if s.group == g) for g in ("EN", "HI", "TA")} == {
        "EN": 4,
        "HI": 4,
        "TA": 4,
    }


def test_stage1_combined_prompt_and_parser():
    ev = [EvidenceItem(evidence_id="e1", text="Paris is the capital of France.")]
    prompt = build_stage1_combined_prompt("Capital of France?", ev)
    assert "STRICT JSON" in prompt
    ans, conf, pt = parse_stage1_combined('{"answer": "Paris", "confidence": 92, "is_supported": true}')
    assert ans == "Paris" and conf == 92.0 and pt == 1.0
    ans_fb, conf_fb, pt_fb = parse_stage1_combined("Paris 80%")
    assert "Paris" in ans_fb and conf_fb == 80.0 and pt_fb is None


def test_all_five_ablations_plots_and_latex(tmp_path):
    recs0 = _make_multigroup_records(n_per_group=30, conflict_rate=0.0, seed=42)
    recs20 = _make_multigroup_records(n_per_group=30, conflict_rate=0.2, seed=43)
    recs50 = _make_multigroup_records(n_per_group=30, conflict_rate=0.5, seed=44)
    seeds = (42, 101, 202)

    loao = run_ablation("leave_one_axis_out", records=recs0, seeds=seeds, alpha=0.15)
    assert set(loao["variants"].keys()) == {
        "R_suff", "R_conf", "R_unc", "R_suff+R_conf", "R_suff+R_unc", "R_conf+R_unc", "Full_3Axis"
    }
    assert "e_aurc" in loao["variants"]["Full_3Axis"]
    assert "auroc" in loao["variants"]["Full_3Axis"]
    assert "coverage" in loao["variants"]["Full_3Axis"]

    stress = run_conflict_injection_stress({0.0: recs0, 0.2: recs20, 0.5: recs50}, seeds=seeds, alpha=0.15)
    assert set(stress["by_rate"].keys()) == {"0%", "20%", "50%"}
    assert "r_conf_detection_auroc" in stress["by_rate"]["20%"]
    assert "raw_conflict_attribution_acc" in stress["by_rate"]["20%"]
    assert "tm_vs_se_wilcoxon" in stress["by_rate"]["20%"]
    assert "kle" in stress["by_rate"]["20%"]["aurc"]
    assert "selfcheckgpt" in stress["by_rate"]["20%"]["aurc"]
    assert "e_aurc" in stress["by_rate"]["20%"]
    assert "auroc" in stress["by_rate"]["20%"]

    transfer = run_cross_domain_and_lingual_transfer(recs0, source_group="EN", seeds=seeds, alpha=0.15)
    assert transfer["groups"] == ["EN", "HI", "TA"]
    assert "parity_gap_wilcoxon" in transfer
    assert "group_coverages" in transfer["naive_transfer"]
    assert "group_coverages" in transfer["mondrian_crc"]
    assert "worst_group_coverage" in transfer["naive_transfer"]
    assert "worst_group_coverage" in transfer["mondrian_crc"]

    pareto = run_cost_vs_aurc_pareto(recs0, seeds=seeds, m_grid=(1, 3, 5))
    assert len(pareto["points"]) == 18

    cal_audit = run_sample_size_and_significance_audit(recs0, cal_sizes=(10, 20), seeds=seeds, alpha=0.15)
    assert set(cal_audit["by_cal_size"].keys()) == {"10", "20"}
    assert set(ABLATION_NAMES) == {
        "leave_one_axis_out",
        "conflict_injection_stress",
        "cross_domain_and_lingual_transfer",
        "cost_vs_aurc_pareto",
        "sample_size_and_significance_audit",
    }

    # Plots (PNG + PDF)
    is_err = np.asarray([1 if not r.is_correct else 0 for r in recs0])
    is_corr = 1 - is_err
    s_fake = np.clip(is_err * 0.7 + 0.15, 0.0, 1.0)
    for png, pdf in (
        plot_risk_coverage_curves({"TruthMeter-MM": s_fake, "Always": np.zeros_like(s_fake)}, is_err, tmp_path / "rc"),
        plot_conflict_stress_bars(stress, tmp_path / "stress"),
        plot_cross_lingual_parity(transfer, 0.15, tmp_path / "parity"),
        plot_cost_aurc_pareto(pareto, tmp_path / "pareto"),
        plot_cal_size_and_reliability(cal_audit, 1.0 - s_fake, is_corr, tmp_path / "cal"),
    ):
        assert png.exists() and png.stat().st_size > 1000
        assert pdf.exists() and pdf.stat().st_size > 1000

    # LaTeX booktabs exporters
    tex_files = [
        export_main_comparison_tex(
            [{"method": "TruthMeter-MM", "aurc": 0.12, "sel_acc_70": 0.88, "ece": 0.04, "brier": 0.05, "risk_violation": 0.0, "significant": True}],
            tmp_path / "main.tex",
        ),
        export_leave_one_axis_tex(loao, tmp_path / "loao.tex"),
        export_cross_lingual_parity_tex(transfer, tmp_path / "parity.tex"),
        export_pareto_cost_tex(pareto, tmp_path / "pareto.tex"),
    ]
    for tf in tex_files:
        txt = tf.read_text(encoding="utf-8")
        assert r"\toprule" in txt and r"\midrule" in txt and r"\bottomrule" in txt


def test_colab_notebook_valid_nbformat_v4():
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_t4_open_inference.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 6
    assert sum(1 for c in nb["cells"] if c["cell_type"] == "code") == 5
    full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "Llama-3.1-8B-Instruct" in full_src
    assert "Qwen2.5-VL-7B-Instruct" in full_src
    assert "mean_logprob" in full_src


def test_colab_nli_baselines_notebook_and_metadata_override():
    from eval.ablations import _rec_graph_degree_risk, _rec_kle_risk, _rec_selfcheckgpt_risk

    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_t4_nli_baselines.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 4
    full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "DeBERTa-v3-base-mnli-fever-anli" in full_src
    assert "nli_baselines_gpu.jsonl" in full_src

    rec = GenerationRecord(
        cache_key="k_meta",
        dataset="syn",
        split="test",
        model="m",
        query_id="q_meta",
        seed=42,
        draft_answer="Paris",
        sampled_answers=["Paris", "London", "Tokyo"],
        semantic_cluster_ids=[0, 1, 2],
        metadata={
            "kle_nli_risk": 0.42,
            "selfcheckgpt_nli_risk": 0.17,
            "graph_degree_nli_risk": 0.33,
        },
    )
    assert _rec_kle_risk(rec) == pytest.approx(0.42)
    assert _rec_selfcheckgpt_risk(rec) == pytest.approx(0.17)
    assert _rec_graph_degree_risk(rec) == pytest.approx(0.33)
    assert "DeBERTa-v3-base-mnli-fever-anli" in full_src
