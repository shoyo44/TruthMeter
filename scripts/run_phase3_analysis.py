"""Local CPU Phase 3 analysis: runs 5-seed ablations, exports 300-DPI figures & LaTeX tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ablations import (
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
    plot_cost_aurc_pareto,
    plot_cross_lingual_parity,
    plot_risk_coverage_curves,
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
from scoring.r_suff import compute_r_suff
from scoring.r_unc import compute_r_unc_from_clusters
from truthmeter.schemas import GenerationRecord


def _load_records(paths: list[str]) -> list[GenerationRecord]:
    recs: list[GenerationRecord] = []
    for p_str in paths:
        p = Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Missing cache file: {p}")
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                recs.append(GenerationRecord.model_validate(json.loads(raw)))
    return recs


def _max_contra(rec: GenerationRecord) -> float:
    if not rec.pair_contradiction_probs:
        return 0.0
    return float(
        min(
            1.0,
            max(0.0, max(float(x.get("p_contra", 0.0)) for x in rec.pair_contradiction_probs)),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="TruthMeter-MM Phase 3 local CPU analysis")
    parser.add_argument("--inputs", nargs="+", required=True, help="Cached GenerationRecord JSONL files")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "paper" / "smoke_preview"))
    parser.add_argument("--alpha", type=float, default=0.20)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 202, 303, 404])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    records = _load_records(args.inputs)
    if not records:
        raise ValueError("No GenerationRecord entries loaded.")

    # Ensure unique query_ids if combining multiple datasets in one preview
    norm_recs: list[GenerationRecord] = []
    for idx, r in enumerate(records):
        norm_recs.append(r.model_copy(update={"query_id": f"{r.dataset}:{r.query_id}"}))
    print(f"Loaded {len(norm_recs)} cached records from {len(args.inputs)} file(s).", flush=True)

    # 1. Leave-one-axis-out
    loao = run_leave_one_axis_out(norm_recs, seeds=args.seeds, alpha=args.alpha)
    export_leave_one_axis_tex(loao, tab_dir / "leave_one_axis.tex")

    # 2. Cost-vs-AURC Pareto
    pareto = run_cost_vs_aurc_pareto(norm_recs, seeds=args.seeds)
    export_pareto_cost_tex(pareto, tab_dir / "pareto_cost.tex")
    plot_cost_aurc_pareto(pareto, fig_dir / "cost_aurc_pareto")

    # 3. Sample-size & significance audit + Reliability diagram
    cal_audit = run_sample_size_and_significance_audit(norm_recs, seeds=args.seeds, alpha=args.alpha)
    u_equal = np.asarray(
        [
            (
                compute_r_suff(r.entailment_probs, r.retrieval_scores, 0.5)
                + _max_contra(r)
                + compute_r_unc_from_clusters(r.semantic_cluster_ids)
            )
            / 3.0
            for r in norm_recs
        ],
        dtype=np.float64,
    )
    is_corr = np.asarray([1 if r.is_correct else 0 for r in norm_recs], dtype=np.int64)
    is_err = 1 - is_corr
    plot_cal_size_and_reliability(cal_audit, 1.0 - u_equal, is_corr, fig_dir / "cal_size_and_reliability")

    # 4. Risk-Coverage curves across TruthMeter-MM vs baselines
    method_scores = {
        "TruthMeter-MM (3-Axis)": u_equal,
        "Semantic Entropy": np.asarray([semantic_entropy_risk(compute_r_unc_from_clusters(r.semantic_cluster_ids)) for r in norm_recs]),
        "Single-Axis Suff.": np.asarray([single_axis_sufficiency_risk(r.entailment_probs, r.retrieval_scores) for r in norm_recs]),
        "P(True)": np.asarray([p_true_risk(r.p_true) for r in norm_recs]),
        "Verbalized Conf.": np.asarray([verbalized_confidence_risk(r.verbalized_confidence) for r in norm_recs]),
        "Retriever Entropy": np.asarray([retriever_threshold_risk(r.retrieval_scores) for r in norm_recs]),
        "Always Answer": np.asarray([always_answer_risk() for _ in norm_recs]),
    }
    if any(r.mean_logprob is not None for r in norm_recs):
        method_scores["Max Logit / PPL"] = np.asarray(
            [max_logit_perplexity_risk(r.mean_logprob) for r in norm_recs]
        )
    plot_risk_coverage_curves(method_scores, is_err, fig_dir / "risk_coverage_curves")

    # 5. Main comparison table from leave-one-axis + baselines
    main_rows = [
        {
            "method": name,
            "aurc": stats["aurc"]["mean"],
            "sel_acc_70": stats["sel_acc_70"]["mean"],
            "ece": stats["ece"]["mean"],
            "brier": stats["brier"]["mean"],
            "risk_violation": stats["risk_violation"]["mean"],
            "significant": False,
        }
        for name, stats in loao["variants"].items()
    ]
    export_main_comparison_tex(main_rows, tab_dir / "main_comparison.tex")

    # 6. Cross-lingual transfer (only if >= 2 groups present)
    summary = {
        "n_records": len(norm_recs),
        "alpha": args.alpha,
        "seeds": args.seeds,
        "inputs": args.inputs,
        "leave_one_axis_out": loao,
        "cost_vs_aurc_pareto": pareto,
        "sample_size_and_significance_audit": cal_audit,
    }
    groups = sorted({r.group for r in norm_recs})
    if len(groups) >= 2 and "EN" in groups:
        transfer = run_cross_domain_and_lingual_transfer(norm_recs, source_group="EN", seeds=args.seeds, alpha=args.alpha)
        summary["cross_lingual_transfer"] = transfer
        export_cross_lingual_parity_tex(transfer, tab_dir / "cross_lingual_parity.tex")
        plot_cross_lingual_parity(transfer, args.alpha, fig_dir / "cross_lingual_parity")

    summary_path = out_dir / "phase3_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Phase 3 outputs -> {out_dir}")


if __name__ == "__main__":
    main()
