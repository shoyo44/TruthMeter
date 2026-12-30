"""Consolidate all real cached TruthMeter-MM runs into Q1 tables, figures & audit CSV."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ablations import (
    _rec_graph_degree_risk,
    _rec_kle_risk,
    _rec_selfcheckgpt_risk,
    _split_records,
    run_conflict_injection_stress,
    run_cross_domain_and_lingual_transfer,
    run_leave_one_axis_out,
)
from eval.latex_tables import (
    export_conflict_stress_tex,
    export_cross_lingual_parity_tex,
    export_main_comparison_tex,
)
from eval.metrics import compute_aurc
from eval.plotting import plot_conflict_stress_bars, plot_cross_lingual_parity
from truthmeter.pipeline import evaluate_split_records
from truthmeter.schemas import GenerationRecord

CACHE_DIR = ROOT / "data" / "cache"
MAN_DIR = ROOT / "data" / "manifests"
OUT_DIR = ROOT / "outputs" / "final_report"


def _load_jsonl(path: Path) -> list[GenerationRecord]:
    return [
        GenerationRecord.model_validate(json.loads(l))
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def _load_manifest_meta() -> dict[str, dict]:
    meta: dict[str, dict] = {}
    if not MAN_DIR.exists():
        return meta
    for p in sorted(MAN_DIR.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                obj = json.loads(raw)
                meta[str(obj["query_id"])] = {
                    "question": obj.get("question", ""),
                    "gold_answers": " | ".join(obj.get("ground_truth_answers") or []),
                }
    return meta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = OUT_DIR / "figures"
    tab_dir = OUT_DIR / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    def _prefer_scaled(scaled_name: str, fallback_name: str, min_rows: int = 100) -> str:
        sp = CACHE_DIR / scaled_name
        if sp.exists():
            n_lines = sum(1 for l in sp.read_text(encoding="utf-8").splitlines() if l.strip())
            if n_lines >= min_rows:
                return scaled_name
        return fallback_name

    gem_sq_file = _prefer_scaled("gemini_squad2_100.jsonl", "smoke_squad2_gemini.jsonl", 100)
    gem_vz_file = _prefer_scaled("gemini_vizwiz_100.jsonl", "smoke_vizwiz_gemini.jsonl", 100)
    gem_sq_lbl = "Gemini-3.5-FL / SQuAD 2.0 (100)" if "100" in gem_sq_file else "Gemini-3.5-FL / SQuAD 2.0 (25)"
    gem_vz_lbl = "Gemini-3.5-FL / VizWiz (100)" if "100" in gem_vz_file else "Gemini-3.5-FL / VizWiz (25)"

    suites = [
        ("Llama-3.1-8B / SQuAD 2.0 (300)", "llama31_8b_squad2_300.jsonl"),
        ("Llama-3.1-8B / HotpotQA-0% (300)", "llama31_8b_hotpot300_conflict0.jsonl"),
        ("Llama-3.1-8B / HotpotQA-50% (300)", "llama31_8b_hotpot300_conflict50.jsonl"),
        ("Llama-3.1-8B / EN-HI-TA (300)", "llama31_8b_parity_en_hi_ta.jsonl"),
        ("Qwen2.5-VL-7B / ChartQA-0% (200)", "qwen25_vl_7b_chartqa200_conflict0.jsonl"),
        ("Qwen2.5-VL-7B / ChartQA-50% (200)", "qwen25_vl_7b_chartqa200_conflict50.jsonl"),
        ("Qwen2.5-VL-7B / VizWiz (300)", "qwen25_vl_7b_vizwiz_300.jsonl"),
        (gem_sq_lbl, gem_sq_file),
        (gem_vz_lbl, gem_vz_file),
        ("Gemini-3.5-FL / EN-HI-TA (60)", "gemini_parity_en_hi_ta_60.jsonl"),
    ]

    summary: dict = {"suites": {}, "ablations": {}}
    table_rows: list[dict] = []
    all_records_for_audit: list[GenerationRecord] = []

    for label, fname in suites:
        p = CACHE_DIR / fname
        if not p.exists():
            continue
        recs = _load_jsonl(p)
        if not recs:
            continue
        all_records_for_audit.extend(recs)
        loao = run_leave_one_axis_out(recs, alpha=0.10)
        full = loao["variants"]["Full_3Axis"]
        r_unc = loao["variants"]["R_unc"]
        r_suff = loao["variants"]["R_suff"]
        tune = [r for r in recs if r.split == "tune"]
        cal = [r for r in recs if r.split == "cal"]
        test = [r for r in recs if r.split == "test"]
        fixed = evaluate_split_records(tune, cal, test, alphas=(0.10, 0.15, 0.20)) if (tune and cal and test) else None

        kle_aurcs = []
        scg_aurcs = []
        gdu_aurcs = []
        for s in (42, 101, 202, 303, 404):
            _, _, test_s = _split_records(recs, seed=s)
            err_s = [1 if not r.is_correct else 0 for r in test_s]
            kle_aurcs.append(compute_aurc([_rec_kle_risk(r) for r in test_s], err_s))
            scg_aurcs.append(compute_aurc([_rec_selfcheckgpt_risk(r) for r in test_s], err_s))
            gdu_aurcs.append(compute_aurc([_rec_graph_degree_risk(r) for r in test_s], err_s))

        has_gpu_nli = all(
            (r.metadata or {}).get("kle_nli_risk") is not None
            and (r.metadata or {}).get("selfcheckgpt_nli_risk") is not None
            for r in recs
        )

        summary["suites"][label] = {
            "file": fname,
            "n_records": len(recs),
            "nli_baselines_mode": "gpu_deberta_nli" if has_gpu_nli else "offline_hybrid_lexical",
            "full_3axis_aurc_mean": round(full["aurc"]["mean"], 4),
            "full_3axis_aurc_std": round(full["aurc"]["std"], 4),
            "full_3axis_e_aurc_mean": round(full["e_aurc"]["mean"], 4),
            "full_3axis_auroc_mean": round(full["auroc"]["mean"], 4) if "auroc" in full else None,
            "full_3axis_auprc_mean": round(full["auprc"]["mean"], 4) if "auprc" in full else None,
            "full_3axis_coverage_mean": round(full["coverage"]["mean"], 4),
            "r_unc_aurc_mean": round(r_unc["aurc"]["mean"], 4),
            "r_suff_aurc_mean": round(r_suff["aurc"]["mean"], 4),
            "kle_aurc_mean": round(float(np.mean(kle_aurcs)), 4),
            "selfcheckgpt_aurc_mean": round(float(np.mean(scg_aurcs)), 4),
            "graph_degree_aurc_mean": round(float(np.mean(gdu_aurcs)), 4),
            "full_3axis_sel70_mean": round(full["sel_acc_70"]["mean"], 4),
            "full_3axis_ece_mean": round(full["ece"]["mean"], 4),
            "full_3axis_risk_viol_mean": round(full["risk_violation"]["mean"], 4),
            "token_savings_pct": fixed["cost"]["token_savings_pct"] if fixed else None,
        }
        table_rows.append(
            {
                "method": label,
                "aurc": full["aurc"]["mean"],
                "e_aurc": full["e_aurc"]["mean"],
                "auroc": full["auroc"]["mean"] if "auroc" in full else None,
                "sel_acc_70": full["sel_acc_70"]["mean"],
                "coverage": full["coverage"]["mean"],
                "ece": full["ece"]["mean"],
                "brier": full["brier"]["mean"],
                "risk_violation": full["risk_violation"]["mean"],
                "significant": False,
            }
        )

    if table_rows:
        export_main_comparison_tex(
            table_rows,
            tab_dir / "main_cross_backbone.tex",
            caption=r"Cross-backbone TruthMeter-MM (Full 3-Axis) 5-seed summary across real cached benchmarks ($\alpha=0.10$).",
            label="tab:cross_backbone",
        )

    # Auto-run Conflict Stress Ablation 2 (prefer scaled HotpotQA-300, fallback to 100)
    hp_files = {
        0.0: CACHE_DIR / "llama31_8b_hotpot300_conflict0.jsonl",
        0.2: CACHE_DIR / "llama31_8b_hotpot300_conflict20.jsonl",
        0.5: CACHE_DIR / "llama31_8b_hotpot300_conflict50.jsonl",
    }
    if not all(p.exists() for p in hp_files.values()):
        hp_files = {
            0.0: CACHE_DIR / "llama31_8b_hotpot_conflict0.jsonl",
            0.2: CACHE_DIR / "llama31_8b_hotpot_conflict20.jsonl",
            0.5: CACHE_DIR / "llama31_8b_hotpot_conflict50.jsonl",
        }
    if all(p.exists() for p in hp_files.values()):
        by_rate = {rate: _load_jsonl(path) for rate, path in hp_files.items()}
        stress = run_conflict_injection_stress(by_rate, alpha=0.10)
        summary["ablations"]["conflict_stress"] = stress
        export_conflict_stress_tex(stress, tab_dir / "conflict_stress.tex")
        plot_conflict_stress_bars(stress, fig_dir / "conflict_stress_bars")

    # Auto-run Cross-Modal ChartQA-200 Conflict Stress Ablation if present
    cq_files = {
        0.0: CACHE_DIR / "qwen25_vl_7b_chartqa200_conflict0.jsonl",
        0.2: CACHE_DIR / "qwen25_vl_7b_chartqa200_conflict20.jsonl",
        0.5: CACHE_DIR / "qwen25_vl_7b_chartqa200_conflict50.jsonl",
    }
    if all(p.exists() for p in cq_files.values()):
        cq_by_rate = {rate: _load_jsonl(path) for rate, path in cq_files.items()}
        cq_stress = run_conflict_injection_stress(cq_by_rate, alpha=0.10)
        summary["ablations"]["chartqa200_conflict_stress"] = cq_stress
        export_conflict_stress_tex(
            cq_stress,
            tab_dir / "chartqa200_conflict_stress.tex",
            caption=r"Cross-modal ChartQA-200 conflict-injection stress test AURC $\downarrow$ across 5 seeds ($\alpha=0.10$).",
            label="tab:chartqa200_conflict_stress",
        )
        plot_conflict_stress_bars(cq_stress, fig_dir / "chartqa200_conflict_stress_bars")

    # Auto-run Cross-Lingual Parity Ablation 3 if EN/HI/TA parity file is present
    par_path = CACHE_DIR / "llama31_8b_parity_en_hi_ta.jsonl"
    if par_path.exists():
        par_recs = _load_jsonl(par_path)
        transfer = run_cross_domain_and_lingual_transfer(par_recs, source_group="EN", alpha=0.10)
        summary["ablations"]["cross_lingual_parity"] = transfer
        export_cross_lingual_parity_tex(transfer, tab_dir / "cross_lingual_parity.tex")
        plot_cross_lingual_parity(transfer, 0.10, fig_dir / "cross_lingual_parity")

    # Export stratified 150-sample Human Audit CSV (Reviewer #2 Defense #4)
    man_meta = _load_manifest_meta()
    rng = np.random.default_rng(42)
    n_audit = min(150, len(all_records_for_audit))
    pick_idx = rng.choice(len(all_records_for_audit), size=n_audit, replace=False) if n_audit else []
    audit_path = OUT_DIR / "human_audit_150.csv"
    with audit_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "row_id",
                "dataset",
                "model",
                "group",
                "query_id",
                "is_unanswerable",
                "question",
                "gold_answers",
                "draft_answer",
                "auto_grade",
                "human_grade",
            ]
        )
        for row_num, idx in enumerate(sorted(int(i) for i in pick_idx), start=1):
            r = all_records_for_audit[idx]
            m = man_meta.get(r.query_id, {"question": "", "gold_answers": ""})
            writer.writerow(
                [
                    row_num,
                    r.dataset,
                    r.model,
                    r.group,
                    r.query_id,
                    bool(r.metadata.get("is_unanswerable", False)),
                    m["question"],
                    m["gold_answers"],
                    r.draft_answer,
                    1 if r.is_correct else 0,
                    "",
                ]
            )

    summary["human_audit_csv"] = str(audit_path)
    summary["human_audit_rows"] = int(n_audit)
    (OUT_DIR / "paper_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved consolidated paper report -> {OUT_DIR} ({len(table_rows)} suites, {n_audit} audit rows)")


if __name__ == "__main__":
    main()
