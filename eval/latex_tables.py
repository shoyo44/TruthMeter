"""Booktabs LaTeX table exporters for Q1 journal submission."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence


def _esc(text: str) -> str:
    return (
        str(text)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def _fmt_ms(stat: Mapping[str, float], digits: int = 4) -> str:
    return f"{stat['mean']:.{digits}f} $\\pm$ {stat['std']:.{digits}f}"


def _write(path: str | Path, content: str) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(content.strip() + "\n", encoding="utf-8")
    return dst


def export_main_comparison_tex(
    rows: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    caption: str = "Main selective prediction and risk-control comparison.",
    label: str = "tab:main_comparison",
) -> Path:
    """Export main comparison booktabs table, bolding lowest AURC."""
    if not rows:
        raise ValueError("rows must be non-empty.")
    best_aurc = min(float(r["aurc"]) for r in rows)
    has_extra = any("e_aurc" in r or "auroc" in r or "coverage" in r for r in rows)
    col_spec = "lcccccccc" if has_extra else "lccccc"
    header = (
        r"Method & AURC $\downarrow$ & E-AURC $\downarrow$ & AUROC $\uparrow$ & "
        r"SelAcc@70 $\uparrow$ & Cov@$\alpha$ $\uparrow$ & ECE $\downarrow$ & Brier $\downarrow$ & Risk Viol. $\downarrow$ \\"
        if has_extra
        else r"Method & AURC $\downarrow$ & SelAcc@70 $\uparrow$ & ECE $\downarrow$ & Brier $\downarrow$ & Risk Viol. $\downarrow$ \\"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for r in rows:
        aurc_val = float(r["aurc"])
        aurc_str = f"\\textbf{{{aurc_val:.4f}}}" if abs(aurc_val - best_aurc) < 1e-9 else f"{aurc_val:.4f}"
        if r.get("significant"):
            aurc_str += r"$^{\dagger}$"
        if has_extra:
            e_aurc_str = f"{float(r['e_aurc']):.4f}" if r.get("e_aurc") is not None else "--"
            auroc_str = f"{float(r['auroc']):.4f}" if r.get("auroc") is not None else "--"
            cov_str = f"{float(r['coverage']):.4f}" if r.get("coverage") is not None else "--"
            lines.append(
                f"{_esc(r['method'])} & {aurc_str} & {e_aurc_str} & {auroc_str} & "
                f"{float(r['sel_acc_70']):.4f} & {cov_str} & "
                f"{float(r['ece']):.4f} & {float(r['brier']):.4f} & {float(r.get('risk_violation', 0.0)):.4f} \\\\"
            )
        else:
            lines.append(
                f"{_esc(r['method'])} & {aurc_str} & {float(r['sel_acc_70']):.4f} & "
                f"{float(r['ece']):.4f} & {float(r['brier']):.4f} & {float(r.get('risk_violation', 0.0)):.4f} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write(out_path, "\n".join(lines))


def export_leave_one_axis_tex(
    ablation_result: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Export Leave-One-Axis-Out decomposition table (mean ± std across seeds)."""
    variants = ablation_result["variants"]
    best_name = min(variants.keys(), key=lambda k: variants[k]["aurc"]["mean"])
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Leave-one-axis-out decomposition across random seeds (mean $\pm$ std).}",
        r"\label{tab:leave_one_axis}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Active Axes & AURC $\downarrow$ & SelAcc@70 $\uparrow$ & ECE $\downarrow$ & Risk Viol. $\downarrow$ \\",
        r"\midrule",
    ]
    for name, stats in variants.items():
        aurc_str = _fmt_ms(stats["aurc"])
        if name == best_name:
            aurc_str = f"\\textbf{{{aurc_str}}}"
        lines.append(
            f"{_esc(name)} & {aurc_str} & {_fmt_ms(stats['sel_acc_70'])} & "
            f"{_fmt_ms(stats['ece'])} & {_fmt_ms(stats['risk_violation'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write(out_path, "\n".join(lines))


def export_cross_lingual_parity_tex(
    transfer_result: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Export Naive EN->HI/TA Transfer vs. Mondrian CRC parity table."""
    groups = transfer_result["groups"]
    alpha = float(transfer_result["alpha"])
    naive = transfer_result["naive_transfer"]
    mond = transfer_result["mondrian_crc"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Cross-lingual calibration parity ($\\alpha={alpha:.2f}$): naive transfer vs. Mondrian CRC.}}",
        r"\label{tab:cross_lingual_parity}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Stratum / Metric & Naive Transfer & Mondrian CRC (Ours) \\",
        r"\midrule",
    ]
    for g in groups:
        lines.append(
            f"{_esc(g)} Risk & {_fmt_ms(naive['group_risks'][g])} & {_fmt_ms(mond['group_risks'][g])} \\\\"
        )
    if "group_coverages" in naive and "group_coverages" in mond:
        src_group = transfer_result.get("source_group")
        lines.append(r"\midrule")
        for g in groups:
            if g not in naive["group_coverages"] or g not in mond["group_coverages"]:
                continue
            n_cov = naive["group_coverages"][g]
            m_cov = mond["group_coverages"][g]
            n_cstr = _fmt_ms(n_cov)
            m_cstr = _fmt_ms(m_cov)
            if g != src_group:
                if float(m_cov["mean"]) > float(n_cov["mean"]) + 1e-9:
                    m_cstr = f"\\textbf{{{m_cstr}}}"
                elif float(n_cov["mean"]) > float(m_cov["mean"]) + 1e-9:
                    n_cstr = f"\\textbf{{{n_cstr}}}"
            lines.append(f"{_esc(g)} Coverage $\\uparrow$ & {n_cstr} & {m_cstr} \\\\")
    if "worst_group_coverage" in naive and "worst_group_coverage" in mond:
        nwgc = naive["worst_group_coverage"]
        mwgc = mond["worst_group_coverage"]
        n_wstr = _fmt_ms(nwgc)
        m_wstr = _fmt_ms(mwgc)
        if float(mwgc["mean"]) >= float(nwgc["mean"]):
            m_wstr = f"\\textbf{{{m_wstr}}}"
        else:
            n_wstr = f"\\textbf{{{n_wstr}}}"
        lines.append(f"Worst-Grp Cov $\\uparrow$ & {n_wstr} & {m_wstr} \\\\")
    lines.append(r"\midrule")
    n_gap = float(naive["parity_gap"]["mean"])
    m_gap = float(mond["parity_gap"]["mean"])
    n_str = _fmt_ms(naive["parity_gap"])
    m_str = _fmt_ms(mond["parity_gap"])
    if m_gap <= n_gap:
        m_str = f"\\textbf{{{m_str}}}"
    else:
        n_str = f"\\textbf{{{n_str}}}"
    lines.append(f"Parity Gap $\\downarrow$ & {n_str} & {m_str} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write(out_path, "\n".join(lines))


def export_conflict_stress_tex(
    stress_result: Mapping[str, Any],
    out_path: str | Path,
    caption: str = r"Conflict-injection stress test AURC $\downarrow$ across random seeds (mean $\pm$ std).",
    label: str = "tab:conflict_stress",
) -> Path:
    """Export 0%/20%/50% conflict-injection stress table (mean ± std across seeds)."""
    by_rate = stress_result["by_rate"]
    rates = list(by_rate.keys())
    methods = list(next(iter(by_rate.values()))["aurc"].keys())
    cols = "l" + "c" * (len(rates) + 1)
    header = "Method & " + " & ".join(f"{_esc(r)} Conflict" for r in rates) + r" & Risk Viol. (50\%) \\"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    best_per_rate = {
        r: min(float(by_rate[r]["aurc"][m]["mean"]) for m in methods) for r in rates
    }
    last_rate = rates[-1]
    for m in methods:
        cells = []
        for r in rates:
            st = by_rate[r]["aurc"][m]
            txt = _fmt_ms(st)
            if abs(float(st["mean"]) - best_per_rate[r]) < 1e-9:
                txt = f"\\textbf{{{txt}}}"
            cells.append(txt)
        rv_txt = _fmt_ms(by_rate[last_rate]["risk_violation"]) if m == "truthmeter_mm" else "--"
        lines.append(f"{_esc(m)} & " + " & ".join(cells) + f" & {rv_txt} \\\\")
    if any(by_rate[r].get("r_conf_detection_auroc") is not None for r in rates):
        lines.append(r"\midrule")
        auroc_cells = [
            _fmt_ms(by_rate[r]["r_conf_detection_auroc"])
            if by_rate[r].get("r_conf_detection_auroc") is not None
            else "--"
            for r in rates
        ]
        lines.append(r"R\_conf Det. AUROC $\uparrow$ & " + " & ".join(auroc_cells) + " & -- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write(out_path, "\n".join(lines))


def export_pareto_cost_tex(
    pareto_result: Mapping[str, Any],
    out_path: str | Path,
) -> Path:
    """Export Cost-vs-AURC Pareto frontier table."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Risk-gated cascade cost-vs-AURC sweep across sample budgets $m$ and bands $[\tau_{\mathrm{low}}, \tau_{\mathrm{high}}]$.}",
        r"\label{tab:pareto_cost}",
        r"\begin{tabular}{ccccc}",
        r"\toprule",
        r"$m$ & Band $[\tau_{\mathrm{low}}, \tau_{\mathrm{high}}]$ & Esc. Rate & Cost ($\times S_1$) & AURC $\downarrow$ \\",
        r"\midrule",
    ]
    for p in pareto_result["points"]:
        band = f"[{p['tau_low']:.1f}, {p['tau_high']:.1f}]"
        lines.append(
            f"{p['m']} & {band} & {_fmt_ms(p['escalation_rate'], 3)} & "
            f"{_fmt_ms(p['cost_multiplier'], 2)} & {_fmt_ms(p['aurc'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write(out_path, "\n".join(lines))
