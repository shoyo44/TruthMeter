"""300-DPI Q1 publication figures (PNG + PDF, non-interactive Agg backend)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# Consistent colorblind-safe Q1 palette matching the proposal deck
PALETTE = {
    "teal": "#007F83",
    "navy": "#16324A",
    "slate": "#40566A",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "sky": "#0284C7",
    "muted": "#94A3B8",
}


def _setup_style():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.edgecolor": "#CFDCDD",
            "grid.color": "#E2E8F0",
            "axes.titleweight": "bold",
            "axes.titlesize": 11.5,
            "axes.labelcolor": PALETTE["navy"],
            "axes.titlecolor": PALETTE["navy"],
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CFDCDD",
        }
    )
    return plt


def _save_both(fig, plt, out_path: str | Path) -> tuple[Path, Path]:
    base = Path(out_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    png_path = base.with_suffix(".png")
    pdf_path = base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def plot_risk_coverage_curves(
    method_scores: Mapping[str, Sequence[float]],
    is_error: Sequence[int | bool],
    out_path: str | Path,
    title: str = "Risk–Coverage Curves",
) -> tuple[Path, Path]:
    """Plot selective risk vs. coverage curves across TruthMeter-MM and baselines."""
    plt = _setup_style()
    err = np.asarray(is_error, dtype=np.float64)
    n = err.size
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = [
        PALETTE["teal"],
        PALETTE["crimson"],
        PALETTE["amber"],
        PALETTE["sky"],
        PALETTE["navy"],
        PALETTE["muted"],
        "#7C3AED",
        "#059669",
    ]

    for idx, (label, raw_scores) in enumerate(method_scores.items()):
        scores = np.asarray(raw_scores, dtype=np.float64)
        order = np.argsort(scores, kind="mergesort")
        e_sorted = err[order]
        cov = np.arange(1, n + 1, dtype=np.float64) / float(n)
        risk = np.cumsum(e_sorted) / np.arange(1, n + 1, dtype=np.float64)
        lw = 2.4 if "truthmeter" in label.lower() else 1.5
        ls = "-" if "truthmeter" in label.lower() else "--"
        ax.plot(
            cov,
            risk,
            label=label,
            color=colors[idx % len(colors)],
            linewidth=lw,
            linestyle=ls,
        )

    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk (Error Rate)")
    ax.set_title(title)
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    return _save_both(fig, plt, out_path)


def plot_conflict_stress_bars(
    stress_result: Mapping[str, Any],
    out_path: str | Path,
    title: str = "Conflict-Injection Stress Test (0% / 20% / 50%)",
) -> tuple[Path, Path]:
    """Grouped bar chart of AURC across conflict injection rates with std error bars."""
    plt = _setup_style()
    by_rate = stress_result["by_rate"]
    rates = list(by_rate.keys())
    methods = list(next(iter(by_rate.values()))["aurc"].keys())
    x = np.arange(len(rates))
    width = 0.8 / max(1, len(methods))
    color_cycle = [
        PALETTE["teal"],
        PALETTE["crimson"],
        "#7C3AED",
        "#059669",
        PALETTE["amber"],
        PALETTE["sky"],
        PALETTE["slate"],
    ]

    fig_w, fig_h = (7.6, 4.4) if len(methods) > 5 else (6.8, 4.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    for i, m in enumerate(methods):
        means = [by_rate[r]["aurc"][m]["mean"] for r in rates]
        stds = [by_rate[r]["aurc"][m]["std"] for r in rates]
        offset = (i - (len(methods) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=stds,
            capsize=2.5,
            label=m,
            color=color_cycle[i % len(color_cycle)],
            edgecolor="#FFFFFF",
            linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(rates)
    ax.set_xlabel("Injected Conflict Rate")
    ax.set_ylabel("AURC (Lower is Better)")
    ax.set_title(title, pad=44 if len(methods) > 5 else 8)
    if len(methods) > 5:
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            fontsize=7.6,
            ncol=4,
            frameon=True,
        )
    else:
        ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    return _save_both(fig, plt, out_path)


def plot_cross_lingual_parity(
    transfer_result: Mapping[str, Any],
    alpha: float,
    out_path: str | Path,
    title: str = "Cross-Lingual Calibration Parity: Naive Transfer vs. Mondrian CRC",
) -> tuple[Path, Path]:
    """Side-by-side selective risk (and coverage, when present) by language stratum."""
    plt = _setup_style()
    groups = list(transfer_result["groups"])
    naive = transfer_result["naive_transfer"]["group_risks"]
    mond = transfer_result["mondrian_crc"]["group_risks"]
    naive_cov = transfer_result["naive_transfer"].get("group_coverages")
    mond_cov = transfer_result["mondrian_crc"].get("group_coverages")
    x = np.arange(len(groups))
    w = 0.34

    if naive_cov and mond_cov:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.9))
        ax1.bar(
            x - w / 2,
            [naive[g]["mean"] for g in groups],
            width=w,
            yerr=[naive[g]["std"] for g in groups],
            capsize=3,
            label=f"Naive ({transfer_result['source_group']} threshold)",
            color=PALETTE["crimson"],
            alpha=0.88,
        )
        ax1.bar(
            x + w / 2,
            [mond[g]["mean"] for g in groups],
            width=w,
            yerr=[mond[g]["std"] for g in groups],
            capsize=3,
            label="Mondrian CRC (Ours)",
            color=PALETTE["teal"],
            alpha=0.95,
        )
        ax1.axhline(alpha, color=PALETTE["navy"], linestyle="--", linewidth=1.4, label=f"Target α = {alpha:.2f}")
        ax1.set_xticks(x)
        ax1.set_xticklabels(groups)
        ax1.set_xlabel("Language Stratum")
        ax1.set_ylabel("Test Selective Risk")
        ax1.set_title("(a) Test Selective Risk (vs. α)")
        ax1.legend(loc="best", fontsize=8.0)

        n_means = [naive_cov[g]["mean"] * 100.0 for g in groups]
        m_means = [mond_cov[g]["mean"] * 100.0 for g in groups]
        b1 = ax2.bar(
            x - w / 2,
            n_means,
            width=w,
            yerr=[naive_cov[g]["std"] * 100.0 for g in groups],
            capsize=3,
            label=f"Naive ({transfer_result['source_group']} threshold)",
            color=PALETTE["crimson"],
            alpha=0.88,
        )
        b2 = ax2.bar(
            x + w / 2,
            m_means,
            width=w,
            yerr=[mond_cov[g]["std"] * 100.0 for g in groups],
            capsize=3,
            label="Mondrian CRC (Ours)",
            color=PALETTE["teal"],
            alpha=0.95,
        )
        max_h = max(
            max(m + naive_cov[g]["std"] * 100.0 for m, g in zip(n_means, groups)),
            max(m + mond_cov[g]["std"] * 100.0 for m, g in zip(m_means, groups)),
        )
        ax2.set_ylim(0, max(35.0, max_h * 1.24))
        for bars, stds in (
            (b1, [naive_cov[g]["std"] * 100.0 for g in groups]),
            (b2, [mond_cov[g]["std"] * 100.0 for g in groups]),
        ):
            for bar, sd in zip(bars, stds):
                h = bar.get_height()
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + sd + 1.2,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color=PALETTE["navy"],
                )
        ax2.set_xticks(x)
        ax2.set_xticklabels(groups)
        ax2.set_xlabel("Language Stratum")
        ax2.set_ylabel("Test Selective Coverage (%)")
        ax2.set_title("(b) Test Selective Coverage (Higher is Better)")
        ax2.legend(loc="best", fontsize=8.0)

        fig.suptitle(title, fontsize=11.5, fontweight="bold", color=PALETTE["navy"], y=1.01)
        fig.tight_layout()
        return _save_both(fig, plt, out_path)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.bar(
        x - w / 2,
        [naive[g]["mean"] for g in groups],
        width=w,
        yerr=[naive[g]["std"] for g in groups],
        capsize=3,
        label=f"Naive ({transfer_result['source_group']} threshold)",
        color=PALETTE["crimson"],
        alpha=0.88,
    )
    ax.bar(
        x + w / 2,
        [mond[g]["mean"] for g in groups],
        width=w,
        yerr=[mond[g]["std"] for g in groups],
        capsize=3,
        label="Mondrian CRC (Ours)",
        color=PALETTE["teal"],
        alpha=0.95,
    )
    ax.axhline(alpha, color=PALETTE["navy"], linestyle="--", linewidth=1.4, label=f"Target α = {alpha:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_xlabel("Language Stratum")
    ax.set_ylabel("Test Selective Risk")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    return _save_both(fig, plt, out_path)


def plot_cost_aurc_pareto(
    pareto_result: Mapping[str, Any],
    out_path: str | Path,
    title: str = "Cost-vs-AURC Pareto Frontier (Risk-Gated Cascade)",
) -> tuple[Path, Path]:
    """Scatter/line Pareto plot of cost multiplier vs. AURC grouped by sample budget m."""
    plt = _setup_style()
    points = pareto_result["points"]
    ms = sorted({int(p["m"]) for p in points})
    color_map = {1: PALETTE["slate"], 3: PALETTE["sky"], 5: PALETTE["teal"], 8: PALETTE["navy"]}

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for m in ms:
        sub = sorted(
            [p for p in points if int(p["m"]) == m],
            key=lambda p: p["cost_multiplier"]["mean"],
        )
        xs = [p["cost_multiplier"]["mean"] for p in sub]
        ys = [p["aurc"]["mean"] for p in sub]
        yerr = [p["aurc"]["std"] for p in sub]
        ax.errorbar(
            xs,
            ys,
            yerr=yerr,
            marker="o",
            markersize=5.5,
            capsize=2.5,
            linewidth=1.8,
            color=color_map.get(m, PALETTE["amber"]),
            label=f"m = {m} samples",
        )

    ax.set_xlabel("Mean Cost Multiplier (× Stage-1 Tokens)")
    ax.set_ylabel("AURC (Lower is Better)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    return _save_both(fig, plt, out_path)


def plot_cal_size_and_reliability(
    cal_audit_result: Mapping[str, Any],
    confidences: Sequence[float],
    is_correct: Sequence[int | bool],
    out_path: str | Path,
    n_bins: int = 8,
) -> tuple[Path, Path]:
    """Two-panel figure: (a) Reliability Diagram, (b) |D_cal| selective risk convergence."""
    plt = _setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))

    # Panel (a): Reliability Diagram
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    corr = np.asarray(is_correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs, bin_accs = [], []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if np.any(mask):
            bin_confs.append(float(np.mean(conf[mask])))
            bin_accs.append(float(np.mean(corr[mask])))

    ax1.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["slate"], linewidth=1.2, label="Perfect")
    ax1.plot(bin_confs, bin_accs, marker="o", color=PALETTE["teal"], linewidth=2.0, label="TruthMeter-MM")
    ax1.set_xlabel("Predicted Confidence (1 − U_w)")
    ax1.set_ylabel("Empirical Accuracy")
    ax1.set_title("(a) Reliability Diagram")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.legend(loc="best", fontsize=8.5)

    # Panel (b): |D_cal| convergence
    by_size = cal_audit_result["by_cal_size"]
    xs = sorted(int(k) for k in by_size.keys())
    means = np.asarray([by_size[str(x)]["selective_risk"]["mean"] for x in xs], dtype=np.float64)
    stds = np.asarray([by_size[str(x)]["selective_risk"]["std"] for x in xs], dtype=np.float64)
    alpha = float(cal_audit_result["alpha"])

    ax2.plot(xs, means, marker="s", color=PALETTE["navy"], linewidth=2.0, label="Mean Test Risk")
    ax2.fill_between(xs, np.clip(means - stds, 0.0, 1.0), np.clip(means + stds, 0.0, 1.0), color=PALETTE["teal"], alpha=0.22, label="±1 std")
    ax2.axhline(alpha, color=PALETTE["crimson"], linestyle="--", linewidth=1.4, label=f"Target α = {alpha:.2f}")
    ax2.set_xlabel("Calibration Set Size |D_cal|")
    ax2.set_ylabel("Held-Out Selective Risk")
    ax2.set_title("(b) Finite-Sample CRC Convergence")
    ax2.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    return _save_both(fig, plt, out_path)
