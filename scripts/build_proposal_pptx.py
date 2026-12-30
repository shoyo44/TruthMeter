"""Build a crisp 300-DPI 16:9 PowerPoint deck (.pptx) with embedded speaker notes."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from pptx import Presentation
from pptx.util import Inches

ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "TruthMeter_MM_Proposal_Slides.pdf"
PPTX_PATH = ROOT / "TruthMeter_MM_Proposal_Slides.pptx"

SPEAKER_NOTES: list[str] = [
    # Slide 1
    (
        "Slide 1 — Title & Team (~20s)\n"
        "Introduce Project No. 8 (ACM Winter School 2026, IIIT Allahabad): TruthMeter-MM — "
        "a black-box, training-free multimodal & cross-lingual Conformal Risk Control framework. "
        "Team: Kashish Bhiwapurkar (ACMWS26IIITA04), Dhanush S (ACMWS26IIITA21), Roopam Zade (ACMWS26IIITA24). "
        "Point out the live scannable QR code to https://github.com/shoyo44/TruthMeter."
    ),
    # Slide 2
    (
        "Slide 2 — Problem Statement & Conflict Example (~45s)\n"
        "Walk through the chart (Q3 = 54%) vs. text ('92% in Q3') conflict example. "
        "Semantic Entropy alone stays low (R_unc = 0.04) because sampled answers collapse onto the text and hallucinate '92%'. "
        "TruthMeter-MM's cross-modal conflict axis catches it (R_conf = 0.91) and explains the abstention."
    ),
    # Slide 3
    (
        "Slide 3 — Related Work & Capability Matrix (~40s)\n"
        "Review Farquhar et al. (Nature 2024, text-only Semantic Entropy), Angelopoulos et al. (ICLR 2024, CRC), "
        "and TruthRL (2025) / VizWiz (CVPR 2018, white-box/trained probes). "
        "Point to the bottom capability matrix: TruthMeter-MM is the only row uniting Black-Box, MM Conflict, "
        "Cost Cascade, CRC Bound, EN/HI/TA Parity, and Diagnostic Attribution."
    ),
    # Slide 4
    (
        "Slide 4 — Research Question & Objectives (~25s)\n"
        "State our testable hypothesis: decomposing risk into R_suff, R_conf, and R_unc with a risk-gated cascade "
        "and Mondrian CRC will strictly lower AURC under conflict, keep Risk_g <= alpha across EN/HI/TA, "
        "and cut Stage-2 multi-sample cost by ~50-65%."
    ),
    # Slide 5
    (
        "Slide 5 — Proposed Methodology & Core Formulae (~55s)\n"
        "Trace the architecture left-to-right: Stage 1 computes R_suff and R_conf in 1x cheap call -> "
        "Cascade Gate [tau_low, tau_high] short-circuits Fast Accept (R_unc <- 0) and Fast Reject (R_unc <- 1) -> "
        "Stage 2 (m=5 bidirectional-NLI Semantic Entropy) runs only inside the ambiguous band -> "
        "Mondrian CRC calibrates lambda_hat_g(alpha) per language stratum -> Verified Answer or Diagnostic Abstention. "
        "Highlight the three core equations in the dark-navy banner."
    ),
    # Slide 6
    (
        "Slide 6 — Dataset & Experimental Design (~35s)\n"
        "Highlight the 4+1 benchmarks (SQuAD 2.0, HotpotQA 0/20/50% conflict, VizWiz-VQA, ChartQA-Unanswerable, "
        "EN/HI/TA Parity via Sarvam mayura:v1), 4 backbones, 7 baselines, 5 seeds, and the zero-leakage "
        "20% D_tune / 40% D_cal^(g) / 40% D_test^(g) split guarded by SplitLeakageError assertions."
    ),
    # Slide 7
    (
        "Slide 7 — Evaluation & Expected Outcomes (~30s)\n"
        "Primary metric is AURC (lower is better); secondary metrics are SelAcc@50/70/90, Risk Violation max(0, Risk_g - alpha), "
        "Cross-Lingual Parity Gap, Token Cost Savings, and Attribution Accuracy. "
        "Acknowledge honest limitations: small-n_g variance, Indic translation noise, and NLI cross-encoder latency."
    ),
    # Slide 8
    (
        "Slide 8 — Execution Plan & Team Responsibilities (~25s)\n"
        "Highlight live momentum: Setup (Done), Prototype with 28/28 tests passing (Done), "
        "Evaluation with 2,500+ cached queries done across all 4+1 open suites (including VizWiz-300) + Gemini-60 / "
        "150-row Cohen's kappa audit (In Progress), Delivery & Q1 manuscript (Planned). Team tracks: "
        "Kashish (datasets/conflict/baselines), Dhanush (3-axis scoring/cascade/Mondrian CRC), "
        "Roopam (evaluation/ablations/plots/docs)."
    ),
    # Slide 9
    (
        "Slide 9 — Preliminary Empirical Validation (~50s)\n"
        "Read the KPI strip (2,500+ real cached queries across 10 complete suites including VizWiz-300 & Gemini-60, "
        "0.158 best AURC on HotpotQA-300 [-22% vs SE], 0.000 risk violation on Gemini-60 & ChartQA-20%, 28/28 tests passing). "
        "Panel A (HotpotQA-300): beats every baseline at 0% (0.158), 20% (0.185), and 50% (0.169) conflict (R_conf Det. AUROC 0.766). "
        "Panel B (ChartQA-200 cross-modal): improves as conflict rises (0.688->0.673), wins 50% (R_conf Det. AUROC 0.927, 44.9% attr. acc.). "
        "Panel C (SQuAD 2.0-300 Pareto): cuts AURC 0.526->0.414, beating every single axis; Gemini-60 achieves 0.318 AURC with 79.7% saved. "
        "Panel D (EN/HI/TA Mondrian Risk & Coverage Parity): recovers 4.2x HI (7%->30%) and 3.6x TA (7%->24%) coverage vs. naive EN transfer (ECE 0.151)."
    ),
    # Slide 10
    (
        "Slide 10 — Live Diagnostic Traces (~35s)\n"
        "Walk through four real held-out test-split records (zero fabricated values): "
        "(1) ChartQA-50% val_155: perturbed caption contradicts chart, 5/5 samples collapse on '0%', "
        "caught by VLM cross-modal probe (R_conf = 1.000) -> Conflicting Evidence. "
        "(2) ChartQA val_59: mismatched chart (R_suff = 0.997) -> Insufficient Evidence. "
        "(3) EN/HI/TA 5ad03f80: divergent samples (R_unc = 1.000) -> High Reasoning Uncertainty. "
        "(4) HotpotQA-20% 5a80b3a9: low risk across all axes -> Verified Answer (Fast Accept, 1x call)."
    ),
]


def build_pptx() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Missing PDF deck: {PDF_PATH}")

    doc = pymupdf.open(str(PDF_PATH))
    try:
        page_count = len(doc)
        if page_count != 10:
            raise RuntimeError(f"Expected 10 pages in {PDF_PATH}, got {page_count}.")
        rect = doc[0].rect
        prs = Presentation()
        prs.slide_width = Inches(rect.width / 72.0)
        prs.slide_height = Inches(rect.height / 72.0)
        blank_layout = prs.slide_layouts[6]

        for idx, page in enumerate(doc):
            pix = page.get_pixmap(dpi=300, alpha=False)
            img_bytes = io.BytesIO(pix.tobytes("png"))
            slide = prs.slides.add_slide(blank_layout)
            slide.shapes.add_picture(
                img_bytes,
                left=0,
                top=0,
                width=prs.slide_width,
                height=prs.slide_height,
            )
            notes_tf = slide.notes_slide.notes_text_frame
            notes_tf.text = SPEAKER_NOTES[idx]
    finally:
        doc.close()

    prs.save(str(PPTX_PATH))

    # Round-trip verification
    check = Presentation(str(PPTX_PATH))
    n_slides = len(check.slides)
    n_notes = sum(1 for s in check.slides if s.notes_slide.notes_text_frame.text.strip())
    n_pics = sum(1 for s in check.slides if any(sh.shape_type == 13 for sh in s.shapes))
    if n_slides != 10 or n_notes != 10 or n_pics != 10:
        raise RuntimeError(
            f"Verification failed: slides={n_slides}, pics={n_pics}, notes={n_notes}"
        )
    print(
        f"Built {PPTX_PATH} | slides={n_slides} | "
        f"size={check.slide_width.inches:.2f}x{check.slide_height.inches:.2f} in | "
        f"notes={n_notes}/10 | bytes={PPTX_PATH.stat().st_size}"
    )


if __name__ == "__main__":
    build_pptx()
