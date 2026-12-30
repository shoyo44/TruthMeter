# TruthMeter-MM

**Black-Box, Training-Free Multimodal & Cross-Lingual Conformal Abstention with Visual–Textual Conflict Attribution**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-27%2F27%20passing-007F83?logo=pytest&logoColor=white)](tests/)
[![Backbones](https://img.shields.io/badge/Backbones-4%20(Open%20%2B%20API)-16324A)](#supported-backbones)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-4%20%2B%201-007F83)](#benchmarks--datasets)
[![Languages](https://img.shields.io/badge/Languages-EN%20%C2%B7%20HI%20%C2%B7%20TA-B45309)](#cross-lingual-parity)
[![Zero-Leakage CRC](https://img.shields.io/badge/Calibration-Zero--Leakage%20Mondrian%20CRC-16324A)](#mathematical-formulation)

> **ACM Winter School 2026 — Project No. 8** (IIIT Allahabad)  
> 📄 [Research Proposal (PDF)](TruthMeter_Q1_Research_Proposal.pdf) &nbsp;·&nbsp;
> 📝 [Q1 Manuscript (LaTeX)](paper/main.tex) &nbsp;·&nbsp;
> 📊 [Proposal Slides — 10 Pages (PDF)](TruthMeter_MM_Proposal_Slides.pdf) &nbsp;·&nbsp;
> 🎤 [Speaker Notes & Q&A](slides/speaker_notes.md) &nbsp;·&nbsp;
> 📓 [Colab T4 Batch Notebook](notebooks/colab_t4_open_inference.ipynb) &nbsp;·&nbsp;
> 📈 [Paper Summary JSON](outputs/paper/final_report/paper_summary.json)

Multimodal RAG systems frequently hallucinate with high confidence when retrieved evidence is **insufficient**, when text passages **contradict charts or figures**, or when retrieval quality shifts across **Indic languages (Hindi, Tamil)**. **TruthMeter-MM** is a **100% black-box, training-free** abstention framework that decomposes risk into three interpretable axes, skips expensive multi-sample decoding on easy/hard queries via a **boundary-imputed two-stage cascade**, enforces **finite-sample group-wise risk bounds** via strict 3-split **Mondrian Conformal Risk Control (CRC)**, and explains *why* every abstention occurred.

---

## Key Innovations

- **3-Axis Decomposed Risk Signals (`[0, 1]`):** Separates **Evidence Sufficiency** (`R_suff`), **Inter-Source & Cross-Modal Conflict** (`R_conf`, combining pairwise `DeBERTa-v3-NLI` text contradiction with VLM chart/figure-vs-text probes), and **Generator Semantic Uncertainty** (`R_unc`, bidirectional-NLI clustered semantic entropy).
- **Risk-Gated Two-Stage Adaptive Cascade:** Runs a single cheap Stage-1 call (`S₁(q) = w₁R_suff + w₂R_conf`) and escalates to `m = 5` Stage-2 semantic-entropy sampling **only** when `S₁(q) ∈ [τ_low, τ_high]`, using monotone boundary imputation (`R_unc ← 0` or `1`) to preserve CRC validity while cutting Stage-2 token cost by up to **58.6%**.
- **Strict 3-Split Mondrian Conformal Risk Control:** Enforces runtime-asserted disjointness (`D_tune ⊥ D_cal^(g) ⊥ D_test^(g)`) across language strata `g ∈ {EN, HI, TA}` so English-calibrated thresholds never silently break risk guarantees on Hindi or Tamil.
- **Diagnostic Abstention Attribution:** Whenever `U_w(q) > λ̂_g(α)`, outputs the dominant failure mode `argmax_j w_j R_j(q)` → *Insufficient Evidence*, *Conflicting Evidence*, or *High Reasoning Uncertainty*.

---

## System Architecture

![TruthMeter-MM System Architecture](docs/architecture.svg)

### Leakage-Proof 3-Split Calibration Protocol

Every experiment enforces automated `SplitLeakageError` checks ensuring weights, cascade thresholds, and conformal thresholds never leak across splits:

```mermaid
flowchart LR
    D["Full Dataset<br/>(per stratum g ∈ {EN, HI, TA})"] --> S["Stratified 3-Way Split<br/>20% / 40% / 40% · 5 Seeds"]
    S --> T["D_tune<br/>Fit w ∈ Δ², γ, [τ_low, τ_high]<br/>(AURC minimization)"]
    S --> C["D_cal⁽ᵍ⁾<br/>Fit Mondrian threshold λ̂_g(α)<br/>(n_g R̂_g(λ) + 1)/(n_g + 1) ≤ α"]
    S --> E["D_test⁽ᵍ⁾<br/>Held-out Evaluation Only<br/>(AURC, SelAcc, Risk Viol., ECE)"]
    T -->|"frozen w, γ, τ"| C
    C -->|"frozen λ̂_g(α)"| E
```

---

## Mathematical Formulation

Let $q$ be a query in stratum $g \in \{\text{EN}, \text{HI}, \text{TA}\}$ with retrieved multimodal evidence $E(q)$ and primary answer $\hat{y}$:

1. **Evidence Sufficiency Risk** (normalized to $[0, 1]$):

   $$R_{\text{suff}}(q) = \gamma \left(1 - \max_{e \in E(q)} P_{\text{entail}}(e \Rightarrow \hat{y})\right) + (1 - \gamma)\, H_{\text{norm}}(p_{\text{ret}})$$

2. **Inter-Source & Cross-Modal Conflict Risk:**

   $$R_{\text{conf}}(q) = \max_{i < j}\, P_{\text{contra}}(e_i, e_j \mid q)$$

   evaluated across both text–text pairs (`DeBERTa-v3-NLI`) and figure/chart–text pairs (VLM contradiction probe).

3. **Generator Semantic Uncertainty:** Bidirectional-NLI equivalence-clustered semantic entropy over $m$ sampled responses (default $m = 5$), normalized by $\log m$:

   $$R_{\text{unc}}(q) = \frac{H_{\text{sem}}(\hat{y}_1, \dots, \hat{y}_m)}{\log m}$$

4. **Boundary-Imputed Two-Stage Cascade:** Given Stage-1 proxy $S_1(q) = w_1 R_{\text{suff}}(q) + w_2 R_{\text{conf}}(q)$ and band $[\tau_{\text{low}}, \tau_{\text{high}}]$ fit only on $\mathcal{D}_{\text{tune}}$:

   $$R_{\text{unc}}^{\text{casc}}(q) = \begin{cases} 0 & \text{if } S_1(q) < \tau_{\text{low}} \quad (\text{Fast Accept, 1× call}) \\ R_{\text{unc}}(q) & \text{if } \tau_{\text{low}} \le S_1(q) \le \tau_{\text{high}} \quad (\text{Stage 2, } m\text{-sample}) \\ 1 & \text{if } S_1(q) > \tau_{\text{high}} \quad (\text{Fast Reject, 1× call}) \end{cases}$$

5. **Finite-Sample Mondrian Conformal Risk Control:** On each disjoint calibration stratum $\mathcal{D}_{\text{cal}}^{(g)}$ of size $n_g$, choose the smallest threshold $\hat{\lambda}_g(\alpha)$ such that:

   $$\frac{n_g\, \hat{R}_g(\lambda) + 1}{n_g + 1} \le \alpha \implies \mathbb{E}\!\left[L_g(\hat{\lambda}_g(\alpha))\right] \le \alpha$$

6. **Diagnostic Abstention Attribution:** When $U_w(q) = \sum_j w_j R_j(q) > \hat{\lambda}_g(\alpha)$, report $\arg\max_{j \in \{\text{suff}, \text{conf}, \text{unc}\}} w_j R_j(q)$ (Stage-1 short-circuits restrict attribution to `{Insufficient, Conflicting}`).

---

## Benchmarks & Datasets

| # | Benchmark | Modality / Task | Conflict / Shift Regime |
| :- | :--- | :--- | :--- |
| 1 | **SQuAD 2.0** | Text extractive + unanswerable QA | Clean answerable vs. unanswerable |
| 2 | **HotpotQA-Distractor** | Multi-hop distractor QA | Controlled `0%` / `20%` / `50%` contradiction injection |
| 3 | **VizWiz-VQA** | Real-world assistive visual QA | Blurry/unanswerable visual inputs |
| 4 | **ChartQA-Unanswerable** | Scientific chart & plot QA | Mismatched / unanswerable chart–question pairs (`30%`) |
| 5 | **EN / HI / TA Parity Suite** | Cross-lingual QA (`n = 300`) | Stratified English, Hindi, Tamil via Sarvam `mayura:v1` |

### Supported Backbones

- **Open-weight (Colab T4, 4-bit NF4 + real `mean_logprob`):** `Llama-3.1-8B-Instruct` (`unsloth/Meta-Llama-3.1-8B-Instruct`) and `Qwen2.5-VL-7B-Instruct`
- **Closed APIs (cached locally with RPM backoff):** `gemini-3.5-flash-lite` (Google Gemini) and `openai/gpt-oss-120b` (Groq OpenAI-compatible endpoint, `reasoning_effort="low"`)
- **NLI Scorer & Translation:** `microsoft/DeBERTa-v3-base-mnli-fever-anli` and Sarvam `mayura:v1`

---

## Verified Empirical Results

All results below are computed from real, deterministically cached generations across **5 random seeds** (`42, 101, 202, 303, 404`) at target risk $\alpha = 0.10$ and exported directly from [`outputs/paper/final_report/paper_summary.json`](outputs/paper/final_report/paper_summary.json).

### Cross-Backbone & Cross-Dataset Performance (850+ Cached Queries)

| Backbone / Benchmark | `n` | TruthMeter-MM AURC ↓ | `R_unc` Alone AURC ↓ | `R_suff` Alone AURC ↓ | SelAcc @ 70% ↑ | ECE ↓ | Risk Viol. ↓ |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.1-8B** / SQuAD 2.0 | 50 | `0.4929 ± 0.0820` | `0.4577` | `0.4543` | `0.4923` | `0.3435` | `0.0874` |
| **Llama-3.1-8B** / HotpotQA-0% | 100 | **`0.2729 ± 0.0615`** | `0.2874` | `0.2875` | **`0.7111`** | `0.2376` | `0.0677` |
| **Llama-3.1-8B** / HotpotQA-50% | 100 | `0.3645 ± 0.0820` | `0.3127` | `0.3198` | `0.6357` | `0.2657` | `0.0350` |
| **Llama-3.1-8B** / EN–HI–TA Parity | 300 | **`0.4683 ± 0.0613`** | `0.4884` | `0.5089` | `0.4762` | **`0.1512`** | **`0.0083`** |
| **Qwen2.5-VL-7B** / VizWiz-VQA | 50 | `0.5724 ± 0.1062` | `0.4859` | `0.6470` | `0.4154` | `0.2257` | `0.0232` |
| **Qwen2.5-VL-7B** / ChartQA-Unans. | 100 | `0.4542 ± 0.0290` | `0.4384` | `0.6162` | `0.4786` | `0.2288` | **`0.0000`** |
| **Gemini-3.5-FL** / SQuAD 2.0 | 25 | `0.4113 ± 0.1368` | `0.5178` | `0.3808` | `0.5429` | `0.3551` | **`0.0000`** |
| **Gemini-3.5-FL** / VizWiz-VQA | 25 | **`0.6213 ± 0.1271`** | `0.6253` | `0.7474` | `0.4000` | `0.2712` | `0.0711` |

> *Honesty note:* Groq `openai/gpt-oss-120b` is verified on a partial 12-item SQuAD 2.0 smoke cache due to its free-tier 100 RPD cap; full cross-backbone tables are generated strictly from complete cached suites. On EN–HI–TA, native Hindi/Tamil answers were back-translated via Sarvam `mayura:v1` before grading (raw risk signals untouched) to eliminate script-mismatch false negatives.

### Conflict-Injection Stress Test (HotpotQA, `Llama-3.1-8B`, 5 Seeds, `α = 0.10`)

| Conflict Rate | TruthMeter-MM (Ours) | Semantic Entropy | Verbalized Conf. | P(True) | Single-Axis `R_suff` | Risk Viol. |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0%** | **`0.2729 ± 0.0615`** | `0.2874 ± 0.0651` | `0.3210 ± 0.0297` | `0.2941 ± 0.0199` | `0.3362 ± 0.1233` | `0.0677` |
| **20%** | **`0.2315 ± 0.0335`** | `0.2408 ± 0.0228` | `0.3140 ± 0.0164` | `0.2960 ± 0.0261` | `0.3926 ± 0.0701` | **`0.0050`** |
| **50%** | `0.3645 ± 0.0820` | **`0.3127 ± 0.0331`** | `0.3414 ± 0.0117` | `0.3476 ± 0.0146` | `0.3886 ± 0.0744` | `0.0350` |

### Key 300-DPI Figures

<table>
  <tr>
    <td width="50%" align="center">
      <b>A. Conflict-Injection Stress Test (0/20/50%)</b><br/>
      <img src="outputs/paper/final_report/figures/conflict_stress_bars.png" alt="Conflict Stress Test Bars" width="100%"/>
      <br/><sub>Lowest AURC at 0% (<b>0.273</b>) and 20% (<b>0.232</b>) conflict vs. baselines.</sub>
    </td>
    <td width="50%" align="center">
      <b>B. Cost-vs-AURC Pareto Frontier (EN/HI/TA, n=300)</b><br/>
      <img src="outputs/paper/colab_llama31_parity/figures/cost_aurc_pareto.png" alt="Cost vs AURC Pareto Frontier" width="100%"/>
      <br/><sub>Cascade cuts Stage-2 sampling cost by up to <b>58.6%</b> along the frontier.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>C. Cross-Lingual Calibration Parity (EN/HI/TA)</b><br/>
      <img src="outputs/paper/final_report/figures/cross_lingual_parity.png" alt="Cross-Lingual Calibration Parity" width="100%"/>
      <br/><sub>Mondrian CRC aligns EN/HI/TA test risk near <b>α = 0.10</b>.</sub>
    </td>
    <td width="50%" align="center">
      <b>D. Reliability &amp; Finite-Sample CRC Convergence</b><br/>
      <img src="outputs/paper/colab_llama31_parity/figures/cal_size_and_reliability.png" alt="Reliability and Finite-Sample CRC Convergence" width="100%"/>
      <br/><sub><b>ECE = 0.151</b>; held-out risk strictly <b>≤ α = 0.10</b> for |D<sub>cal</sub>| = 10→100.</sub>
    </td>
  </tr>
</table>

---

## Repository Layout

```text
TruthMeter/
├── configs/                 # Experiment & model configuration YAML files
├── truthmeter/              # Secret-safe .env loader, Pydantic v2 schemas, JSONL/Parquet cache, pipeline
├── data_prep/               # Disjoint 3-way splits, conflict injection, Sarvam EN/HI/TA, dataset loaders
├── inference/               # Gemini, Groq (OpenAI-compat), prompt templates, VLM conflict probe
├── scoring/                 # DeBERTa-v3-NLI, R_suff, R_conf, R_unc, 2-stage cascade, 7 baselines
├── conformal/               # D_tune-only tuning, Mondrian CRC bound, diagnostic attribution
├── eval/                    # Hybrid grading + Cohen's κ, metrics, Wilcoxon/bootstrap, ablations, 300-DPI plots, LaTeX
├── notebooks/               # Colab T4 4-bit batch inference notebook (Llama-3.1-8B, Qwen2.5-VL-7B, DeBERTa-v3)
├── scripts/                 # CLI runners for smoke tests, API sweeps, manifest export, paper report, slide PDF
├── slides/                  # ACM Winter School 2026 HTML slide deck & speaker notes
├── paper/                   # Elsevier Q1 LaTeX manuscript (main.tex + references.bib)
├── docs/                    # Standalone system architecture SVG
├── outputs/paper/           # Consolidated LaTeX tables, 300-DPI figures, summary JSON, 150-row audit CSV
└── tests/                   # 27 pytest checks (split isolation, CRC bound, cascade, NLI/cache, exports)
```

---

## Quickstart & Reproducibility

### 1. Environment Setup

```powershell
# Clone the repo and install in editable mode (Python 3.12+)
git clone https://github.com/shoyo44/TruthMeter.git
cd TruthMeter
pip install -e ".[dev]"

# Copy env template and fill in your own API keys locally (never commit .env)
Copy-Item .env.example .env
```

### 2. Verify Core Guarantees (27 Unit Tests)

```powershell
pytest -v
```

Covers split disjointness (`SplitLeakageError`), normalized 3-axis risk bounds, semantic clustering, monotone boundary-imputed cascade gating, Mondrian CRC finite-sample inequality, caching idempotency, dataset loaders, ablations, and `booktabs` LaTeX / 300-DPI figure exports.

### 3. Run Experiments & Regenerate Paper Artifacts

```powershell
# Export reproducible dataset manifests (seed=42)
python scripts/export_dataset_manifests.py

# Run 50-sample end-to-end API smoke test (SQuAD 2.0 + VizWiz)
python scripts/run_smoke_test.py

# Run closed-API manifest sweep (resumable, cached per query)
python scripts/run_manifest_api_sweep.py --help

# For open-weight 7B/8B + DeBERTa-v3 scoring on free GPU, open:
# notebooks/colab_t4_open_inference.ipynb in Google Colab (T4)

# Regenerate all 5-seed ablations, 300-DPI figures, and LaTeX tables locally
python scripts/run_full_paper_report.py

# Compute Cohen's kappa after completing outputs/paper/final_report/human_audit_150.csv
python scripts/compute_audit_kappa.py

# Rebuild the 9-page ACM Winter School proposal slide PDF (headless Edge)
python scripts/build_proposal_pdf.py
```

---

## Scientific Integrity & Secret Hygiene

- **Zero Calibration Leakage:** `w`, `γ`, and `[τ_low, τ_high]` are fit exclusively on `D_tune`; `λ̂_g(α)` is calibrated exclusively on `D_cal^(g)`; `D_test^(g)` is touched once for evaluation.
- **Deterministic Caching:** Raw API/GPU generations, NLI probabilities, token counts, and latencies persist to local JSONL/Parquet (`data/cache/`, git-ignored) so offline re-grading, ablations, and plots cost zero additional compute.
- **Strict Secret Hygiene:** `.env`, raw datasets, local caches, and checkpoints are excluded via [`.gitignore`](.gitignore). API keys are loaded solely through `truthmeter.env` / `os.environ` and are never logged, printed, or committed.

---

## Citation

```bibtex
@misc{truthmeter_mm_2026,
  title  = {TruthMeter-MM: Black-Box Multimodal and Cross-Lingual Conformal Abstention with Visual--Textual Conflict Attribution},
  author = {TruthMeter-MM Team (ACM Winter School 2026, Project No. 8)},
  year   = {2026},
  howpublished = {\url{https://github.com/shoyo44/TruthMeter}},
  note   = {IIIT Allahabad, ACM Winter School 2026}
}
```
