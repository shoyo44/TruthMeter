# TruthMeter-MM

**Black-Box, Training-Free Multimodal & Cross-Lingual Conformal Abstention with Visual–Textual Conflict Attribution**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-28%2F28%20passing-007F83?logo=pytest&logoColor=white)](tests/)
[![Backbones](https://img.shields.io/badge/Backbones-4%20(Open%20%2B%20API)-16324A)](#supported-backbones)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-4%20%2B%201-007F83)](#benchmarks--datasets)
[![Languages](https://img.shields.io/badge/Languages-EN%20%C2%B7%20HI%20%C2%B7%20TA-B45309)](#cross-lingual-parity)
[![Zero-Leakage CRC](https://img.shields.io/badge/Calibration-Zero--Leakage%20Mondrian%20CRC-16324A)](#mathematical-formulation)

> **ACM Winter School 2026 — Project No. 8** (IIIT Allahabad)  
> 📄 [Research Proposal (PDF)](TruthMeter_Q1_Research_Proposal.pdf) &nbsp;·&nbsp;
> 📝 [Q1 Manuscript (LaTeX)](paper/main.tex) &nbsp;·&nbsp;
> 📊 [Proposal Slides — 10 Pages (PDF)](TruthMeter_MM_Proposal_Slides.pdf) &nbsp;·&nbsp;
> 🖥️ [Proposal Slides — 300-DPI (PPTX)](TruthMeter_MM_Proposal_Slides.pptx) &nbsp;·&nbsp;
> 🎤 [Speaker Notes & Q&A](slides/speaker_notes.md) &nbsp;·&nbsp;
> 📓 [Colab T4 Batch Notebook](notebooks/colab_t4_open_inference.ipynb) &nbsp;·&nbsp;
> 📈 [Paper Summary JSON](outputs/paper/final_report/paper_summary.json) &nbsp;·&nbsp;
> ✅ [Verification Script](scripts/verify_reproducibility.py)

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

### Cross-Backbone & Cross-Dataset Performance (2,500+ Cached Queries)

| Backbone / Benchmark | `n` | TruthMeter-MM AURC ↓ | `R_unc` Alone AURC ↓ | `R_suff` Alone AURC ↓ | SelAcc @ 70% ↑ | ECE ↓ | Risk Viol. ↓ |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.1-8B** / SQuAD 2.0 | 300 | **`0.4139 ± 0.0244`** | `0.4364` | `0.5009` | `0.5595` | `0.1272` | `0.0267` |
| **Llama-3.1-8B** / HotpotQA-0% | 300 | **`0.1576 ± 0.0181`** | `0.2031` | `0.2272` | `0.7786` | `0.2099` | **`0.0017`** |
| **Llama-3.1-8B** / HotpotQA-50% | 300 | **`0.1686 ± 0.0263`** | `0.1968` | `0.2539` | **`0.7905`** | **`0.1193`** | `0.0250` |
| **Llama-3.1-8B** / EN–HI–TA Parity | 300 | **`0.4683 ± 0.0613`** | `0.4884` | `0.5089` | `0.4762` | `0.1512` | **`0.0083`** |
| **Qwen2.5-VL-7B** / ChartQA-0% | 200 | `0.6879 ± 0.0358` | `0.6808` | `0.7837` | `0.2964` | `0.2708` | `0.0175` |
| **Qwen2.5-VL-7B** / ChartQA-50% | 200 | **`0.6732 ± 0.0312`** | `0.6991` | `0.7834` | `0.2909` | `0.3153` | `0.0159` |
| **Qwen2.5-VL-7B** / VizWiz-VQA | 300 | `0.5695 ± 0.0401` | `0.5515` | `0.6086` | **`0.4795`** | `0.2354` | `0.0207` |
| **Gemini-3.5-FL** / SQuAD 2.0 | 25 | `0.4113 ± 0.1368` | `0.5178` | `0.3808` | `0.5429` | `0.3551` | **`0.0000`** |
| **Gemini-3.5-FL** / VizWiz-VQA | 25 | **`0.6213 ± 0.1271`** | `0.6253` | `0.7474` | `0.4000` | `0.2712` | `0.0711` |
| **Gemini-3.5-FL** / EN–HI–TA Parity | 60 | **`0.3175 ± 0.0513`** | `0.4140` | `0.3823` | `0.5625` | `0.2104` | **`0.0000`** |

> *Honesty note:* Groq `openai/gpt-oss-120b` is verified on a partial SQuAD 2.0 smoke cache (`10/25` items in `groq_squad2_25.jsonl`, plus earlier `12`-item pilot) due to its free-tier 100 RPD cap; full cross-backbone tables include only complete cached suites. On EN–HI–TA, native Hindi/Tamil answers were back-translated via Sarvam `mayura:v1` before grading (raw risk signals untouched) to eliminate script-mismatch false negatives (Gemini accuracy: EN `100%`, HI `90%`, TA `100%`; Llama accuracy: EN `96%`, HI `84%`, TA `64%`).

### Text & Cross-Modal Conflict-Injection Stress Tests (5 Seeds, `α = 0.10`)

#### A. Stealth-Tag HotpotQA-300 (`Llama-3.1-8B-Instruct`)

| Conflict Rate | TruthMeter-MM (Ours) | Semantic Entropy | Verbalized Conf. | P(True) | Single-Axis `R_suff` | Risk Viol. | `R_conf` AUROC ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0%** | **`0.1576 ± 0.0181`** | `0.2031 ± 0.0208` | `0.2428 ± 0.0089` | `0.2499 ± 0.0176` | `0.2151 ± 0.0198` | **`0.0017`** | — |
| **20%** | **`0.1853 ± 0.0224`** | `0.1981 ± 0.0088` | `0.2372 ± 0.0088` | `0.2380 ± 0.0143` | `0.2453 ± 0.0329` | **`0.0100`** | **`0.7658 ± 0.0385`** |
| **50%** | **`0.1686 ± 0.0263`** | `0.1968 ± 0.0332` | `0.2482 ± 0.0105` | `0.2430 ± 0.0176` | `0.2389 ± 0.0181` | `0.0250` | **`0.7577 ± 0.0136`** |

#### B. Cross-Modal ChartQA-200 (`Qwen2.5-VL-7B-Instruct`, Perturbed Chart Captions)

| Conflict Rate | TruthMeter-MM (Ours) | Semantic Entropy | Verbalized Conf. | P(True) | Single-Axis `R_suff` | Risk Viol. | `R_conf` AUROC ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0%** | `0.6879 ± 0.0358` | **`0.6808 ± 0.0156`** | `0.6944 ± 0.0192` | `0.7089 ± 0.0276` | `0.8096 ± 0.0360` | `0.0175` | — |
| **20%** | `0.6834 ± 0.0376` | **`0.6786 ± 0.0084`** | `0.7074 ± 0.0450` | `0.7184 ± 0.0188` | `0.8177 ± 0.0162` | **`0.0000`** | **`0.9017 ± 0.0326`** |
| **50%** | **`0.6732 ± 0.0312`** | `0.6991 ± 0.0200` | `0.7426 ± 0.0288` | `0.7452 ± 0.0252` | `0.8179 ± 0.0303` | **`0.0159`** | **`0.9266 ± 0.0350`** |

#### C. Cross-Lingual Calibration Parity (`EN/HI/TA-300`, `α = 0.10`)

Naive EN threshold transfer exhibits a smaller risk parity gap (`0.0550` vs. `0.1300`) **only by refusing 93%–93.5% of Hindi and Tamil queries**. Mondrian CRC recovers **`4.2×` Hindi coverage (`7.0% → 29.5%`)** and **`3.6×` Tamil coverage (`6.5% → 23.5%`)** while keeping EN matched (`20.5%`). See [`outputs/paper/final_report/figures/cross_lingual_parity.png`](outputs/paper/final_report/figures/cross_lingual_parity.png).

### Key 300-DPI Figures

<table>
  <tr>
    <td width="50%" align="center">
      <b>A. Text Conflict Stress (HotpotQA-300, Llama-3.1-8B)</b><br/>
      <img src="outputs/paper/final_report/figures/conflict_stress_bars.png" alt="HotpotQA-300 Conflict Stress Test Bars" width="100%"/>
      <br/><sub>Beats every baseline across <b>0% (0.158)</b>, <b>20% (0.185)</b>, and <b>50% (0.169)</b> conflict.</sub>
    </td>
    <td width="50%" align="center">
      <b>B. Cross-Modal Chart Conflict (ChartQA-200, Qwen2.5-VL)</b><br/>
      <img src="outputs/paper/final_report/figures/chartqa200_conflict_stress_bars.png" alt="ChartQA-200 Cross-Modal Conflict Stress" width="100%"/>
      <br/><sub>Improves as conflict rises (<b>0.688→0.673</b>); wins <b>50%</b> conflict (<b>44.9%</b> attr. acc.).</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>C. Cost-vs-AURC Pareto Frontier (EN/HI/TA, n=300)</b><br/>
      <img src="outputs/paper/colab_llama31_parity/figures/cost_aurc_pareto.png" alt="Cost vs AURC Pareto Frontier" width="100%"/>
      <br/><sub>Cascade cuts Stage-2 sampling cost by up to <b>58.6%</b> along the frontier.</sub>
    </td>
    <td width="50%" align="center">
      <b>D. Reliability &amp; Finite-Sample CRC Convergence</b><br/>
      <img src="outputs/paper/colab_llama31_parity/figures/cal_size_and_reliability.png" alt="Reliability and Finite-Sample CRC Convergence" width="100%"/>
      <br/><sub><b>ECE = 0.151</b>; held-out risk strictly <b>≤ α = 0.10</b> for |D<sub>cal</sub>| = 10→100.</sub>
    </td>
  </tr>
</table>

---

## Reviewer Verification & Zero-GPU Reproducibility

To make every number in the paper and slides **independently auditable without API keys or a GPU**, all raw JSONL inference logs (`data/cache/*.jsonl`, **3,032 real LLM/VLM rows + 319 Sarvam translations = 3,351 rows**) and deterministic dataset manifests (`data/manifests/*.jsonl`, **15 files**, ~14 MB total) are committed directly in this repository. Each inference record includes the public benchmark `query_id`, raw `draft_answer`, `sampled_answers`, `mean_logprob`, `verbalized_confidence`, `p_true`, `DeBERTa-v3-NLI` probabilities, token counts, and millisecond latencies.

```powershell
# 1) Audit SHA-256 checksums, JSONL schemas, and recompute ALL 10 summary suites live from cache
python scripts/verify_reproducibility.py --full

# 2) Regenerate every LaTeX table, 300-DPI figure, Wilcoxon test, and paper_summary.json
python scripts/run_full_paper_report.py
```

### Real Public Benchmarks vs. Controlled Stress Extensions

- **Untouched public benchmarks:** `SQuAD 2.0` (`rajpurkar/squad_v2`), `HotpotQA-Distractor` (`hotpotqa/hotpot_qa`), `VizWiz-VQA` (`lmms-lab/VizWiz-VQA`), and `ChartQA` (`HuggingFaceM4/ChartQA`).
- **Controlled experimental extensions (standard stress-testing, clearly documented):**
  - `0% / 20% / 50%` conflict injection (`data_prep/conflict_injector.py`) deterministically perturbs real HotpotQA passages and ChartQA captions to provide ground-truth conflict labels.
  - `ChartQA-Unanswerable` pairs real ChartQA images with mismatched evidence to form verifiable unanswerable visual queries.
  - `EN/HI/TA Parity Suite` translates real SQuAD 2.0 items into Hindi and Tamil via the live Sarvam `mayura:v1` API (and back-translates model answers strictly inside offline grading).
- **Explicitly pending / partial items (never fabricated):** `outputs/paper/final_report/human_audit_150.csv` is `0/150` graded and marked `[PENDING]` in `paper/main.tex`; Groq `openai/gpt-oss-120b` is partial (`10/25` + `12` smoke due to the free-tier 100 RPD cap).

---

## Repository Layout

```text
TruthMeter/
├── configs/                 # Experiment & model configuration YAML files
├── truthmeter/              # Secret-safe .env loader, Pydantic v2 schemas, JSONL/Parquet cache, pipeline
├── data/
│   ├── cache/               # Committed raw JSONL inference logs (3,351 rows; .parquet ignored)
│   └── manifests/           # Committed deterministic dataset manifests (15 JSONL files)
├── data_prep/               # Disjoint 3-way splits, conflict injection, Sarvam EN/HI/TA, dataset loaders
├── inference/               # Gemini, Groq (OpenAI-compat), prompt templates, VLM conflict probe
├── scoring/                 # DeBERTa-v3-NLI, R_suff, R_conf, R_unc, 2-stage cascade, 7 baselines
├── conformal/               # D_tune-only tuning, Mondrian CRC bound, diagnostic attribution
├── eval/                    # Hybrid grading + Cohen's κ, metrics, Wilcoxon/bootstrap, ablations, 300-DPI plots, LaTeX
├── notebooks/               # Colab T4 4-bit batch inference notebook (Llama-3.1-8B, Qwen2.5-VL-7B, DeBERTa-v3)
├── scripts/                 # CLI runners for verification, API sweeps, manifests, paper report, PDF & PPTX decks
├── slides/                  # ACM Winter School 2026 HTML slide deck & speaker notes
├── paper/                   # Elsevier Q1 LaTeX manuscript (main.tex + references.bib, 35 citations)
├── docs/                    # Standalone system architecture SVG
├── outputs/paper/           # Consolidated LaTeX tables, 300-DPI figures, summary JSON, 150-row audit CSV
└── tests/                   # 28 pytest checks (split isolation, CRC bound, cascade, NLI/cache, exports)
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

### 2. Verify Core Guarantees (28 Unit Tests)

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

# Rebuild the 10-page ACM Winter School proposal slide PDF (headless Edge) & 300-DPI PPTX
python scripts/build_proposal_pdf.py
python scripts/build_proposal_pptx.py
```

---

## Scientific Integrity & Secret Hygiene

- **Zero Calibration Leakage:** `w`, `γ`, and `[τ_low, τ_high]` are fit exclusively on `D_tune`; `λ̂_g(α)` is calibrated exclusively on `D_cal^(g)`; `D_test^(g)` is touched once for evaluation.
- **Audited Deterministic Caching:** Raw API/GPU generations, NLI probabilities, token counts, and latencies persist to committed JSONL logs (`data/cache/*.jsonl`, SHA-256 verified via `scripts/verify_reproducibility.py`) alongside `data/manifests/*.jsonl` so reviewers can verify and regenerate every metric offline with zero additional compute.
- **Strict Secret Hygiene:** `.env`, raw Hugging Face downloads (`data/raw/`), binary `.parquet` mirrors, checkpoints, and Office lock files are excluded via [`.gitignore`](.gitignore). API keys are loaded solely through `truthmeter.env` / `os.environ` and are never logged, printed, or committed.
