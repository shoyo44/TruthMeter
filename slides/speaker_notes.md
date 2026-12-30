# TruthMeter-MM — Speaker Notes & Judge Q&A Cheat Sheet

**ACM Winter School 2026 · Project No. 8 · IIIT Allahabad**  
**Deck:** `TruthMeter_MM_Proposal_Slides.pdf` (10 slides, ~6 minutes + Q&A)  
**Repo:** `https://github.com/shoyo44/TruthMeter`

---

## Timed 6-Minute Presentation Script

| Slide | Title | Time | Total | Core Message |
| :---: | :--- | :---: | :---: | :--- |
| **1** | Title & QR | 20 s | 0:20 | Project No. 8: black-box, training-free multimodal & cross-lingual Conformal Risk Control. Code is live via QR. |
| **2** | Problem & Conflict Example | 45 s | 1:05 | Walk through the chart (`Q3 = 54%`) vs. text (`"92% in Q3"`) conflict: Semantic Entropy stays low (`0.04`) and hallucinates; `R_conf` catches it (`0.91`). |
| **3** | Related Work & Matrix | 40 s | 1:45 | Point straight at the bottom `✓/✗` matrix — TruthMeter-MM is the only row uniting black-box scoring, multimodal conflict, cascade cost savings, CRC bounds, EN/HI/TA parity, and cause attribution. |
| **4** | RQ & Objectives | 25 s | 2:10 | State the testable hypothesis: lower AURC under conflict, `Risk_g ≤ α` across EN/HI/TA, and ~50–65% fewer Stage-2 samples. |
| **5** | Methodology (Architecture) | 55 s | 3:05 | Trace left→right: Stage 1 computes `R_suff` and `R_conf` in 1× cheap call → `[τ_low, τ_high]` gate short-circuits confident accepts (`R_unc ← 0`) and rejects (`R_unc ← 1`) → Stage 2 (`m=5`) runs only on the uncertain band → Mondrian CRC calibrates `λ̂_g(α)` per language. |
| **6** | Dataset & Zero-Leakage Split | 35 s | 3:40 | Emphasize the 20/40/40 stratified bar + `SplitLeakageError` guard across 5 seeds, 4 backbones, 4+1 benchmarks, and 7 baselines. |
| **7** | Evaluation & Limitations | 30 s | 4:10 | Highlight primary metric (AURC) plus Risk Violation, Parity Gap, Token Cost, and honest limitations (small `n_g` variance, Indic translation noise, NLI overhead). |
| **8** | Execution Plan & Status | 25 s | 4:35 | Emphasize momentum: Setup & Prototype are **Done ✓** (28/28 tests passing), Evaluation is **In Progress** (2,500+ cached queries across all 4+1 open suites + Gemini-60; 150-row audit), Delivery is planned. |
| **9** | Preliminary Validation | 50 s | 5:25 | Read the 4 KPI pills (`2,500+`, `0.158`, `0.000`, `28/28`), then **A** (HotpotQA-300 wins 0/20/50%, `R_conf` AUROC `0.766`), **B** (ChartQA-200 wins 50%, `R_conf` AUROC `0.927`, `44.9%` attr.), **C** (SQuAD-300 `0.526→0.414`; Gemini-60 `0.318` AURC, `79.7%` saved), and **D** (Mondrian recovers `4.2×` HI / `3.6×` TA coverage vs. naive EN transfer, `ECE 0.151`). |
| **10** | Live Diagnostic Traces | 35 s | 6:00 | Walk Card 1 (`ChartQA-50% val_155`): perturbed caption contradicts chart, 5/5 samples collapse on `"0%"`, caught by VLM cross-modal probe (`R_conf = 1.000`)! Contrast with Card 2 (`R_suff = 0.997`), Card 3 (`R_unc = 1.000`), and Card 4 (`Fast Accept` in 1× call). |

---

## Tough Judge Q&A Cheat Sheet

### 1. *How does skipping Stage 2 preserve the finite-sample Conformal Risk Control (CRC) guarantee?*
- We use **deterministic boundary imputation** (`R_unc ← 0` when `S₁ < τ_low`, `R_unc ← 1` when `S₁ > τ_high`) with `w, γ, [τ_low, τ_high]` **frozen on `D_tune` before `D_cal^(g)` is ever touched**.
- Therefore, for fixed `D_tune`, the composite score `U_w^casc(q)` is a deterministic, exchangeable function of `(q, E(q))` on `D_cal^(g) ∪ D_test^(g)`. The resulting abstention loss `L_g(λ) = 1[U_w^casc(q) ≤ λ] · err(q)` remains **bounded in `[0, 1]` and monotone non-decreasing in `λ`**, so Theorem 1 of Angelopoulos et al. (2024) holds verbatim: `(n_g R̂_g(λ) + 1) / (n_g + 1) ≤ α` guarantees `E[L_g(λ̂_g)] ≤ α`.

### 2. *Does TruthMeter-MM actually beat Semantic Entropy under heavy 50% conflict?*
- **Yes — in both text and cross-modal settings.** After removing the earlier synthetic `[CONFLICTING REPORT]` tag in `data_prep/conflict_injector.py`, our scaled stealth-tag **`HotpotQA-300`** sweep beats every baseline at all three conflict rates: `0%` (`0.1576`), `20%` (`0.1853`, `R_conf` Det. AUROC `0.766`), and `50%` (`0.1686`).
- On **`ChartQA-200`**, active cross-modal VLM probing improves monotonically as conflict rises (`0.6879 → 0.6834 → 0.6732`), wins `50%` conflict with **`R_conf` Det. AUROC `0.927`** and `44.9%` weighted conflict attribution.
- Note transparently: on `HotpotQA-300`, pure-AURC simplex tuning often puts `w₂ = 0.0` (so weighted conflict attribution is low even though standalone `R_conf` detects conflicts accurately).

### 3. *Didn't back-translating Hindi/Tamil answers with Sarvam `mayura:v1` leak into your risk scores?*
- **No.** Back-translation is used **strictly inside the offline evaluator (`eval/grading.py`)** to avoid false-negative string mismatches when grading Devanagari/Tamil answers against English gold spans (which had artificially depressed accuracy to HI `32%`, TA `20%` → real accuracy HI `84%`, TA `64%`, EN `96%`).
- Every raw risk signal (`R_suff`, `R_conf`, `R_unc`), model generation, and conformal threshold is computed on the **untouched native-language outputs**.

### 4. *Why is `R_unc` competitive with `Full 3-Axis` on some clean datasets (e.g., SQuAD 2.0, VizWiz)?*
- On clean single-source datasets with low inter-passage contradiction, generator uncertainty naturally carries most of the signal — though on `SQuAD 2.0-300` (`0.4139`), `Full 3-Axis` still beats every single axis alone (`R_unc 0.4364`, `R_suff 0.5009`, `R_conf 0.5572`), and on `VizWiz-300`, `Full 3-Axis` delivers the highest `SelAcc@70` (`0.4795`) while `R_conf + R_unc` hits `0.5467` AURC.
- TruthMeter-MM's largest gains appear under **multi-source & cross-modal conflict** (`HotpotQA-300` 0/20/50%, `ChartQA-200` 50%), **cross-lingual parity** (`EN/HI/TA-300` lowest `ECE = 0.1512`, `0.0083` risk violation), and **compute efficiency** (`58.6%` token savings on Llama-3.1-8B, `79.7%` fixed-split savings on `Gemini-60`).

### 5. *Why did naive EN→HI/TA transfer look close to Mondrian CRC on risk parity gap alone?*
- **Critical Reviewer #2 check:** Naive EN transfer achieved a smaller raw risk parity gap (`0.0550` vs `0.1300`) **only by collapsing Indic coverage** to `7.0%` (Hindi) and `6.5%` (Tamil) — refusing almost every query.
- **Mondrian CRC** preserves target risk bounds while recovering **`4.2×` Hindi coverage (`7.0% → 29.5%`)** and **`3.6×` Tamil coverage (`6.5% → 23.5%`)**, which is why Slide 9D plots both Risk and Coverage side by side.

### 6. *What about closed-API backbones (`gemini-3.5-flash-lite`, Groq `openai/gpt-oss-120b`) and human grading audit?*
- **Complete & cached (10 suites, `2,500+` queries):** All 4+1 open-weight scaled suites (`SQuAD-300`, `HotpotQA-300` 0/20/50%, `ChartQA-200` 0/20/50%, `VizWiz-300`, `EN/HI/TA-300`) **plus `Gemini-60` EN/HI/TA (`0.3175` AURC, `0.0000` risk violation, `79.69%` fixed-split token savings)** and 25-item Gemini smoke suites (`SQuAD2`, `VizWiz`) are cached. Groq (`openai/gpt-oss-120b`, `reasoning_effort="low"`) has partial smoke caches (`12` + `10/25`, rolling `100 RPD` cap).
- A **150-row stratified human audit sheet** (`outputs/paper/final_report/human_audit_150.csv`) is ready to grade with `scripts/compute_audit_kappa.py` to report Cohen's κ on our hybrid grader.
