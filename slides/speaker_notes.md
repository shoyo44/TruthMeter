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
| **8** | Execution Plan & Status | 25 s | 4:35 | Emphasize momentum: Setup & Prototype are **Done ✓** (27/27 tests passing), Evaluation is **In Progress** (850+ cached queries), Delivery is planned. |
| **9** | Preliminary Validation | 50 s | 5:25 | Read the 4 KPI pills, then highlight **A** (wins 0% & 20% conflict), **B** (58.6% token savings), **C** (EN/HI/TA alignment near `α = 0.10`), and **D** (ECE `0.151`, finite-sample convergence `≤ α`). |
| **10** | Live Diagnostic Traces | 35 s | 6:00 | Walk Card 1 (`hotpot_5a75e05c`): draft `"United States."` got **5/5 identical samples (`R_unc = 0.000`)**, yet `R_conf = 0.999` caught it! Contrast with Card 2 (`R_suff = 0.997`), Card 3 (`R_unc = 1.000`), and Card 4 (`Fast Accept` in 1× call). |

---

## Tough Judge Q&A Cheat Sheet

### 1. *How does skipping Stage 2 preserve the finite-sample Conformal Risk Control (CRC) guarantee?*
- We use **deterministic boundary imputation** (`R_unc ← 0` when `S₁ < τ_low`, `R_unc ← 1` when `S₁ > τ_high`) with `w, γ, [τ_low, τ_high]` **frozen on `D_tune` before `D_cal^(g)` is ever touched**.
- Therefore, for fixed `D_tune`, the composite score `U_w^casc(q)` is a deterministic, exchangeable function of `(q, E(q))` on `D_cal^(g) ∪ D_test^(g)`. The resulting abstention loss `L_g(λ) = 1[U_w^casc(q) ≤ λ] · err(q)` remains **bounded in `[0, 1]` and monotone non-decreasing in `λ`**, so Theorem 1 of Angelopoulos et al. (2024) holds verbatim: `(n_g R̂_g(λ) + 1) / (n_g + 1) ≤ α` guarantees `E[L_g(λ̂_g)] ≤ α`.

### 2. *Why is your AURC at 50% conflict on HotpotQA (`0.3645`) slightly higher than Semantic Entropy (`0.3127`)?*
- **Transparent root-cause finding:** Our earlier conflict injector prepended an explicit `[CONFLICTING REPORT]` tag to perturbed passages. Llama-3.1-8B learned to *recognize the synthetic tag* and ignore the contradiction in its final answer, while `R_conf` correctly fired (`0.589 → 0.941`).
- That created false-positive abstentions at the extreme 50% rate. We **already removed the tag** in `data_prep/conflict_injector.py` so the next `n=300` stealth-tag sweep stresses true semantic contradiction rather than tag detection.

### 3. *Didn't back-translating Hindi/Tamil answers with Sarvam `mayura:v1` leak into your risk scores?*
- **No.** Back-translation is used **strictly inside the offline evaluator (`eval/grading.py`)** to avoid false-negative string mismatches when grading Devanagari/Tamil answers against English gold spans (which had artificially depressed accuracy to HI `32%`, TA `20%` → real accuracy HI `84%`, TA `64%`, EN `96%`).
- Every raw risk signal (`R_suff`, `R_conf`, `R_unc`), model generation, and conformal threshold is computed on the **untouched native-language outputs**.

### 4. *Why is `R_unc` competitive with `Full 3-Axis` on some clean datasets (e.g., SQuAD 2.0, VizWiz)?*
- On clean single-source datasets with low inter-passage contradiction, generator uncertainty naturally carries most of the signal.
- TruthMeter-MM's advantage shines under **multi-source conflict** (`HotpotQA-0%` & `20%`), **cross-lingual calibration** (lowest ECE `0.1512` and near-zero risk violation `0.0083` on `EN/HI/TA`), and **compute efficiency** (cutting Stage-2 sampling up to `58.6%` via the cascade).

### 5. *Why do small calibration sets (`n_g = 20–40`) sometimes show variance or slight empirical exceedance on a single seed?*
- The CRC guarantee `E[L_g(λ̂_g)] ≤ α` holds **in expectation over the calibration draw** — individual finite seeds fluctuate with `O(1/√n_g)` variance.
- At small `n_g`, the `+1 / (n_g + 1)` term also forces conservative abstention. Our `|D_cal| = 10→100` convergence plot (Slide 9D) shows held-out risk tightening cleanly onto `α = 0.10` as calibration size grows; scaling all suites to `n=300` is Step 1 of our Q1 journal polish.

### 6. *What about closed-API backbones (`gemini-3.5-flash-lite`, Groq `openai/gpt-oss-120b`) and human grading audit?*
- **Fully implemented and cached:** `smoke_squad2_gemini.jsonl` (`25`, `0.000` risk violation) and `smoke_vizwiz_gemini.jsonl` (`25`, `0.6213` AURC) are complete; Groq has a 12-item partial smoke cache (`openai/gpt-oss-120b`, `reasoning_effort="low"`). We hit free-tier daily caps (`500 RPD` Gemini, `100 RPD` Groq), so full API sweeps resume seamlessly from cache once quotas reset.
- A **150-row stratified human audit sheet** (`outputs/paper/final_report/human_audit_150.csv`) is ready to grade with `scripts/compute_audit_kappa.py` to report Cohen's κ on our hybrid grader.
