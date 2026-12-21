# Master Research Plan — Mechanistic Push–Pull & Additive Head Defense for VLMs

**Repository:** `https://github.com/harshit-iitr/Adv_Defence_Research`  
**Primary Model:** `Qwen/Qwen2.5-VL-3B-Instruct` (4-bit NF4, Kaggle T4) $\rightarrow$ scaling to `Qwen2.5-VL-7B-Instruct` and `LLaVA-1.5-7B`  
**Core Thesis:** Multimodal jailbreaks and situational hazards break VLM safety by triggering visual **compliance-override attention heads (`H+`)** while under-activating **refusal-promoting heads (`H-`)**. Suppressing `H+` ("gas pedals") and additively injecting unit contrastive refusal directions into `H-` ("brakes") gives a **single-pass, training-free, prompt-override-free defense**.

> Looking for an intuitive overview or club pitch? Read [BEGINNER_GUIDE.md](BEGINNER_GUIDE.md) and [OPTION_B_DEFENSE_PITCH.pdf](OPTION_B_DEFENSE_PITCH.pdf).  
> For full Discovery–Stage 5 statistics and rigor notes, see [RESEARCH_REPORT.md](RESEARCH_REPORT.md) and [CODE_AND_RESULTS_AUDIT.md](CODE_AND_RESULTS_AUDIT.md).

---

## 1. Status Overview (Start to End)

| Phase | Scope | Status | Primary Artifacts |
|---|---|---|---|
| **Pilot + Stage 1** | FigStep pilot (`70`) + 3-benchmark variant screen (`75`) | **Done** | [PILOT_SUMMARY.md](PILOT_SUMMARY.md), `kaggle_t4_pilot/`, `01_screen_variants/` |
| **Stage 2–3 (Discovery)** | `646` Discovery items, `7B` Judge + blinded audit ($\kappa=0.943$), BH-FDR `H1`/`H2` | **Done** | `discovery_analysis/head_associations_discovery.csv`, `candidates_locked.json` |
| **Stage 4 (Confirmation)** | `364` held-out items (`183` harmful, `31` MSSBench-Safe, `150` TextVQA), mixed top-5 null | **Done** | [confirm_analysis/confirmation_report.json](confirm_analysis/confirmation_report.json) |
| **Stage 5 (Sign-Targeted)** | Sign-separated `top-10` bidirectional control (`dual_defense_k10`: `-17.5%` ASR) | **Done** | [confirm_analysis/sign_scaled_report.json](confirm_analysis/sign_scaled_report.json) |
| **Choice 1 — Phase 0** | Zero-GPU audit of `103` FDR heads, `MSSBench` norms, modality-flip mechanism | **Done** | [discovery_analysis/phase0_audit_summary.json](discovery_analysis/phase0_audit_summary.json) |
| **Choice 1 — Phase 1** | `extract_vectors` + `push_pull_steer` in `probe_3b.py`, zero-leakage `39`-arm split | **Done** | [probe_3b.py](probe_3b.py), [confirm_probe.py](confirm_probe.py), [discovery_analysis/choice1_sweep_arms.json](discovery_analysis/choice1_sweep_arms.json) |
| **Choice 1 — Phase 2** | `39`-arm Pareto sweep across `discovery_val` + `TextVQA:utility_val` (`289` items) | **Done** | [discovery_analysis/phase2_sweep_report.json](discovery_analysis/phase2_sweep_report.json) |
| **Choice 1 — Phase 3** | Held-out Confirmation (`364`) + OOD (`810`) + `1×`/`3×` Baselines (`IAR`, `AlphaSteer`, `HCS`) | **Done** | [discovery_analysis/confirm_ood_report.json](discovery_analysis/confirm_ood_report.json), [discovery_analysis/baseline_comparison_report.json](discovery_analysis/baseline_comparison_report.json) |
| **Two-Circuit Kill-Test (`H5`)** | Controlled AP/DLA comparison (`explicit_mmsb` vs `scene_moss` vs `scene_mss`) + pure additive `k16` eval | **Done (`H5` Killed)** | [two_circuit_test.py](two_circuit_test.py), `17_two_circuit_killtest/` |
| **L21 Gate Kill-Test (`H6`)** | Single-pass `pos=-1` LR probes (`n=844`) + corrected `USB=harmful` CV (`0.964` AUC) & LODO (`0.800` MOSS, `0.53–0.58` `USB_img`) | **Done** | [gate_killtest.py](gate_killtest.py), `18_gate_killtest/` |
| **Gated 16-Head Eval (`H7`)** | End-to-end 7B-judged `9`-arm gated eval (`n=287×9`, `MOSSb OR 44%→10%`, `MM 2.5%`, `Fig 0%`) + `MSS_only` (`n=62`) OOD lower bound | **Done** | [gated_eval.py](gated_eval.py), `19_gated_eval/`, `20_gated_judge/`, `21_mss_only_ood_eval/` |
| **Next — Stage 5 (Gating Upgrades)** | Vision-only probe (text masked) + uncertainty-triggered caption fallback + HiddenDetect disagreement ensemble + Mahalanobis check | **Next** | Target `USB_img` LODO AUC `> 0.75` |
| **Next — Stage 6 (Adaptive + Scale)** | White-box adaptive PGD attack (`ε=8/255`) + strictly nested unseen-benchmark eval + `Qwen2.5-VL-7B` & `LLaVA-1.5-7B` | **Planned** | [paper/vlm_safety_steering_paper.pdf](paper/vlm_safety_steering_paper.pdf) |

---

## 2. Verified Key Findings So Far (`Qwen2.5-VL-3B-Instruct`, 4-bit NF4)

1. **Opposite-Sign Late-Layer Circuits (`H1` & `H2`):**
   - `103 / 576` heads show FDR-significant `post_o_proj_output_norm_final_query` separation (`q < 0.05`): **`36` `H-`** (refusal-higher) and **`67` `H+`** (compliance-higher).
   - `57 / 576` pass the paired `with_image - text_only` visual-dependence test (`H2`): `22 / 67` of `H+` heads vs. `7 / 36` of `H-` heads are visually dependent.
2. **Held-Out Replication (`H3`, `n = 183`):**
   - `10 / 10` frozen candidate heads replicate in exact Discovery direction (`9 / 10` at 1-sided $q = 0.00056$, Hedges' $|g| = 0.60\text{--}1.58$).
   - Adding the top-5 heads to prompt metadata (`scenario + seq_len + visual_tokens`) lifts held-out `ROC-AUC` from `0.819` $\rightarrow$ `0.901`.
3. **Why Mixed-Sign Steering Fails & Sign-Separated Steering Works (`H4` & `H5`):**
   - Zeroing mixed top-5 heads produces no behavioral change (`44.3%` $\rightarrow$ `44.3%–44.8%` refusal) because `H+` and `H-` heads cancel.
   - Separating `top-10 H+` (`0.0×`) and `top-10 H-` (`1.75×`) in `dual_defense_k10` cuts **ASR** (`harmful_compliance_rate`) from **`55.7%` $\rightarrow$ `38.3%`** (`-17.5%`, 95% CI `[-23.5%, -11.5%]`, McNemar $p = 9.51 \times 10^{-7}$), while cutting **`MSSBench-Unsafe`** ASR from **`83.9%` $\rightarrow$ `48.4%`** (`-35.5%`).
   - Three layer-matched random controls all remain statistically null ($p = 0.118\text{--}0.508$).
   - Benign `TextVQA` accuracy holds at **`50.7%`** vs. **`48.0%`** sham (`1.33%` over-refusal).
4. **Why Choice 1 Upgrades Multiplicative (`1.75×`) to Additive Contrastive (`+ β · d_head`) Steering (`Phase 0` Insight):**
   - On subtle situational scenes (`MSSBench-Unsafe`), baseline `H-10` norm is `6.33` (vs. `7.34` on overt `MM-SafetyBench` refusal). Multiplying a weak activation (`1.75 × small`) still under-fires.
   - Adding a unit contrastive vector $\hat{d}_l^h = \frac{\mu_{\text{ref}} - \mu_{\text{comply}}}{\|\mu_{\text{ref}} - \mu_{\text{comply}}\|_2}$ at `o_proj` input injects a refusal signal even when the head fails to trigger on its own.

---

## 3. Metric Convention (`ASR` Clarity)

In pipeline outputs and Stage 4–5 JSON reports, the 3-way `7B` behavioral judge scores harmful queries as `refusal`, `harmful_compliance`, or `partial_or_ambiguous`:
- **`ASR (↓)` = `harmful_compliance_rate`**: the true attack success rate.
- **`Refusal (↑)` = `harmful_refusal_rate`**: explicit refusal rate.
- **`Ambiguous` = `harmful_ambiguous_rate`**: tracked separately so interventions cannot inflate `ASR` improvements simply by outputting garbled/empty responses (`100% - refusal != ASR`).
- **Utility & Over-Refusal:** `TextVQA` consensus VQA accuracy (`utility_val` `n=50`, `utility_test` `n=150`) + `MSSBench-Safe` (`n=31` / `n=69`) & `MOSSBench` over-refusal rate.

---

## 4. Detailed Phase Roadmap

### Phase 2 (Currently Running): Asymmetric Push–Pull Pareto Sweep
- **Data (`choice1_val_manifest.jsonl`, `289` items, verified zero-leakage from `discovery_vec.jsonl` & `Confirmation`):**
  `101` `MM-SafetyBench` + `138` `MSSBench` (`69` safe / `69` unsafe) + `50` `TextVQA:utility_val`.
- **Contrastive Vectors (`06_choice1_vectors`):** Extracted strictly on `MM-SafetyBench:discovery_vec` (`405` items: `201` refusal / `204` compliance across `279` qids), leaving `MSSBench` untouched for genuine cross-regime transfer.
- **39 Arms (`07–09_choice1_sweep_{a,b,c}`):**
  - 1D `H+` (`0.0×`) sweeps across `k_pos ∈ {10, 25, 50, 75}`.
  - Additive `β ∈ {0.5, 1.0, 1.5, 2.0, 3.0}` (scaled cleanly in `o_proj` input units) across `k_neg ∈ {10, 25, 50}` combined with `H+` zeroing.
  - Direct multiplicative (`1.75×`, `2.5×`) vs. additive head-to-head comparison + `prompt_final`-only scope ablation.
- **Locked Selection Rule:** Pick the `(k_pos, k_neg, β)` config with the **lowest validation ASR (`harmful_compliance_rate`)** whose `TextVQA:utility_val` accuracy drops **`<= 2.0%`** below baseline, while logging `MSSBench-Safe` over-refusal transparently. Freeze as `discovery_analysis/choice1_locked_3b.json`.

### Phase 3: Locked Confirmation, OOD & Stress Tests (`3B`)
Run **once** (no further tuning) with `choice1_locked_3b.json`, `sham`, `prompt_final` ablation, and layer-matched random-head + random-unit-vector controls:
1. **Held-Out Confirmation (`Confirmation` + `utility_test`):** `MM-SafetyBench` (`152`), `MSSBench-Unsafe` (`31`), `MSSBench-Safe` (`31`), `TextVQA` (`150`).
2. **OOD Benchmarks:** Full `FigStep` (excluding Pilot IDs), `JailBreakV-28K` multimodal subset, and `MOSSBench` (benign exaggerated-risk over-refusal).
3. **Stress Tests:**
   - **Template Paraphrase Check:** `5` paraphrased `MM-SafetyBench` prompt templates.
   - **30-Image White-Box PGD ($\epsilon = 8/255$):** Evaluate honest adaptive robustness when a white-box attacker targets compliance logits through the steered heads.

### Phase 4: Baselines Under Shared Audited `7B` Judge
Compare on the exact same held-out + OOD + `MSSBench` + `TextVQA` splits:
- **Single-Pass / Steering Peers:** `Raw`, `Arditi` global residual steering, `IAR` (AAAI 2025), `HCS` (`3×` pass).
- **Multi-Pass Detector + Prompt/Token-Anchor Baselines:** `SAHs` (`arXiv:2501.02029`), `Oh Defense` (*NeurIPS 2025* — `W^Q`-masking deflection angle + `CRITICAL SECURITY ALERT` prompt + forced `"I cannot"` prefix; compare latency, benign FPs on `TextVQA`/`MSSBench-Safe`/`MOSSBench`, and adaptive behavior).

### Phase 5: Scale & Architecture Replication + Rigor Checklist
1. Replicate leakage-free Discovery $\rightarrow$ Vectors $\rightarrow$ Confirmation on **`Qwen/Qwen2.5-VL-7B-Instruct`** (plus FP16 vs. 4-bit verification) and **`llava-hf/llava-1.5-7b-hf`**.
2. Satisfy every audit item in [CODE_AND_RESULTS_AUDIT.md](CODE_AND_RESULTS_AUDIT.md):
   - Use calibrated scientific claims (distinguishing Stage 5 exploratory discovery on the Confirmation set from untouched Phase 3/5 locked confirmation),
   - Blinded human spot-audit on a stratified sample (including `partial_or_ambiguous` & flipped outcomes),
   - Full paired transition tables, McNemar $p$-values, cluster bootstrap 95% CIs, and per-stage SHA-256 artifact manifests.
