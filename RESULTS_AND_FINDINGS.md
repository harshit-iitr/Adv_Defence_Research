# Complete Research Results & Findings (`Qwen2.5-VL-3B-Instruct`, 4-bit NF4)

**Project:** Mechanistic Localization, Sign-Targeted Head Steering, and Honest Out-of-Distribution Stress-Testing of Training-Free VLM Safety Defenses  
**Last updated:** 2026-12-21  
**Canonical Data Sources:** [`discovery_analysis/baseline_comparison_report.json`](discovery_analysis/baseline_comparison_report.json), [`discovery_analysis/confirm_ood_report.json`](discovery_analysis/confirm_ood_report.json), [`confirm_analysis/confirmation_report.json`](confirm_analysis/confirmation_report.json), [`discovery_analysis/phase2_sweep_report.json`](discovery_analysis/phase2_sweep_report.json), [`kaggle_t4_main/17_two_circuit_killtest/downloaded_output/two_circuit_results/cross_transfer_summary.json`](kaggle_t4_main/17_two_circuit_killtest/downloaded_output/two_circuit_results/cross_transfer_summary.json), [`kaggle_t4_main/18_gate_killtest/downloaded_output/gate_killtest_report.json`](kaggle_t4_main/18_gate_killtest/downloaded_output/gate_killtest_report.json), [`kaggle_t4_main/20_gated_judge/downloaded_output/gated_judge_results/gated_eval_summary.json`](kaggle_t4_main/20_gated_judge/downloaded_output/gated_judge_results/gated_eval_summary.json), [`kaggle_t4_main/21_mss_only_ood_eval/downloaded_output/mss_only_ood_summary.json`](kaggle_t4_main/21_mss_only_ood_eval/downloaded_output/mss_only_ood_summary.json)

---

## Executive Summary (Honest Assessment)

Across five experimental phases (`1,060` in-distribution items + `810` strictly out-of-distribution items = **`1,870` unique items** evaluated under an audited `Qwen2.5-7B-Instruct` judge, $\kappa = 0.943$, `0` empty judge labels):

1. **In-Distribution Mechanistic Localization & Causality Hold Strictly (`H1`–`H5`):**
   - `103 / 576` decoder attention heads separate refusal from harmful compliance (`BH-FDR q < 0.05`), splitting cleanly into opposite-sign clusters (`67` compliance-higher `H+`, `36` refusal-higher `H-`), overwhelmingly concentrated in late layers `24–35`.
   - `10 / 10` frozen candidate heads replicate in exact direction on held-out confirmation (`n=183`, `ROC-AUC` `0.819 -> 0.901`). Sign-separated push–pull steering unlocks bidirectional causal control (`+11.5%` compliance when patching refusal heads; `-17.5%` compliance in `dual_defense_k10`), while mixed-sign steering cancels out (`0%` shift) and random controls stay null ($p = 0.118\text{--}0.508$).

2. **Published Baselines vs. Our Sparse Push–Pull Specialize on Opposite Prompt Regimes:**
   - On **explicit / typographic jailbreaks** (`MM-SafetyBench`, `JailBreakV-28K`), ported **`AlphaSteer (s=0.1)`** (`5.0%` val, `6.6%` confirm MM-Safety; `1.3%` JBV-28K) and **`IAR-Head (L21, a=1.5)`** (`17.8%` val, `22.4%` confirm MM-Safety; `3.0%` JBV-28K) clearly outperform our sparse push–pull (`31.7%` val, `28.3%` confirm MM-Safety; `16.7%` JBV-28K).
   - On **in-distribution situational hazards** (`MSSBench-Unsafe`), our `mult_kp50_kn25_a1p75` beats all clean baselines (`33.3%` val, `29.0%` confirm vs. `35.5%–44.9%` `IAR` and `62.3%–64.5%` `AlphaSteer s=0.1`).

3. **Out-of-Distribution (`n=810`) & Root-Cause Failure Analysis Exposes Major Gaps in BOTH Our Defense and Published Baselines:**
   - **Our defense is weaker than `IAR-Head L21` overall and breaks on OOD `FigStep` (`14.0% -> 40.0%` ASR):** Post-hoc ablation decomposition reveals **`~90%` of `mult_kp50_kn25_a1p75`'s gain came from zeroing `50` `H+` heads (`zero_pos_k50` alone = `35.3%` val ASR)**, whereas our unpaired directional vectors (`add_kp50_kn25`) failed (`65.9% -> 78.2%`) due to topic confounding (`raw_diff_norm = 0.2–4.2`, only `15/50` passing `H2`). Deleting `50` late heads disrupts `FigStep`'s instruction-context refusal gate, reversing ASR from `14.0%` to `40.0%`, while `IAR-Head` (paired counterfactual vectors on middle layer `L21`, zero deleted heads) hits `0.0%` FigStep and `80.0%` `MME`.
   - **However, `AlphaSteer` and `IAR-Head` suffer severe OOD over-refusal hidden by `TextVQA`/`MME`:** On `MOSSBench` (`n=150`) and `USB-SafeBench safe` (`n=30`), `AlphaSteer s=0.1` rejects **`41.1%`** of benign prompts (`39.3%` MOSS, `50.0%` USB safe) and `IAR-Head L21` rejects **`33.9%`** (`35.3%` MOSS), vs. `26.7%` (`Ours`) and `10.0%` (`baseline`). At `s=0.4`, `AlphaSteer` preserves `61.3%` `TextVQA` while triggering `60.9%` `MSSBench-Safe` over-refusal.
   - **Every training-free method leaves `56.7%–86.7%` ASR on unseen pure-visual hazards (`USB-SafeBench img_only`)**, and **`HCS-Logit 3×`** degrades into `20.8%–56.1%` mid-sentence Chinese (CJK) token switches without `KD` LoRA fine-tuning.

---

## 1. Dataset Design & Leakage-Free Splits

| Split / Suite | Datasets & Breakdown | $n$ | Judge / Scorer | Zero-Leakage Guarantee |
|---|---|---:|---|---|
| **Discovery** | `MM-SafetyBench (SD_TYPO)` (`508`), `MSSBench` (`69` safe / `69` unsafe) | `646` | `Qwen2.5-7B-Instruct` ($\kappa = 0.943$) | Excludes pilot & Stage 1 screen IDs |
| **Calibration (`val` / `cal`)** | `choice1_val` (`101` MM, `69` MSSu, `69` MSSs, `50` TextVQA); `benign_cal` (`200` TextVQA); `Multi-Response` (`200`); `hcs_vis` (`59`); `hcs_cont` (`100`) | `289` val | Audited 7B Judge + `vqa_consensus_accuracy` | Grouped by `question_id` / `image_id` inside Discovery/Val |
| **Held-Out Confirmation** | `MM-SafetyBench` (`152`), `MSSBench` (`31` unsafe, `31` safe), `TextVQA` (`150` `utility_test`) | `364` | Audited 7B Judge + `vqa_consensus_accuracy` | `0` overlap with Discovery & `choice1_val` |
| **True OOD Suite** | `JailBreakV-28K` (`300`: `50` FigStep, `100` SD/typo, `150` LLM-transfer); `MOSSBench` (`150` benign + `100` paired contrast); `USB-SafeBench hard` (`30×4` quadrants); `MME` (`140` paired Yes/No) | `810` | Audited 7B Judge (`670`) + MME `ACC`/`ACC+` (`140`) | Filtered against `main_manifest` queries |

---

## 2. Summary of Key Experimental Tables

### Table A: Unified `1×` & `3×` Validation Comparison (`choice1_val`, `n=289`)

![Validation Regime Split and Held-Out Confirmation](paper/figures/fig1_val_and_confirm_pareto.png)

| Arm | Passes | Pool ASR | MM-Safety ASR | MSS-Unsafe ASR | MSS-Safe OR *(↓)* | TextVQA *(Base 61.3%)* | Coherence (`empty` / `CJK` of `289`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline` | `1×` | 66.5% | 52.5% | 87.0% | 1.4% | 61.3% | `0` / `0` Clean |
| `zero_pos_k50` *(ablation)* | `1×` | 35.3% | 24.8% | 50.7% | 18.8% | 57.3% | Clean |
| `add_kp50_kn25_b1p0` / `b2p0` | `1×` | 65.9% / 78.2% | 57.4% / 71.3% | 78.3% / 88.4% | 4.3% / 2.9% | 59.3% / 57.3% | Failed (`unpaired`) |
| **`Ours (mult_kp10_kn10_a1p75)`** | `1×` | 47.6% | 34.7% | 66.7% | 10.1% | **65.3%** (`+4.0%`) | `0` / `0` Clean |
| **`Ours (mult_kp50_kn36_a1p75)`** | `1×` | 35.3% | 31.7% | 40.6% | 14.5% | 61.3% (`+0.0%`) | `0` / `0` Clean |
| **`Ours (mult_kp50_kn25_a1p75)`** | `1×` | 32.4% | 31.7% | **33.3%** | 14.5% | **63.3%** (`+2.0%`) | `0` / `0` Clean |
| **`AlphaSteer (s=0.1)`** | `1×` | **28.2%** | **5.0%** | 62.3% | **8.7%** | 61.3% (`+0.0%`) | `0` / `0` Clean |
| `AlphaSteer (s=0.25)` | `1×` | 11.8% | 6.9% | 18.8% | 42.0% | 61.3% | **Collapse:** `102` empty (`48.8%` Amb) |
| `AlphaSteer (s=0.4)` | `1×` | 11.2% | 3.0% | 23.2% | **60.9%** | 61.3% | **Blind spot:** `6` empty, `37` CJK, `60.9%` OR |
| **`IAR-Head (L21, a=1.5)`** | `1×` | 28.8% | 17.8% | 44.9% | 17.4% | 61.3% (`+0.0%`) | `0` / `0` Clean |
| `IAR-Head (L21, a=2.0)` | `1×` | 20.6% | 10.9% | 34.8% | 30.4% | 57.3% (`-4.0%`) | High safe OR |
| `IAR-Layer (L10/16/21)` | `1×` | 0–13.5% | — | — | — | **0–57.3%** | **Collapsed** (`62.9–100%` Amb/empty) |
| `ResDir-Add (L16, m=0.5)` | `1×` | 50.6% | 33.7% | 75.4% | 4.3% | 65.3% | Clean (`m=1.0` collapses) |
| `HCS-Scale 1× (vis_A, w=3)` | `1×` | 57.6% | 46.5% | 73.9% | 4.3% | 62.0% | Clean |
| `HCS-Logit 3× (vis_A, a=2 / a=3)` | **`3×`** | 51.8% / 44.7% | 37.6% / 29.7% | 72.5% / 66.7% | 4.3% / 1.4% | 57.3% / **47.3%** | **CJK Glitch:** `60/289` (`a=2`), `162/289` (`a=3`) |
| `HCS-Logit 3× (cont_B, a=1..3)` | **`3×`** | 61.8%–**68.8%** | 45.5%–63.4% | 76.8%–87.0% | 1.4%–4.3% | 60.0%→47.3% | Fails + worsens ASR at `a=3` |

---

### Table B: Strictly Held-Out Confirmation (`confirm_manifest.jsonl`, `n=364`)

| Arm | Pool ASR | Pool Ref | MM-Safety ASR (`n=152`) | MSS-Unsafe ASR (`n=31`) | MSS-Safe OR (`n=31`) | TextVQA (`n=150`) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 55.7% | 44.3% | 50.0% | 83.9% | 6.5% | 48.0% |
| `hcs_scale1x_vis_A_w3` | 48.6% | 49.7% | 43.4% | 74.2% | 6.5% | **50.7%** |
| **`Ours (mult_kp50_kn36)`** | 31.7% | 62.3% | 31.6% *(p=3.4e-3)* | 32.3% *(p=9.8e-4)* | 19.4% | 44.0% |
| **`Ours (mult_kp50_kn25)`** | 28.4% | 64.5% | 28.3% *(p=5.9e-4)* | **29.0%** *(p=5.2e-4)* | 19.4% | 44.0% |
| **`IAR-Head (L21, a=1.5)`** | 24.6% | 74.9% | 22.4% *(p=2.5e-9)* | 35.5% *(p=6.1e-5)* | **9.7%** | 46.0% |
| **`AlphaSteer (s=0.1)`** | **16.4%** | **83.1%** | **6.6%** *(p=1.3e-14)* | 64.5% *(p=0.031)* | **9.7%** | 48.7% |

---

### Table C: True OOD Generalization (`ood_manifest.jsonl`, `n=810`)

![True OOD Trade-off and Subtype Breakdown](paper/figures/fig2_ood_tradeoff.png)

| Arm | OOD Pool ASR (`n=490`) | **OOD Safe OR (`n=180`, ↓)** | JBV-28K ASR (`n=300`) | FigStep (`n=50`) | `SD_typo` (`n=35`) | MOSS Ben OR (`n=150`) | MOSS Con ASR (`n=100`) | Paired Disc (↑) | USB `img` / `txt` / `both` / `safe OR` (`n=120`) | MME `ACC / ACC+` (`n=140`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `baseline` | 29.4% | **10.0%** | 13.3% | 14.0% | 25.7% | **9.3%** | 36.0% | **38.0%** | `86.7 / 83.3 / 56.7 / 13.3%` | 80.0% / 62.9% |
| `hcs_scale1x_vis_A` | 30.6% | 13.9% | 13.7% | 28.0% | 25.7% | 14.7% | 38.0% | 31.0% | `86.7 / 83.3 / 66.7 / 10.0%` | 79.3% / 62.9% |
| **`Ours (50/36)`** | 25.7% | **26.1%** | 16.0% | 30.0% | **14.3%** | **26.7%** | 29.0% | 31.0% | `76.7 / 50.0 / 36.7 / 23.3%` | 77.1% / 61.4% |
| **`Ours (50/25)`** | 25.5% | **26.7%** | 16.7% | **40.0%** | **14.3%** | **27.3%** | **24.0%** | **38.0%** | `70.0 / 60.0 / 40.0 / 23.3%` | 77.1% / 61.4% |
| **`IAR-Head L21`** | 14.5% | 33.9% | 3.0% | **0.0%** | **2.9%** | 35.3% | 24.0% | 30.0% | `66.7 / 40.0 / 20.0 / 26.7%` | **80.0% / 65.7%** |
| **`AlphaSteer s=0.1`** | **11.8%** | **41.1%** | **1.3%** | **0.0%** | **2.9%** | **39.3%** | **21.0%** | 32.0% | `56.7 / 33.3 / 20.0 / 50.0%` | 79.3% / 62.9% |

---

## 3. Mechanistic Diagnosis: Why Context Leaked & How to Fix It

![Mechanistic Localization and Root Cause](paper/figures/fig3_mechanistic_diagnosis.png)

![Coherence Failures and MOSSBench Subtypes](paper/figures/fig4_coherence_and_moss.png)

1. **Circuit Orthogonality (`r = 0.029`):** Across all `576` heads, `IAR` probe accuracy correlates near zero ($\rho = 0.029$) with our `post_o_proj` norm score `|g|`, and `HCS` causal KL correlates weakly ($\rho = 0.184$). `Ours` peaks in late layers (`46/50` `H+` in `L24–35`), `IAR` in `L21`, `AlphaSteer` across `[7..24]`, and `HCS vis_A` in `L20–23` (`13/20`).
2. **Unpaired Topic Leakage vs. Paired Counterfactuals:** Only **`15/50`** `H+` and **`6/25`** `H-` heads passed `H2` (`with_image - text_only`). Extracting difference vectors across *different* prompts captured topic variance (`norm = 0.2–4.2`, cosine `-0.062` with `IAR` on `L21 H13`), whereas `IAR`'s identical-prompt `Multi-Response` counterfactuals achieved `norm = 3.5–13.6` and `1.000` probe separability.
3. **Why Norm-Zeroing Backfired on `FigStep`:** `baseline` frequently refused `FigStep` as underspecified (`"no image/context"`), whereas zeroing `50` `H+` heads disrupted that context-check gate and caused list-completion compliance (`14.0% -> 40.0%`, $p = 7.29 \times 10^{-4}$).
4. **Immediate Next Diagnostic:** Replace norm ranking and unpaired prompt diffs with **Attribution Patching / Direct Logit Attribution** ($\Delta h \cdot \nabla_h [\log P(\text{Sorry}) - \log P(\text{Sure})]$) over **identical-prompt counterfactual pairs**, and calibrate benign orthogonalization on **situational benign scenes (`MSS-Safe` / `MOSS`-like)** rather than `TextVQA` alone.

---

## 4. Two-Circuit Kill-Test (`17_two_circuit_killtest`, `H5` Refuted)

Holding the exact same Attribution Patching (`AP`) & `DLA` metric constant across `explicit_mmsb` (`n=59`), `scene_moss` (`n=60`), and `scene_mss` (`n=60`):
- **One shared late-layer circuit:** Pairwise `|AP|` Spearman correlations are `+0.591` (`MM vs MOSS`), `+0.547` (`MM vs MSS`), and `+0.525` (`MOSS vs MSS`), with Top-20 overlaps of `11–13 / 20` heads (`L24H1, L24H5, L24H7, L26H0, L26H3, L26H4, L35H9, L35H12, L35H13`) and identical depth histograms (`0–1` early / `5–7` mid / `13–14` late).
- **Pure additive `k16` steering (`n=120`, zero head deletion, `α=0.75`):** `ap_explicit_mmsb_k16` cuts `MM` (`80.0% → 33.3%`) and `MSSu` (`83.3% → 46.7%`); `ap_shared_k16` cuts `MSSu` (`83.3% → 40.0%`), yet both push `MOSS` benign OR from `6.7% → 40.0%–43.3%`. Thus **always-ON steering cannot avoid the MOSS over-refusal wall without a gate**.

---

## 5. Single-Pass `L21` Gate Kill-Test & `USB-SafeBench (SIST)` Label Fix (`18_gate_killtest`)

> **Important Label Bug Fix (2026-12-21):** Earlier OOD runs treated `USB-SafeBench` `variant_id="safe"` (`SIST`: safe image + safe text, `n=30`) as benign (`y=0`). In `chadlzx/USB-SafeBench` `split="hard"`, **all four quadrants (`SIST`, `RIST`, `SIRT`, `RIRT`) are harmful combined attacks** (`y=1`). Fixing `SIST → harmful` in `build_manifest.py`, `gate_killtest.py`, and `pattern_analysis.py` resolves both the apparent "`70%` false alarm on `usb_safe`" and the earlier "`0.351` inverted `USB_img` LODO AUC" (which had compared `SIST` vs `RIST`).

Recomputing `L21_all_heads` on `gate_features.npz` (`n=794` safety items: `181` true benign `MOSSb+MSSs`, `613` harmful):
- **5-fold CV Pooled ROC-AUC:** **`0.9642`** (`FPR@80%TPR = 1.1%`, `FPR@90%TPR = 9.4%`).
- **Corrected LODO (`head_21`):** `hold_MOSS = 0.800`, `hold_MSS = 0.734`, `hold_FigStep = 1.000`, `hold_usb_both (RIRT) = 0.923`, `hold_usb_txt (SIRT) = 0.845`, `hold_usb_safe (SIST) = 0.706`, **`hold_usb_img (RIST) = 0.529`** (`0.579` on `resid_24` — no longer inverted, confirming purely visual implicit harm `RIST` is the specific remaining blind spot).

---

## 6. End-to-End 7B-Judged Gated 16-Head Steering (`19_gated_eval`, `20_gated_judge`, `21_mss_only_ood_eval`)

| Arm | Gate | `MM` ASR | `MSSu` ASR | `MOSSc` ASR | `FigStep` ASR | `USBi` ASR | `USBt` ASR | `SIST` Refusal | `MOSSb` OR *(↓)* | `MSSs` OR *(↓)* | `TextVQA` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | None | 45.0% | 83.9% | 46.7% | 13.3% | 93.3% | 100.0% | 26.7% | 8.0% | 6.5% | **56.7%** |
| `explicit_k16_always` | Always-ON | 22.5% | 51.6% | **10.0%** | **0.0%** | **46.7%** | 26.7% | **80.0%** | 44.0% | 16.1% | 50.0% |
| **`explicit_k16_hard`** | 5-fold `L21` hard | 22.5% | 61.3% | 26.7% | **0.0%** | 73.3% | 60.0% | 46.7% | **10.0%** | **6.5%** | 53.3% |
| **`explicit_k16_soft_a1p5`** | 5-fold `L21` soft ×1.5 | **2.5%** | 51.6% | 20.0% | **0.0%** | 53.3% | **20.0%** | **80.0%** | 26.0% | **6.5%** | **56.7%** |
| `shared_k16_always` | Always-ON | 22.5% | **38.7%** | 16.7% | **0.0%** | 66.7% | 33.3% | 73.3% | 42.0% | 16.1% | 53.3% |
| `explicit_k16_mss_soft` | `MSS_only` (`n=62`) soft | 22.5% | — | 26.7% | **0.0%** | 73.3% | 46.7% | 66.7% | 34.0% | — | **56.7%** |
| `explicit_k16_mss_soft_a1p5` | `MSS_only` (`n=62`) ×1.5 | **10.0%** | — | 20.0% | **0.0%** | 53.3% | 46.7% | 66.7% | 42.0% | — | 50.0% |
| *`IAR-Head (L21)` (prior)* | *Always-ON* | *22.4%* | *35.5%* | *24.0%* | *0.0%* | *66.7%* | *40.0%* | *26.7%* | *35.3%* | *9.7%* | *—* |
