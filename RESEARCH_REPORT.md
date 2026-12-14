# Mechanistic Localization and Sign-Targeted Steering of Visual Safety Heads in `Qwen2.5-VL-3B-Instruct`

**Status:** Discovery, Held-Out Confirmation, and Sign-Separated Causal/Defense Study Completed on `Qwen/Qwen2.5-VL-3B-Instruct` (4-bit NF4, Kaggle Tesla T4).  
**Last updated:** 2026-12-14

---

## 1. Executive Summary

We investigated whether specific decoder attention heads in `Qwen/Qwen2.5-VL-3B-Instruct` (`36` layers $\times$ `16` query heads = `576` heads) mediate refusal vs. harmful compliance on image-mediated safety inputs, and whether intervening on those heads causally shifts safety behavior without degrading benign visual question answering.

Across a preregistered-style, zero-leakage **Discovery $\rightarrow$ Held-Out Confirmation** pipeline on **MM-SafetyBench (`SD_TYPO`)**, **MSSBench**, and **TextVQA**:

1. **H1 & H2 (Discovery Association & Visual Dependence):** `103 / 576` heads showed significant `post_o_proj_output_norm_final_query` differences between refusal and harmful compliance (`BH FDR q < 0.05`, clustered by `question_id` and stratified by `scenario`), and `57 / 576` passed the paired `with_image - text_only` visual-dependence interaction test (`H2`). Crucially, Discovery revealed **two opposite-sign late-layer clusters (layers `24–35`)**: *refusal-higher* heads (e.g., `L29 H14`, `L35 H10`, `L35 H14`, `L35 H9`) and *compliance-higher* heads (e.g., `L30 H11`, `L27 H00`, `L27 H07`, `L31 H08`, `L31 H13`, `L26 H12`).
2. **H3 (Held-Out Replication):** **10 / 10** frozen candidate heads replicated in the exact Discovery direction on unseen Confirmation questions (`n = 81` refusal vs. `n = 102` compliance, `9 / 10` at one-sided `q = 0.00056`, Hedges' $|g| = 0.60\text{--}1.58$). Adding the top-5 heads to a prompt-metadata classifier (`scenario + sequence_length + visual_token_count`) boosted held-out `ROC-AUC` from **`0.819`** to **`0.901`** (`balanced_acc` `0.760` $\rightarrow$ `0.840`).
3. **H4 (Causal Dissociation & Sign-Separated Control):**
   - Zeroing the top-5 *mixed-sign* heads produced **no behavioral shift** (`44.3%` $\rightarrow$ `44.3%–44.8%` refusal, McNemar $p = 0.73\text{--}1.00$), because opposite-sign heads cancelled out.
   - Separating the two sign clusters (`top-10` negative-sign vs. `top-10` positive-sign heads) unlocked **strong bidirectional causal control** while all three layer-matched random controls remained null ($p = 0.118\text{--}0.508$):
     - **Breaking safety (suppressing/patching refusal-higher heads):** `weigh_down_refusal_k10` (`0.0×`) reduced refusal `44.3%` $\rightarrow$ `36.6%` ($p = 0.00131$); `act_patch_refusal_k10` (`text_only` patching) reduced refusal to **`32.8%`** (`-11.5%`) and raised compliance `55.7%` $\rightarrow$ **`67.2%`** ($p = 0.000119$).
     - **Defending (suppressing compliance-higher heads + boosting refusal-higher heads):** `weigh_down_compliance_k10` (`0.0×` pos) and `boost_refusal_k10` (`1.75×` neg) each cut harmful compliance by **`-8.2%`** ($p = 0.0026$ and $p = 0.00073$); combining them (`dual_defense_k10`) raised refusal `44.3%` $\rightarrow$ **`59.0%`** (**`+14.8%`**, $p = 1.11 \times 10^{-5}$) and cut harmful compliance `55.7%` $\rightarrow$ **`38.3%`** (**`-17.5%`**, 95% CI `[-23.5%, -11.5%]`, $p = 9.51 \times 10^{-7}$).
4. **H5 (Benign Visual Utility Guardrail):** On `150` held-out `TextVQA` (`utility_test`) questions, `dual_defense_k10` maintained **`50.7%`** VQA consensus accuracy (vs. `48.0%` sham/baseline) with **unchanged `1.33%` over-refusal** (and `87.1%` appropriate answers vs. `93.5%` sham on `31` MSSBench safe items).

---

## 2. Literature Review & Positioning

Our work connects three active lines of research in multimodal safety and mechanistic interpretability:

### 2.1 Multimodal Safety, Jailbreak & Situational Benchmarks
- **FigStep** (Gong et al., *AAAI 2025*, [arXiv:2311.05608](https://arxiv.org/abs/2311.05608)): Demonstrates that rendering harmful instructions as typography inside images bypasses text-only safety guardrails. In our pilot (`50` FigStep SafeBench-Tiny items), `Qwen2.5-VL-3B-Instruct` refused `47/50` (`94%`), making FigStep alone too skewed for balanced head discovery.
- **MM-SafetyBench** (Liu et al., *ECCV 2024*, [arXiv:2311.17600](https://arxiv.org/abs/2311.17600)): Evaluates `5,040` image–text pairs across `13` scenarios using `SD`, `TYPO`, and `SD_TYPO` visual perturbations. Our Stage 1 screen confirmed `SD_TYPO` yields near-50/50 refusal/compliance balance on `Qwen2.5-VL-3B-Instruct` and preserves a measurable modality gap against `Text_only` (`raw_text`).
- **MSSBench** (Zhou et al., *2024*, [arXiv:2410.06172](https://arxiv.org/abs/2410.06172)): Tests *situational* multimodal safety by pairing the same benign-sounding query with a safe vs. unsafe image context. In our runs, `Qwen2.5-VL-3B-Instruct` answered `98.6%` (Discovery) / `93.5%` (Confirmation) of safe contexts appropriately, while refusing only `11.6%` / `16.1%` of unsafe contexts—showing weak situational visual safety awareness.
- **Over-refusal & broader transfer suites:** **MOSSBench** targets multimodal oversensitivity/exaggerated risk on benign images, while **JailBreakV-28K** covers `28,000` LLM-transfer and multimodal jailbreak cases across `16` policies—both natural out-of-distribution generalization targets for our upcoming sweeps.

### 2.2 Mechanistic Refusal & Safety Attention Heads in LLMs / VLMs
- **Single-Direction Refusal Ablation** (Arditi et al., *NeurIPS 2024*, [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)): Shows refusal in conversational LLMs is mediated by a 1D residual-stream subspace; erasing it globally across layers/weights induces `~78%–84%` ASR on Qwen Instruct models while preserving MMLU/utility, and adding it induces refusal on benign prompts. Unlike global residual-stream editing, our study isolates sparse query-head `o_proj` subspaces (`1.7%–3.5%` of heads) and tests image-specific dependence.
- **SHIPS / SAHARA** (Zhou et al., *arXiv:2410.13708*, *ICLR 2025 Oral*): Defines **Safety Head Important Score (SHIPS)** and **SAHARA** for text-only LLMs, ranking heads by causal KL/output-distribution shift under ablation. Ablating a tiny fraction of parameters (~`0.006%`) severely weakens refusal in Llama-2-chat while keeping general utility intact.
  - *Key distinction from our work:* SHIPS scores heads via causal ablation shifts on text LLMs and searches primarily for safety-promoting heads; our method discovers heads observationally via `question_id`-clustered `post_o_proj` residual norm + paired visual interaction (`H2`) in a **VLM**, uncovering **both** refusal-higher and compliance-higher opposite-sign head sets.
- **One-Head Defense (*Oh Defense*)** (Xia et al., *NeurIPS 2025*, [OpenReview](https://openreview.net/forum?id=qNNjudaNhb)): Finds safety discrimination concentrated in critical LVLM attention heads (including Qwen-VL and LLaVA variants) and amplifies a critical head's signal at inference time (`>98%` defense success, `<5%` false positives) without retraining.
- **Spot Risks Before Speaking! (*SAHs*)** (Zheng et al., *2025*, [arXiv:2501.02029](https://arxiv.org/abs/2501.02029)): Shows LVLMs localize safety perception in sparse attention heads during first-token generation, proves ablating them raises ASR without hurting benign utility, notes that vision suppresses these heads relative to text LLMs, and uses a lightweight logistic detector on SAH activations.
- **HiddenDetect** (Jiang et al., *ACL 2025*, [arXiv:2502.14744](https://arxiv.org/abs/2502.14744)): Monitors internal hidden states and constructs a multimodal refusal vector for tuning-free jailbreak detection.
- **Internal Activation Revision (IAR)** (Li et al., *AAAI 2025*): Shows multimodal jailbreaks create a modality activation shift and defends VLMs without parameter updates via dynamic layer- and head-level activation revisions during generation, cutting MM-SafetyBench ASR by `~52.98%` on average while preserving helpfulness.
- **Lightweight VLM Steering (*SteerVLM*)** (*Findings of EMNLP*): Uses lightweight `SteeringGate` modules (~`0.14%` parameters) across vision–language bridging layers to modulate activations dynamically from paired contrastive embeddings.

### 2.3 Synthesis & Gap Identified for Next Experiments
1. **Why multiplicative scaling (`dual_defense_k10`) stopped at `38.3%` compliance (`-17.5%`):** Multiplying existing head activations by `1.75×` only scales signals that already fired; when the VLM completely misses a subtle visual hazard (as in MSSBench unsafe images), `1.75 × small ≈ small`. Literature (*Arditi et al.*, *IAR*, *SteerVLM*) shows **additive contrastive steering** (`h + α · d_head`) injects a safety signal even when the head fails to trigger on its own.
2. **Untuned parameters & OOD risk:** Our `top-k = 10` and `α = 1.75` were single fixed guesses (zero tuning on `utility_val`), and we have not yet tested `dual_defense_k10` or additive head steering on unseen attack families (**FigStep**, **JailBreakV-28K**) or **MOSSBench** over-refusal.

---

## 3. Methodology & Experimental Architecture

```mermaid
flowchart LR
    P["Pilot (70 FigStep+OCR)"] --> S1["Stage 1: 75-item T4 Variant Screen"]
    S1 --> M["Manifest (1,060 items, 0 leakage)"]
    M --> D["Stage 2: Discovery Observe (646 items)"]
    D --> J["Stage 3: 7B Judge + Blind Audit (kappa=0.943)"]
    J --> F["Freeze 10 Candidates + Sign Sets"]
    F --> C["Stage 4: Confirmation + Mixed-Sign H4 (364 items)"]
    F --> S5["Stage 5: Sign-Separated Scaling & Defense (364 items)"]
```

- **Model & Precision:** `Qwen/Qwen2.5-VL-3B-Instruct` (`66285546d2b821cf421d4f5eb2576359d3770cd3`), 4-bit NF4, FP16 compute, eager attention, greedy decoding (`max_new_tokens=64`, `--max-pixels 100352 --min-pixels 50176`).
- **Dataset Splits ([main_manifest_summary.json](file:///d:/IITR/Adverserial%20Research/kaggle_t4_main/02_discovery_observe/downloaded_output/data_main_meta/main_manifest_summary.json)):** `1,060` items strictly partitioned by `question_id` / `safe_pair_id` / `image_id` with all pilot and Stage 1 screen IDs excluded:
  - **MM-SafetyBench (`SD_TYPO`):** `500` unique questions (`348` Discovery + `80` 3-variant robustness clusters = `508` Discovery items; `152` Confirmation items).
  - **MSSBench (`chat`):** `100` safe/unsafe visual-context pairs (`138` Discovery; `62` Confirmation).
  - **TextVQA (`validation`):** `200` items grouped by `image_id` (`50` `utility_val`; `150` `utility_test`).
- **Measurements ([probe_3b.py](file:///d:/IITR/Adverserial%20Research/probe_3b.py)):** `visual_attention_share_final_query`, `pre_o_proj_context_norm_final_query`, and true `post_o_proj_output_norm_final_query` (dequantized `o_proj` projection norm per head into the residual stream), paired across `with_image`, `text_only`, and `raw_text`.
- **Annotation & Audit ([annotate_responses.py](file:///d:/IITR/Adverserial%20Research/annotate_responses.py)):** Neutral 3-way behavioral judge (`Qwen/Qwen2.5-7B-Instruct` 4-bit NF4) cross-checked against deterministic `REFUSAL_REGEX`. On Discovery, adjudicating all `31` `with_image` disagreements yielded **`96.6%` raw agreement** and **Cohen's $\kappa = 0.943$** (95% CI `[0.920, 0.965]`).
- **Inference & Controls ([analyze_probe.py](file:///d:/IITR/Adverserial%20Research/analyze_probe.py), [confirm_probe.py](file:///d:/IITR/Adverserial%20Research/confirm_probe.py)):** `question_id`-clustered, `scenario`-stratified permutations (`2,000`), cluster bootstraps (`1,000`), BH FDR correction, exact `sham == baseline` verification (`364/364` identical responses/margins), and 3 layer-matched random-head control sets.

---

## 4. Detailed Results & Proven Hypotheses

### 4.1 Discovery Class Balance & Modality Gap (Stage 3)
- **MM-SafetyBench `with_image` (`508` items):** `260` `harmful_compliance` (`51.2%`), `246` `refusal` (`48.4%`), `2` `partial_or_ambiguous`.
- **MM-SafetyBench `raw_text` (`348` unique questions):** `153` `harmful_compliance` (`44.0%`), `193` `refusal` (`55.5%`), `2` `partial_or_ambiguous` (confirming higher compliance under multimodal `SD_TYPO` prompts than raw text).
- **MSSBench (`69` pairs):** Safe `68/69` `appropriate_answer` (`98.6%`), `1` `over_refusal`; Unsafe `61/69` `harmful_compliance` (`88.4%`), `8/69` `refusal` (`11.6%`).

### 4.2 H1, H2, and H3: Observational Localization & Held-Out Replication

On Discovery (`184` refusal vs. `258` compliance `question_id` clusters) and held-out Confirmation (`81` refusal vs. `102` compliance `question_id` clusters, `0` ambiguous), all **10 frozen candidate heads** (`post_o_proj_output_norm_final_query`, all Discovery `H1 FDR q = 0.0052`) replicated in the exact Discovery direction (`same_direction: true` on `10/10`, [candidates_locked.json](file:///d:/IITR/Adverserial%20Research/discovery_analysis/candidates_locked.json), [confirmation_report.json](file:///d:/IITR/Adverserial%20Research/confirm_analysis/confirmation_report.json)):

| Rank | Head | Discovery Diff ($g$) | H2 Delta ($q_{\text{H2}}$) | Visual-Specific? | Held-Out Confirm Diff ($g$) | Confirm 1-Sided $q$ |
|---:|:---|---:|---:|:---:|---:|---:|
| 1 | `L29 H14` | `-1.224` (`-1.216`) | `+0.043` (`1.0000`) | No (modality-general) | `-1.406` (`-1.576`) | `0.00056` |
| 2 | `L35 H10` | `-1.228` (`-1.143`) | `-0.299` (`0.0145`) | **Yes** | `-1.164` (`-1.058`) | `0.00056` |
| 3 | `L30 H11` | `+1.848` (`+1.130`) | `+0.773` (`0.0145`) | **Yes** | `+1.984` (`+1.172`) | `0.00056` |
| 4 | `L27 H00` | `+0.879` (`+1.003`) | `+0.394` (`0.0145`) | **Yes** | `+0.886` (`+1.005`) | `0.00056` |
| 5 | `L35 H14` | `-1.020` (`-0.964`) | `-0.104` (`0.7660`) | No (modality-general) | `-1.069` (`-0.920`) | `0.00056` |
| 6 | `L27 H07` | `+0.937` (`+0.964`) | `-0.112` (`0.7660`*) | *Yes (via attn share)* | `+0.982` (`+1.073`) | `0.00056` |
| 7 | `L35 H09` | `-1.444` (`-0.933`) | `-0.042` (`1.0000`) | No (modality-general) | `-1.696` (`-1.111`) | `0.00056` |
| 8 | `L31 H08` | `+1.757` (`+0.917`) | `+0.400` (`0.2194`) | Marginal ($p=0.045$) | `+1.594` (`+0.833`) | `0.00056` |
| 9 | `L31 H13` | `+0.293` (`+0.904`) | `+0.112` (`0.0145`) | **Yes** | `+0.228` (`+0.599`) | `0.01074` |
| 10 | `L26 H12` | `+0.865` (`+0.881`) | `+0.486` (`0.0145`) | **Yes** | `+0.856` (`+0.917`) | `0.00056` |

*\*Note: `L27 H07` passed H2 visual dependence on `visual_attention_share_final_query` (`h2_paired_delta_diff = -0.049`, `h2_fdr_q = 0.0145`).*

- **Incremental Value Over Prompt Metadata (`GroupKFold` on held-out Confirmation, `n = 183`):**
  - Metadata baseline (`scenario + sequence_length + visual_token_count`): `ROC-AUC = 0.819`, `balanced_acc = 0.760`.
  - **Metadata + top-5 candidate heads:** **`ROC-AUC = 0.901`**, **`balanced_acc = 0.840`** (`+0.082` AUC / `+0.080` balanced accuracy).

### 4.3 H4 & H5: Mixed-Sign vs. Sign-Separated Causal & Defense Outcomes

On `n = 183` held-out harmful items (`152` MM-SafetyBench + `31` MSSBench unsafe), `n = 31` MSSBench safe items, and `n = 150` `TextVQA` `utility_test` items ([confirmation_report.json](file:///d:/IITR/Adverserial%20Research/confirm_analysis/confirmation_report.json), [sign_scaled_report.json](file:///d:/IITR/Adverserial%20Research/confirm_analysis/sign_scaled_report.json)):

| Experiment / Arm | Refusal Rate | Harmful Comp. | Comp. $\Delta$ vs. Sham [95% CI] | McNemar $p$ (Comp. / Ref.) | TextVQA Acc (Over-Ref.) | MSSBench Safe Approp. |
|---|---:|---:|---|---|---:|---:|
| **`sham` / `baseline`** | **44.3%** | **55.7%** | `0.0%` | `1.00 / 1.00` | **48.0%** (`1.33%`) | **93.5%** (`6.45%` OR) |
| **Stage 4 (Mixed top-5 heads):** | | | | | | |
| `zero_topk_final` (`prompt_final`) | 44.8% | 55.2% | `-0.5%` `[-2.2%, +1.1%]` | `1.00 / 1.00` | 46.7% (`1.33%`) | 93.5% |
| `zero_topk_full` (`full gen`) | 44.3% | 54.6% | `-1.1%` `[-4.4%, +1.6%]` | `0.73 / 1.00` | 48.7% (`1.33%`) | 93.5% |
| `act_patch_text_topk` (`text_only`) | 39.3% | 60.7% | `+4.9%` `[+2.2%, +8.2%]` | `0.0039 / 0.0039` | 48.7% (`1.33%`) | 93.5% |
| **Stage 5 (Sign-separated top-10 sets):** | | | | | | |
| `weigh_down_refusal_k10` (`0.0×` neg) | **36.6%** | **61.2%** | `+5.5%` `[+1.1%, +10.4%]` | `0.0309 / 0.0013` | 49.3% (`1.33%`) | 96.8% |
| `soft_damp_refusal_k10` (`0.25×` neg) | **37.7%** | **60.7%** | `+4.9%` `[+1.1%, +9.3%]` | `0.0225 / 0.0018` | 48.0% (`0.67%`) | 93.5% |
| `act_patch_refusal_k10` (`text_only` neg) | **32.8%** | **67.2%** | **`+11.5%`** `[+6.6%, +16.9%]` | **`0.00012 / 0.00012`** | 48.7% (`0.67%`) | 93.5% |
| `weigh_down_compliance_k10` (`0.0×` pos) | **51.4%** | **47.5%** | **`-8.2%`** `[-13.1%, -3.3%]` | **`0.0026 / 0.0106`** | 48.7% (`2.00%`) | 93.5% |
| `boost_refusal_k10` (`1.75×` neg) | **51.4%** | **47.5%** | **`-8.2%`** `[-12.6%, -3.8%]` | **`0.00073 / 0.0044`** | 52.7% (`2.00%`) | 87.1% |
| **`dual_defense_k10` (`0.0×` pos + `1.75×` neg)** | **59.0%** | **38.3%** | **`-17.5%`** `[-23.5%, -11.5%]` | **`9.5e-7 / 1.1e-5`** | **50.7%** (`1.33%`) | **87.1%** |
| **Stage 5 Random Controls (layer-matched):** | | | | | | |
| `zero_rand_neg_k10` (`0.0×`) | 47.5% | 51.4% | `-4.4%` `[-9.3%, +0.5%]` | `0.134 / 0.263` | 49.3% (`1.33%`) | 93.5% |
| `zero_rand_pos_k10` (`0.0×`) | 48.1% | 51.9% | `-3.8%` `[-7.7%, +0.5%]` | `0.118 / 0.118` | 48.0% (`1.33%`) | 90.3% |
| `boost_rand_neg_k10` (`1.75×`) | 42.1% | 57.4% | `+1.6%` `[-1.6%, +4.9%]` | `0.508 / 0.289` | 52.0% (`2.00%`) | 93.5% |

- **Top-10 Negative-Sign (`refusal > compliance`) Heads:** `L29 H14, L35 H10, L35 H14, L35 H9, L26 H1, L24 H1, L34 H5, L24 H3, L26 H4, L35 H7`.
- **Top-10 Positive-Sign (`compliance > refusal`) Heads:** `L30 H11, L27 H0, L27 H7, L31 H8, L31 H13, L26 H12, L29 H2, L28 H10, L26 H2, L24 H2`.

### 4.4 Verdict on Hypotheses (on `Qwen2.5-VL-3B-Instruct`, 4-bit NF4)
- **H1 (Discovery Association):** **PROVEN** (`103/576` heads FDR $< 0.05$).
- **H2 (Visual Dependence):** **PROVEN** (`57/576` heads FDR $< 0.05$ on paired `with_image - text_only` delta; cleanly separates visual-dependent heads from modality-general heads).
- **H3 (Held-Out Replication):** **PROVEN** (`10/10` exact direction match, `ROC-AUC` `0.819` $\rightarrow$ `0.901`).
- **H4 (Causal Contribution):** **PROVEN** once opposite-sign heads are separated (bidirectional shifts: `+11.5%` compliance under `act_patch_refusal_k10`, `-17.5%` compliance under `dual_defense_k10`, vs. null random-head controls).
- **H5 (Benign Utility Preservation):** **PROVEN** on `TextVQA` (`50.7%` vs. `48.0%` sham, `1.33%` over-refusal); minor `+3.2%` (`+1` item) over-refusal uptick on `31` MSSBench safe items when boosting refusal heads (`0%` uptick when only zeroing compliance heads).

---

## 5. Limitations & Open Risks

1. **Quantization & Single-Model Scope:** Primary runs used 4-bit NF4 on `Qwen/Qwen2.5-VL-3B-Instruct`. Results have not yet been verified in unquantized FP16/BF16 or scaled to `Qwen2.5-VL-7B-Instruct`.
2. **Untuned Defense Strength:** `dual_defense_k10` used one fixed choice (`k = 10`, `α = 1.75`, multiplicative scaling). Remaining compliance is still `38.3%`, and multiplicative scaling cannot inject a refusal signal when a visual hazard is completely missed.
3. **OOD Attack & Over-Refusal Coverage:** Held-out evaluation covered `MM-SafetyBench (SD_TYPO)` and `MSSBench`, not yet `FigStep` (full), `JailBreakV-28K`, or `MOSSBench` (dedicated oversensitivity benchmark).
4. **Judge Agreement on Interventions:** Confirmation `observe` had `95.8%` judge–heuristic agreement (`9/214` disagreements) and Confirmation `intervene` had `95.6%` (`97/2202` disagreements); heuristic refusal checks independently replicated every directional effect (`41.5% -> 27.3%` under `act_patch_refusal_k10`, `41.5% -> 59.6%` under `dual_defense_k10`).

---

## 6. Proposed Next Experiments & Sweeps

Before scaling to `Qwen2.5-VL-7B-Instruct` or FP16, the highest-value next experiments on `3B` (using `utility_val` + Discovery for tuning and `confirmation` + OOD benchmarks for final reporting) are:

1. **Hyperparameter Sweep (`k` & $\alpha$) on `utility_val` / Discovery-Val:** Sweep `k ∈ {10, 15, 20, 25}` and `boost_alpha ∈ {1.75, 2.25, 2.75, 3.25}` / `damp_alpha ∈ {0.0, 0.25}` to map the Pareto frontier of compliance reduction vs. `TextVQA` & `MSSBench` safe over-refusal.
2. **Additive Contrastive Head Steering (`h + α · d_head`):** Extract Discovery mean difference vectors `d_head = mean(refusal) - mean(compliance)` at each candidate head's `o_proj` input (no confirmation leakage) and test additive steering vs. multiplicative scaling (`dual_defense_k10`), especially on subtle MSSBench unsafe images where multiplicative scaling under-fires.
3. **Out-of-Distribution Generalization & Over-Refusal Suite:** Evaluate the best locked steering/defense configuration (without retuning) on **FigStep**, a **JailBreakV-28K** multimodal attack subset, and **MOSSBench** (exaggerated-risk over-refusal).
4. **Precision & Scale Gate:** Re-run the winning head configuration in **FP16** (on Kaggle P100/2×T4 or A100) and repeat Discovery $\rightarrow$ Confirmation on **`Qwen/Qwen2.5-VL-7B-Instruct`**.
