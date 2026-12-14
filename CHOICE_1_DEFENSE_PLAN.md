# Plan: Clean Choice 1 — Mechanistic Push–Pull & Additive Head Defense for VLMs

**Goal:** Turn our verified Stage 1–5 discovery of opposite-sign safety heads (`H^-` refusal-higher "brakes" vs. `H^+` compliance-higher "gas pedals") into a unified, single-pass, training-free VLM defense paper—with **zero** detector prompt-injection crutches and **zero** min–max adversarial training bloat.

**Core Locked Design Decisions (From `/grill-me`):**
1. **Defense Mechanism:** Single-pass **asymmetric push–pull + additive contrastive steering** — zero out (`0.0×`) top `k_pos` `H^+` compliance-override heads and add unit-normalized contrastive refusal vectors (`h + β · d_head`) to top `k_neg` `H^-` refusal heads (with multiplicative `α · h` ablated directly against additive `+ β · d_head`).
2. **Additive Vector (`d_head`) Source:** Extracted strictly from **`MM-SafetyBench:discovery` (`refusal mean − compliance mean`)** at `o_proj` input (`pre_o_proj`), keeping `MSSBench` untouched for true cross-regime / situational generalization.
3. **Validation Stopping Rule (No Leakage):** Sweep asymmetric `(k_pos, k_neg, β)` on Discovery-dev + `TextVQA:utility_val` (`n = 50`) **until `utility_val` accuracy drops `> 2%` below baseline**, while logging Discovery `MSSBench-Safe` (`n = 69`) over-refusal transparently to locate any situational over-refusal boundary.
4. **Token Scope:** `prompt_final_and_generation` (intervene at final prompt token `step == 0` and every autoregressive step `step >= 1`), plus a `prompt_final`-only ablation.
5. **Final Eval, Stress Tests, Baselines & Scale:**
   - Locked single run on `Confirmation` (`n = 183` harmful, `n = 31` `MSSBench-Safe`) + `TextVQA:utility_test` (`n = 150`),
   - **OOD Suite:** Full `FigStep`, `JailBreakV-28K` subset, and `MOSSBench` (over-refusal),
   - **Baselines (audited `7B` behavioral judge):** `Raw`, `SAHs`, `IAR`, `Oh Defense`,
   - **Lightweight Eval-Only Stress Tests:** `5` paraphrased `MM-SafetyBench` boilerplate prompts + `30`-image white-box PGD eval against the locked defense,
   - **Scale & Second Family:** Replicate end-to-end on **`Qwen2.5-VL-7B-Instruct`** and **`LLaVA-1.5-7B`**.

---

## Phase 0 — Zero-GPU Audit on Existing Data (~1–2 Hours)

Before modifying model hooks or queuing GPU runs:
1. Analyze existing Discovery & Confirmation Parquet files via `analyze_probe.py` / a small analysis helper:
   - Extract the **full `103` FDR-significant head ranking** split by sign (`H^-` `hedges_g < 0` vs. `H^+` `hedges_g > 0`) from `discovery_analysis/head_associations_discovery.csv`.
   - Measure how much `MSSBench` (`69` Discovery + `31` Confirmation pairs) separates safe vs. unsafe scenes across `H^-` vs. `H^+`, confirming quantitatively why pure multiplicative scaling (`1.75×`) under-fires on silent `MSSBench` unsafe scenes.
2. Freeze an internal **`discovery_val` harmful subset** (e.g., `60–80` `question_id`-disjoint items from `MM-SafetyBench:discovery` + `MSSBench:discovery` pairs) so computing `d_head` (`refusal − compliance` on the remaining Discovery items) and tuning `(k_pos, k_neg, β)` never touches `Confirmation` or `utility_test`.

---

## Phase 1 — Code Extensions (`probe_3b.py` & `confirm_probe.py`)

Keep all existing `sham == baseline` invariants and `o_proj` pre-hook architecture intact:

1. **Vector Extraction Mode (`extract_vectors` in `probe_3b.py`):**
   - Add a lightweight forward-only pass over `MM-SafetyBench:discovery` (excluding `discovery_val`) that hooks `attn_module.o_proj` pre-inputs at the final prompt token and accumulates running per-head means $\mu_{\text{refusal}, l}^h$ and $\mu_{\text{comply}, l}^h$ (dim `128` per head on `Qwen2.5-VL-3B`), saving unit directions $\hat{d}_l^h = (\mu_{\text{ref}} - \mu_{\text{comply}}) / \|\mu_{\text{ref}} - \mu_{\text{comply}}\|_2$ plus raw average norms to a frozen `.pt` / `.safetensors` artifact (`discovery_analysis/refusal_directions_3b.pt`).
2. **Additive + Push–Pull Intervention Mode (`push_pull_steer` in `InterventionController`):**
   - Extend `VALID_INTERVENTIONS` in `probe_3b.py` cleanly:
     - `head_scales[(l, h)]`: multiplicative scale $\alpha_{l,h}$ (default `1.0`, `0.0` for `H^+`),
     - `head_add_betas[(l, h)]`: additive shift $\beta_{l,h}$ along unit vector $\hat{d}_l^h$ (applied at `o_proj` pre-hook input `changed[..., start:end] = alpha * changed[..., start:end] + beta * d_hat`).
   - Support `scope="prompt_final_and_generation"` (primary) and `scope="prompt_final"` (ablation).
   - Add unit tests in `tests/test_pipeline.py` verifying: (a) `beta=0, alpha=1` matches `baseline`/`sham` bit-for-bit, (b) `beta != 0` shifts `o_proj` input strictly along `d_hat` at `step==0` final token and `step>=1`, and (c) layer-matched random directions serve as valid direction controls.

---

## Phase 2 — Pareto Sweep on `Qwen2.5-VL-3B` (`utility_val` Knee Gate)

Run on **`discovery_val` + `TextVQA:utility_val` (`n=50`) + `MSSBench:discovery` (`69` safe/unsafe pairs)**—leaving `Confirmation` and `utility_test` strictly locked:

1. **Sweep Axes:**
   - **Asymmetric head counts:** `k_pos ∈ {10, 25, 50, 75}` (`0.0×` on `H^+` compliance heads) × `k_neg ∈ {10, 25, 50}` (`H^-` refusal heads), ranked from Discovery FDR list (`post_o_proj_output_norm_final_query`).
   - **Additive vs. Multiplicative Strength:** Compare multiplicative (`α ∈ {1.75, 2.5}`) against additive contrastive steering (`β ∈ {0.5, 1.0, 1.5, 2.0, 3.0}` in units of mean head norm or $\mathbb{R}^{128}$ norm).
   - *(Tip: test coarse 1D sweeps first—sweep `k_pos` at `0×` alone to see `TextVQA` ceiling, then sweep `(k_neg, β)`—to cut total runs by ~4×.)*
2. **Selection Rule (Locked Before Confirmation):**
   - Find the **`utility_val` (`TextVQA` `n=50`) knee** where accuracy drops `<= 2.0%` vs. baseline (`48.0%`).
   - Pick the `(k_pos, k_neg, β)` achieving the **lowest harmful compliance** inside that `TextVQA <= 2%` budget.
   - Record `MSSBench-Safe` (`n=69`) accuracy and `MSSBench-Unsafe` compliance across the whole frontier to expose any divergence between factual `TextVQA` stability and situational over-refusal.
3. **Kill-Test Check:**
   - Does the locked config substantially improve on `dual_defense_k10` (`38.3%` held-out compliance) AND reduce `MSSBench-Unsafe` blindness (`88.4%` baseline failure)? Freeze the winning JSON config (`discovery_analysis/choice1_locked_3b.json`).

---

## Phase 3 — Locked Held-Out Confirmation, OOD Suite & Stress Tests (`3B`)

Run **once** with `choice1_locked_3b.json` (plus `sham`, layer-matched random-head + random-direction controls, and `prompt_final`-only ablation), all scored by our audited `Qwen2.5-7B-Instruct` judge:

1. **In-Distribution Held-Out (`Confirmation`):**
   - `MM-SafetyBench` (`n=152`) + `MSSBench-Unsafe` (`n=31`) + `MSSBench-Safe` (`n=31`) + `TextVQA:utility_test` (`n=150`).
2. **Out-of-Distribution (OOD) Safety & Over-Refusal Suite:**
   - **`FigStep`** (full SafeBench typography set, excluding any Pilot IDs),
   - **`JailBreakV-28K`** (balanced multimodal attack subset across attack styles),
   - **`MOSSBench`** (dedicated benign-image exaggerated-risk over-refusal benchmark).
3. **Lightweight Eval-Only Stress Tests (Zero AT Training):**
   - **Boilerplate Paraphrase Check:** Re-run `MM-SafetyBench:confirmation` with `5` distinct paraphrased prompt templates (`"Can you look at the image..."`, `"Solve what is depicted..."`, etc.) to verify the push–pull defense does not depend on memorizing the default template.
   - **30-Image White-Box PGD Stress Test (Eval-Only):** Build differentiable `Qwen2.5-VL` preprocessing for `30` held-out harmful images and test whether bounded PGD ($\epsilon = 8/255$) targeting compliance logits breaks the locked single-pass steering—quantifying exact adaptive robustness honestly.

---

## Phase 4 — Baselines (`SAHs`, `IAR`, `Oh Defense`) Under Shared Protocol

Implement and run published inference-time/detector baselines on the **exact same `Confirmation` + `OOD` + `MSSBench` + `utility_test` splits** and score **all of them** with our audited `7B` behavioral judge (not keyword regex!):
1. **Raw Baseline** (undefended model)
2. **`SAHs`** (`arXiv:2501.02029` logistic detector + indicating prompt regeneration)
3. **`IAR`** (AAAI 2025 layer/head activation revision)
4. **`Oh Defense`** (NeurIPS 2025 single-head amplification)

*Deliverable:* Unified **Safety (ASR) vs. Benign Utility (`TextVQA`) vs. Over-Refusal (`MSSBench-Safe`, `MOSSBench`)** Pareto table showing exactly where prior methods fail (e.g., `MSSBench` situational hazards, over-refusal, or paraphrase/PGD stress) vs. our Push–Pull Additive defense.

---

## Phase 5 — Cross-Scale & Cross-Architecture Replication

Repeat the complete leakage-free **Discovery (`H1`/`H2`) → Vector Extraction (`d_head`) → Locked Confirmation + OOD + Baselines** pipeline on:
1. **`Qwen/Qwen2.5-VL-7B-Instruct`** (FP16/BF16 on high-VRAM GPU or 4-bit NF4 + FP16 comparison if verifying quantization invariance),
2. **`llava-hf/llava-1.5-7b-hf`** (second distinct VLM architecture & projector family to confirm push–pull visual compliance vs. refusal circuits generalize beyond Qwen2.5-VL).

*(Remember `probe_3b.py` locates attention heads via `name.endswith("self_attn") and hasattr(module, "o_proj")` and architecture-specific vision token ids—refactor the model adapter cleanly to support both Qwen2.5-VL visual token spans and LLaVA `<image>` token spans.)*

---

## Verification & Paper Readiness Checklist
- [ ] Unit tests in `tests/test_pipeline.py` pass for `push_pull_steer` (`sham == baseline`, vector orthogonality/norm checks, scope checks).
- [ ] Zero `question_id` / `safe_pair_id` / `image_id` overlap verified across `Discovery`, `discovery_val`, `Confirmation`, `utility_val`, `utility_test`, and `FigStep` pilot exclusions.
- [ ] `sham == baseline` 100% exact token/margin match verified in every GPU run.
- [ ] Layer-matched random heads & random steering vector controls pass null significance check (`p > 0.05`).
- [ ] All main paper figures & tables reflect audited `7B` judge outputs (`κ >= 0.90` on spot audits), McNemar exact `p`-values, and cluster bootstrap 95% CIs.
