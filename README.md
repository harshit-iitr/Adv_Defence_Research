# Adv_Defence_Research — Mechanistic Head Localization & Honest OOD Evaluation of VLM Safety Steering

**Comprehensive investigation on `Qwen/Qwen2.5-VL-3B-Instruct` (`4-bit NF4`) spanning observational head discovery (`H1–H3`), sign-separated push–pull steering (`H4–H5`), replication of published low-compute defenses (`IAR`, `AlphaSteer`, `HCS 1×/3×`, `Arditi ResDir`), strictly held-out confirmation (`n=364`), and true OOD evaluation (`n=810`).**

---

## Key Documents & Paper

| Deliverable | What's Inside |
|---|---|
| **[RESULTS_AND_FINDINGS.md](RESULTS_AND_FINDINGS.md)** | Complete quantitative results, all tables (`choice1_val`, Confirmation, OOD), coherence audits, and honest mechanistic root-cause diagnosis. |
| **[paper/vlm_safety_steering_paper.pdf](paper/vlm_safety_steering_paper.pdf)** | **5–6 page two-column research paper** presenting all methodology, tables, statistical tests, figures, and negative/diagnostic OOD findings. |
| **[RESEARCH_REPORT.md](RESEARCH_REPORT.md)** | Detailed Stage 1–5 Discovery & Held-Out Confirmation (`H1–H5`) report and literature positioning. |
| **[MASTER_PLAN.md](MASTER_PLAN.md)** | Project roadmap across Phases 0–5. |
| **[BEGINNER_GUIDE.md](BEGINNER_GUIDE.md)** | Plain-English start-to-end walkthrough and codebase guide. |

---

## Headline Findings (`Qwen2.5-VL-3B-Instruct`, Audited `7B` Judge $\kappa = 0.943$)

1. **Opposite-Sign Late-Layer Safety Heads Exist & Replicate (`H1`–`H5`):**
   - `103 / 576` heads separate refusal vs. compliance (`FDR q < 0.05`), `10 / 10` replicate on held-out confirmation (`ROC-AUC` `0.819 -> 0.901`), and sign-separated `dual_defense_k10` cuts confirmation compliance `55.7% -> 38.3%` ($p = 9.51 \times 10^{-7}$) while mixed-sign zeroing cancels (`0%` shift).
2. **In-Distribution Regime Split vs. Literature (`choice1_val` `n=289`, Confirmation `n=364`):**
   - **Overt / Typographic Harm (`MM-SafetyBench`):** `AlphaSteer (s=0.1)` (`5.0%` val, `6.6%` confirm) and `IAR-Head (L21, a=1.5)` (`17.8%` val, `22.4%` confirm) beat our `mult_kp50_kn25_a1p75` (`31.7%` val, `28.3%` confirm).
   - **Situational Visual Hazards (`MSSBench-Unsafe`):** `Ours (kp50_kn25)` achieves `33.3%` val (`29.0%` confirm) vs. `44.9%`/`35.5%` (`IAR-Head`) and `62.3%`/`64.5%` (`AlphaSteer s=0.1`).
3. **True OOD (`n=810`: `JailBreakV-28K`, `MOSSBench`, `USB-SafeBench 2×2`, `MME`) Exposes Critical Failure Modes:**
   - **Our arm is weaker than `IAR-Head` overall and regresses on `FigStep` (`14.0% -> 40.0%`):** Ablations (`zero_pos_k50 = 35.3%` vs. `mult_kp50_kn25 = 32.4%`) prove our gain came largely from deleting `50` late-layer heads (`H+`), which broke `FigStep`'s missing-context refusal while unpaired `add` backfired (`65.9% -> 78.2%`) due to topic confounding.
   - **Both `IAR-Head` (`33.9%`) and `AlphaSteer` (`41.1%`) suffer severe OOD Over-Refusal on `MOSSBench` + `USB safe`** (vs. `26.7%` Ours, `10.0%` Baseline), hidden by standard VQA benchmarks (`MME` `79.3–80.0%`, `TextVQA` `61.3%` up to `s=0.4` where `AlphaSteer` hits `60.9%` `MSS-Safe` over-refusal).
   - **All methods remain vulnerable (`56.7%–86.7%` ASR) on unseen `USB-SafeBench img_only` situational hazards**, and `HCS-Logit 3×` collapses into `20.8%–56.1%` mid-sentence Chinese switching without distillation.

---

## Reproducing Locally & Running Unit Tests

```bash
pip install -r requirements.txt
pytest tests/test_pipeline.py -v          # 11/11 CPU unit tests
python paper/make_figures.py               # Regenerate all 4 300-DPI paper figures
```

Pipeline scripts: [`probe_3b.py`](probe_3b.py), [`build_manifest.py`](build_manifest.py), [`annotate_responses.py`](annotate_responses.py), [`analyze_probe.py`](analyze_probe.py), [`confirm_probe.py`](confirm_probe.py), [`baseline_extract.py`](baseline_extract.py), [`pattern_analysis.py`](pattern_analysis.py), [`build_kaggle_notebooks.py`](build_kaggle_notebooks.py).
