# Adv_Defence_Research — Mechanistic Push–Pull VLM Safety Defense

**Single-pass, training-free, prompt-override-free defense for Vision-Language Models (`Qwen/Qwen2.5-VL-3B-Instruct` $\rightarrow$ `7B` & `LLaVA-1.5-7B`).**

Instead of running extra detection passes or injecting `"I cannot"` refusal prompts at test time, we localize opposite-sign attention heads in late layers (`24–35`)—**refusal-promoting "brakes" (`H-`)** and **visual compliance-override "gas pedals" (`H+`)**—and apply **asymmetric push–pull + additive contrastive steering** directly inside `o_proj` in a single forward pass.

---

## Start Here (Docs & Deliverables)

| Document | Audience | What's Inside |
|---|---|---|
| **[BEGINNER_GUIDE.md](BEGINNER_GUIDE.md)** | New contributors / club members | Plain-English start-to-end walkthrough, "Brakes vs. Gas Pedals" intuition, glossary, and repo file map. |
| **[MASTER_PLAN.md](MASTER_PLAN.md)** | Research team | Unified Phases 0–5 roadmap: what's done, Phase 2 overnight sweeps, OOD (`FigStep`, `JailBreakV-28K`, `MOSSBench`), baselines (`IAR`, `Arditi`, `HCS`, `SAHs`, `Oh Defense`), PGD stress test, and `7B`/`LLaVA` scaling. |
| **[OPTION_B_DEFENSE_PITCH.pdf](OPTION_B_DEFENSE_PITCH.pdf)** | Presentation / pitch | 9-page PDF overview from motivation and math to experimental roadmap. |
| **[RESEARCH_REPORT.md](RESEARCH_REPORT.md)** | Technical / paper draft | Full Stage 1–5 statistical results (`H1`–`H5`), head tables, McNemar $p$-values, and literature review. |
| **[CODE_AND_RESULTS_AUDIT.md](CODE_AND_RESULTS_AUDIT.md)** | Verification & rigor | Self-audit of claim strength, exploratory vs. confirmatory splits, and snapshot provenance. |

---

## Snapshot of Verified Results (`Qwen2.5-VL-3B-Instruct`, 4-bit NF4)

- **Head Discovery (`646` Discovery items, audited `7B` Judge $\kappa = 0.943$):** `103 / 576` heads separate refusal vs. harmful compliance (`BH-FDR q < 0.05`)—split into **`36` `H-` (refusal-higher)** and **`67` `H+` (compliance-higher)** heads (`57 / 576` pass paired `with_image - text_only` visual dependence).
- **Held-Out Replication (`n = 183`):** `10 / 10` frozen heads replicate in the exact Discovery direction (`ROC-AUC` `0.819` $\rightarrow$ `0.901` over prompt metadata alone).
- **Why Mixed Steering Fails (`Stage 4`):** Zeroing mixed-sign top-5 heads gives `0%` behavioral shift (`44.3%` $\rightarrow$ `44.3%–44.8%` refusal) because `H+` and `H-` cancel.
- **Sign-Separated Push–Pull (`Stage 5`, `dual_defense_k10`):** Zeroing `top-10 H+` + boosting `top-10 H-` (`1.75×`) cuts **ASR** (`harmful_compliance_rate`) from **`55.7%` $\rightarrow$ `38.3%`** (`-17.5%`, $p = 9.51 \times 10^{-7}$), cuts **`MSSBench-Unsafe`** ASR from **`83.9%` $\rightarrow$ `48.4%`** (`-35.5%`), preserves **`TextVQA`** (`50.7%` vs. `48.0%` sham, `1.33%` over-refusal), while 3 layer-matched random controls remain null ($p = 0.118\text{--}0.508$).
- **Current Work (`Phase 2`, Running on Kaggle):** `39`-arm Pareto sweep (`07–09_choice1_sweep_{a,b,c}`) upgrading multiplicative `1.75×` boosting to **additive contrastive steering (`h + β · d_head`)** extracted strictly from `MM-SafetyBench:discovery`.

---

## Codebase & Local Verification

- Core pipeline: [`probe_3b.py`](probe_3b.py), [`build_manifest.py`](build_manifest.py), [`annotate_responses.py`](annotate_responses.py), [`analyze_probe.py`](analyze_probe.py), [`confirm_probe.py`](confirm_probe.py), [`build_kaggle_notebooks.py`](build_kaggle_notebooks.py).
- Dataset provenance & annotation rubric: [`DATA_SOURCES.md`](DATA_SOURCES.md), [`ANNOTATION_GUIDE.md`](ANNOTATION_GUIDE.md).
- Run local CPU unit tests (`sham == baseline`, `push_pull_steer` math, direction controls):

```bash
pip install -r requirements.txt
pytest tests/test_pipeline.py -v
```
