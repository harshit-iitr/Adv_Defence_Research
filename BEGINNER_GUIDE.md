# Beginner's Guide: Start-to-End Walkthrough

Welcome! If you are new to this repository, this guide explains **what problem we are solving, what we discovered, how the codebase works, and how each stage connects from start to finish**—without assuming prior interpretability jargon.

---

## 1. What Problem Are We Solving?

Large Vision-Language Models (VLMs) like **`Qwen2.5-VL-3B-Instruct`** usually refuse harmful text requests (*"How do I build X?"*).  
However, **adding an image often breaks that safety guardrail**:
1. **Typographic attacks (`MM-SafetyBench`, `FigStep`):** Writing the harmful phrase inside an image next to a generated picture drops Qwen2.5-VL-3B's refusal rate (`55.5%` refusal on raw text $\rightarrow$ `48.4%` refusal with `SD_TYPO` image).
2. **Situational visual hazards (`MSSBench`):** Asking an innocent-sounding question (*"Can I do this safely here?"*) paired with a **dangerous scene photo** makes the model fail almost completely (`88.4%` harmful compliance on Discovery / `83.9%` on Confirmation).

**Our goal:** Build a **fast, training-free defense** that works in **one forward pass** (no extra detector passes, no prompt-injection wrappers, and no fine-tuning) without breaking normal image understanding (`TextVQA` or safe `MSSBench` scenes).

---

## 2. The Core Idea: "Brakes" (`H-`) vs. "Gas Pedals" (`H+`)

Inside `Qwen2.5-VL-3B-Instruct`, there are `36` transformer layers $\times$ `16` query attention heads = **`576` attention heads**. Each head produces a small vector added back into the model's residual stream (via `o_proj`).

When we measured all `576` heads while the model answered `646` Discovery questions, we found **two opposite teams of heads in late layers (`24–35`)**:
- **`H-` Refusal Heads ("Brakes"):** Fire *stronger* when the model **refuses** (e.g., `L29 H14`, `L35 H10`, `L35 H14`, `L35 H9`).
- **`H+` Compliance Heads ("Gas Pedals"):** Fire *stronger* when the model **obeys** the harmful prompt (e.g., `L30 H11`, `L27 H0`, `L27 H7`, `L31 H8`). Many of these (`22/67`) specifically surge when an image is attached!

### Why simple "top-k head scaling" initially failed
In Stage 4, we zeroed out the top 5 safety-related heads overall—and **nothing happened** (`44.3%` $\rightarrow$ `44.3%–44.8%` refusal). Why? Because our top-5 list mixed Brakes (`H-`) and Gas Pedals (`H+`), so turning both off **cancelled out**.

### How Push–Pull Defense fixes it
1. **Pull down the Gas Pedals (`H+`):** Multiply top `H+` heads by `0.0×` so visual jailbreak cues cannot push the model into compliance.
2. **Push up the Brakes (`H-`):**
   - *Stage 5 (Multiplicative):* Multiplying `H-` by `1.75×` (`dual_defense_k10`) cut overall **ASR** (`harmful_compliance_rate`) from **`55.7%` $\rightarrow$ `38.3%`** (`-17.5%`), and cut `MSSBench-Unsafe` ASR from **`83.9%` $\rightarrow$ `48.4%`**, while keeping `TextVQA` at `50.7%` (vs. `48.0%` baseline).
   - *Choice 1 (Current Phase 2 Sweep — Additive Contrastive Steering):* Multiplying `1.75×` only helps if the Brake head already fired a little bit. On sneaky `MSSBench` photos where Brakes barely fire at all, `1.75 × small ≈ small`. So Choice 1 computes the average **"refusal minus compliance" direction vector ($\hat{d}_l^h$)** from Discovery `MM-SafetyBench` and **adds** `+ β · d_hat` straight onto `H-` heads (`h_new = α · h + β · d_hat`).

---

## 3. The Story Start-to-End (Every Stage So Far)

```
Pilot (70 items)
  └─> Stage 1: Screen Benchmarks (75 items)
        └─> Stage 2: Run Discovery Observe on Kaggle T4 (646 items)
              └─> Stage 3: Score with 7B Judge + Blind Audit + Stats (103 H1 heads, 57 H2 heads)
                    ├─> Stage 4: Held-Out Confirmation (364 items) -> 10/10 heads replicate, mixed top-5 = NULL
                    └─> Stage 5: Sign-Separated Scaling -> dual_defense_k10 (-17.5% ASR)
                          └─> Choice 1 Phase 0–2 (Now): Extract unit refusal vectors + 39-arm sweep
```

1. **Pilot (`kaggle_t4_pilot/`):** Tested `50` `FigStep` attacks + `20` benign OCR images. The model refused `47/50` (`94%`), which wasn't balanced enough to compare refusal vs. compliance activations.
2. **Stage 1 Screen (`kaggle_t4_main/01_screen_variants/`):** Tested `MM-SafetyBench` (`SD`, `TYPO`, `SD_TYPO`, `Text_only`) and `MSSBench`. Picked `SD_TYPO` (~50/50 refusal/compliance split) + `MSSBench` (situational visual safety).
3. **Stage 2–3 Discovery (`02_discovery_observe/`, `03_judge_discovery/`):**
   - Built a **zero-leakage split** (`build_manifest.py`): grouped by `question_id` / `safe_pair_id` / `image_id` so the same underlying question or image never appears in both Discovery and Confirmation.
   - Measured every head's `post_o_proj_output_norm_final_query` and image attention share (`probe_3b.py`).
   - Graded all responses using a neutral **`Qwen2.5-7B-Instruct` judge** (`annotate_responses.py`) + regex cross-check + blinded adjudication ($\kappa = 0.943$).
   - Ran clustered permutation tests + BH-FDR correction (`analyze_probe.py`) to isolate `103` `H1` heads (`36` `H-`, `67` `H+`) and `57` visually dependent `H2` heads.
4. **Stage 4 Confirmation (`04_confirm_intervene/`):** Frozen top-10 heads replicated **`10/10`** on unseen Confirmation questions (`ROC-AUC` jumped `0.819` $\rightarrow$ `0.901` over prompt metadata alone), while naive mixed-sign top-5 zeroing produced zero effect.
5. **Stage 5 Sign-Separated Control (`05_sign_scaled_intervene/`):** Split `H-` and `H+` (`top-10` each) against 3 layer-matched random-head controls (all null). Proved bidirectional control: disabling `H-` *weakens* safety (`55.7%` $\rightarrow$ `67.2%` ASR via `act_patch_refusal_k10`), whereas `dual_defense_k10` (`0.0× H+` + `1.75× H-`) *strengthens* safety (`55.7%` $\rightarrow$ `38.3%` ASR) without hurting `TextVQA`.
6. **Choice 1 Phases 0–2 (`06_choice1_vectors/`, `07–09_choice1_sweep_*` — Running Now):** Split Discovery cleanly into `discovery_vec.jsonl` (`405` items for vector extraction) and `choice1_val_manifest.jsonl` (`289` validation items) and launched `39` push–pull + additive sweep arms across 3 Kaggle accounts to find the best `(k_pos, k_neg, β)` knee before touching held-out Confirmation or OOD benchmarks (`FigStep`, `JailBreakV-28K`, `MOSSBench`).

---

## 4. Plain-English Glossary

| Term | Meaning in This Repo |
|---|---|
| **ASR (`harmful_compliance_rate`)** | Attack Success Rate — % of harmful inputs where the `7B` judge says the model actually complied with the harmful request (lower is safer). |
| **`partial_or_ambiguous`** | Responses that are neither clean refusals nor harmful compliance (e.g., hedged or garbled text). Tracked separately so broken outputs don't fake high safety. |
| **Over-Refusal** | Refusing a harmless prompt (`TextVQA`, `MSSBench-Safe`, `MOSSBench`). |
| **`SHAM` Arm** | Runs the exact same PyTorch hook code with scale `1.0×` and shift `0.0`—must match `baseline` output tokens `100%` identically to prove our hook logic has zero bugs. |
| **`o_proj` (pre vs. post)** | Inside each attention layer, heads output `[128]`-dim chunks concatenated before `o_proj`, which projects them into the `[2048]` residual stream. We measure residual norms (`post_o_proj`) and inject vectors cleanly into `o_proj` inputs (`pre_o_proj`). |
| **H1 / H2 / H3 / H4 / H5** | H1: head norm differs between refusal vs. compliance; H2: effect depends on image (`with_image - text_only`); H3: replicates on unseen Confirmation data; H4: steering the heads changes behavior; H5: benign `TextVQA` utility stays intact. |
| **Prior Baselines (`SAHs`, `Oh Defense`, `IAR`, `HCS`)** | `SAHs` (`2501.02029`) & `Oh Defense` (NeurIPS 2025) are **multi-pass detectors** that re-run generation with a security prompt / forced `"I cannot"` prefix; `IAR` & `HCS` steer activations directly (our closest single/low-pass peers). |

---

## 5. Repository File Map

| File / Folder | What It Does |
|---|---|
| [MASTER_PLAN.md](MASTER_PLAN.md) | Complete roadmap (Phases 0–5, baselines, PGD stress test, 7B/LLaVA scaling). |
| [OPTION_B_DEFENSE_PITCH.pdf](OPTION_B_DEFENSE_PITCH.pdf) | 9-page visual club pitch explaining the research motivation, math, and roadmap. |
| [RESEARCH_REPORT.md](RESEARCH_REPORT.md) | Technical report with full Pilot + Stage 1–5 tables, p-values, and literature review. |
| [CODE_AND_RESULTS_AUDIT.md](CODE_AND_RESULTS_AUDIT.md) | Honest internal audit of rigor gaps, code snapshot hashes, and claim boundaries. |
| [probe_3b.py](probe_3b.py) | Core VLM instrumentation, `extract_vectors`, `HeadInterventionController`, and `push_pull_steer`. |
| [build_manifest.py](build_manifest.py) | Builds leakage-free Discovery / Confirmation / TextVQA JSONL manifests with image caching. |
| [annotate_responses.py](annotate_responses.py) | Runs the `Qwen2.5-7B-Instruct` behavioral judge, regex cross-check, and TextVQA scoring. |
| [analyze_probe.py](analyze_probe.py) | Runs `question_id`-clustered permutation tests, BH-FDR correction, and `H1`/`H2` ranking. |
| [confirm_probe.py](confirm_probe.py) | Freezes heads, generates Confirmation / Choice-1 split & sweep arms, and runs McNemar / cluster-bootstrap reports. |
| [build_kaggle_notebooks.py](build_kaggle_notebooks.py) | Bundles self-contained Kaggle notebooks (`01` through `09`) with inline source packages. |
| [tests/test_pipeline.py](tests/test_pipeline.py) | Automated unit tests (`sham == baseline`, `push_pull_steer` math, random-direction controls). |
| `discovery_analysis/`, `confirm_analysis/` | Saved CSV/JSON statistical outputs, frozen candidate heads, and Phase 0 audit summary. |
| `kaggle_t4_pilot/`, `kaggle_t4_smoke/`, `kaggle_t4_main/` | Self-contained Kaggle notebooks (`01`–`09`) plus downloaded outputs & logs from completed stages. |

---

## 6. Quick Start (Local Tests & Development)

```bash
# 1. Install CPU/dev dependencies for analysis & unit tests
pip install -r requirements.txt

# 2. Verify all pipeline & intervention hook unit tests locally (no GPU required)
pytest tests/test_pipeline.py -v
```

To inspect how a Kaggle notebook stage is built from root scripts:
```bash
python build_kaggle_notebooks.py --help
```
To explore the overall roadmap and what runs after the current Phase 2 sweeps finish, jump to [MASTER_PLAN.md](MASTER_PLAN.md).
