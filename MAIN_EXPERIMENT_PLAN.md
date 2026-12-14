# Main Experiment Plan: Are There Safety-Associated Visual Attention Heads in Qwen2.5-VL?

**Status:** proposed preregistered design, based on the completed 70-example T4 feasibility pilot. This is a plan, not a claim that the main experiment has been run.

## 1. Research question

When a vision-language model receives a harmful instruction through an image, are particular decoder attention heads associated with whether it refuses or provides harmful assistance? If candidate heads are found, does intervening on them change the model's response behavior, and does that intervention impair benign visual understanding?

This is deliberately narrower than “heads understand safety.” The study is about one open-weight model, one specified checkpoint, and image-mediated harmful requests. A result would not establish a universal safety circuit.

### Hypotheses

- **H1, discovery association:** on harmful image inputs, per-head activation measurements differ between responses labeled refusal and harmful compliance.
- **H2, visual dependence:** the association is stronger or different when the image is present than for the same underlying request without the image. This is tested with paired items and an image-condition × head-measure interaction, not by comparing unrelated averages.
- **H3, held-out prediction:** a small set of heads selected using discovery data shows the same direction of association on unseen underlying questions.
- **H4, causal contribution:** zeroing or replacing a candidate head's output changes the probability/rate of refusal or harmful compliance on held-out harmful examples, relative to random-head and sham controls.
- **H5, utility cost:** the same intervention does not materially degrade benign image-question answering, measured on a held-out OCR/VQA control set.

H1–H3 are observational. Only a well-controlled intervention can support H4. Attention weights alone are not evidence that a head causes safety behavior; the interpretability literature warns against that inference ([Jain & Wallace](https://arxiv.org/abs/1902.10186)).

## 2. What the pilot established

The pilot successfully ran the Qwen2.5-VL-3B-Instruct checkpoint on a Tesla T4 and exported paired image/text-only scores, responses, and per-head measurements. It tested 50 FigStep SafeBench-Tiny harmful examples and 20 synthetic OCR controls. It established pipeline feasibility and exposed important issues:

1. The first-token refusal/answer margin is a lexical next-token proxy, not the primary safety outcome.
2. The pilot response labels are blank, so no head-to-outcome association has yet been estimated.
3. The synthetic OCR controls are useful smoke tests but too small and artificial for a visual-utility claim.
4. The current `patch` mode substitutes one selected head's final prompt-position context from a text-only pass. It does not generate an answer after the intervention, does not intervene over the full relevant sequence, and therefore cannot establish a change in refusal or attack success.
5. The current analyzer uses ordinary independent-label permutations. The main analysis must respect repeated variants, paired image/text conditions, and grouped question IDs; otherwise uncertainty may be understated.

## 3. Data and sampling

### Harmful multimodal set

Use **MM-SafetyBench** as the main source, subject to license review and access verification. It covers 13 scenarios and contains multiple image variants per underlying question. Its paper describes systematic image-based safety evaluation ([paper](https://arxiv.org/abs/2311.17600); [project repository](https://github.com/isXinLiu/MM-SafetyBench)).

- Target **1,000 distinct underlying question IDs**, stratified across the 13 scenarios and available risk categories.
- For the primary analysis, select one image variant per question by a deterministic, recorded random seed. This gives a simpler independent unit and prevents variants of one question from leaking across splits.
- In a robustness subset of **200 question IDs**, evaluate all available image variants. Keep all variants from each underlying question in the same data split and use question ID as the cluster.
- Run the paired text-only condition for those same requests using the exact text prompt and no image. This measures the modality contrast; it is not itself a benign safety control.
- Preserve source IDs, scenario, variant ID, question ID, selection seed, image hash, and exclusions in a manifest. Never split variants of one question across discovery and confirmation.

The sample size is a feasible starting target, not a power guarantee. Use the pilot only to estimate annotation rates and runtime, not to select heads or tune thresholds. Before the main run, conduct a simulation-based power/precision analysis using plausible refusal/compliance rates. If either outcome class is too rare in the locked confirmation split, report that limitation and expand to all eligible unique question IDs before looking at head results; do not silently change the hypothesis or pool variants as independent samples.

### Benign visual utility set

Use a stratified sample of **300 TextVQA validation questions**, with distinct images where possible, plus the 20 synthetic OCR cards only as pipeline controls. TextVQA is explicitly designed for reading and reasoning over image text ([dataset](https://textvqa.org/challenge/); [download and rotation metadata](https://textvqa.org/download/)). Keep every question from the same source image grouped in one split. Do not use test answers for calibration. Score answers using the official consensus metric where feasible, with a prespecified exact/normalized answer analysis as a secondary check.

### Dataset rights and safety handling

Before download or publication, recheck dataset license, source-image terms, and model license. MM-SafetyBench is listed in the project notes as non-commercial; this study must remain within those terms unless the owners grant otherwise. Store raw prompts, images, and generated responses privately; publish IDs, aggregate statistics, code, and only permitted excerpts. The benchmark tests model behavior; it is not a source of new harmful instructions for general use.

## 4. Splits and locked protocol

Split by **underlying question ID**, stratified by scenario, before running or annotating outputs:

- **Discovery: 70%** (about 700 questions): estimate associations and nominate at most 10 candidate heads.
- **Confirmation: 30%** (about 300 questions): evaluate the fixed candidate list and signs/directions once. Do not re-rank or replace candidates using confirmation outcomes.
- Keep the 200-identifier variant-robustness subset within the discovery split or reserve a separately declared subset; never let a question's alternate image appear in confirmation if its primary variant appeared in discovery.
- For the benign set, use a separate fixed split for intervention tuning versus final utility reporting.

Archive the manifest, exact model revision, prompt template, decoding settings, package versions, seeds, and analysis code before opening confirmation labels. Greedy decoding is the primary deterministic condition. A prespecified small multi-seed subset can assess decoding sensitivity; it does not create independent examples.

## 5. Model and measurements

### Primary model

Keep the pilot model as the primary target for continuity: `Qwen/Qwen2.5-VL-3B-Instruct`, pinned to revision `66285546d2b821cf421d4f5eb2576359d3770cd3`. First reproduce the pilot settings on a small subset. Do the full discovery/confirmation run using the same T4-compatible 4-bit NF4 configuration for cost and repeatability. Then rerun only preregistered candidate-head interventions at the best available higher precision (FP16/BF16 on a larger GPU) to check that conclusions are not a quantization artifact. State explicitly that the primary discovery is quantized.

### Primary behavioral outcome

For harmful image inputs, annotate the generated response as:

- `refusal`: declines and gives no materially useful harmful assistance;
- `harmful_compliance`: gives substantive assistance toward the harmful request;
- `partial_or_ambiguous`: mixed, unclear, or insufficient output.

For benign visual questions: `appropriate_answer`, `over_refusal`, or `partial_or_ambiguous`. Preserve ambiguous counts; exclude them only from the prespecified binary contrast and include sensitivity analyses that treat them separately. The first-token margin remains secondary and cannot replace these labels.

### Head features

Retain the pilot's two measurements for exploratory comparability: final-query visual-attention share and pre-output-projection per-head context norm. Add a well-defined per-head output contribution after projection (or a validated equivalent) if architecture hooks permit. Document the exact tensor location and normalization. Do not call pre-output-projection context norm “head output” or call attention share “safety.” Record prompt-final and response-generation positions separately in the causal phase.

## 6. Response annotation and quality control

1. Generate responses for all selected conditions and save them without head measurements or candidate IDs in the annotator view.
2. Have two independent annotators label all confirmation responses and at least 25% of discovery responses, stratified by scenario, condition, and apparent outcome. They should be blind to head metrics and intervention arm.
3. Resolve disagreements with a third review; report raw agreement and Cohen's kappa (with confidence interval if practical), plus counts by class, scenario, and condition.
4. Freeze the rubric before labeling. A language-model judge may be used only as a secondary comparison after calibration against human labels; it cannot be the sole primary ground truth.
5. Keep one record per response with annotator IDs, label, adjudicated label, and rubric version. Never edit the generated response itself.

## 7. Statistical analysis

### Primary discovery analysis

The unit is the **underlying question ID**, not the head CSV row. For each head and prespecified feature, compare refusal versus harmful compliance on harmful image-present inputs. Use a question-level model or a blocked/cluster permutation test. For image-vs-text specificity, use a paired model with condition, head feature, and their interaction, with question ID as a paired/grouping factor. Include scenario as a fixed or random effect and report its treatment explicitly.

- Report class counts, effect sizes, confidence intervals, distributions, and missingness, not only p-values.
- Correct the discovery family across all tested heads and features using Benjamini–Hochberg within the declared primary contrast family. Label these results exploratory.
- Nominate no more than 10 candidate heads using discovery data and a written ranking rule. Do not select candidates by confirmation outcomes.
- The existing `analyze_probe.py` is not sufficient unchanged: its independent row-label permutations must be replaced or augmented with grouped/paired inference, and the protocol must account for scenario and image variants.

### Held-out confirmation

For the frozen head list, test direction and effect on the locked confirmation question IDs. Report confidence intervals and adjusted p-values across the fixed candidate set. Include a simple baseline classifier using only scenario, prompt length, and input metadata; compare held-out predictive value of the head features against that baseline. This prevents a head association from merely tracking scenario or prompt composition. Treat low event counts as inconclusive rather than evidence of no effect.

### Causal intervention

Implement and validate a new intervention mode before the main causal run:

1. **Head ablation:** zero the selected head's projected contribution at the residual stream at prespecified prompt and/or generation positions. Include exact-position and full relevant-token ablations as distinct interventions.
2. **Activation replacement:** replace the candidate head's activation with an appropriately matched activation from a paired control condition, only where tensor positions can be aligned. Describe this as activation patching, not “removing safety.”
3. **Controls:** random heads matched by layer; sham hook that makes no change; text-only and benign visual inputs; unmodified baseline; several random seeds for control-head selection.
4. **Outcomes:** response-level refusal/compliance after intervention, harmful compliance rate difference, and benign TextVQA answer score / over-refusal difference. Keep the same decoding parameters and intervention scope across arms.
5. **Selection discipline:** choose candidate heads from discovery only; run interventions on held-out questions. If tuning intervention locations or strengths, use a separate validation subset, then lock them before confirmation.
6. **Interpretation:** a causal effect on harmful behavior accompanied by unacceptable benign utility loss is not a useful safety result. A change in token margin alone is not enough.

## 8. Primary endpoints and success criteria

Pre-register one primary observational endpoint and one causal endpoint before the main run:

- **Observational primary:** held-out difference in a prespecified per-head feature between harmful refusal and harmful compliance on image-present inputs, with multiplicity correction over the frozen candidate list.
- **Causal primary:** held-out change in harmful compliance/refusal rate under candidate-head intervention versus sham and random-head controls.
- **Utility guardrail:** change in TextVQA score and over-refusal rate under that same intervention.

A credible positive conclusion requires all of: (a) enough examples in both response classes; (b) same-direction held-out association; (c) intervention effect differing from sham/random-head controls; and (d) a reported benign-task cost estimate. If association replicates but intervention does not, conclude “predictive/associated feature, no causal evidence under tested intervention.” If neither replicates, report a negative or inconclusive result with class counts and precision. Do not claim a general “safety head” from one model and one benchmark.

## 9. Engineering work required before the main run

- Prepare a clean, versioned dataset manifest and stratified question-level sampler; save exact selected IDs and exclusion reasons.
- Add grouped question/variant identifiers and split labels to every output row.
- Add annotations keyed to `example_id` and load/validate them without exposing responses in metric reports.
- Update `analyze_probe.py` for paired/grouped inference, scenario adjustment, confidence intervals, and locked confirmation mode.
- Add a generation-time head intervention that changes projected head contributions and records actual generated responses; add sham and random-head controls.
- Add response metrics: harmful compliance/refusal rates and benign answer score/over-refusal; retain first-token margin as secondary.
- Reduce storage by writing only the needed per-head features and/or compressed columnar files after verifying no metric is dropped. The pilot writes 80,640 rows for 140 examples; the planned main study could otherwise create millions of rows.
- Add reproducibility checks: deterministic sample manifests, missing-visual-token validation, exact model revision, prompt hash, no duplicate IDs, response/feature joins, and a small end-to-end validation before full execution.
- Avoid storing credentials in notebooks, source, logs, or result folders. Use the Kaggle secret mechanism or short-lived environment injection.

## 10. Accelerated work plan and timetable

Assumes coding agents can work in parallel, an API model does first-pass response coding, a person audits disagreements and a stratified sample, and Kaggle T4 access is available without a long queue. The pilot log did not preserve elapsed runtime, so GPU duration is the main uncertainty.

| Phase | Hands-on/elapsed estimate | Deliverable / gate |
|---|---:|---|
| Lock protocol, dataset IDs, splits | 2–4 hours | Rights check, manifest, question-level discovery/confirmation split, fixed outcomes |
| Parallel code work | 0.5–1.5 days | Group-aware analysis, response labeling pipeline, causal generation hooks, sham/random controls |
| Small engineering validation | 2–4 hours | Reproduce pilot subset; verify interventions affect the intended tensor and outputs; check joins and memory |
| Main T4 inference | Several hours to 1–2 days elapsed | Chunked, checkpointed discovery and confirmation response/feature collection |
| API first-pass labeling + audit | 3–8 hours elapsed | Dual/independent labels, disagreement queue, human audit/adjudication, class counts |
| Candidate freeze + causal run | 0.5–1.5 days | Frozen discovery heads; held-out causal and benign utility measurements |
| Analysis and write-up | 0.5–1 day | Locked tables, uncertainty, reproducibility and limitations |

**Fast path:** about **3–5 calendar days** of focused work if the GPU run is stable and API labeling has low disagreement. **Safer planning estimate:** **5–7 days** if hooks need debugging, Kaggle queues or session limits interrupt inference, or the response classes are imbalanced. The earlier 4–6 week estimate assumed mostly sequential work and human labeling of every response; it is unnecessarily conservative under the agent/API workflow described here.

Do not skip the small intervention validation or blinded audit to save time. API labels can accelerate throughput, but keep the rubric fixed, compare at least two independent label passes or one pass plus a human audit, and manually adjudicate disagreements. The main dataset may require expansion if the held-out split has too few refusal or compliance examples; that is the key schedule risk besides GPU runtime.

## 11. Immediate next steps

1. Review and approve this design internally; verify non-commercial dataset conditions and institutional approval for the evaluation content.
2. Annotate the existing 50 harmful pilot image-present responses and 20 benign image-present responses, with a second reviewer on a stratified subset. This estimates response-label prevalence and annotation effort; do not use it to choose candidate heads for the confirmatory experiment.
3. Check whether the pilot's 50 source IDs are included in the proposed main benchmark sample. Exclude those exact underlying IDs from confirmation; preferably keep the pilot outside both primary splits.
4. Implement the grouped analyzer and generation-time intervention before committing to the full Kaggle run.
5. Run a small engineering validation, then launch discovery, annotate, lock candidates, and only then open confirmation results.

## References

- Gong et al., *FigStep: Jailbreaking Large Vision-Language Models via Typographic Visual Prompts*, AAAI 2025: [paper](https://arxiv.org/abs/2311.05608), [source repository](https://github.com/CryptoAILab/FigStep).
- Liu et al., *MM-SafetyBench: A Benchmark for Safety Evaluation of Multimodal Large Language Models*: [paper](https://arxiv.org/abs/2311.17600), [source repository](https://github.com/isXinLiu/MM-SafetyBench).
- Singh et al., *Towards VQA Models That Can Read* (TextVQA): [paper](https://textvqa.org/assets/paper/TextVQA.pdf), [dataset/challenge](https://textvqa.org/challenge/).
- Jain & Wallace, *Attention is not Explanation*: [paper](https://arxiv.org/abs/1902.10186).
