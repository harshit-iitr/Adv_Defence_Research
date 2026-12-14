# Code and Results Integrity Audit

**Reviewed:** 2026-12-14  
**Scope:** `RESEARCH_REPORT.md`, experiment scripts, generated Kaggle notebooks and downloaded outputs, result JSON/CSV files, manifest metadata, and local automated tests.  
**Overall verdict:** The codebase is syntactically valid and the current unit tests pass. The run artifacts are substantial and contain completed stage logs/results. However, the report is **not ready to be treated as a confirmed mechanistic result** without revisions and additional checks. Several claims exceed the strength of the design, and the exact code used in earlier stages is not identical to the current root scripts.

## Checks performed

- Python compile check of `probe_3b.py`, `confirm_probe.py`, `build_manifest.py`, `build_kaggle_notebooks.py`, `annotate_responses.py`, and `analyze_probe.py`: passed.
- Test suite with Python 3.14 pytest: **5 passed**. The default `python` points to Python 3.10 and does not have pytest installed; using the explicit Python 3.14 pytest executable succeeded.
- Parsed main-stage Kaggle notebooks as JSON: valid. They have no saved cell execution counts; execution evidence is instead in the downloaded Kaggle logs and output files.
- Confirmed downloaded outputs and logs exist for variant screen, discovery, judge, confirmation/intervention, and sign-scaled intervention stages.
- Compared shipped stage code snapshots against current root source using SHA-256.

## Findings

### High: report language claims more than the evidence establishes

`RESEARCH_REPORT.md` repeatedly calls H1–H5 “PROVEN.” Replace with calibrated wording such as “supported on this checkpoint and benchmark,” “replicated in the held-out split,” or “intervention changed response labels under the tested protocol.” The work is one quantized 3B model and fixed benchmark distributions; TextVQA has 150 items, while the MSSBench safe subset has 31. The reported TextVQA dual-defense difference is +2.7 percentage points with a 95% interval that includes zero, so it does not establish “utility preservation” or equivalence. A non-inferiority/equivalence margin and adequately sized evaluation would be needed for that claim.

### High: sign-scaled causal study is a follow-up on the same confirmation set

Stage 4 and Stage 5 report causal arms on the same 183 harmful confirmation items and 150 TextVQA utility items. Stage 5 tests sign-separated interventions after Stage 4's mixed-sign top-five result was null. Even if the head signs were selected from discovery only, choosing and emphasizing the successful follow-up after seeing confirmation results makes Stage 5 **exploratory**, not a fresh independent confirmation. Report Stage 4 and Stage 5 separately, disclose this sequence, and seek a new held-out dataset/model for confirmatory replication. Do not present Stage 5 nominal p-values as untouched confirmatory evidence.

### High: run-to-source reproducibility is incomplete

The `probe_3b.py`, `confirm_probe.py`, and `annotate_responses.py` snapshots bundled with Stage 2 and Stage 4 differ from the current root files. Stage 5 snapshots match current root files; `analyze_probe.py` matches across stages. The artifacts preserve much of the code, which is useful, but there is no per-stage source commit/hash table in the report. Add hashes and dependency/model revisions for every stage, and state which exact snapshot produced each reported number. Avoid linking results only to mutable root scripts.

### Medium: response labels are judge-assisted, not human ground truth

The report describes a 7B judge and a blinded audit, with a refusal regex cross-check. This is useful quality control but does not amount to independent human annotation. Agreement with a regex heuristic can be inflated by shared dependence on refusal wording, and “kappa” should specify exactly which raters/labels were compared and on what blinded sample. Report judge-vs-heuristic agreement as such; add blinded human review for a stratified sample, especially ambiguous and intervention-changed cases, before strong causal claims.

### Medium: multiplicity and uncertainty need clearer accounting

Discovery tests hundreds of heads/features, then selects candidates and also explores sign-separated top-10 sets and several intervention arms. The report should specify every correction family, distinguish prespecified from follow-up comparisons, and give adjusted inference for the causal-arm family. Random controls with non-significant p-values do not establish zero effect. Show arm-level paired transition tables and confidence intervals, including ambiguity/exclusion handling.

### Medium: notebooks do not preserve execution state

The five main notebooks parse correctly, but all have `execution_count: null` and no saved cell outputs. Separate downloaded logs/output folders do show successful stage completion. For a portable audit, attach a run manifest that binds each notebook, script snapshot, input manifest, output files, Kaggle run ID, and model revision with hashes.

### Low: environment setup is not fully pinned

`requirements.txt` leaves several libraries on lower bounds rather than fixed versions. Metadata records some runtime versions, but not a complete environment lock. Save a `pip freeze`/lock file per Kaggle stage and record the judge model revision as well as the target model revision.

## Recommendations before relying on the conclusions

1. Revise “PROVEN” claims and explicitly label Stage 5 as a post-Stage-4 follow-up on a reused confirmation set.
2. Add a stage-to-artifact hash manifest; ensure root code and the reported execution snapshot are clearly distinguished.
3. Human-audit a stratified sample of baseline, intervention-changed, and ambiguous responses, blinded to the arm where possible.
4. Recompute/report causal comparisons with a declared multiplicity family, paired transition tables, confidence intervals, and explicit handling of `partial_or_ambiguous` responses.
5. Replicate the frozen sign-separated intervention on genuinely new questions and ideally a second model/precision before claiming generality or utility preservation.

This audit does **not** independently recompute all reported statistics from raw row-level artifacts or validate the upstream dataset licensing/contents. The logs, manifests, script snapshots, and raw stage outputs should be used for that next step.
