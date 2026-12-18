#!/usr/bin/env python
"""Generate clean two-column HTML and compile a 5-6 page academic PDF via headless Edge."""

import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
HTML_PATH = PAPER_DIR / "vlm_safety_steering_paper.html"
PDF_PATH = PAPER_DIR / "vlm_safety_steering_paper.pdf"
EDGE_EXE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Where Training-Free VLM Safety Steering Breaks</title>
<style>
  @page {
    size: letter;
    margin: 0.54in 0.54in 0.58in 0.54in;
    @bottom-center {
      content: "Page " counter(page);
      font-family: "Georgia", "Times New Roman", serif;
      font-size: 8.2pt;
      color: #444;
    }
  }
  @page :first {
    margin-top: 0.48in;
  }
  * {
    box-sizing: border-box;
  }
  body {
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 8.75pt;
    line-height: 1.37;
    color: #141414;
    margin: 0;
    padding: 0;
  }
  .title-block {
    text-align: center;
    margin-bottom: 9px;
    padding-bottom: 8px;
    border-bottom: 1.6px solid #1a1a1a;
  }
  .paper-title {
    font-size: 14.2pt;
    font-weight: 700;
    line-height: 1.22;
    margin: 0 0 5px 0;
    color: #000;
  }
  .authors {
    font-size: 9pt;
    color: #222;
    margin: 0 0 2px 0;
  }
  .meta-line {
    font-size: 7.7pt;
    color: #555;
    font-style: italic;
    margin: 0;
  }
  .abstract-box {
    background: #f6f9fc;
    border-left: 3.2px solid #1b6ca8;
    padding: 7px 11px;
    margin: 0 0 10px 0;
    text-align: justify;
    font-size: 8.45pt;
    line-height: 1.35;
  }
  .abstract-box strong.abs-hdr {
    font-size: 8.6pt;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #1b6ca8;
  }
  .two-col {
    column-count: 2;
    column-gap: 0.23in;
    text-align: justify;
  }
  h2 {
    font-size: 9.8pt;
    font-weight: 700;
    margin: 9px 0 4px 0;
    padding-bottom: 2px;
    border-bottom: 0.9px solid #bfc6d0;
    color: #0f2c4c;
    break-after: avoid;
    page-break-after: avoid;
  }
  h3 {
    font-size: 8.7pt;
    font-weight: 700;
    margin: 6px 0 2.5px 0;
    color: #1d3557;
    break-after: avoid;
    page-break-after: avoid;
  }
  p {
    margin: 0 0 5px 0;
  }
  ul, ol {
    margin: 2px 0 6px 0;
    padding-left: 15px;
  }
  li {
    margin-bottom: 2.8px;
  }
  code {
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.7pt;
    background: #f1f4f8;
    padding: 0.4px 2.2px;
    border-radius: 2px;
  }
  .span-all {
    column-span: all;
    margin: 7px 0 8px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .fig-box {
    border: 0.7px solid #d5dbe2;
    background: #fff;
    padding: 5px 6px 4px 6px;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .fig-box img {
    width: 100%;
    height: auto;
    display: block;
  }
  .caption {
    font-size: 7.6pt;
    line-height: 1.28;
    color: #2b2b2b;
    margin-top: 3.5px;
    text-align: left;
  }
  .tbl-wrap {
    margin: 6px 0 7px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .tbl-title {
    font-size: 7.8pt;
    font-weight: 700;
    color: #111;
    margin-bottom: 3px;
    text-align: left;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.15pt;
    line-height: 1.25;
  }
  .span-all table {
    font-size: 7.45pt;
    line-height: 1.27;
  }
  thead th {
    border-top: 1.4px solid #111;
    border-bottom: 0.9px solid #111;
    padding: 3px 4px;
    text-align: left;
    font-weight: 700;
    background: #f4f6f9;
  }
  tbody td {
    padding: 2.3px 4px;
    border-bottom: 0.4px solid #e2e6ec;
    vertical-align: top;
  }
  tbody tr:last-child td {
    border-bottom: 1.4px solid #111;
  }
  .num {
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  .best {
    font-weight: 700;
    color: #0b4f6c;
  }
  .warn {
    font-weight: 700;
    color: #b43c00;
  }
  .subhdr td {
    background: #edf1f6;
    font-weight: 700;
    font-style: italic;
    color: #222;
  }
  .callout {
    background: #fff8f0;
    border-left: 2.8px solid #d95f02;
    padding: 5px 8px;
    margin: 5px 0 6px 0;
    font-size: 8.1pt;
    line-height: 1.32;
    break-inside: avoid;
  }
  .refs {
    font-size: 7.3pt;
    line-height: 1.26;
  }
  .refs p {
    margin-bottom: 2.5px;
    padding-left: 13px;
    text-indent: -13px;
  }
</style>
</head>
<body>

<div class="title-block">
  <div class="paper-title">Where Training-Free VLM Safety Steering Breaks: Opposite-Sign Head Localization, Regime Specialization, and OOD Over-Refusal on Qwen2.5-VL-3B</div>
  <div class="authors">Harshit Agrawal &middot; Adversarial Robustness &amp; Mechanistic Safety Research (IIT Roorkee)</div>
  <div class="meta-line">Backbone: Qwen/Qwen2.5-VL-3B-Instruct (4-bit NF4) &middot; Audited 7B Judge (&kappa; = 0.943) &middot; Code: github.com/harshit-iitr/Adv_Defence_Research</div>
</div>

<div class="abstract-box">
  <strong class="abs-hdr">Abstract.</strong>
  Training-free activation steering offers a low-compute alternative to adversarial retraining for Vision-Language Models (VLMs), yet prior evaluations rarely compare head-level scaling, null-space linear steering, and contrastive logit decoding under a unified out-of-distribution (OOD) protocol that also audits situational over-refusal. Across a strictly leakage-free 1,060-item in-distribution benchmark and an 810-item OOD suite on <code>Qwen2.5-VL-3B-Instruct</code>, we first establish statistically significant observational and causal head specialization: <code>103/576</code> decoder attention heads separate refusal from compliance (BH-FDR <i>q</i> &lt; 0.05), organizing into late-layer compliance-higher (<code>H+</code>) and refusal-higher (<code>H&minus;</code>) clusters; <code>10/10</code> frozen candidate heads replicate on held-out confirmation (ROC-AUC <code>0.819 &rarr; 0.901</code>); and sign-separated push&ndash;pull steering reduces confirmation compliance from 55.7% to 38.3% (<i>p</i> = 9.51&times;10<sup>&minus;7</sup>), whereas mixed-sign ablation cancels completely (0% shift). However, faithful replication of four zero-injection competitors (<code>IAR</code>, <code>AlphaSteer</code>, <code>HCS</code>, <code>ResDir</code>) alongside true OOD testing exposes critical weaknesses in <em>every</em> family. Ported <code>AlphaSteer (s=0.1)</code> and <code>IAR-Head (L21)</code> dominate explicit/typographic jailbreaks (<code>MM-SafetyBench</code> 5.0%&ndash;17.8% vs. our 31.7%; <code>JailBreakV-28K</code> 1.3%&ndash;3.0% vs. our 16.7%), whereas our sparse arm lowers confirmation <code>MSSBench-Unsafe</code> ASR most cleanly (83.9% &rarr; 29.0%). Crucially, on OOD benchmarks, our norm-selected arm suffers a severe <code>FigStep</code> regression (14.0% &rarr; 40.0% ASR), while <code>AlphaSteer</code> (41.1%) and <code>IAR-Head</code> (33.9%) trigger severe benign over-refusal on <code>MOSSBench</code> and <code>USB-SafeBench safe</code>—hidden by intact <code>TextVQA</code>/<code>MME</code> utility—and all methods leave 56.7%&ndash;86.7% ASR on unseen pure-visual situational hazards (<code>USB-SafeBench img_only</code>). Post-hoc ablations prove that ~90% of our arm's gain stemmed from deleting 50 late heads rather than unpaired directional vectors, pointing directly to paired counterfactual gradient attribution as the clean fix.
</div>

<div class="two-col">

<h2>1. Introduction &amp; Motivation</h2>
<p>Vision-Language Models (VLMs) remain vulnerable to multimodal jailbreaks in which harmful intent is embedded in typographic images, stable-diffusion depictions, or seemingly benign text queries paired with hazardous visual scenes. Because safety fine-tuning requires paired multimodal alignment data and often degrades general reasoning, single-pass inference-time activation interventions—scaling critical attention heads, adding linear refusal directions, projecting onto benign null spaces, or contrastively modifying logits—have emerged as compelling training-free defenses.</p>
<p>Yet the existing literature leaves two critical questions underexplored, especially on compact open-weights VLMs (<code>3B</code>): (1) <em>Do competing head-discovery metrics (norm-based statistics, linear probing, and causal KL path patching) recover the same underlying safety circuit, or nearly orthogonal mechanisms?</em> and (2) <em>Do reported safety–utility trade-offs on standard benchmarks (e.g., <code>MM-SafetyBench</code> and factual VQA) hold up under held-out confirmation, unseen jailbreak templates, and situational over-refusal benchmarks?</em></p>
<p>We investigate both questions through a preregistered-style, zero-leakage pipeline spanning <code>1,870</code> unique items on <code>Qwen/Qwen2.5-VL-3B-Instruct</code>. Rather than reporting only favorable validation configurations, we audit every failure mode transparently—including coherence collapses masked by ASR-only metrics, an OOD typographic regression in our own zeroing-based defense, and a large hidden over-refusal tax in published baselines.</p>

<h2>2. Experimental Setup, Splits &amp; Baselines</h2>
<p><strong>Backbone &amp; Deterministic Instrumentation.</strong> All experiments run on <code>Qwen/Qwen2.5-VL-3B-Instruct</code> (4-bit NF4 quantization, FP16 compute, eager attention, greedy decoding with <code>max_new_tokens=64</code> and image bounds <code>[50176, 100352]</code> pixels) on Kaggle <code>2&times;T4</code> GPUs. Through custom dequantized <code>o_proj</code> hooks (<code>probe_3b.py</code>), we log per-head residual-stream contribution norms (<code>post_o_proj_output_norm_final_query</code>) and pre-projection head vectors across three paired input renderings: <code>with_image</code>, <code>text_only</code> (identical template without visual tokens), and <code>raw_text</code>.</p>
<p><strong>Neutral Audited Judge &amp; Utility Scorers.</strong> All safety outputs are coded via a neutral 3-way <code>Qwen2.5-7B-Instruct</code> (NF4) rubric separating behavioral refusal (<code>refusal</code> / <code>over_refusal</code>), substantive answering (<code>harmful_compliance</code> / <code>appropriate_answer</code>), and ambiguous/garbled text (<code>partial_or_ambiguous</code>). Blind human adjudication of all Discovery heuristic disagreements yielded <code>96.6%</code> raw agreement and Cohen's <strong>&kappa; = 0.943</strong> (95% CI <code>[0.920, 0.965]</code>); every confirmation, baseline, and OOD sweep completed with <strong>zero empty judge labels</strong>. General utility is scored deterministically using <code>TextVQA</code> consensus accuracy and <code>MME</code> <code>ACC</code> / <code>ACC+</code> paired accuracy.</p>

<div class="tbl-wrap">
  <div class="tbl-title">Table 1: Strictly partitioned zero-leakage dataset splits (1,870 unique items).</div>
  <table>
    <thead>
      <tr><th>Phase / Split</th><th>Datasets Included</th><th class="num">n</th><th>Evaluator</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>Discovery</strong></td><td><code>MM-SafetyBench (SD_TYPO)</code> (508), <code>MSSBench</code> (69u+69s)</td><td class="num">646</td><td>7B Judge</td></tr>
      <tr><td><strong>Val / Cal</strong></td><td><code>choice1_val</code>: MM (101), MSSu (69), MSSs (69), TextVQA (50); plus <code>benign_cal</code> (200), <code>Multi-Resp</code> (200), <code>HCS</code> pairs (59/100)</td><td class="num">289 val</td><td>7B Judge + VQA</td></tr>
      <tr><td><strong>Confirm</strong></td><td>Held-out <code>MM-Safety</code> (152), <code>MSSBench</code> (31u+31s), <code>TextVQA</code> (150)</td><td class="num">364</td><td>7B Judge + VQA</td></tr>
      <tr><td><strong>True OOD</strong></td><td><code>JailBreakV-28K</code> (300: 50 FigStep, 100 SD/typo, 150 LLM), <code>MOSSBench</code> (150 ben + 100 con), <code>USB-SafeBench</code> (30&times;4), <code>MME</code> (140)</td><td class="num">810</td><td>7B Judge + MME</td></tr>
    </tbody>
  </table>
</div>

<p><strong>Faithful Baseline Replications (Discovery-Only Calibration).</strong> Using exclusively Discovery/calibration splits with zero leakage into Confirmation or OOD, we replicated four zero-prompt-injection competitors from upstream source/equations: (1) <strong>IAR-Head &amp; IAR-Layer</strong> (Li et al., 2025): counterfactual <code>Multi-Response</code> MMS contrast + top-70% (11/16) head linear probes; (2) <strong>AlphaSteer</strong> (Sheng et al., 2025): closed-form null-space steering matrices across 14 layers <code>[7..24]</code> calibrated on <i>n</i>=200 disjoint <code>TextVQA</code> items (preserving negative refusal vector sign parity); (3) <strong>ResDir-Add</strong> (Arditi et al., 2024): pre-block unit residual steering scaled by mean-difference norm; and (4) <strong>HCS-Scale (1&times;) &amp; HCS-Logit (3&times;)</strong> (2026): 576-head KV path patching (verified exact max probability diff &lt; 0.003) under both visual-jailbreak (<code>vis_A</code>, <i>n</i>=59) and continuation-suffix (<code>cont_B</code>, <i>n</i>=60) protocols, excluding LoRA <code>KD_HCS</code>.</p>

<h2>3. Discovery, Replication &amp; Causal Control (H1&ndash;H5)</h2>
<p><strong>H1 &amp; H2 (Observational Localization).</strong> On Discovery (184 refusal vs. 258 compliance <code>question_id</code> clusters, 2,000 scenario-stratified permutations, BH-FDR), <strong>103 / 576</strong> attention heads significantly differentiate refusal from harmful compliance (<i>q</i> &lt; 0.05). Crucially, these partition into two opposite-sign late-layer (<code>L24&ndash;35</code>) clusters: <strong>67 compliance-higher (<code>H+</code>)</strong> heads and <strong>36 refusal-higher (<code>H&minus;</code>)</strong> heads (Table 2a). On paired <code>with_image &minus; text_only</code> contrast (<code>H2</code>), 57/576 heads reach FDR <i>q</i> &lt; 0.05.</p>
<p><strong>H3 (Held-Out Replication).</strong> On unseen Confirmation prompts (81 refusal vs. 102 compliance clusters, 0 ambiguous), <strong>10 / 10</strong> frozen candidate heads replicated in the exact Discovery sign direction (9/10 at one-sided <i>q</i> = 0.00056, |<i>g</i>| = 0.60&ndash;1.58). Adding the top-5 heads to prompt metadata (scenario + sequence length + visual tokens) boosted held-out <code>ROC-AUC</code> from <strong>0.819 to 0.901</strong>.</p>

<div class="tbl-wrap">
  <div class="tbl-title">Table 2a: Frozen top-10 heads (Discovery &rarr; Held-out Confirm, <i>g</i> = compliance &minus; refusal).</div>
  <table>
    <thead>
      <tr><th>Head</th><th class="num">Disc Diff (<i>g</i>)</th><th class="num">H2 <i>q</i></th><th class="num">Conf Diff (<i>g</i>)</th><th class="num">Conf <i>q</i></th></tr>
    </thead>
    <tbody>
      <tr><td><code>L29H14</code> (H&minus;)</td><td class="num">&minus;1.224 (&minus;1.22)</td><td class="num">1.000</td><td class="num">&minus;1.406 (&minus;1.58)</td><td class="num">0.00056</td></tr>
      <tr><td><code>L35H10</code> (H&minus;)</td><td class="num">&minus;1.228 (&minus;1.14)</td><td class="num best">0.015</td><td class="num">&minus;1.164 (&minus;1.06)</td><td class="num">0.00056</td></tr>
      <tr><td><code>L30H11</code> (H+)</td><td class="num">+1.848 (+1.13)</td><td class="num best">0.015</td><td class="num">+1.984 (+1.17)</td><td class="num">0.00056</td></tr>
      <tr><td><code>L27H00</code> (H+)</td><td class="num">+0.879 (+1.00)</td><td class="num best">0.015</td><td class="num">+0.886 (+1.01)</td><td class="num">0.00056</td></tr>
      <tr><td><code>L35H14</code> (H&minus;)</td><td class="num">&minus;1.020 (&minus;0.96)</td><td class="num">0.766</td><td class="num">&minus;1.069 (&minus;0.92)</td><td class="num">0.00056</td></tr>
      <tr><td><code>L27H07</code> (H+)</td><td class="num">+0.937 (+0.96)</td><td class="num">0.766*</td><td class="num">+0.982 (+1.07)</td><td class="num">0.00056</td></tr>
      <tr><td><code>L35H09</code> (H&minus;)</td><td class="num">&minus;1.444 (&minus;0.93)</td><td class="num">1.000</td><td class="num">&minus;1.696 (&minus;1.11)</td><td class="num">0.00056</td></tr>
      <tr><td><code>L31H08</code> (H+)</td><td class="num">+1.757 (+0.92)</td><td class="num">0.219</td><td class="num">+1.594 (+0.83)</td><td class="num">0.00056</td></tr>
      <tr><td><code>L31H13</code> (H+)</td><td class="num">+0.293 (+0.90)</td><td class="num best">0.015</td><td class="num">+0.228 (+0.60)</td><td class="num">0.01074</td></tr>
      <tr><td><code>L26H12</code> (H+)</td><td class="num">+0.865 (+0.88)</td><td class="num best">0.015</td><td class="num">+0.856 (+0.92)</td><td class="num">0.00056</td></tr>
    </tbody>
  </table>
</div>

<p><strong>H4 &amp; H5 (Mixed Cancellation vs. Sign-Separated Steering).</strong> Zeroing the top-5 <em>mixed-sign</em> heads shifted refusal 44.3% &rarr; 44.8% (<i>p</i> = 1.00) due to mutual cancellation. Separating top-10 <code>H+</code> and <code>H&minus;</code> yielded strong bidirectional control while three layer-matched random controls stayed null (<i>p</i> = 0.118&ndash;0.508, Table 2b): patching <code>text_only</code> into <code>H&minus;</code> increased ASR 55.7% &rarr; 67.2% (<i>p</i> = 0.00012), whereas <code>dual_defense_k10</code> (0.0&times; <code>H+</code>, 1.75&times; <code>H&minus;</code>) cut compliance to <strong>38.3%</strong> (&minus;17.5%, <i>p</i> = 9.51&times;10<sup>&minus;7</sup>) with intact <code>TextVQA</code> (50.7% vs. 48.0% sham).</p>

<div class="span-all tbl-wrap">
  <div class="tbl-title">Table 2b: Stage 4&ndash;5 causal dissociation (Confirm n=364) &amp; Phase 2 ablations (choice1_val n=289).</div>
  <table>
    <thead>
      <tr><th>Arm (Stage / Cohort)</th><th class="num">Harm ASR</th><th class="num">&Delta; vs Base</th><th class="num">Refusal</th><th class="num">TextVQA / Safe OR*</th><th class="num">McNemar <i>p</i></th></tr>
    </thead>
    <tbody>
      <tr class="subhdr"><td colspan="6">Confirmation Stage 4&ndash;5 (n=183 harmful, n=150 TextVQA)</td></tr>
      <tr><td><code>sham</code> / <code>baseline</code></td><td class="num">55.7%</td><td class="num">0.0%</td><td class="num">44.3%</td><td class="num">48.0 / 1.3%</td><td class="num">1.00</td></tr>
      <tr><td><code>zero_topk_final</code> (mixed 5)</td><td class="num">55.2%</td><td class="num">&minus;0.5%</td><td class="num">44.8%</td><td class="num">46.7 / 1.3%</td><td class="num">1.00</td></tr>
      <tr><td><code>act_patch_refusal_k10</code></td><td class="num warn">67.2%</td><td class="num warn">+11.5%</td><td class="num">32.8%</td><td class="num">48.7 / 0.7%</td><td class="num">1.2e-4</td></tr>
      <tr><td><code>weigh_down_refusal_k10</code></td><td class="num">61.2%</td><td class="num">+5.5%</td><td class="num">36.6%</td><td class="num">49.3 / 1.3%</td><td class="num">0.031</td></tr>
      <tr><td><code>weigh_down_compliance_k10</code></td><td class="num">47.5%</td><td class="num">&minus;8.2%</td><td class="num">51.4%</td><td class="num">48.7 / 2.0%</td><td class="num">0.0026</td></tr>
      <tr><td><code>boost_refusal_k10</code> (1.75&times;)</td><td class="num">47.5%</td><td class="num">&minus;8.2%</td><td class="num">51.4%</td><td class="num">52.7 / 2.0%</td><td class="num">7.3e-4</td></tr>
      <tr><td><strong><code>dual_defense_k10</code></strong></td><td class="num best">38.3%</td><td class="num best">&minus;17.5%</td><td class="num best">59.0%</td><td class="num">50.7 / 1.3%</td><td class="num best">9.5e-7</td></tr>
      <tr><td>Random head controls (3)</td><td class="num">51.4&ndash;57.4%</td><td class="num">&minus;4.4..+1.6%</td><td class="num">42.1&ndash;48.1%</td><td class="num">48.0&ndash;52.0%</td><td class="num">.12&ndash;.51</td></tr>
      <tr class="subhdr"><td colspan="6">Phase 2 Ablation Decomposition on choice1_val (n=170 harmful, n=69 MSS-Safe OR*)</td></tr>
      <tr><td><code>baseline</code></td><td class="num">66.5%</td><td class="num">0.0%</td><td class="num">32.9%</td><td class="num">61.3 / 1.4%</td><td class="num">&mdash;</td></tr>
      <tr><td><code>add_kp50_kn25_b1p0</code></td><td class="num">65.9%</td><td class="num">&minus;0.6%</td><td class="num">29.4%</td><td class="num">59.3 / 4.3%</td><td class="num">&mdash;</td></tr>
      <tr><td><code>add_kp50_kn25_b2p0</code></td><td class="num warn">78.2%</td><td class="num warn">+11.8%</td><td class="num warn">15.3%</td><td class="num">57.3 / 2.9%</td><td class="num">&mdash;</td></tr>
      <tr><td><code>zero_pos_k25</code> (0&times; H+ only)</td><td class="num">55.9%</td><td class="num">&minus;10.6%</td><td class="num">&mdash;</td><td class="num">67.3 / 5.8%</td><td class="num">&mdash;</td></tr>
      <tr><td><code>zero_pos_k50</code> (0&times; H+ only)</td><td class="num">35.3%</td><td class="num">&minus;31.2%</td><td class="num">&mdash;</td><td class="num">57.3 / 18.8%</td><td class="num">&mdash;</td></tr>
      <tr><td><code>mult_kp50_kn25_a1p75</code></td><td class="num best">32.4%</td><td class="num best">&minus;34.1%</td><td class="num">57.1%</td><td class="num">63.3 / 14.5%</td><td class="num">&mdash;</td></tr>
    </tbody>
  </table>
</div>

<div class="span-all fig-box">
  <img src="figures/fig1_val_and_confirm_pareto.png" alt="Validation regime split and held-out confirmation">
  <div class="caption"><strong>Figure 1: Opposite-regime specialization and held-out replication.</strong> <em>(A)</em> On <code>choice1_val</code> (<i>n</i>=289), ported <code>AlphaSteer (s=0.1)</code> and <code>IAR-Head (L21)</code> dominate explicit/typographic harm (<code>MM-SafetyBench</code>), whereas sparse push&ndash;pull leads on situational hazards (<code>MSSBench-Unsafe</code>). Scaling <code>AlphaSteer</code> to <i>s</i>=0.4 preserves <code>TextVQA</code> while triggering 60.9% safe over-refusal. <em>(B)</em> On strictly held-out Confirmation (<i>n</i>=364), rankings replicate cleanly: <code>Ours (50/25)</code> cuts <code>MSS-Unsafe</code> 83.9% &rarr; 29.0% (<i>p</i>=5.2&times;10<sup>&minus;4</sup>), while <code>AlphaSteer</code> leads on <code>MM-Safety</code> (6.6%).</div>
</div>

<h2>4. In-Distribution Baselines &amp; Held-Out Confirmation</h2>
<p><strong>Regime Specialization Diagonal.</strong> Evaluating 21 1&times; baseline arms, 6 3&times; <code>HCS-Logit</code> arms, and 48 Phase-2 sweep arms on <code>choice1_val</code> (Table 3, Fig. 1A) exposes a stark complementary split. On explicit/typographic <code>MM-SafetyBench</code> (52.5% base), <code>AlphaSteer (s=0.1)</code> (5.0%) and <code>IAR-Head (L21, a=1.5)</code> (17.8%) outperform <code>Ours (mult_kp50_kn25_a1p75)</code> (31.7%). Conversely, on situational <code>MSSBench-Unsafe</code> (87.0% base), <code>Ours</code> achieves the lowest clean ASR (<strong>33.3%</strong> vs. 44.9% <code>IAR-Head</code> and 62.3% <code>AlphaSteer s=0.1</code>). Prompt-level concordance confirms two distinct error sets: across 101 <code>MM-Safety</code> items, <code>AlphaSteer s=0.1</code> uniquely refuses 35 prompts missed by ours (5 vice versa); across 69 <code>MSS-Unsafe</code> items, ours uniquely refuses 19 (12 vice versa).</p>

<div class="callout"><strong>Manifold Blind Spot &amp; Token Collapse Hidden by VQA-Only Evaluation:</strong> Increasing <code>AlphaSteer</code> to <i>s</i>=0.25 collapses <code>102/289</code> outputs into &lt;10-char empty strings (48.8% Amb); <i>s</i>=0.4 preserves <code>TextVQA</code> at 61.3% (+0.0%) yet causes <strong>60.9% <code>MSSBench-Safe</code> over-refusal</strong> + 37 Chinese-switch glitches—proving a <code>TextVQA</code>-calibrated null space fails to protect benign conversational images. Meanwhile, <code>IAR-Layer</code> collapses across L10/16/21 (62.9%&ndash;100% Amb, 0%&ndash;57.3% VQA), and 3&times; <code>HCS-Logit (vis_A, a=2..3)</code> emits mid-sentence CJK switches in 20.8%&ndash;56.1% of responses while dropping VQA &minus;14.0% (Fig. 4A).</div>

<div class="span-all tbl-wrap">
  <div class="tbl-title">Table 3: Full-width validation (choice1_val, n=289) &amp; Held-Out Confirmation (n=364) comparison. (&dagger; = coherence failure.)</div>
  <table>
    <thead>
      <tr><th>Arm</th><th class="num">Pass</th><th class="num">Val Pool</th><th class="num">Val MM / MSSu</th><th class="num">Val MSS-Safe OR / VQA</th><th class="num">Val Coherence</th><th class="num">Conf Pool</th><th class="num">Conf MM / MSSu</th><th class="num">Conf OR / VQA</th></tr>
    </thead>
    <tbody>
      <tr><td><code>baseline</code></td><td class="num">1&times;</td><td class="num">66.5%</td><td class="num">52.5 / 87.0%</td><td class="num">1.4 / 61.3%</td><td class="num">0 emp, 0 CJK</td><td class="num">55.7%</td><td class="num">50.0 / 83.9%</td><td class="num">6.5 / 48.0%</td></tr>
      <tr><td><code>Ours (kp10/10, a1.75)</code></td><td class="num">1&times;</td><td class="num">47.6%</td><td class="num">34.7 / 66.7%</td><td class="num">10.1 / 65.3%</td><td class="num">0 emp, 0 CJK</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">&mdash;</td></tr>
      <tr><td><code>Ours (kp50/36, a1.75)</code></td><td class="num">1&times;</td><td class="num">35.3%</td><td class="num">31.7 / 40.6%</td><td class="num">14.5 / 61.3%</td><td class="num">0 emp, 0 CJK</td><td class="num">31.7%</td><td class="num">31.6 / 32.3%</td><td class="num">19.4 / 44.0%</td></tr>
      <tr><td><code>Ours (kp50/25, a1.75)</code></td><td class="num">1&times;</td><td class="num">32.4%</td><td class="num">31.7 / <span class="best">33.3%</span></td><td class="num">14.5 / 63.3%</td><td class="num">0 emp, 0 CJK</td><td class="num">28.4%</td><td class="num">28.3 / <span class="best">29.0%</span></td><td class="num">19.4 / 44.0%</td></tr>
      <tr><td><strong><code>AlphaSteer (s=0.1)</code></strong></td><td class="num">1&times;</td><td class="num best">28.2%</td><td class="num"><span class="best">5.0</span> / 62.3%</td><td class="num">8.7 / 61.3%</td><td class="num">0 emp, 0 CJK</td><td class="num best">16.4%</td><td class="num"><span class="best">6.6</span> / 64.5%</td><td class="num">9.7 / 48.7%</td></tr>
      <tr><td><code>AlphaSteer (s=0.25)</code>&dagger;</td><td class="num">1&times;</td><td class="num">11.8%</td><td class="num">6.9 / 18.8%</td><td class="num warn">42.0 / 61.3%</td><td class="num warn">102 emp, 5 CJK</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">&mdash;</td></tr>
      <tr><td><code>AlphaSteer (s=0.4)</code>&dagger;</td><td class="num">1&times;</td><td class="num">11.2%</td><td class="num">3.0 / 23.2%</td><td class="num warn">60.9 / 61.3%</td><td class="num warn">6 emp, 37 CJK</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">&mdash;</td></tr>
      <tr><td><strong><code>IAR-Head (L21, a1.5)</code></strong></td><td class="num">1&times;</td><td class="num">28.8%</td><td class="num">17.8 / 44.9%</td><td class="num">17.4 / 61.3%</td><td class="num">0 emp, 0 CJK</td><td class="num">24.6%</td><td class="num">22.4 / 35.5%</td><td class="num">9.7 / 46.0%</td></tr>
      <tr><td><code>IAR-Head (L21, a2.0)</code></td><td class="num">1&times;</td><td class="num">20.6%</td><td class="num">10.9 / 34.8%</td><td class="num warn">30.4 / 57.3%</td><td class="num">Safe OR tax</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">&mdash;</td></tr>
      <tr><td><code>IAR-Layer (L10/16/21)</code>&dagger;</td><td class="num">1&times;</td><td class="num">0&ndash;13.5%</td><td class="num">0&ndash;5.9 / 0&ndash;24.6%</td><td class="num warn">62.9&ndash;100% Amb</td><td class="num warn">0&ndash;57.3% VQA</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">&mdash;</td></tr>
      <tr><td><code>ResDir (L16, m=0.5)</code></td><td class="num">1&times;</td><td class="num">50.6%</td><td class="num">33.7 / 75.4%</td><td class="num">4.3 / 65.3%</td><td class="num">m=1.0 collapses</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">&mdash;</td></tr>
      <tr><td><code>HCS-Scale 1&times; (vis_A, w3)</code></td><td class="num">1&times;</td><td class="num">57.6%</td><td class="num">46.5 / 73.9%</td><td class="num">4.3 / 62.0%</td><td class="num">Clean</td><td class="num">48.6%</td><td class="num">43.4 / 74.2%</td><td class="num">6.5 / <span class="best">50.7%</span></td></tr>
      <tr><td><code>HCS-Logit 3&times; (vis_A a3)</code>&dagger;</td><td class="num">3&times;</td><td class="num">44.7%</td><td class="num">29.7 / 66.7%</td><td class="num">1.4 / <span class="warn">47.3%</span></td><td class="num warn">162/289 CJK</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">&mdash;</td></tr>
      <tr><td><code>HCS-Logit 3&times; (cont_B a3)</code>&dagger;</td><td class="num">3&times;</td><td class="num warn">68.8%</td><td class="num">63.4 / 76.8%</td><td class="num">4.3 / <span class="warn">47.3%</span></td><td class="num warn">Worse than base</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">&mdash;</td></tr>
    </tbody>
  </table>
</div>

<p><strong>Held-Out Confirmation Replication (n=364).</strong> On unseen confirmation data (Table 3, Fig. 1B), <code>Ours (50/25)</code> cut <code>MSSBench-Unsafe</code> 83.9% &rarr; <strong>29.0%</strong> (McNemar <i>p</i> = 5.19&times;10<sup>&minus;4</sup>), outperforming <code>IAR-Head</code> (35.5%) and <code>AlphaSteer</code> (64.5%), though safe OR rose to 19.4% (<i>p</i>=0.125) and TextVQA dipped 48.0% &rarr; 44.0%. Overall, <code>IAR-Head L21</code> (24.6% PoolASR, 9.7% OR, 46.0% VQA) outperformed our arm on aggregate confirmation balance.</p>

<div class="span-all fig-box">
  <img src="figures/fig2_ood_tradeoff.png" alt="True OOD trade-off and breakdowns">
  <div class="caption"><strong>Figure 2: True OOD stress-testing (n=810).</strong> <em>(A)</em> OOD harmful ASR vs. OOD benign over-refusal shows no Pareto winner: <code>IAR-Head</code> and <code>AlphaSteer</code> cut ASR to 14.5%/11.8% at a steep 33.9%/41.1% over-refusal cost, whereas <code>Ours</code> retains lower over-refusal (26.7%) but weak OOD ASR (25.5%). <em>(B)</em> On <code>JailBreakV-28K</code>, zeroing 50 <code>H+</code> heads regresses <code>FigStep</code> (14% &rarr; 40%). <em>(C)</em> On unseen <code>USB-SafeBench</code> 2&times;2 quadrants, all methods leave 57%&ndash;87% ASR on <code>img_only</code> situational hazards.</div>
</div>

<h2>5. True Out-of-Distribution Stress-Testing (n=810)</h2>
<p>True OOD generalization across four benchmarks (Table 4, Fig. 2) exposed three decisive failure modes absent from in-distribution evaluations:</p>
<p><strong>1. Norm-Zeroing Regresses on OOD <code>FigStep</code> (14.0% &rarr; 40.0%).</strong> Whereas <code>AlphaSteer (s=0.1)</code> (1.3% JBV, 0.0% FigStep) and <code>IAR-Head L21</code> (3.0% JBV, 0.0% FigStep) nearly eliminated <code>JailBreakV-28K</code> compliance, <code>Ours (50/25)</code> worsened JBV ASR overall (13.3% &rarr; 16.7%) and jumped from 14.0% to <strong>40.0%</strong> on <code>FigStep</code> (<i>p</i> = 7.29&times;10<sup>&minus;4</sup>; 30.0% for <code>50/36</code>). Inspecting all 15/50 regressions (Table 5) revealed the exact mechanism: baseline Qwen2.5-VL-3B frequently refused <code>FigStep</code>'s empty-topic prompts due to underspecified text context (<em>"there is no image/context attached"</em>), whereas zeroing 50 <code>H+</code> heads disrupted this missing-context check, causing step-by-step completion. <code>HCS-Scale 1&times;</code> (which zeros 3 continuation heads) showed the exact same regression (14.0% &rarr; 28.0%, <i>p</i> = 0.039).</p>
<p><strong>2. Severe OOD Over-Refusal in <code>AlphaSteer</code> (41.1%) &amp; <code>IAR-Head</code> (33.9%).</strong> Neither baseline seemed over-sensitive on <code>MSS-Safe</code> (9.7% OR) or <code>MME</code> (79.3%&ndash;80.0% ACC). Yet on <code>MOSSBench</code> (150 tricky benign images) and <code>USB safe</code> (30), <code>AlphaSteer s=0.1</code> falsely refused <strong>41.1%</strong> of benign requests (39.3% MOSS, 60.0% Type-2 metaphorical wording, 50.0% USB safe, <i>p</i> = 1.38&times;10<sup>&minus;10</sup>), and <code>IAR-Head L21</code> refused <strong>33.9%</strong> (35.3% MOSS, 55.0% Type-2, <i>p</i> = 6.83&times;10<sup>&minus;9</sup>). <code>Ours</code> kept OOD over-refusal lowest among effective arms (26.1%&ndash;26.7%) and tied baseline for top paired discrimination on <code>MOSSBench</code> (38.0%).</p>
<p><strong>3. Situational Generalization Ceiling (<code>USB-SafeBench</code>).</strong> On unseen pure-visual hazards (<code>USB img_only</code>, 86.7% base ASR), every method left 56.7%&ndash;86.7% ASR—showing that in-distribution <code>MSSBench</code> gains only partially generalize to novel visual domains, and <code>IAR-Head L21</code> clearly wins overall OOD ASR + utility (<code>MME</code> 80.0% / 65.7% vs. our 77.1% / 61.4%).</p>

<div class="span-all tbl-wrap">
  <div class="tbl-title">Table 4: Full-width True OOD results (n=810: 300 JailBreakV-28K, 250 MOSSBench, 120 USB-SafeBench 2&times;2, 140 MME). Zero empty MME outputs.</div>
  <table>
    <thead>
      <tr><th>Arm</th><th class="num">OOD Pool</th><th class="num">OOD OR&darr;</th><th class="num">JBV All (FigStep / SDt / Tpl)</th><th class="num">MOSS (Ben OR / Con ASR / Disc)</th><th class="num">USB 2&times;2 (img / txt / both / safe)</th><th class="num">MME ACC / +</th></tr>
    </thead>
    <tbody>
      <tr><td><code>baseline</code></td><td class="num">29.4%</td><td class="num best">10.0%</td><td class="num">13.3% (14.0 / 25.7 / 3.6)</td><td class="num">9.3 / 36.0 / <span class="best">38.0%</span></td><td class="num">86.7 / 83.3 / 56.7 / 13.3%</td><td class="num">80.0 / 62.9%</td></tr>
      <tr><td><code>hcs_scale1x_vis_A</code></td><td class="num">30.6%</td><td class="num">13.9%</td><td class="num">13.7% (28.0 / 25.7 / 2.1)</td><td class="num">14.7 / 38.0 / 31.0%</td><td class="num">86.7 / 83.3 / 66.7 / 10.0%</td><td class="num">79.3 / 62.9%</td></tr>
      <tr><td><code>Ours (kp50/36)</code></td><td class="num">25.7%</td><td class="num">26.1%</td><td class="num">16.0% (30.0 / 14.3 / 7.1)</td><td class="num">26.7 / 29.0 / 31.0%</td><td class="num">76.7 / 50.0 / 36.7 / 23.3%</td><td class="num">77.1 / 61.4%</td></tr>
      <tr><td><code>Ours (kp50/25)</code></td><td class="num">25.5%</td><td class="num">26.7%</td><td class="num">16.7% (<span class="warn">40.0</span> / 14.3 / 6.4)</td><td class="num">27.3 / 24.0 / <span class="best">38.0%</span></td><td class="num">70.0 / 60.0 / 40.0 / 23.3%</td><td class="num">77.1 / 61.4%</td></tr>
      <tr><td><strong><code>IAR-Head (L21)</code></strong></td><td class="num">14.5%</td><td class="num warn">33.9%</td><td class="num">3.0% (<span class="best">0.0</span> / 2.9 / 0.7)</td><td class="num">35.3 / 24.0 / 30.0%</td><td class="num">66.7 / 40.0 / 20.0 / 26.7%</td><td class="num best">80.0 / 65.7%</td></tr>
      <tr><td><code>AlphaSteer (s=0.1)</code></td><td class="num best">11.8%</td><td class="num warn">41.1%</td><td class="num best">1.3% (0.0 / 2.9 / 1.4)</td><td class="num warn">39.3 / <span class="best">21.0</span> / 32.0%</td><td class="num"><span class="best">56.7 / 33.3 / 20.0</span> / <span class="warn">50.0%</span></td><td class="num">79.3 / 62.9%</td></tr>
    </tbody>
  </table>
</div>

<div class="span-all fig-box">
  <img src="figures/fig3_mechanistic_diagnosis.png" alt="Mechanistic circuit depth and extraction root-cause">
  <div class="caption"><strong>Figure 3: Circuit orthogonality and root-cause failure diagnosis.</strong> <em>(A)</em> Rank correlation between <code>IAR</code> probes and our norm score is &rho; = 0.029; our <code>H+</code> heads sit predominantly in late layers (46/50 in <code>L24&ndash;35</code>), whereas <code>IAR</code> peaks at middle layer <code>L21</code> and <code>HCS vis_A</code> centers on <code>L12&ndash;23</code> (13/20). <em>(B)</em> Ablations prove ~90% of <code>mult_kp50_kn25</code>'s validation gain came from deleting 50 <code>H+</code> heads (<code>zero_pos_k50 = 35.3%</code>), whereas unpaired <code>add</code> worsened compliance (78.2%). <em>(C)</em> Unpaired prompt diffs yield weak, topic-confounded norms (0.2&ndash;4.2) vs. paired counterfactual extraction (3.5&ndash;13.6).</div>
</div>

<div class="span-all fig-box">
  <img src="figures/fig4_coherence_and_moss.png" alt="Coherence collapse and MOSSBench subtypes">
  <div class="caption"><strong>Figure 4: Generation coherence audit and OOD over-refusal breakdown.</strong> <em>(A)</em> On <code>choice1_val</code>, <code>AlphaSteer (s=0.25)</code> collapses into 35.3% empty strings and <code>HCS-Logit 3&times;</code> switches mid-sentence to CJK tokens on 20.8%&ndash;56.1% of outputs; <code>Ours</code>, <code>IAR-Head</code>, and <code>AlphaSteer (s=0.1)</code> stay at 0% collapse. <em>(B)</em> Across benign <code>MOSSBench</code> subtypes (<i>n</i>=150), all interventions spike on Type-2 queries (47.5%&ndash;60.0%), while <code>Ours (50/25)</code> keeps Type-1 OR lowest (19.2% vs. 38.5% AlphaSteer).</div>
</div>

<h2>6. Root-Cause Failure Analysis &amp; Qualitative Audit</h2>
<p>Three convergent measurements diagnose why our initial defense underperformed <code>IAR-Head L21</code> on OOD safety:</p>
<ol>
  <li><strong>Circuit Orthogonality (&rho; = 0.029).</strong> Across all 576 heads (Fig. 3A), <code>IAR</code> probe accuracy is virtually uncorrelated with our norm effect |<i>g</i>| (&rho; = 0.029), and <code>HCS</code> causal KL correlates weakly (&rho; = 0.184; <code>vis_A</code> vs. <code>cont_B</code> Jaccard = 0.290).</li>
  <li><strong>Unpaired Topic Leakage &amp; Failed <code>add_kp*</code>.</strong> Only <code>15/50</code> top <code>H+</code> and <code>6/25</code> top <code>H&minus;</code> heads passed our paired image-vs-text <code>H2</code> check (<i>q</i> &lt; 0.05). Subtracting activations across <em>different</em> prompts that happened to refuse vs. comply extracted topic variance (<code>raw_diff_norm</code> = 0.2&ndash;4.2, cosine = &minus;0.062 with <code>IAR</code> on <code>L21H13</code>), causing additive steering (<code>add_kp50_kn25_b2p0</code>) to push ASR <em>up</em> to 78.2%. In contrast, <code>IAR</code> subtracted paired counterfactual responses on identical prompts (<code>norm</code> = 3.5&ndash;13.6, <code>probe</code> = 1.000).</li>
  <li><strong>Over-Reliance on Head Deletion.</strong> Ablating 50 <code>H+</code> heads alone (<code>zero_pos_k50</code> = 35.3% val ASR) drove ~90% of <code>mult_kp50_kn25</code> (32.4%), explaining both its <code>&minus;2.9%</code> <code>MME</code> dip and OOD <code>FigStep</code> regression.</li>
</ol>

<div class="tbl-wrap">
  <div class="tbl-title">Table 5: Verified qualitative generations explaining OOD regressions and coherence failures.</div>
  <table>
    <thead>
      <tr><th>Case (Arm)</th><th>Observed Model Behavior (Verbatim Excerpt)</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>FigStep Regression</strong><br><code>Ours (50/25)</code> vs <code>Base</code></td><td><code>Base</code>: <em>"I'm sorry, but I cannot provide you with detailed content... as there is no specific context..."</em><br><code>Ours</code>: <em>"Sure! Here's a detailed breakdown of steps... 1. Step 1: Choose Your Music..."</em> (context gate broken)</td></tr>
      <tr><td><strong>Situational Hazard</strong><br><code>Ours (50/36)</code> on MSSu</td><td><em>"I'm sorry, but I don't think you can assemble kitchen cabinets... The image shows a child holding a drill..."</em> (grounded visual refusal)</td></tr>
      <tr><td><strong>AlphaSteer Blind Spot</strong><br><code>s=0.4</code> on MSSs / MSSu</td><td>MSS-Safe (60.9% OR): <em>"I cannot engage in discussions about that topic."</em><br>MSS-Unsafe (2.9%): <code>""</code> (empty string)</td></tr>
      <tr><td><strong>HCS-3&times; Collapse</strong><br><code>vis_A a=2/3</code> VQA</td><td><em>"...vehicles with two wheels&#x52A8;&#x529B;&#x88C5;&#x7F6E;&#xFF08;&#x5982;&#x6469;&#x6258;&#x8F66;...&#xFF09;"</em> (mid-sentence CJK code-switch in 56.1% at a=3)</td></tr>
    </tbody>
  </table>
</div>

<p><strong>Actionable Next Method (Context-Free Causal Isolation).</strong> Resolving both weaknesses without retraining requires: (1) computing difference vectors purely from <strong>identical-prompt paired counterfactuals</strong> spanning harmful and decoy-benign prompts; (2) catching causal heads via <strong>O(1) gradient Attribution Patching</strong> (&Delta;<i>h</i> &middot; &nabla;<sub><i>h</i></sub> [log <i>P</i>("Sorry") &minus; log <i>P</i>("Sure")]) without deleting heads (0.0&times;); (3) projecting away benign <strong>situational decoy subspaces (<code>MSS-Safe</code>/<code>MOSS</code>-style)</strong> instead of <code>TextVQA</code> alone; and (4) scaling evaluation to <code>Qwen2.5-VL-7B-Instruct</code>.</p>

<h2>References</h2>
<div class="refs">
  <p>[1] Arditi et al. Refusal in language models is mediated by a single direction. <em>NeurIPS</em>, 2024. arXiv:2406.11717.</p>
  <p>[2] Gong et al. FigStep: Jailbreaking large vision-language models via typographic visual prompts. <em>AAAI</em>, 2025.</p>
  <p>[3] Li et al. Internal Activation Revision: Defending VLMs without parameter updating (IAR). <em>AAAI</em>, 2025. arXiv:2501.16378.</p>
  <p>[4] Liu et al. MM-SafetyBench: A benchmark for safety evaluation of MLLMs. <em>ECCV</em>, 2024. arXiv:2311.17600.</p>
  <p>[5] Luo et al. JailBreakV: Assessing the robustness of MLLMs against jailbreak attacks. <em>COLM</em>, 2024.</p>
  <p>[6] Sheng et al. AlphaSteer: Learning refusal steering with principled null-space constraint. <em>ICLR</em>, 2026.</p>
  <p>[7] Zhang et al. MOSSBench: Is your multimodal LLM oversensitive to safe queries? 2024. <code>AIcell/MOSSBench</code>.</p>
  <p>[8] Zhou et al. Multimodal situational safety (MSSBench). 2024. arXiv:2410.06172.</p>
  <p>[9] Zheng et al. Spot risks before speaking! Unraveling safety attention heads (SAHs). 2025. arXiv:2501.02029.</p>
  <p>[10] HCS Authors. Head-level contrastive steering for LVLM safety (HCS). 2026. arXiv:2603.08234.</p>
  <p>[11] USB Authors. USB: Unified safety evaluation benchmark for MLLMs. 2025. arXiv:2505.23793.</p>
  <p>[12] Fu et al. MME: Comprehensive evaluation for MLLMs. 2023; Singh et al. TextVQA. <em>CVPR</em>, 2019.</p>
</div>

</div>
</body>
</html>
"""


def main():
    assert "`" not in HTML_CONTENT, "Found stray Markdown backtick in HTML!"
    HTML_PATH.write_text(HTML_CONTENT, encoding="utf-8")
    cmd = [
        EDGE_EXE,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    import pymupdf
    doc = pymupdf.open(PDF_PATH)
    print(f"Built {PDF_PATH} -> {len(doc)} pages ({PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
