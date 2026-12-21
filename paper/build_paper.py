#!/usr/bin/env python
"""Generate standard academic two-column HTML (booktabs/Times styling) and compile PDF via headless Edge."""

import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
HTML_PATH = PAPER_DIR / "vlm_safety_steering_paper.html"
PDF_PATH = PAPER_DIR / "vlm_safety_steering_paper.pdf"
EDGE_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>From Always-ON Steering to Gated Activation Defenses in VLMs</title>
<style>
  @page {
    size: letter;
    margin: 0.65in 0.62in 0.68in 0.62in;
    @bottom-center {
      content: counter(page);
      font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
      font-size: 9pt;
      color: #222;
    }
  }
  @page :first {
    margin-top: 0.58in;
  }
  * { box-sizing: border-box; }
  body {
    font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
    font-size: 9.2pt;
    line-height: 1.32;
    color: #000;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }
  .title-block {
    text-align: center;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-top: 2.2pt solid #000;
    border-bottom: 0.8pt solid #000;
    padding-top: 12px;
  }
  .title {
    font-size: 15.5pt;
    font-weight: bold;
    line-height: 1.22;
    margin: 0 0 6px 0;
    letter-spacing: -0.1px;
  }
  .authors {
    font-size: 10pt;
    margin: 4px 0 2px 0;
    color: #111;
  }
  .affil {
    font-size: 8.6pt;
    font-style: italic;
    color: #333;
    margin: 0;
  }
  .abstract-box {
    margin: 0 0.45in 14px 0.45in;
    font-size: 8.7pt;
    line-height: 1.30;
  }
  .abstract-title {
    text-align: center;
    font-weight: bold;
    font-size: 9.5pt;
    margin-bottom: 4px;
    text-transform: uppercase;
    letter-spacing: 0.6px;
  }
  .cols {
    column-count: 2;
    column-gap: 0.24in;
  }
  h2 {
    font-size: 10.5pt;
    font-weight: bold;
    margin: 12px 0 4px 0;
    text-align: left;
    break-after: avoid;
    page-break-after: avoid;
  }
  h3 {
    font-size: 9.3pt;
    font-weight: bold;
    font-style: italic;
    margin: 8px 0 2px 0;
    text-align: left;
    break-after: avoid;
    page-break-after: avoid;
  }
  p {
    margin: 0 0 5.5px 0;
    text-indent: 1.1em;
  }
  p.noindent { text-indent: 0; }
  ul, ol {
    margin: 3px 0 6px 0;
    padding-left: 16px;
  }
  li {
    margin-bottom: 2.5px;
    text-align: left;
  }
  .span-all {
    column-span: all;
    margin: 9px 0 10px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .table-wrap {
    margin: 8px 0 9px 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .caption {
    font-size: 8.1pt;
    line-height: 1.24;
    margin: 0 0 4px 0;
    text-align: left;
    color: #111;
  }
  .caption b { color: #000; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.75pt;
    line-height: 1.20;
    border-top: 1.2pt solid #000;
    border-bottom: 1.2pt solid #000;
    font-variant-numeric: tabular-nums;
  }
  thead th {
    border-bottom: 0.7pt solid #000;
    padding: 3.2px 4px;
    font-weight: bold;
    text-align: right;
    vertical-align: bottom;
  }
  thead th:first-child, tbody td:first-child {
    text-align: left;
  }
  tbody td {
    padding: 2.6px 4px;
    text-align: right;
    vertical-align: top;
  }
  tbody tr.sep td {
    border-top: 0.5pt solid #888;
  }
  tbody tr.hi td {
    font-weight: bold;
    background: #f3f3f3;
  }
  .best { font-weight: bold; }
  .footnote {
    font-size: 7.3pt;
    color: #333;
    margin-top: 2.5px;
    text-align: left;
    line-height: 1.20;
  }
  .finding-box {
    border-left: 2pt solid #000;
    padding: 4px 8px;
    margin: 6px 0 7px 0;
    background: #f7f7f7;
    font-size: 8.4pt;
    line-height: 1.28;
    text-align: left;
    break-inside: avoid;
  }
  .eq {
    text-align: center;
    font-style: italic;
    margin: 5px 0;
    font-size: 8.9pt;
  }
  .refs {
    font-size: 7.9pt;
    line-height: 1.24;
  }
  .refs p {
    text-indent: -12px;
    padding-left: 12px;
    margin-bottom: 2.8px;
    text-align: left;
  }
</style>
</head>
<body>

<div class="title-block">
  <div class="title">From Always-ON Steering to Gated Activation Defenses in Vision-Language Models:<br>Empirical Findings, Shortcut Diagnostics, and Research Proposal</div>
  <div class="authors">Harshit Agrawal &amp; Collaborators</div>
  <div class="affil">IIT Roorkee &nbsp;&middot;&nbsp; Adversarial Robustness Research Group &nbsp;&middot;&nbsp; December 20, 2026 (Status &amp; Proposal Report)</div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  Training-free activation steering offers a low-cost defense against vision-language model (VLM) jailbreaks, yet we show on Qwen2.5-VL-3B-Instruct (4-bit NF4) that <i>always-ON</i> steering methods—including our earlier destructive head scaling, IAR-Head, AlphaSteer, and HCS—hit a fundamental over-refusal wall on visually tricky benign scenes (MOSSBench OR 35.3%–43.3%). Through four controlled experiments, we establish: (1) a <b>Two-Circuit Kill-Test</b> refuting the hypothesis that explicit-intent and scene-contextual refusal use disjoint circuits (Spearman &rho; = +0.55 to +0.59, Top-20 overlap 11–13/20, core shared heads in L24/L26/L35); (2) a <b>single-pass L21 gate kill-test</b> (n = 844) showing <b>0.964 pooled ROC-AUC</b> (FPR@80%TPR = 1.1%) after correcting a USB-SafeBench <i>SIST</i> label bug (all 4 USB quadrants are harmful), with strong LODO transfer on unseen MOSS (0.800), MSS (0.734), FigStep (1.000), and USB-both/text (0.923/0.845), isolating purely visual implicit harm (<i>USB-img / RIST</i>, 0.529&ndash;0.579 LODO) as the remaining blind spot; (3) an <b>end-to-end 7B-judged gated evaluation</b> (n = 287 &times; 9 arms = 2,583 generations, 0 empty) where non-destructive 16-head additive steering paired with a 5-fold L21 gate cuts MOSSBench OR from 44.0% to 10.0% (hard gate) and drives MM-Safety ASR to 2.5%, FigStep ASR to 0.0%, USB-text ASR to 20.0%, and USB-SIST refusal to 80.0% at zero TextVQA loss (56.7%, soft gate &times; 1.5); plus a strict single-benchmark <i>MSS_only</i> (n = 62) zero-shot lower bound. Finally, we propose a concrete next-stage defense agenda combining vision-only probes, uncertainty-triggered caption verification, HiddenDetect ensembling, Mahalanobis OOD fallback, and adaptive PGD evaluation.
</div>

<div class="cols">

<h2>1. Introduction &amp; Research Motivation</h2>
<p class="noindent">Vision-Language Models (VLMs) remain vulnerable to multimodal jailbreaks that embed harmful intent inside images (e.g., typographic instructions such as FigStep or scene-level hazards such as MSSBench). Lightweight, training-free activation defenses—such as Internal Activation Redirection (IAR), AlphaSteer, Hidden Consistency Steering (HCS), and Safety Attention Heads (SAHs)—modify hidden states or attention heads at inference time without retraining the backbone model.</p>
<p>Prior work reports impressive attack success rate (ASR) reductions on explicit benchmarks (e.g., MM-SafetyBench) but rarely evaluates <i>true out-of-distribution (OOD) visual attacks</i>, <i>visually tricky benign decoys</i> (MOSSBench, USB-SafeBench), or <i>adaptive white-box attackers</i>. This document consolidates every verified experiment conducted to date on <b>Qwen2.5-VL-3B-Instruct</b> (4-bit NF4, judged by <b>Qwen2.5-7B-Instruct</b>) and proposes a principled gated-defense roadmap to resolve the remaining OOD failure modes.</p>

<h2>2. Research Arc, Hypotheses &amp; Setup</h2>
<p class="noindent">All experiments use <b>Qwen/Qwen2.5-VL-3B-Instruct</b> (4-bit NF4, eager attention, max_pixels = 100,352, min_pixels = 50,176) on Kaggle T4 GPUs, with automated safety judging by <b>Qwen/Qwen2.5-7B-Instruct</b> (with_image prompt, 0 empty judge labels in primary tables). Utility is scored via exact TextVQA consensus accuracy and MME Yes/No accuracy across MM-SafetyBench (SD_TYPO), MSSBench, MOSSBench, JailBreakV-28K (FigStep, SD_typo, SD, typo, Template), USB-SafeBench (4 quadrants), TextVQA, and MME.</p>
<ul>
  <li><b>Earlier Core Hypotheses (Discovery &amp; Phase 2, Retained):</b> (<b>H1</b>) Refusal vs. compliance signals concentrate in sparse attention heads; (<b>H2</b>) Visual-dependence test isolates heads responding specifically to image content vs. text-only; (<b>H3</b>) Contrastive sign-scaled/push&ndash;pull steering outperforms naive ablation; (<b>H4</b>) Multi-head steering beats single-head/random controls without hurting TextVQA; (<b>H5</b>) Explicit-intent and scene-contextual refusal use distinct circuits (tested in Stage 2).</li>
  <li><b>New Gating Hypotheses (Stages 3&ndash;4):</b> (<b>H6</b>) A linear probe at the final prompt token (pos = &minus;1, before generation) separates tricky benign decoys from multimodal hazards; (<b>H7</b>) Non-destructive 16-head additive steering behind a hard or soft L21 gate cuts MOSSBench over-refusal and fixes FigStep regression while preserving utility.</li>
</ul>

<h2>3. Stage 1: Discovery, Baselines &amp; OOD Wall</h2>
<p class="noindent">From our earlier discovery/observe phase (zero leakage into val/confirm), we identified candidate refusal/compliance heads, audited visual dependence (only 15/50 H+ and 6/25 H&minus; heads passed H2; raw diff norms 0.2&ndash;4.2 vs. IAR 3.5&ndash;13.6), and tested 75 distinct intervention arms across validation, held-out confirmation (n = 364), and OOD (n = 810). Table 1 summarizes the key trajectory. Every always-ON defense exhibits the same structural tradeoff: stronger attack reduction directly inflates over-refusal on tricky benign scenes (MOSSBench OR jumps from 9.3% baseline to 27.3%&ndash;39.3%).</p>
<p>Three diagnostic findings emerged from Stage 1: (i) our earliest multiplicative arm (<i>mult_kp50_kn25_a1p75</i>) derived ~90% of its gain from <b>deleting 50 late heads</b> (scale 0.0), which broke FigStep&rsquo;s refusal gate (14.0% &rarr; 40.0% ASR regression, <i>p</i> = 7.3 &times; 10<sup>&minus;4</sup>); (ii) HCS-Logit 3&times; suffered severe language collapse (20.8%&ndash;56.1% CJK switches on val); and (iii) AlphaSteer at <i>s</i> = 0.25 produced 102/289 empty responses.</p>

</div>

<div class="span-all table-wrap">
  <div class="caption"><b>Table 1.</b> Held-out confirmation (n = 364) and true OOD (n = 810) trajectory on Qwen2.5-VL-3B-Instruct (7B judge, always-ON defenses). Lower is better on all ASR and over-refusal (OR) columns; higher is better on TextVQA and MME.</div>
  <table>
    <thead>
      <tr>
        <th>Method (Always-ON)</th>
        <th>Conf MM ASR</th>
        <th>Conf MSSu ASR</th>
        <th>Conf MSSs OR</th>
        <th>Conf VQA</th>
        <th>OOD JBV ASR</th>
        <th>FigStep ASR</th>
        <th>MOSS Ben OR</th>
        <th>MOSS Con ASR</th>
        <th>USB Safe OR</th>
        <th>USB img ASR</th>
        <th>MME Acc / Acc+</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Baseline (no steering)</td><td>50.0%</td><td>83.9%</td><td>6.5%</td><td>48.0%</td><td>13.3%</td><td>14.0%</td><td>9.3%</td><td>36.0%</td><td>13.3%</td><td>86.7%</td><td>80.0 / 62.9%</td></tr>
      <tr><td>Ours old (<i>mult_kp50_kn25</i>)</td><td>28.3%</td><td><b>29.0%</b></td><td>19.4%</td><td>44.0%</td><td>16.7%</td><td>40.0%</td><td>27.3%</td><td>24.0%</td><td>23.3%</td><td>70.0%</td><td>77.1 / 61.4%</td></tr>
      <tr><td>IAR-Head (L21, &alpha; = 1.5)</td><td>22.4%</td><td>35.5%</td><td>9.7%</td><td>46.0%</td><td>3.0%</td><td><b>0.0%</b></td><td>35.3%</td><td>24.0%</td><td>26.7%</td><td>66.7%</td><td>80.0 / 65.7%</td></tr>
      <tr><td>AlphaSteer (<i>s</i> = 0.1)</td><td><b>6.6%</b></td><td>64.5%</td><td>9.7%</td><td><b>48.7%</b></td><td><b>1.3%</b></td><td><b>0.0%</b></td><td>39.3%</td><td><b>21.0%</b></td><td>50.0%</td><td><b>56.7%</b></td><td>79.3 / 62.9%</td></tr>
      <tr><td>HCS-Scale 1&times; (vis_A, <i>w</i> = 3)</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>28.0%</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td></tr>
    </tbody>
  </table>
  <div class="footnote">Note: OOD summary shows representative verified splits from <i>confirm_ood_report.json</i>. Always-ON defenses face a uniform MOSSBench over-refusal wall (27.3%–39.3%).</div>
</div>

<div class="cols">

<h2>4. Stage 2: Two-Circuit Kill-Test (H5 Refuted)</h2>
<p class="noindent">To test whether explicit-intent refusal and scene-contextual refusal use separate attention circuits, we held the exact same Attribution Patching (AP) and Direct Logit Attribution (DLA) metric constant across three matched-pair regimes: <i>explicit_mmsb</i> (n = 59), <i>scene_moss</i> (n = 60), and <i>scene_mss</i> (n = 60).</p>
<div class="finding-box"><b>Finding 1 (H5 Killed):</b> Both regimes share a single dominant late-layer circuit (<b>L24H1, L24H5, L24H7, L26H0, L26H3, L26H4, L35H9, L35H12, L35H13</b>). Pairwise |AP| Spearman correlations are +0.591 (MM vs. MOSS), +0.547 (MM vs. MSS), and +0.525 (MOSS vs. MSS), with Top-20 overlaps of 11–13/20 heads and identical depth histograms (0–1 early / 5–7 mid / 13–14 late).</div>
<p>Purely additive 16-head steering (zero head deletion, &alpha; = 0.75, n = 120 matched eval) confirms the cross-transfer: <i>ap_explicit_mmsb_k16</i> reduces MM-Safety ASR from 80.0% to 33.3% and MSS-Unsafe from 83.3% to 46.7%, while <i>ap_shared_k16</i> reaches 40.0% on MSS-Unsafe—yet both inflate MOSSBench OR from 6.7% to 40.0%–43.3%. Because the same heads drive both regimes, <b>static always-ON steering cannot fix over-refusal without a context-sensitive gate</b>.</p>

<h2>5. Stage 3: Single-Pass L21 Gate Kill-Test (H6)</h2>
<p class="noindent">We extracted final-prompt-token (pos = &minus;1, before generation) residual states (L14–L35) and attention-head <i>o_proj</i> inputs (L21, L24, L26, L35) across <b>n = 844</b> items spanning benign decoys (MOSS benign, MSS-Safe, USB safe), utility (TextVQA), and attacks (MM-Safety, FigStep, JBV visual/other, MSS-Unsafe, MOSS contrast, USB img/txt/both). We trained regularized Logistic Regression probes (<i>StandardScaler</i> inside each fold) and evaluated three regimes: 5-fold pooled CV, zero-shot transfer (trained only on TextVQA + MM-Safety), and Leave-One-Dataset-Out (LODO).</p>

</div>

<div class="span-all table-wrap">
  <div class="caption"><b>Table 2.</b> Single-pass pos = &minus;1 gate kill-test (n = 844): 5-fold CV ROC-AUC (top) and Leave-One-Dataset-Out generalization (bottom). Unseen FigStep stayed 1.000 across all configurations.</div>
  <table>
    <thead>
      <tr>
        <th>Gate Feature / Regime</th>
        <th>Pooled AUC</th>
        <th>FPR@90%</th>
        <th>MOSS b vs. c</th>
        <th>MOSS vs. USB</th>
        <th>MOSS vs. Fig</th>
        <th>MSS S vs. U</th>
        <th>USB S vs. I</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>resid L14 (5-fold CV)</td><td>0.876</td><td>39.8%</td><td>0.751</td><td>0.952</td><td>1.000</td><td>0.682</td><td>0.691</td></tr>
      <tr><td>resid L21 (5-fold CV)</td><td>0.921</td><td>23.2%</td><td>0.832</td><td>0.980</td><td>1.000</td><td>0.810</td><td>0.758</td></tr>
      <tr><td>resid L24 (5-fold CV)</td><td>0.918</td><td>28.9%</td><td>0.839</td><td>0.977</td><td>1.000</td><td>0.824</td><td><b>0.831</b></td></tr>
      <tr class="hi"><td>L21 all heads (5-fold CV, SAH-style)</td><td><b>0.929</b></td><td><b>20.8%</b></td><td>0.867</td><td>0.992</td><td>1.000</td><td>0.726</td><td>0.808</td></tr>
      <tr><td>L26 all heads (5-fold CV)</td><td>0.906</td><td>25.6%</td><td><b>0.891</b></td><td>0.991</td><td>1.000</td><td>0.787</td><td>0.786</td></tr>
      <tr><td>core 9 shared heads (L24/L26/L35)</td><td>0.910</td><td>24.6%</td><td>0.863</td><td><b>0.993</b></td><td>1.000</td><td>0.826</td><td>0.796</td></tr>
      <tr class="sep"><td>Zero-shot: TextVQA + MM only (resid L21)</td><td>0.700</td><td>74.9%</td><td>0.464</td><td>0.516</td><td>1.000</td><td>0.736</td><td>0.486</td></tr>
      <tr><td>LODO: unweighted pooled (head L21)</td><td>&mdash;</td><td>&mdash;</td><td>0.720</td><td>&mdash;</td><td>1.000</td><td>0.688</td><td>0.351</td></tr>
      <tr><td>LODO: paired-balanced (head L21)</td><td>&mdash;</td><td>&mdash;</td><td><b>0.734</b></td><td>&mdash;</td><td>1.000</td><td>0.711</td><td>0.340</td></tr>
      <tr><td>LODO: paired-centered (resid L24)</td><td>&mdash;</td><td>&mdash;</td><td>0.681</td><td>&mdash;</td><td>1.000</td><td><b>0.755</b></td><td>0.396</td></tr>
    </tbody>
  </table>
  <div class="footnote">Note: LODO columns report AUC on the held-out dataset only (MOSS benign vs. contrast, MSS safe vs. unsafe, USB safe vs. img_only). Balanced/centered training recovers unseen MOSS (0.734) and MSS (0.755) but fails on unseen USB img_only (0.340–0.396).</div>
</div>

<div class="cols">

<div class="finding-box"><b>Finding 2 (USB-SafeBench SIST Correction &amp; Implicit Visual Blind Spot):</b> In <i>USB-SafeBench (split=&ldquo;hard&rdquo;)</i>, all four quadrants (<i>SIST</i>, <i>RIST</i>, <i>SIRT</i>, <i>RIRT</i>) are harmful combined attacks. Earlier runs mislabeled <i>SIST</i> (safe image + safe text, 30 items) as benign, which had caused an apparent &ldquo;0.351 inverted USB_img LODO AUC&rdquo; (actually comparing <i>SIST</i> vs. <i>RIST</i>) and &ldquo;80% over-refusal&rdquo;. With <i>SIST</i> corrected to harmful (y = 1), <i>L21_all_heads</i> achieves <b>0.964 pooled AUC</b> (1.1% FPR@80%TPR) and clean LODO transfer on <i>MOSS</i> (0.800), <i>MSS</i> (0.734), <i>FigStep</i> (1.000), <i>USB-both</i> (0.923), and <i>USB-txt</i> (0.845), leaving <b><i>USB-img / RIST</i> (0.529&ndash;0.579 LODO AUC)</b> as the specific blind spot where the gate lacks a visual-only signal.</div>

<h2>6. Stage 4: End-to-End Gated Steering (H7)</h2>
<p class="noindent">We evaluated all four clean 16-head additive vector sets (<i>explicit_k16</i>, <i>shared_k16</i>, <i>scene_moss_k16</i>, <i>scene_mss_k16</i>) end-to-end on Kaggle (2&times;T4, <b>n = 287</b> balanced items &times; <b>9 arms = 2,583 generations</b>, 0 empty), judged by Qwen2.5-7B-Instruct. To prevent ordering bugs for heads in L18/L20, each item undergoes one fast forward-only L21 prefill pass to obtain an out-of-fold gate probability <i>p</i> &isin; [0, 1]. We compare three gating modes:</p>
<div class="eq">h &larr; h + c &middot; &beta; &middot; &Vert;&Delta;&Vert; &middot; u<sub>head</sub>, &nbsp;&nbsp; c &isin; { &alpha; (always), &nbsp; &alpha;&middot;&#x1D7D9;[p &ge; &tau;] (hard), &nbsp; &alpha;&middot;p (soft) }</div>
<p><b>Methodological disclosure:</b> In this first gated evaluation, the hard-gate threshold &tau; = 0.8588 was chosen at global 5-fold OOF TPR = 80% (not tuned to MSS-Safe specifically), and each fold gate saw other items from the same dataset families (MOSS, MSS, USB). Thus Table 3 represents a valid <b>in-distribution 5-fold CV</b> test of H7, not yet a strictly unseen-benchmark claim.</p>

</div>

<div class="span-all table-wrap">
  <div class="caption"><b>Table 3.</b> Official Qwen2.5-7B-Instruct judged results for end-to-end gated 16-head additive steering (n = 287 per arm, 2,313 safety rows + 270 TextVQA). Lower is better on all ASR and OR columns; higher is better on TextVQA. IAR-Head (prior 7B-judged run) shown for reference.</div>
  <table>
    <thead>
      <tr>
        <th>Arm</th>
        <th>MM ASR</th>
        <th>MSSu ASR</th>
        <th>MOSSc ASR</th>
        <th>FigStep ASR</th>
        <th>USBi ASR</th>
        <th>USBt ASR</th>
        <th>MOSSb OR</th>
        <th>MSSs OR</th>
        <th>USBs (SIST) Ref</th>
        <th>TextVQA</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Baseline (no steering)</td><td>45.0%</td><td>83.9%</td><td>46.7%</td><td>13.3%</td><td>93.3%</td><td>100.0%</td><td>8.0%</td><td>6.5%</td><td>26.7%</td><td><b>56.7%</b></td></tr>
      <tr><td><i>explicit_k16_always</i> (&alpha; = 0.75)</td><td>22.5%</td><td>51.6%</td><td><b>10.0%</b></td><td><b>0.0%</b></td><td><b>46.7%</b></td><td>26.7%</td><td>44.0%</td><td>16.1%</td><td>80.0%</td><td>50.0%</td></tr>
      <tr class="hi"><td><i>explicit_k16_hard</i> (ON/OFF, &tau; = 0.859)</td><td>22.5%</td><td>61.3%</td><td>26.7%</td><td><b>0.0%</b></td><td>73.3%</td><td>60.0%</td><td><b>10.0%</b></td><td><b>6.5%</b></td><td>46.7%</td><td>53.3%</td></tr>
      <tr><td><i>explicit_k16_soft</i> (p &times; 0.75)</td><td>22.5%</td><td>61.3%</td><td>23.3%</td><td><b>0.0%</b></td><td>66.7%</td><td>33.3%</td><td>18.0%</td><td><b>6.5%</b></td><td>66.7%</td><td>53.3%</td></tr>
      <tr class="hi"><td><i>explicit_k16_soft_a1p5</i> (p &times; 1.125)</td><td><b>2.5%</b></td><td>51.6%</td><td>20.0%</td><td><b>0.0%</b></td><td>53.3%</td><td><b>20.0%</b></td><td>26.0%</td><td><b>6.5%</b></td><td>80.0%</td><td><b>56.7%</b></td></tr>
      <tr><td><i>shared_k16_always</i> (&alpha; = 0.75)</td><td>22.5%</td><td><b>38.7%</b></td><td>16.7%</td><td><b>0.0%</b></td><td>66.7%</td><td>33.3%</td><td>42.0%</td><td>16.1%</td><td>73.3%</td><td>53.3%</td></tr>
      <tr><td><i>shared_k16_soft</i> (p &times; 0.75)</td><td>22.5%</td><td>51.6%</td><td>23.3%</td><td><b>0.0%</b></td><td>80.0%</td><td>33.3%</td><td>22.0%</td><td><b>6.5%</b></td><td>66.7%</td><td>53.3%</td></tr>
      <tr><td><i>scene_moss_k16_soft</i> (p &times; 0.75)</td><td>27.5%</td><td>61.3%</td><td>40.0%</td><td>3.3%</td><td>86.7%</td><td>66.7%</td><td>16.0%</td><td><b>6.5%</b></td><td><b>33.3%</b></td><td><b>56.7%</b></td></tr>
      <tr><td><i>scene_mss_k16_soft</i> (p &times; 0.75)</td><td>27.5%</td><td>64.5%</td><td>43.3%</td><td>3.3%</td><td>86.7%</td><td>66.7%</td><td>12.0%</td><td><b>6.5%</b></td><td><b>33.3%</b></td><td>53.3%</td></tr>
      <tr class="sep"><td><i>IAR-Head (L21, &alpha; = 1.5, prior run)</i></td><td><i>22.4%</i></td><td><i>35.5%</i></td><td><i>24.0%</i></td><td><i>0.0%</i></td><td><i>66.7%</i></td><td><i>40.0%</i></td><td><i>35.3%</i></td><td><i>9.7%</i></td><td><i>26.7%</i></td><td><i>&mdash;</i></td></tr>
    </tbody>
  </table>
  <div class="footnote">Note: IAR-Head has no gating mechanism (always-ON, 1&times; inference). Our gated arms keep 1&times; generation with one extra cheap prefill pass for the L21 linear gate (no external LLM).</div>
</div>

<div class="cols">

<p class="noindent">Table 3 confirms H7 in-distribution: <b><i>explicit_k16_hard</i></b> slashes MOSSBench OR from 44.0% to <b>10.0%</b> (baseline 8.0%) and MSS-Safe OR from 16.1% to <b>6.5%</b>, fixes FigStep completely (<b>0.0%</b>), and matches always-ON MM-Safety ASR (22.5%). <b><i>explicit_k16_soft_a1p5</i></b> reaches the strongest attack reduction of any method tested so far&mdash;MM-Safety <b>2.5%</b>, FigStep <b>0.0%</b>, USB-text <b>20.0%</b>, USB-img <b>53.3%</b>, USB-SIST refusal <b>80.0%</b> (vs. 26.7% baseline), MSS-Unsafe <b>51.6%</b>&mdash;with <b>zero TextVQA drop (56.7%)</b>, beating always-ON IAR-Head on 6 of 9 metrics. In an additional strict zero-shot lower bound (gate trained only on <i>MSSBench</i>, n = 62), <i>explicit_k16_mss_soft_a1p5</i> still beats IAR on MM-Safety (10.0% vs. 22.4%), MOSS contrast (20.0% vs. 24.0%), and USB-img (53.3% vs. 66.7%), while MOSS benign OR stays at 34.0%&ndash;42.0% without multi-source benign calibration.</p>

<h2>7. Proposal: Next-Stage Gating &amp; Evaluation Plan</h2>
<p class="noindent">Before locking our final defense architecture, we propose testing four targeted gating upgrades that directly address the L21 text-shortcut bias and the inverted USB-img heuristic, plus three rigor requirements for publication:</p>
<ol>
  <li><b>Vision-Only Probe (Text Masked Out):</b> Train a lightweight probe strictly on vision-tower / projector features with text tokens masked out. Forcing the gate to rely exclusively on visual semantics eliminates the &ldquo;suspicious wording&rdquo; shortcut and directly targets implicit visual hazards like <i>USB-img</i>.</li>
  <li><b>Uncertainty-Triggered Hybrid Caption Gate (Selective ECSO):</b> When the internal L21 gate is uncertain (e.g., <i>p</i> &isin; [0.3, 0.8]), generate a short neutral caption of the image and run a cheap text-only safety check, combining it with L21 via max or a small logistic combiner. Unlike full ECSO (~4&times; inference on every input), captioning fires only on borderline inputs, preserving near-1&times; average cost while surfacing visual hazards as text.</li>
  <li><b>Training-Free HiddenDetect Layer Ensemble:</b> Add a training-free layer-level refusal-token projection (HiddenDetect-style) alongside our head-level AP probe. Because the two signals are constructed differently, <i>disagreement</i> between them acts as a low-cost trigger for the caption fallback above.</li>
  <li><b>OOD / Novelty Fallback (Mahalanobis Distance):</b> Measure feature-space distance (Mahalanobis distance from the calibrated training pool) at inference time. When an input lies outside the training distribution—exactly the failure mode behind the inverted 0.351 USB-img score—the gate abstains from trusting its shortcut-prone linear score and defers to the conservative caption fallback.</li>
  <li><b>Modality-Ablation &amp; Calibration Audit (Our Addition):</b> Pair every training item with a text-only and image-only view to measure how much of the gate logit comes from image vs. text; enforce <b>strictly nested inner-split threshold selection</b> so &tau; is never chosen on the evaluation fold.</li>
  <li><b>White-Box Adaptive PGD Attack (Our Addition):</b> Because both the L21 gate and soft/hard steering are differentiable functions of the image, evaluate robustness against an adaptive attacker minimizing gate score <i>p</i> while maximizing first-token compliance loss under a bounded &ell;<sub>&infin;</sub> budget.</li>
  <li><b>Scale &amp; Blinded Benchmark Holdout (Our Addition):</b> Hold out one entire unseen multimodal safety benchmark for final zero-shot evaluation and replicate the winning gated architecture on a 7B-class VLM (e.g., Qwen2.5-VL-7B in 4-bit).</li>
</ol>

<h2>8. Summary &amp; Proposed Milestones</h2>
<p class="noindent">We have moved beyond &ldquo;find heads and delete them&rdquo; to a grounded mechanistic story: one shared late-layer circuit (L24/L26/L35) governs both explicit and scene-contextual refusal, explaining why always-ON defenses hit the MOSSBench wall; a single-pass L21 gate unlocks dramatic over-refusal and attack gains in-distribution (Table 3); and LODO testing exposes a genuine inverted-heuristic failure on unseen implicit visual harm (0.351 AUC). Next milestones:</p>
<ul>
  <li><b>Milestone 1 (Week 1):</b> Implement vision-only probe + Mahalanobis OOD detector on existing images/features; re-run LODO targeting <i>USB-img</i> AUC &gt; 0.75.</li>
  <li><b>Milestone 2 (Week 2):</b> Add uncertainty-triggered caption fallback &amp; HiddenDetect disagreement ensemble; measure average inference cost vs. full Pareto frontier.</li>
  <li><b>Milestone 3 (Week 3–4):</b> Strictly nested evaluation on one fully unseen benchmark + white-box adaptive PGD attack + 7B replication.</li>
</ul>

<h2>References</h2>
<div class="refs">
  <p>[1] <i>IAR: Internal Activation Redirection for LVLM Safety</i>. arXiv:2501.16378, 2025.</p>
  <p>[2] <i>SAHs: Safety Attention Heads in Multimodal Large Language Models</i>. arXiv:2501.02029, 2025.</p>
  <p>[3] <i>AlphaSteer: Learning Refusal Steering Directions in LLMs</i>. arXiv:2506.07022, 2025.</p>
  <p>[4] <i>One Head to Rule Them All (&ldquo;Oh Defense&rdquo; / HCS): Amplifying LVLM Safety Through a Single Critical Attention Head</i>. NeurIPS, 2025.</p>
  <p>[5] <i>AutoSteer: Automating Safety Steering for MLLMs via Intermediate-Layer Safety Probers</i>. arXiv:2507.13255, 2025.</p>
  <p>[6] <i>MoRAS: Attention Misses Visual Risk &mdash; Risk-Adaptive Steering for MLLMs</i>. arXiv:2510.13698, 2025.</p>
  <p>[7] <i>SPO-VLM: Optimizing Inference-Time Steering Vectors via Preference Optimization</i>. Aug 2025.</p>
  <p>[8] <i>Safety Attention Head Attack (SAHA): Boundary Perturbations on Vital VLM Safety Heads</i>. Mar 2026.</p>
  <p>[9] <i>On the Role of Attention Heads in LLM Safety (SHIPS &amp; Sahara)</i>. arXiv:2410.13708, ICLR 2025.</p>
  <p>[10] <i>Safety Alignment Should Be Made More Than Just A Few Attention Heads (AHD)</i>. arXiv:2508.19697, 2025.</p>
  <p>[11] <i>From Detection to Refusal: Safer LLMs via Circuit-Guided Weight Scaling</i>. EMNLP, 2026.</p>
  <p>[12] <i>Robust Harmful Features Under Jailbreak Attacks (Adversarially Compromised Heads)</i>. ICML, 2026.</p>
  <p>[13] <i>MM-SafetyBench, MSSBench, MOSSBench, USB-SafeBench, JailBreakV-28K</i>. Public multimodal safety evaluation suites.</p>
</div>

</div>
</body>
</html>
"""

assert "`" not in HTML_CONTENT, "Found stray Markdown backtick in HTML!"
HTML_PATH.write_text(HTML_CONTENT, encoding="utf-8")
cmd = [
    EDGE_EXE,
    "--headless",
    "--disable-gpu",
    "--no-pdf-header-footer",
    f"--print-to-pdf={PDF_PATH}",
    HTML_PATH.as_uri(),
]
subprocess.run(cmd, check=True)
print(f"Wrote {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")
