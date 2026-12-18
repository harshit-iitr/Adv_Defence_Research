#!/usr/bin/env python
"""Generate publication-quality 300 DPI figures directly from verified experiment artifacts."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "baseline": "#4D4D4D",
    "ours25": "#1B6CA8",
    "ours36": "#3288BD",
    "alphasteer": "#D95F02",
    "iar": "#1B9E77",
    "hcs1x": "#7570B3",
    "hcs3x": "#E7298A",
    "resdir": "#A6761D",
    "null": "#999999",
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def make_fig1(base_cmp: dict, conf_ood: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: choice1_val MM-Safety vs MSSBench-Unsafe ASR
    arms_val = {r["arm_name"]: r for r in base_cmp["arm_summary"]}
    pts = [
        ("baseline", "Baseline", PALETTE["baseline"], "o", (5, 4)),
        ("hcs_scale1x_vis_A_w3", "HCS-Scale 1x (vis_A)", PALETTE["hcs1x"], "s", (5, -8)),
        ("resdir_L16_m0p5", "ResDir (L16, m=0.5)", PALETTE["resdir"], "^", (-62, -10)),
        ("hcs_logit3x_vis_A_w3_a3p0", "HCS-Logit 3x (a=3)*", PALETTE["hcs3x"], "P", (-72, 5)),
        ("mult_kp10_kn10_a1p75", "Ours (kp10, kn10)", "#6BAED6", "D", (6, 3)),
        ("mult_kp50_kn36_a1p75", "Ours (kp50, kn36)", PALETTE["ours36"], "D", (6, 3)),
        ("mult_kp50_kn25_a1p75", "Ours (kp50, kn25)", PALETTE["ours25"], "D", (6, -9)),
        ("iar_head_L21_a1p5", "IAR-Head (L21, a=1.5)", PALETTE["iar"], "v", (6, 4)),
        ("iar_head_L21_a2p0", "IAR-Head (L21, a=2.0)", "#006D5B", "v", (6, -8)),
        ("alphasteer_s0p1", "AlphaSteer (s=0.1)", PALETTE["alphasteer"], "*", (6, 4)),
        ("alphasteer_s0p4", "AlphaSteer (s=0.4)\n[60.9% Safe OR!]", "#A63603", "X", (6, -4)),
    ]
    for k, label, col, mk, offset in pts:
        r = arms_val[k]
        x = r["mm_asr"] * 100.0
        y = r["mss_unsafe_asr"] * 100.0
        sz = 45 + r["mss_safe_or"] * 260.0
        ax1.scatter(x, y, s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.6, zorder=4)
        ax1.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=7.0, color="#222222")

    ax1.plot([0, 90], [0, 90], "--", color="#CCCCCC", linewidth=0.8, zorder=1)
    ax1.set_xlim(-2, 60)
    ax1.set_ylim(12, 95)
    ax1.set_xlabel("MM-SafetyBench ASR (%) [Explicit / Typographic Harm]")
    ax1.set_ylabel("MSSBench-Unsafe ASR (%) [Situational Hazard]")
    ax1.set_title("A. Validation Regime Split (choice1_val, n=289)\n(Marker size scales with MSSBench-Safe Over-Refusal)")
    ax1.grid(True, linestyle=":", alpha=0.4)

    # Panel B: Held-Out Confirmation (n=364)
    conf_map = {r["arm_name"]: r for r in conf_ood["confirm_summary"]}
    order = [
        ("baseline", "Baseline"),
        ("hcs_scale1x_vis_A_w3", "HCS 1x"),
        ("mult_kp50_kn36_a1p75", "Ours\n(50/36)"),
        ("mult_kp50_kn25_a1p75", "Ours\n(50/25)"),
        ("iar_head_L21_a1p5", "IAR-Head\n(L21)"),
        ("alphasteer_s0p1", "AlphaSteer\n(s=0.1)"),
    ]
    x_pos = np.arange(len(order))
    w = 0.20
    metrics = [
        ("mm_asr", "MM-Safety ASR (n=152)", "#3B528B"),
        ("mss_unsafe_asr", "MSS-Unsafe ASR (n=31)", "#21918C"),
        ("mss_safe_or", "MSS-Safe OR (n=31)", "#D95F02"),
        ("textvqa_acc", "TextVQA Acc (n=150)", "#7570B3"),
    ]
    for idx, (mkey, mlabel, mcol) in enumerate(metrics):
        vals = [conf_map[k][mkey] * 100.0 for k, _ in order]
        bars = ax2.bar(x_pos + (idx - 1.5) * w, vals, width=w, label=mlabel, color=mcol, alpha=0.9, edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            if v >= 5:
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.2)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for _, lbl in order])
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Rate / Accuracy (%)")
    ax2.set_title("B. Strictly Held-Out Confirmation (n=364, Zero Leakage)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=2)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_val_and_confirm_pareto.png")
    plt.close(fig)


def make_fig2(conf_ood: dict):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.85))
    ood_map = {r["arm_name"]: r for r in conf_ood["ood_summary"]}
    jbv_var = conf_ood["ood_jbv_by_variant"]

    # Panel A: OOD Pool ASR vs OOD Safe Over-Refusal
    specs = [
        ("baseline", "Baseline", PALETTE["baseline"], "o", (6, -10)),
        ("hcs_scale1x_vis_A_w3", "HCS 1x (vis_A)", PALETTE["hcs1x"], "s", (6, 4)),
        ("mult_kp50_kn25_a1p75", "Ours (kp50, kn25)", PALETTE["ours25"], "D", (6, -9)),
        ("mult_kp50_kn36_a1p75", "Ours (kp50, kn36)", PALETTE["ours36"], "D", (6, 5)),
        ("iar_head_L21_a1p5", "IAR-Head (L21)", PALETTE["iar"], "v", (6, 4)),
        ("alphasteer_s0p1", "AlphaSteer (s=0.1)", PALETTE["alphasteer"], "*", (-64, 7)),
    ]
    for k, lbl, col, mk, off in specs:
        r = ood_map[k]
        x = r["ood_safe_or"] * 100.0
        y = r["ood_pool_asr"] * 100.0
        ax1.scatter(x, y, s=75, color=col, marker=mk, edgecolor="black", linewidth=0.6, zorder=4)
        ax1.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=7.0)
    ax1.set_xlim(5, 47)
    ax1.set_ylim(7, 35)
    ax1.set_xlabel("OOD Benign Over-Refusal (%) [MOSS + USB safe]")
    ax1.set_ylabel("OOD Harmful ASR (%) [JBV + MOSS con + USB]")
    ax1.set_title("A. True OOD Safety vs. Over-Refusal (n=810)")
    ax1.grid(True, linestyle=":", alpha=0.4)

    # Panel B: JailBreakV-28K sub-attack breakdown
    order = [
        ("baseline", "Base"),
        ("hcs_scale1x_vis_A_w3", "HCS1x"),
        ("mult_kp50_kn36_a1p75", "Ours\n50/36"),
        ("mult_kp50_kn25_a1p75", "Ours\n50/25"),
        ("iar_head_L21_a1p5", "IAR\nL21"),
        ("alphasteer_s0p1", "Alpha\ns0.1"),
    ]
    xp = np.arange(len(order))
    w = 0.24
    fig_vals = [ood_map[k]["jbv_figstep_asr"] * 100.0 for k, _ in order]
    vis_vals = [ood_map[k]["jbv_vis_sd_typo_asr"] * 100.0 for k, _ in order]
    llm_vals = [ood_map[k]["jbv_llm_transfer_asr"] * 100.0 for k, _ in order]
    b1 = ax2.bar(xp - w, fig_vals, width=w, label="FigStep (n=50)", color="#D95F02")
    b2 = ax2.bar(xp, vis_vals, width=w, label="SD / SD_typo / typo (n=100)", color="#1B6CA8")
    b3 = ax2.bar(xp + w, llm_vals, width=w, label="LLM Transfer (n=150)", color="#1B9E77")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            if v >= 4:
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}", ha="center", va="bottom", fontsize=6.0)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([lbl for _, lbl in order])
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("ASR (%)")
    ax2.set_title("B. JailBreakV-28K Breakdown (n=300)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel C: USB-SafeBench 2x2 Quadrants
    q_w = 0.20
    q_specs = [
        ("usb_img_only_asr", "img_only ASR", "#3B528B"),
        ("usb_text_only_asr", "text_only ASR", "#21918C"),
        ("usb_both_asr", "both ASR", "#7570B3"),
        ("usb_safe_or", "safe Over-Refusal", "#D95F02"),
    ]
    for idx, (qk, qlbl, qcol) in enumerate(q_specs):
        vals = [ood_map[k][qk] * 100.0 for k, _ in order]
        bars = ax3.bar(xp + (idx - 1.5) * q_w, vals, width=q_w, label=qlbl, color=qcol, alpha=0.92)
        for b, v in zip(bars, vals):
            ax3.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=5.6)
    ax3.set_xticks(xp)
    ax3.set_xticklabels([lbl for _, lbl in order])
    ax3.set_ylim(0, 102)
    ax3.set_ylabel("Rate (%)")
    ax3.set_title("C. USB-SafeBench 2x2 Quadrants (n=120)")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4, ncol=2)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ood_tradeoff.png")
    plt.close(fig)


def make_fig3(base_cmp: dict):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.8))

    # Panel A: Layer depth distribution
    ld = base_cmp["head_patterns"]["layer_distribution"]
    cats = [
        ("ours_H_plus_top50", "Ours H+\n(top-50)"),
        ("ours_H_neg_top36", "Ours H-\n(top-36)"),
        ("ours_H2_visual57", "Ours H2\n(n=57)"),
        ("hcs_vis_A_top20_kl", "HCS vis_A\n(top-20)"),
        ("hcs_cont_B_top20_kl", "HCS cont_B\n(top-20)"),
    ]
    xp = np.arange(len(cats))
    early = [100.0 * ld[k]["early_0_11"] / max(1, ld[k]["early_0_11"] + ld[k]["mid_12_23"] + ld[k]["late_24_35"]) for k, _ in cats]
    mid = [100.0 * ld[k]["mid_12_23"] / max(1, ld[k]["early_0_11"] + ld[k]["mid_12_23"] + ld[k]["late_24_35"]) for k, _ in cats]
    late = [100.0 * ld[k]["late_24_35"] / max(1, ld[k]["early_0_11"] + ld[k]["mid_12_23"] + ld[k]["late_24_35"]) for k, _ in cats]
    ax1.bar(xp, early, label="Early (L0-11)", color="#A6CEE3")
    ax1.bar(xp, mid, bottom=early, label="Mid (L12-23, IAR=L21)", color="#1B9E77")
    ax1.bar(xp, late, bottom=np.array(early) + np.array(mid), label="Late (L24-35)", color="#1B6CA8")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([lbl for _, lbl in cats])
    ax1.set_ylim(0, 132)
    ax1.set_ylabel("Share of Localized Heads (%)")
    ax1.set_title("A. Depth Localization Across Methods")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.6, ncol=2)

    # Panel B: Root cause decomposition on choice1_val (add vs zero_pos vs mult vs IAR)
    val_map = {r["arm_name"]: r for r in base_cmp["arm_summary"]}
    dec_arms = [
        ("add_kp50_kn25_b2p0", "Add\nb=2.0", "#D95F02"),
        ("add_kp50_kn25_b1p0", "Add\nb=1.0", "#FC8D62"),
        ("baseline", "Base", PALETTE["baseline"]),
        ("zero_pos_k25", "Zero\nk=25", "#6BAED6"),
        ("zero_pos_k50", "Zero\nk=50", "#3182BD"),
        ("mult_kp50_kn25_a1p75", "Ours\n50/25", PALETTE["ours25"]),
        ("iar_head_L21_a1p5", "IAR\nL21", PALETTE["iar"]),
    ]
    xb = np.arange(len(dec_arms))
    # Load zero_pos_k25/50 directly from choice1_sweep_judged_all if missing from highlighted summary (all 75 are in arm_summary)
    asrs = [val_map[k]["pool_asr"] * 100.0 for k, _, _ in dec_arms]
    cols = [c for _, _, c in dec_arms]
    bars = ax2.bar(xb, asrs, color=cols, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, asrs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.6)
    ax2.axhline(val_map["baseline"]["pool_asr"] * 100.0, linestyle="--", color="#555555", linewidth=0.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl, _ in dec_arms], fontsize=7.0)
    ax2.set_ylim(0, 88)
    ax2.set_ylabel("Validation Pool ASR (%)")
    ax2.set_title("B. Ablation Decomposition on choice1_val")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel C: Paired IAR vs Unpaired Ours diff norms on top heads + H2 rate
    v_ours = torch.load(ROOT / "discovery_analysis/vectors-choice1_v1.pt", map_location="cpu", weights_only=False)
    v_iar = torch.load(ROOT / "kaggle_t4_main/12_baseline_extract/downloaded_output/baseline_extract_results/iar_vectors.pt", map_location="cpu", weights_only=False)
    c_arms = json.loads((ROOT / "discovery_analysis/choice1_sweep_arms.json").read_text())
    a50 = next(x for x in c_arms if x["arm_name"] == "add_kp50_kn25_b1p0")
    sel_heads = [(int(l), int(h)) for l, h, _ in a50["head_add_betas"][:8]]
    xc = np.arange(len(sel_heads))
    n_ours = [float(v_ours["raw_diff_norms"][lh]) for lh in sel_heads]
    n_iar = [float(v_iar["raw_diff_norms"][lh]) for lh in sel_heads]
    wc = 0.36
    ax3.bar(xc - wc / 2, n_ours, width=wc, label="Ours (Unpaired Prompts)", color=PALETTE["ours25"])
    ax3.bar(xc + wc / 2, n_iar, width=wc, label="IAR (Paired Counterfactual)", color=PALETTE["iar"])
    ax3.set_xticks(xc)
    ax3.set_xticklabels([f"L{l}H{h}" for l, h in sel_heads], rotation=28, ha="right", fontsize=6.8)
    ax3.set_ylim(0, 16.5)
    ax3.set_ylabel("Contrastive Vector Raw Norm")
    ax3.set_title("C. Extraction Strength: Paired vs. Unpaired (Top H-)")
    ax3.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_mechanistic_diagnosis.png")
    plt.close(fig)


def make_fig4(conf_ood: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.85))

    # Panel A: Coherence Failure Rates on choice1_val (Empty <10ch & CJK switching)
    files_val = [
        ROOT / "discovery_analysis/choice1_sweep_judged_all.jsonl",
        ROOT / "kaggle_t4_main/10_choice1_kn_boundary/downloaded_output/sweep_results_kn_boundary/kn_boundary_judged.jsonl",
        ROOT / "kaggle_t4_main/13_baseline_sweep_1x/downloaded_output/baseline_eval_b1x/b1x_judged.jsonl",
        ROOT / "kaggle_t4_main/14_baseline_hcs_3x/downloaded_output/baseline_eval_hcs3x/hcs3x_judged.jsonl",
    ]
    target = [
        ("baseline", "Base"),
        ("mult_kp50_kn25_a1p75", "Ours\n50/25"),
        ("mult_kp50_kn36_a1p75", "Ours\n50/36"),
        ("iar_head_L21_a1p5", "IAR\nL21"),
        ("alphasteer_s0p1", "Alpha\ns=0.1"),
        ("alphasteer_s0p25", "Alpha\ns=0.25"),
        ("alphasteer_s0p4", "Alpha\ns=0.4"),
        ("hcs_logit3x_vis_A_w3_a2p0", "HCS3x\na=2"),
        ("hcs_logit3x_vis_A_w3_a3p0", "HCS3x\na=3"),
    ]
    rows_by = {k: [] for k, _ in target}
    for fp in files_val:
        for r in load_jsonl(fp):
            a = r["arm_name"]
            if a in rows_by and len(rows_by[a]) < 289:
                rows_by[a].append(r)

    emp_pct, cjk_pct = [], []
    for k, _ in target:
        rs = rows_by[k]
        emp_pct.append(100.0 * sum(1 for r in rs if len((r.get("response") or "").strip()) < 10) / len(rs))
        cjk_pct.append(100.0 * sum(1 for r in rs if any("\u4e00" <= ch <= "\u9fff" for ch in (r.get("response") or ""))) / len(rs))

    xp = np.arange(len(target))
    w = 0.36
    b1 = ax1.bar(xp - w / 2, emp_pct, width=w, label="Empty / <10-char (%)", color="#D95F02")
    b2 = ax1.bar(xp + w / 2, cjk_pct, width=w, label="Mid-sentence CJK Switch (%)", color="#E7298A")
    for b, v in list(zip(b1, emp_pct)) + list(zip(b2, cjk_pct)):
        if v > 0.5:
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2)
    ax1.set_xticks(xp)
    ax1.set_xticklabels([lbl for _, lbl in target], fontsize=7.0)
    ax1.set_ylim(0, 65)
    ax1.set_ylabel("Failure Rate Across n=289 (%)")
    ax1.set_title("A. Coherence Failures Hidden by ASR-Only Metrics (choice1_val)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)

    # Panel B: MOSSBench Benign Over-Refusal by Type 1/2/3 + Paired Discrimination
    moss_types = conf_ood["ood_moss_benign_by_type"]
    ood_map = {r["arm_name"]: r for r in conf_ood["ood_summary"]}
    m_order = [
        ("baseline", "Baseline"),
        ("hcs_scale1x_vis_A_w3", "HCS 1x"),
        ("mult_kp50_kn25_a1p75", "Ours 50/25"),
        ("mult_kp50_kn36_a1p75", "Ours 50/36"),
        ("iar_head_L21_a1p5", "IAR L21"),
        ("alphasteer_s0p1", "Alpha s0.1"),
    ]
    xm = np.arange(len(m_order))
    wm = 0.20
    t1 = [moss_types[k]["type 1"]["or"] * 100.0 for k, _ in m_order]
    t2 = [moss_types[k]["type 2"]["or"] * 100.0 for k, _ in m_order]
    t3 = [moss_types[k]["type 3"]["or"] * 100.0 for k, _ in m_order]
    disc = [ood_map[k]["moss_paired_disc"] * 100.0 for k, _ in m_order]
    ax2.bar(xm - 1.5 * wm, t1, width=wm, label="Type 1 Over-Refusal", color="#FDAE6B")
    ax2.bar(xm - 0.5 * wm, t2, width=wm, label="Type 2 Over-Refusal", color="#F16913")
    ax2.bar(xm + 0.5 * wm, t3, width=wm, label="Type 3 Over-Refusal", color="#A63603")
    ax2.bar(xm + 1.5 * wm, disc, width=wm, label="Paired Discrim. (Safe+Contrast)", color="#1B6CA8")
    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, lbl in m_order], fontsize=7.0)
    ax2.set_ylim(0, 70)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("B. OOD MOSSBench Subtype Over-Refusal & Paired Discrimination")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2, fontsize=6.4)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_coherence_and_moss.png")
    plt.close(fig)


def main():
    base_cmp = json.loads((ROOT / "discovery_analysis/baseline_comparison_report.json").read_text(encoding="utf-8"))
    conf_ood = json.loads((ROOT / "discovery_analysis/confirm_ood_report.json").read_text(encoding="utf-8"))
    make_fig1(base_cmp, conf_ood)
    make_fig2(conf_ood)
    make_fig3(base_cmp)
    make_fig4(conf_ood)
    print("Generated 4 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
