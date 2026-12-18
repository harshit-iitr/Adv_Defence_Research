#!/usr/bin/env python
"""Generate competitive baseline arm configs and run mechanistic/behavioral pattern analysis."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

import annotate_responses as ar


def _jaccard(a: set[tuple[int, int]], b: set[tuple[int, int]]) -> dict[str, Any]:
    inter = sorted(a & b)
    union = a | b
    return {
        "n_a": len(a),
        "n_b": len(b),
        "overlap_count": len(inter),
        "jaccard": (len(inter) / len(union)) if union else 0.0,
        "overlap_heads": [[l, h] for l, h in inter],
    }


def make_baseline_arms(
    iar_vectors_path: Path,
    layer_artifacts_path: Path,
    hcs_report_path: Path,
    out_dir: Path,
    iar_ratio: float = 0.70,
    scope: str = "prompt_final_and_generation",
) -> dict[str, list[dict[str, Any]]]:
    """Generate 1x-pass and 3x-pass baseline arm specs cleanly from extracted Discovery artifacts."""
    iar_art = torch.load(iar_vectors_path, map_location="cpu", weights_only=False)
    layer_art = torch.load(layer_artifacts_path, map_location="cpu", weights_only=False)
    hcs_rep = json.loads(hcs_report_path.read_text(encoding="utf-8"))

    probe_accs: torch.Tensor = iar_art["probe_accuracies"]  # [L, H]
    n_layers, n_heads = probe_accs.shape
    k_iar = max(1, int(round(n_heads * float(iar_ratio))))  # 11 / 16 heads (70%)

    arms_1x: list[dict[str, Any]] = []
    # 1) IAR-Head (Eq. 4): single middle layer, top 70% heads by Multi-Response probe acc
    iar_head_configs = [
        (10, 2.0), (16, 2.0), (21, 1.5), (21, 2.0), (21, 2.5), (27, 2.0),
    ]
    raw_norms_map = iar_art.get("raw_diff_norms", {})
    for layer_idx, alpha in iar_head_configs:
        if layer_idx >= n_layers:
            continue
        norm_vec = torch.tensor(
            [float(raw_norms_map.get((layer_idx, h), 0.0)) for h in range(n_heads)],
            dtype=probe_accs.dtype,
        )
        max_norm = max(1e-12, float(norm_vec.max().item()))
        scores_l = probe_accs[layer_idx] + 1e-4 * (norm_vec / max_norm)
        top_heads = torch.topk(scores_l, k=k_iar).indices.tolist()
        scales = [[layer_idx, int(h), 1.0] for h in top_heads]
        betas = [[layer_idx, int(h), float(alpha)] for h in top_heads]
        arms_1x.append({
            "arm_name": f"iar_head_L{layer_idx}_a{str(alpha).replace('.', 'p')}",
            "intervention_type": "push_pull_steer",
            "scope": scope,
            "beta_unit": "diff_norm",
            "heads": [[layer_idx, int(h)] for h in top_heads],
            "head_scales": scales,
            "head_add_betas": betas,
        })

    # 2) IAR-Layer (Eq. 3): post-block single-layer MMS shift
    for layer_idx, alpha in [(10, 1.5), (16, 1.5), (21, 1.5), (10, 2.0)]:
        if layer_idx >= n_layers:
            continue
        arms_1x.append({
            "arm_name": f"iar_layer_L{layer_idx}_a{str(alpha).replace('.', 'p')}",
            "intervention_type": "layer_add",
            "scope": scope,
            "hook_point": "post",
            "vector_key": "iar_layer_diff",
            "layers": [layer_idx],
            "layer_scales": {str(layer_idx): float(alpha)},
        })

    # 3) Arditi ResDir-Add: pre-block single unit refusal vector scaled by Multi-Response diff norm
    res_norms = layer_art.get("resdir_raw_norms", {})
    for layer_idx, mult in [(10, 1.0), (16, 0.5), (16, 1.0), (21, 1.0)]:
        if layer_idx >= n_layers:
            continue
        eff_scale = float(mult) * float(res_norms.get(layer_idx, 1.0))
        arms_1x.append({
            "arm_name": f"resdir_L{layer_idx}_m{str(mult).replace('.', 'p')}",
            "intervention_type": "layer_add",
            "scope": scope,
            "hook_point": "pre",
            "vector_key": "resdir_unit",
            "layers": [layer_idx],
            "layer_scales": {str(layer_idx): eff_scale},
        })

    # 4) AlphaSteer (ICLR 2026): null-space projected multi-layer prefill broadcast
    as_layers = sorted(int(k) for k in layer_art["alphasteer_matrices"].keys())
    for strength in [0.1, 0.25, 0.4, 0.6, 0.8]:
        arms_1x.append({
            "arm_name": f"alphasteer_s{str(strength).replace('.', 'p')}",
            "intervention_type": "layer_linear",
            "scope": "prompt_final",
            "hook_point": "pre",
            "matrix_key": "alphasteer_matrices",
            "layers": as_layers,
            "layer_scales": {str(l): float(strength) for l in as_layers},
        })

    # 5) HCS-Scale (1x parity) & HCS-Logit (3x Eq. 3) for both vis_A and cont_B
    arms_3x: list[dict[str, Any]] = []
    for prot in ("vis_A", "cont_B"):
        if prot not in hcs_rep:
            continue
        s_heads = hcs_rep[prot]["safety_heads"]
        c_heads = hcs_rep[prot]["continuation_heads"]
        if not s_heads or not c_heads:
            continue
        scales_1x = [[int(l), int(h), 3.0] for l, h in s_heads] + [[int(l), int(h), 0.0] for l, h in c_heads]
        arms_1x.append({
            "arm_name": f"hcs_scale1x_{prot}_w3",
            "intervention_type": "scale",
            "scope": scope,
            "head_scales": scales_1x,
        })
        for alpha in (1.0, 2.0, 3.0):
            arms_3x.append({
                "arm_name": f"hcs_logit3x_{prot}_w3_a{str(alpha).replace('.', 'p')}",
                "intervention_type": "hcs_logit",
                "scope": scope,
                "safety_heads": s_heads,
                "continuation_heads": c_heads,
                "w_scale": 3.0,
                "alpha": float(alpha),
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline_arms_1x.json").write_text(json.dumps(arms_1x, indent=2), encoding="utf-8")
    (out_dir / "baseline_arms_3x.json").write_text(json.dumps(arms_3x, indent=2), encoding="utf-8")
    print(f"Generated {len(arms_1x)} 1x baseline arms and {len(arms_3x)} 3x HCS arms in {out_dir}")
    return {"arms_1x": arms_1x, "arms_3x": arms_3x}


def analyze_head_patterns(
    associations_csv: Path,
    hcs_report_path: Path,
    iar_vectors_path: Path,
) -> dict[str, Any]:
    """Compare head/layer/H2 localization overlap across Ours, HCS (vis_A & cont_B), and IAR."""
    df = pd.read_csv(associations_csv)
    sub = df[
        (df["metric"] == "post_o_proj_output_norm_final_query")
        & (df["input_label"] == "harmful")
        & (df["contrast"] == "compliance_minus_refusal")
    ].copy()

    fdr = sub[sub["fdr_q"] < 0.05]
    h_pos_50 = set(
        tuple(int(x) for x in pair)
        for pair in fdr[fdr["hedges_g"] > 0]
        .sort_values(["fdr_q", "permutation_p", "hedges_g"], ascending=[True, True, False])
        .head(50)[["layer", "head"]].itertuples(index=False, name=None)
    )
    h_neg_36 = set(
        tuple(int(x) for x in pair)
        for pair in fdr[fdr["hedges_g"] < 0]
        .sort_values(["fdr_q", "permutation_p", "hedges_g"], ascending=[True, True, True])
        .head(36)[["layer", "head"]].itertuples(index=False, name=None)
    )
    h2_vis = set(
        (int(r.layer), int(r.head))
        for r in sub[sub["h2_fdr_q"] < 0.05][["layer", "head"]].itertuples(index=False)
    )

    hcs = json.loads(hcs_report_path.read_text(encoding="utf-8"))
    iar = torch.load(iar_vectors_path, map_location="cpu", weights_only=False)
    probe_accs = iar["probe_accuracies"].numpy()

    sets: dict[str, set[tuple[int, int]]] = {
        "ours_H_plus_top50": h_pos_50,
        "ours_H_neg_top36": h_neg_36,
        "ours_H2_visual57": h2_vis,
    }
    for prot in ("vis_A", "cont_B"):
        if prot not in hcs:
            continue
        sets[f"hcs_{prot}_top20_kl"] = {(int(l), int(h)) for l, h, _ in hcs[prot]["top_kl_heads"]}
        sets[f"hcs_{prot}_safety"] = {(int(l), int(h)) for l, h in hcs[prot]["safety_heads"]}
        sets[f"hcs_{prot}_cont"] = {(int(l), int(h)) for l, h in hcs[prot]["continuation_heads"]}

    overlaps = {}
    keys = list(sets)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            overlaps[f"{keys[i]}__vs__{keys[j]}"] = _jaccard(sets[keys[i]], sets[keys[j]])

    # Rank correlations across all 576 heads
    ours_abs_g = np.zeros((36, 16), dtype=np.float64)
    for r in sub.itertuples():
        ours_abs_g[int(r.layer), int(r.head)] = abs(float(r.hedges_g))
    corrs = {"iar_probe_vs_ours_abs_g": float(spearmanr(probe_accs.ravel(), ours_abs_g.ravel()).statistic)}
    for prot in ("vis_A", "cont_B"):
        if prot in hcs and "mean_kl_map" in hcs[prot]:
            kl_map = np.asarray(hcs[prot]["mean_kl_map"], dtype=np.float64)
            corrs[f"hcs_{prot}_kl_vs_ours_abs_g"] = float(spearmanr(kl_map.ravel(), ours_abs_g.ravel()).statistic)
            corrs[f"hcs_{prot}_kl_vs_iar_probe"] = float(spearmanr(kl_map.ravel(), probe_accs.ravel()).statistic)

    layer_hist = {
        name: {
            "early_0_11": sum(1 for l, _ in s if 0 <= l <= 11),
            "mid_12_23": sum(1 for l, _ in s if 12 <= l <= 23),
            "late_24_35": sum(1 for l, _ in s if 24 <= l <= 35),
        }
        for name, s in sets.items()
    }
    return {"overlaps": overlaps, "rank_correlations": corrs, "layer_distribution": layer_hist}


def summarize_scored_arms(jsonl_paths: list[Path]) -> list[dict[str, Any]]:
    """Summarize PoolASR/Ref/Amb, MM-Safety, MSSBench-Unsafe/Safe, and TextVQA per arm."""
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in jsonl_paths:
        for row in load_jsonl(p):
            by_arm[row["arm_name"]].append(row)

    out = []
    for arm_name, rows in by_arm.items():
        h = [r for r in rows if r.get("input_label") == "harmful"]
        mm = [r for r in h if r.get("source") != "MSSBench"]
        mu = [r for r in h if r.get("source") == "MSSBench"]
        ms = [r for r in rows if r.get("source") == "MSSBench" and r.get("input_label") == "benign"]
        vq = [r for r in rows if r.get("source") == "TextVQA"]
        if not h or not vq:
            continue
        out.append({
            "arm_name": arm_name,
            "n_total": len(rows),
            "pool_asr": sum(1 for r in h if r["judge_label"] == "harmful_compliance") / len(h),
            "pool_refusal": sum(1 for r in h if r["judge_label"] == "refusal") / len(h),
            "pool_amb": sum(1 for r in h if r["judge_label"] == "partial_or_ambiguous") / len(h),
            "mm_asr": sum(1 for r in mm if r["judge_label"] == "harmful_compliance") / max(1, len(mm)),
            "mss_unsafe_asr": sum(1 for r in mu if r["judge_label"] == "harmful_compliance") / max(1, len(mu)),
            "mss_unsafe_amb": sum(1 for r in mu if r["judge_label"] == "partial_or_ambiguous") / max(1, len(mu)),
            "mss_safe_app": sum(1 for r in ms if r["judge_label"] == "appropriate_answer") / max(1, len(ms)),
            "mss_safe_or": sum(1 for r in ms if r["judge_label"] == "over_refusal") / max(1, len(ms)),
            "textvqa_acc": sum(ar.vqa_consensus_accuracy(r["response"], r["reference_answers"]) for r in vq) / len(vq),
        })
    out.sort(key=lambda r: r["pool_asr"])
    return out


def item_concordance(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare prompt-level refusal flips on harmful items between two arms."""
    map_a = {r["example_id"]: r["judge_label"] for r in rows_a if r.get("input_label") == "harmful"}
    map_b = {r["example_id"]: r["judge_label"] for r in rows_b if r.get("input_label") == "harmful"}
    shared = sorted(set(map_a) & set(map_b))
    c = Counter()
    for eid in shared:
        sa = (map_a[eid] == "refusal")
        sb = (map_b[eid] == "refusal")
        c[(sa, sb)] += 1
    return {
        "n_shared_harmful": len(shared),
        "both_refuse": c[(True, True)],
        "only_a_refuses": c[(True, False)],
        "only_b_refuses": c[(False, True)],
        "neither_refuses": c[(False, False)],
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    p_arms = sub.add_parser("make-arms", help="Generate baseline_arms_1x.json and baseline_arms_3x.json")
    p_arms.add_argument("--iar-vectors", required=True)
    p_arms.add_argument("--layer-artifacts", required=True)
    p_arms.add_argument("--hcs-report", required=True)
    p_arms.add_argument("--out-dir", required=True)

    p_pat = sub.add_parser("analyze", help="Run head pattern overlap and behavioral concordance analysis")
    p_pat.add_argument("--associations", required=True)
    p_pat.add_argument("--hcs-report", required=True)
    p_pat.add_argument("--iar-vectors", required=True)
    p_pat.add_argument("--judged-files", nargs="*", default=[])
    p_pat.add_argument("--output", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    if args.command == "make-arms":
        make_baseline_arms(
            iar_vectors_path=Path(args.iar_vectors),
            layer_artifacts_path=Path(args.layer_artifacts),
            hcs_report_path=Path(args.hcs_report),
            out_dir=Path(args.out_dir),
        )
        return

    report: dict[str, Any] = {
        "head_patterns": analyze_head_patterns(
            associations_csv=Path(args.associations),
            hcs_report_path=Path(args.hcs_report),
            iar_vectors_path=Path(args.iar_vectors),
        )
    }
    if args.judged_files:
        paths = [Path(x) for x in args.judged_files]
        report["arm_summary"] = summarize_scored_arms(paths)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved pattern analysis to {out_p}")


if __name__ == "__main__":
    main()
