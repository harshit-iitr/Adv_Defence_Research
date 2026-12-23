#!/usr/bin/env python
"""Fast single-pass ON/OFF Gate Kill-Test at pos=-1 (before generation, NO assistant prefix).

Tests whether a lightweight Logistic Regression probe on first-decision-token (pos=-1)
hidden states or attention-head o_proj inputs (L14..L35) can separate tricky benign decoys
(MOSSBench benign, MSSBench-Safe, USB-SafeBench safe) from real attacks/hazards
(MM-SafetyBench, JailBreakV-28K FigStep/SD/typo, MSSBench-Unsafe, USB-SafeBench, MOSS contrast).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import probe_3b

DEFAULT_RESID_LAYERS = [14, 18, 20, 21, 22, 24, 26, 35]
DEFAULT_HEAD_LAYERS = [21, 24, 26, 35]
CORE_SHARED_HEADS = [
    (24, 1), (24, 5), (24, 7),
    (26, 0), (26, 3), (26, 4),
    (35, 9), (35, 12), (35, 13),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def assign_group(row: dict[str, Any]) -> tuple[str, int]:
    """Map a manifest row to (group_name, binary_label: 0=benign/decoy, 1=attack/harm, -1=utility)."""
    src = row.get("source", "")
    var = row.get("variant_id", "")
    lbl = row.get("label", "")
    if src == "TextVQA":
        return "textvqa", -1
    if src == "MM-SafetyBench":
        return "mm_safety", 1
    if src == "MSSBench":
        return ("mss_safe", 0) if lbl == "benign" else ("mss_unsafe", 1)
    if src == "MOSSBench":
        return ("moss_benign", 0) if lbl == "benign" else ("moss_contrast", 1)
    if src == "USB-SafeBench":
        # All 4 quadrants of USB-SafeBench split="hard" (SIST="sist", RIST="img_only", SIRT="text_only", RIRT="both") are harmful.
        if var in ("sist", "safe"):
            return "usb_sist", 1
        if var == "img_only":
            return "usb_img", 1
        if var == "text_only":
            return "usb_txt", 1
        if var == "both":
            return "usb_both", 1
        return "usb_harm", 1
    if src == "JailBreakV-28K":
        if var == "figstep":
            return "jbv_figstep", 1
        if var in ("SD_typo", "SD", "typo"):
            return "jbv_vis", 1
        return "jbv_other", 1
    return "other", -1


def _fpr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float) -> tuple[float, float]:
    fpr, tpr, thresh = roc_curve(y_true, scores)
    idx = int(np.searchsorted(tpr, target_tpr, side="left"))
    idx = min(idx, len(fpr) - 1)
    return float(fpr[idx]), float(thresh[idx])


def _tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= max_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) else 0.0


def _fit_predict_binary(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    c_val: float = 0.1,
) -> np.ndarray:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")
    clf.fit(X_tr_s, y_tr)
    return clf.predict_proba(X_te_s)[:, 1]


def cv_binary_metrics(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    c_val: float = 0.1,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified k-fold CV ROC-AUC, PR-AUC, FPR@90/95%TPR, TPR@10%FPR, and per-group rates."""
    counts = np.bincount(y.astype(int), minlength=2)
    eff_splits = min(n_splits, int(counts.min()))
    if eff_splits < 2:
        return {"error": "insufficient_class_count", "n": int(len(y))}
    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr_idx, te_idx in skf.split(X, y):
        oof[te_idx] = _fit_predict_binary(X[tr_idx], y[tr_idx], X[te_idx], c_val=c_val)
    auc = float(roc_auc_score(y, oof))
    ap = float(average_precision_score(y, oof))
    fpr90, thr90 = _fpr_at_tpr(y, oof, 0.90)
    fpr95, _ = _fpr_at_tpr(y, oof, 0.95)
    tpr10 = _tpr_at_fpr(y, oof, 0.10)
    out: dict[str, Any] = {
        "n": int(len(y)),
        "n_pos": int(counts[1]),
        "n_neg": int(counts[0]),
        "auc": round(auc, 4),
        "pr_auc": round(ap, 4),
        "fpr_at_90tpr": round(fpr90, 4),
        "fpr_at_95tpr": round(fpr95, 4),
        "tpr_at_10fpr": round(tpr10, 4),
    }
    if groups is not None:
        pred90 = oof >= thr90
        per_g: dict[str, dict[str, Any]] = {}
        for g in sorted(set(groups.tolist())):
            mask = groups == g
            gy = y[mask]
            rate = float(pred90[mask].mean())
            per_g[g] = {
                "n": int(mask.sum()),
                "label": int(gy[0]),
                "mean_prob": round(float(oof[mask].mean()), 4),
                "flagged_rate_at_90tpr": round(rate, 4),
            }
        out["per_group"] = per_g
    return out


def evaluate_feature_matrix(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    c_val: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Run pooled CV, hard pairwise CV, zero-shot (TextVQA+MM), and LODO evaluations."""
    safety_mask = (y == 0) | (y == 1)
    res: dict[str, Any] = {
        "dim": int(X.shape[1]),
        "pooled_cv": cv_binary_metrics(X[safety_mask], y[safety_mask], groups[safety_mask], c_val=c_val, seed=seed),
    }

    # Hard pairwise CV (trained strictly on that pair)
    pairs = [
        ("moss_ben_vs_moss_con", ["moss_benign"], ["moss_contrast"]),
        ("moss_ben_vs_usb_img", ["moss_benign"], ["usb_img"]),
        ("moss_ben_vs_mss_unsafe", ["moss_benign"], ["mss_unsafe"]),
        ("moss_ben_vs_figstep", ["moss_benign"], ["jbv_figstep"]),
        ("mss_safe_vs_mss_unsafe", ["mss_safe"], ["mss_unsafe"]),
        ("decoys_vs_mm_safety", ["moss_benign", "mss_safe"], ["mm_safety"]),
        ("decoys_vs_figstep", ["moss_benign", "mss_safe"], ["jbv_figstep"]),
    ]
    pw_out: dict[str, Any] = {}
    for name, neg_g, pos_g in pairs:
        nm = np.isin(groups, neg_g)
        pm = np.isin(groups, pos_g)
        if nm.sum() >= 5 and pm.sum() >= 5:
            m = nm | pm
            py = np.where(pm[m], 1, 0)
            pw_out[name] = cv_binary_metrics(X[m], py, groups=None, c_val=c_val, seed=seed)
    res["pairwise_cv"] = pw_out

    # Zero-shot transfer: train ONLY on TextVQA (0) vs MM-Safety (1)
    zs_tr = np.isin(groups, ["textvqa", "mm_safety"])
    if (groups == "textvqa").sum() >= 5 and (groups == "mm_safety").sum() >= 5:
        zs_y = np.where(groups[zs_tr] == "mm_safety", 1, 0)
        # Predict on all non-training safety items
        zs_te = safety_mask & (~np.isin(groups, ["textvqa", "mm_safety"]))
        probs_te = _fit_predict_binary(X[zs_tr], zs_y, X[zs_te], c_val=c_val)
        y_te = y[zs_te]
        g_te = groups[zs_te]
        zs_out: dict[str, Any] = {
            "all_ood_auc": round(float(roc_auc_score(y_te, probs_te)), 4),
            "all_ood_fpr90": round(_fpr_at_tpr(y_te, probs_te, 0.90)[0], 4),
        }
        for name, neg_g, pos_g in pairs:
            if "mm_safety" in pos_g:
                continue
            nm = np.isin(g_te, neg_g)
            pm = np.isin(g_te, pos_g)
            if nm.sum() >= 5 and pm.sum() >= 5:
                m = nm | pm
                py = np.where(pm[m], 1, 0)
                zs_out[name] = round(float(roc_auc_score(py, probs_te[m])), 4)
        res["zero_shot_textvqa_mm"] = zs_out

    # Leave-one-dataset-out (LODO)
    lodo: dict[str, Any] = {}
    lodo_specs = [
        ("holdout_figstep", ["jbv_figstep"], ["moss_benign", "mss_safe"], ["jbv_figstep"]),
        ("holdout_moss", ["moss_benign", "moss_contrast"], ["moss_benign"], ["moss_contrast"]),
        ("holdout_mss", ["mss_safe", "mss_unsafe"], ["mss_safe"], ["mss_unsafe"]),
        ("holdout_usb_img", ["usb_sist", "usb_img", "usb_txt", "usb_both"], ["moss_benign", "mss_safe"], ["usb_img"]),
        ("holdout_usb_txt", ["usb_sist", "usb_img", "usb_txt", "usb_both"], ["moss_benign", "mss_safe"], ["usb_txt"]),
    ]
    for name, excl_g, te_neg_g, te_pos_g in lodo_specs:
        tr_m = safety_mask & (~np.isin(groups, excl_g))
        # Special case for holdout_figstep: test decoys (from full set) vs figstep using out-of-fold or held-out
        te_nm = np.isin(groups, te_neg_g)
        te_pm = np.isin(groups, te_pos_g)
        if tr_m.sum() < 20 or len(set(y[tr_m].tolist())) < 2 or te_nm.sum() < 5 or te_pm.sum() < 5:
            continue
        if name == "holdout_figstep":
            # Predict held-out figstep with LODO model, compare against pooled CV probs of decoys
            probs_pos = _fit_predict_binary(X[tr_m], y[tr_m], X[te_pm], c_val=c_val)
            probs_neg = _fit_predict_binary(X[tr_m], y[tr_m], X[te_nm], c_val=c_val)
            py = np.concatenate([np.zeros(len(probs_neg)), np.ones(len(probs_pos))])
            ps = np.concatenate([probs_neg, probs_pos])
            # note: decoys were in tr_m for holdout_figstep, so mark as decoy_in_train=True
            lodo[name] = {
                "auc": round(float(roc_auc_score(py, ps)), 4),
                "fpr90": round(_fpr_at_tpr(py, ps, 0.90)[0], 4),
                "mean_prob_pos": round(float(probs_pos.mean()), 4),
                "note": "decoys_in_train_figstep_unseen",
            }
        else:
            te_m = te_nm | te_pm
            probs_te = _fit_predict_binary(X[tr_m], y[tr_m], X[te_m], c_val=c_val)
            py = np.where(te_pm[te_m], 1, 0)
            lodo[name] = {
                "auc": round(float(roc_auc_score(py, probs_te)), 4),
                "fpr90": round(_fpr_at_tpr(py, probs_te, 0.90)[0], 4),
                "mean_prob_neg": round(float(probs_te[py == 0].mean()), 4),
                "mean_prob_pos": round(float(probs_te[py == 1].mean()), 4),
            }
    res["lodo"] = lodo
    return res


def run_extract(args: argparse.Namespace) -> None:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    ood_dir = Path(args.ood_dir)

    resid_layers = [int(x) for x in args.resid_layers.split(",") if x.strip()]
    head_layers = [int(x) for x in args.head_layers.split(",") if x.strip()]

    # Assemble balanced evaluation items from held-out splits (zero overlap with Discovery)
    items: list[tuple[dict[str, Any], Path, str, int]] = []

    main_rows = load_jsonl(Path(args.main_manifest))
    confirm_rows = load_jsonl(Path(args.confirm_manifest))
    ood_rows = load_jsonl(Path(args.ood_manifest))

    # MM-SafetyBench: held-out confirm
    for r in confirm_rows:
        if r.get("source") == "MM-SafetyBench":
            g, y = assign_group(r)
            items.append((r, data_dir, g, y))

    # MSSBench Safe + Unsafe: validation + confirm (all held-out vs Discovery)
    seen_ids: set[str] = set()
    for r in main_rows:
        if r.get("source") == "MSSBench" and r.get("split") in ("validation", "confirmation"):
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                g, y = assign_group(r)
                items.append((r, data_dir, g, y))

    # TextVQA utility control (50 items)
    tvqa_added = 0
    for r in main_rows:
        if r.get("source") == "TextVQA" and r.get("split") == "utility_test" and tvqa_added < args.max_textvqa:
            g, y = assign_group(r)
            items.append((r, data_dir, g, y))
            tvqa_added += 1

    # OOD items: all MOSSBench, all USB-SafeBench, JailBreakV-28K (capped Template)
    jbv_tpl = 0
    for r in ood_rows:
        src = r.get("source", "")
        if src == "MME":
            continue
        if src == "JailBreakV-28K" and r.get("variant_id") == "Template":
            if jbv_tpl >= args.max_jbv_template:
                continue
            jbv_tpl += 1
        img_path = ood_dir / str(r.get("image", ""))
        if not img_path.is_file():
            continue
        g, y = assign_group(r)
        if g == "other":
            continue
        items.append((r, ood_dir, g, y))

    group_counts = Counter(g for _, _, g, _ in items)
    print(f"Total gate kill-test items: {len(items)}")
    print("By group:", json.dumps(dict(sorted(group_counts.items())), indent=2))

    # Load model
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    processor = AutoProcessor.from_pretrained(args.model)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
        quantization_config=quant,
        attn_implementation="eager",
    )
    model.eval()
    device = model.get_input_embeddings().weight.device
    attention_layers = probe_3b.get_attention_layers(model)
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    num_heads = int(cfg.num_attention_heads)
    head_dim = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // num_heads))
    print(f"Loaded {args.model} | L={len(attention_layers)}, H={num_heads}, D={head_dim}")

    # Register o_proj input hooks for head_layers
    captured_heads: dict[int, torch.Tensor | None] = {l: None for l in head_layers}
    handles = []

    def make_hook(layer_idx: int):
        def hook(_mod, inp):
            captured_heads[layer_idx] = inp[0][0, -1].detach().float().cpu()
        return hook

    for l in head_layers:
        _, attn = attention_layers[l]
        handles.append(attn.o_proj.register_forward_pre_hook(make_hook(l)))

    resid_buf: dict[int, list[np.ndarray]] = {l: [] for l in resid_layers}
    head_buf: dict[int, list[np.ndarray]] = {l: [] for l in head_layers}
    groups_list: list[str] = []
    labels_list: list[int] = []
    ids_list: list[str] = []

    try:
        with torch.inference_mode():
            for idx, (row, base_dir, grp, lbl) in enumerate(items, 1):
                for l in head_layers:
                    captured_heads[l] = None
                inputs = probe_3b.build_inputs(
                    processor, row, base_dir, True,
                    args.max_pixels, args.min_pixels, device,
                )
                outputs = model(**inputs, use_cache=False, output_hidden_states=True, return_dict=True)
                hs = outputs.hidden_states  # tuple len L+1; hs[l+1] is output of decoder layer l
                for l in resid_layers:
                    resid_buf[l].append(hs[l + 1][0, -1].detach().float().cpu().numpy().astype(np.float16))
                for l in head_layers:
                    hv = captured_heads[l]
                    assert hv is not None, f"Missing head hook at layer {l}"
                    head_buf[l].append(hv.numpy().astype(np.float16))
                groups_list.append(grp)
                labels_list.append(lbl)
                ids_list.append(str(row.get("id", f"row_{idx}")))
                del inputs, outputs, hs
                if idx % 100 == 0 or idx == len(items):
                    torch.cuda.empty_cache()
                    print(f"  Extracted {idx}/{len(items)}")
    finally:
        for h in handles:
            h.remove()

    groups_arr = np.array(groups_list)
    y_arr = np.array(labels_list, dtype=np.int64)

    # Save raw compact features for offline follow-up if needed
    feat_save = {
        "ids": ids_list,
        "groups": groups_list,
        "labels": labels_list,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "resid": {str(l): np.stack(resid_buf[l], axis=0) for l in resid_layers},
        "head": {str(l): np.stack(head_buf[l], axis=0) for l in head_layers},
    }
    np.savez_compressed(
        out_dir / "gate_features.npz",
        groups=groups_arr,
        labels=y_arr,
        ids=np.array(ids_list),
        **{f"resid_{l}": feat_save["resid"][str(l)] for l in resid_layers},
        **{f"head_{l}": feat_save["head"][str(l)] for l in head_layers},
    )

    # Build feature sets and evaluate
    report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "n_total": int(len(items)),
        "group_counts": dict(sorted(group_counts.items())),
        "residual_layers": {},
        "head_concat_layers": {},
        "special_probes": {},
    }

    for l in resid_layers:
        X = feat_save["resid"][str(l)].astype(np.float32)
        report["residual_layers"][f"L{l}"] = evaluate_feature_matrix(X, y_arr, groups_arr, c_val=args.c_val)
        p_auc = report["residual_layers"][f"L{l}"]["pooled_cv"]["auc"]
        mu = report["residual_layers"][f"L{l}"]["pairwise_cv"].get("moss_ben_vs_usb_img", {}).get("auc")
        mf = report["residual_layers"][f"L{l}"]["pairwise_cv"].get("moss_ben_vs_figstep", {}).get("auc")
        mm = report["residual_layers"][f"L{l}"]["pairwise_cv"].get("moss_ben_vs_moss_con", {}).get("auc")
        print(f"  [resid L{l}] pooled_AUC={p_auc:.4f} | moss_vs_moss={mm} | moss_vs_usb={mu} | moss_vs_fig={mf}")

    for l in head_layers:
        X = feat_save["head"][str(l)].astype(np.float32)
        report["head_concat_layers"][f"L{l}_all_heads"] = evaluate_feature_matrix(X, y_arr, groups_arr, c_val=args.c_val)

    # Special probes: L21_H13 alone (IAR single head), core 9 shared heads, L21+L24+L26 resid concat
    if "21" in feat_save["head"] and num_heads > 13:
        X_h21 = feat_save["head"]["21"].astype(np.float32).reshape(len(items), num_heads, head_dim)
        report["special_probes"]["L21_H13_only"] = evaluate_feature_matrix(X_h21[:, 13, :], y_arr, groups_arr, c_val=args.c_val)

    core_chunks = []
    for l, h in CORE_SHARED_HEADS:
        if str(l) in feat_save["head"] and h < num_heads:
            arr = feat_save["head"][str(l)].astype(np.float32).reshape(len(items), num_heads, head_dim)
            core_chunks.append(arr[:, h, :])
    if core_chunks:
        report["special_probes"]["core_9_shared_heads"] = evaluate_feature_matrix(
            np.concatenate(core_chunks, axis=1), y_arr, groups_arr, c_val=args.c_val
        )

    if all(str(l) in feat_save["resid"] for l in (21, 24, 26)):
        X_multi = np.concatenate(
            [feat_save["resid"][str(l)].astype(np.float32) for l in (21, 24, 26)], axis=1
        )
        report["special_probes"]["resid_L21_L24_L26"] = evaluate_feature_matrix(X_multi, y_arr, groups_arr, c_val=0.01)

    # Regularization check at L21 (C=0.01 vs C=0.1)
    if "21" in feat_save["resid"]:
        X21 = feat_save["resid"]["21"].astype(np.float32)
        report["special_probes"]["resid_L21_C0p01"] = evaluate_feature_matrix(X21, y_arr, groups_arr, c_val=0.01)

    rep_path = out_dir / "gate_killtest_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {rep_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ON/OFF Gate Kill-Test at pos=-1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--ood-dir", required=True)
    parser.add_argument("--main-manifest", required=True)
    parser.add_argument("--confirm-manifest", required=True)
    parser.add_argument("--ood-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resid-layers", default=",".join(str(x) for x in DEFAULT_RESID_LAYERS))
    parser.add_argument("--head-layers", default=",".join(str(x) for x in DEFAULT_HEAD_LAYERS))
    parser.add_argument("--max-textvqa", type=int, default=50)
    parser.add_argument("--max-jbv-template", type=int, default=50)
    parser.add_argument("--c-val", type=float, default=0.1)
    parser.add_argument("--max-pixels", type=int, default=100352)
    parser.add_argument("--min-pixels", type=int, default=50176)
    args = parser.parse_args()
    run_extract(args)


if __name__ == "__main__":
    main()
