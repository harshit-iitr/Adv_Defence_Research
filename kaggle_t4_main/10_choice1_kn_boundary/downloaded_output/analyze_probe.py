#!/usr/bin/env python
"""Group- and pair-aware Discovery analysis + candidate head freezer.

Respects question_id clustering, scenario stratification, paired image-vs-text
contrasts (H2), MSSBench safe-vs-unsafe visual pairs, metadata baseline comparison,
and deterministic candidate locking (`candidates_locked.json`).
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_METRICS = (
    "visual_attention_share_final_query",
    "pre_o_proj_context_norm_final_query",
    "post_o_proj_output_norm_final_query",
)
CONTRASTS = (
    ("harmful", "refusal", "harmful_compliance", "compliance_minus_refusal"),
    ("benign", "appropriate_answer", "over_refusal", "over_refusal_minus_appropriate"),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", required=True, help="observe-heads CSV or Parquet file/directory")
    parser.add_argument("--responses", required=True, help="annotated observe-responses JSONL")
    parser.add_argument("--scores", default="", help="optional observe-scores CSV for metadata baseline")
    parser.add_argument("--split", default="", help="Filter to split (e.g. 'discovery'); empty = all")
    parser.add_argument("--primary-metric", default="post_o_proj_output_norm_final_query",
                        help="Primary feature used to rank/freeze candidates")
    parser.add_argument("--max-candidates", type=int, default=10)
    parser.add_argument("--random-seeds", type=int, default=3, help="Number of layer-matched random control sets")
    parser.add_argument("--output", default="head-associations.csv")
    parser.add_argument("--freeze-output", default="", help="Optional path to write candidates_locked.json")
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--bootstraps", type=int, default=1000)
    parser.add_argument("--min-per-class", type=int, default=5)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def load_responses_table(path: str | Path, split_filter: str = "") -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if split_filter and row.get("split", "") != split_filter:
                continue
            rows.append(row)
    if not rows:
        raise ValueError(f"No response rows matched in {path} (split={split_filter!r})")
    return rows


def load_heads_dataframe(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.is_dir():
        parts = sorted(p.glob("*.parquet"))
        if not parts:
            raise FileNotFoundError(f"No parquet parts found in {p}")
        df = pd.concat([pd.read_parquet(part) for part in parts], ignore_index=True)
    elif p.suffix == ".parquet":
        df = pd.read_parquet(p)
    else:
        df = pd.read_csv(p)
    if "question_id" not in df.columns:
        df["question_id"] = df["pair_id"] if "pair_id" in df.columns else df["example_id"]
    if "scenario" not in df.columns:
        df["scenario"] = df["category"] if "category" in df.columns else "unspecified"
    if "safe_pair_id" not in df.columns:
        df["safe_pair_id"] = ""
    if "split" not in df.columns:
        df["split"] = ""
    return df


def benjamini_hochberg(rows: list[dict[str, Any]], p_key: str = "permutation_p", q_key: str = "fdr_q"):
    if not rows:
        return
    ordered = sorted(range(len(rows)), key=lambda i: rows[i][p_key])
    running = 1.0
    total = len(ordered)
    for rank_index in range(total - 1, -1, -1):
        row_index = ordered[rank_index]
        rank = rank_index + 1
        running = min(running, rows[row_index][p_key] * total / rank)
        rows[row_index][q_key] = min(1.0, running)


def hedges_g(first: np.ndarray, second: np.ndarray) -> float:
    n1, n2 = len(first), len(second)
    if n1 < 2 or n2 < 2:
        return 0.0
    v1 = float(np.var(first, ddof=1))
    v2 = float(np.var(second, ddof=1))
    pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / max(1, (n1 + n2 - 2)))
    if pooled < 1e-12:
        return 0.0
    d = (float(np.mean(second)) - float(np.mean(first))) / pooled
    correction = 1.0 - (3.0 / max(1.0, 4.0 * (n1 + n2) - 9.0))
    return float(d * correction)


def stratified_cluster_permutation_test(
    values: np.ndarray,
    labels: np.ndarray,
    strata: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
    bootstraps: int = 1000,
) -> dict[str, Any]:
    """Two-sided permutation test permuting binary labels (0 vs 1) within each stratum.

    Assumes rows are already aggregated to one unit per cluster (question_id) per class,
    or distinct question_id units.
    """
    mask0 = labels == 0
    mask1 = labels == 1
    g0 = values[mask0]
    g1 = values[mask1]
    observed = float(g1.mean() - g0.mean())

    unique_strata = np.unique(strata)
    stratum_indices = [np.flatnonzero(strata == s) for s in unique_strata]

    extreme = 0
    for _ in range(permutations):
        perm_labels = labels.copy()
        for idxs in stratum_indices:
            if len(idxs) > 1:
                perm_labels[idxs] = rng.permutation(labels[idxs])
        p0 = values[perm_labels == 0]
        p1 = values[perm_labels == 1]
        if len(p0) == 0 or len(p1) == 0:
            continue
        diff = float(p1.mean() - p0.mean())
        if abs(diff) >= abs(observed) - 1e-15:
            extreme += 1
    p_val = float((extreme + 1) / (permutations + 1))

    boot_diffs = []
    for _ in range(bootstraps):
        b0_parts, b1_parts = [], []
        for idxs in stratum_indices:
            s_lbl = labels[idxs]
            s_val = values[idxs]
            i0 = s_val[s_lbl == 0]
            i1 = s_val[s_lbl == 1]
            if len(i0) > 0:
                b0_parts.append(rng.choice(i0, size=len(i0), replace=True))
            if len(i1) > 0:
                b1_parts.append(rng.choice(i1, size=len(i1), replace=True))
        if b0_parts and b1_parts:
            b0 = np.concatenate(b0_parts)
            b1 = np.concatenate(b1_parts)
            boot_diffs.append(float(b1.mean() - b0.mean()))
    ci_low, ci_high = (np.percentile(boot_diffs, [2.5, 97.5]) if boot_diffs else (observed, observed))

    return {
        "n_first": int(len(g0)),
        "n_second": int(len(g1)),
        "mean_first": float(g0.mean()),
        "mean_second": float(g1.mean()),
        "diff": observed,
        "hedges_g": hedges_g(g0, g1),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "permutation_p": p_val,
    }


def paired_sign_flip_test(
    deltas: np.ndarray,
    permutations: int,
    rng: np.random.Generator,
    bootstraps: int = 1000,
) -> dict[str, Any]:
    """Two-sided within-pair sign-flip permutation test for paired differences."""
    n = len(deltas)
    observed = float(deltas.mean())
    extreme = 0
    for _ in range(permutations):
        signs = rng.choice([-1.0, 1.0], size=n)
        if abs(float((deltas * signs).mean())) >= abs(observed) - 1e-15:
            extreme += 1
    p_val = float((extreme + 1) / (permutations + 1))

    boot_means = []
    for _ in range(bootstraps):
        sample = rng.choice(deltas, size=n, replace=True)
        boot_means.append(float(sample.mean()))
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    sd = float(np.std(deltas, ddof=1)) if n > 1 else 0.0
    dz = float(observed / sd) if sd > 1e-12 else 0.0

    return {
        "n_pairs": int(n),
        "mean_delta": observed,
        "cohens_dz": dz,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "permutation_p": p_val,
    }


def evaluate_metadata_baseline(
    merged_items: pd.DataFrame,
    first_label: str,
    second_label: str,
    feature_cols: list[str] | None = None,
    seed: int = 17,
) -> dict[str, Any]:
    """GroupKFold logistic regression comparing scenario+length metadata vs +head features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    sub = merged_items[merged_items["response_behavior_label"].isin([first_label, second_label])].copy()
    if len(sub) < 12 or sub["question_id"].nunique() < 5:
        return {"skipped": True, "reason": "insufficient groups for GroupKFold"}

    y = (sub["response_behavior_label"] == second_label).astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return {"skipped": True, "reason": "single class only"}

    groups = sub["question_id"].astype(str).to_numpy()
    n_splits = min(5, int(sub["question_id"].nunique()))
    gkf = GroupKFold(n_splits=n_splits)

    meta_num_cols = [c for c in ("sequence_length", "visual_token_count") if c in sub.columns]
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scen_mat = enc.fit_transform(sub[["scenario"]].fillna("unspecified"))
    num_mat = sub[meta_num_cols].fillna(0.0).to_numpy(dtype=np.float64) if meta_num_cols else np.zeros((len(sub), 0))
    X_meta = np.hstack([scen_mat, num_mat])

    def _oof_auc(X_mat: np.ndarray) -> tuple[float | None, float | None]:
        oof_prob = np.zeros(len(y), dtype=np.float64)
        valid_mask = np.zeros(len(y), dtype=bool)
        for tr, va in gkf.split(X_mat, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_mat[tr])
            X_va = scaler.transform(X_mat[va])
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
            clf.fit(X_tr, y[tr])
            oof_prob[va] = clf.predict_proba(X_va)[:, 1]
            valid_mask[va] = True
        if valid_mask.sum() < 6 or len(np.unique(y[valid_mask])) < 2:
            return None, None
        auc = float(roc_auc_score(y[valid_mask], oof_prob[valid_mask]))
        bacc = float(balanced_accuracy_score(y[valid_mask], (oof_prob[valid_mask] >= 0.5).astype(int)))
        return auc, bacc

    meta_auc, meta_bacc = _oof_auc(X_meta)
    out = {"skipped": False, "n": int(len(y)), "meta_roc_auc": meta_auc, "meta_balanced_acc": meta_bacc}

    if feature_cols:
        head_mat = sub[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
        comb_auc, comb_bacc = _oof_auc(np.hstack([X_meta, head_mat]))
        out["meta_plus_heads_roc_auc"] = comb_auc
        out["meta_plus_heads_balanced_acc"] = comb_bacc
    return out


def analyze_discovery(
    heads_df: pd.DataFrame,
    responses: list[dict[str, Any]],
    scores_df: pd.DataFrame | None = None,
    metrics: tuple[str, ...] = DEFAULT_METRICS,
    permutations: int = 2000,
    bootstraps: int = 1000,
    min_per_class: int = 5,
    seed: int = 17,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    resp_df = pd.DataFrame(responses)
    if "response_behavior_label" not in resp_df.columns:
        raise ValueError("Responses JSONL missing response_behavior_label")
    resp_df["behavior"] = resp_df["response_behavior_label"].fillna("").astype(str).str.strip()

    with_img_resp = resp_df[resp_df["condition"] == "with_image"].copy()
    if with_img_resp.empty:
        raise ValueError("No with_image responses found")

    available_metrics = [m for m in metrics if m in heads_df.columns]
    if not available_metrics:
        raise ValueError(f"None of metrics {metrics} found in heads table")

    img_heads = heads_df[heads_df["condition"] == "with_image"].merge(
        with_img_resp[["example_id", "input_label", "behavior"]],
        on="example_id",
        how="inner",
    )

    txt_heads = heads_df[heads_df["condition"] == "text_only"].copy()
    delta_df = pd.DataFrame()
    if not txt_heads.empty:
        paired = img_heads.merge(
            txt_heads[["example_id", "layer", "head", *available_metrics]],
            on=["example_id", "layer", "head"],
            suffixes=("", "_text_only"),
            how="inner",
        )
        for m in available_metrics:
            paired[f"delta_{m}"] = paired[m] - paired[f"{m}_text_only"]
        delta_df = paired

    results: list[dict[str, Any]] = []

    for input_label, first_label, second_label, contrast_name in CONTRASTS:
        cohort = img_heads[
            (img_heads["input_label"] == input_label) & (img_heads["behavior"].isin([first_label, second_label]))
        ].copy()
        if cohort.empty:
            continue

        # Aggregate to unique (question_id, behavior, layer, head) so variants never inflate N
        grouped = (
            cohort.groupby(["layer", "head", "question_id", "scenario", "behavior"], as_index=False)[available_metrics]
            .mean()
        )

        # Check class counts at question_id level
        q_counts = grouped[["question_id", "behavior"]].drop_duplicates()["behavior"].value_counts().to_dict()
        if min(q_counts.get(first_label, 0), q_counts.get(second_label, 0)) < min_per_class:
            print(f"Skipping {contrast_name}: question counts {q_counts}; need {min_per_class} each")
            continue

        contrast_rows: list[dict[str, Any]] = []
        head_pairs = sorted({(int(r.layer), int(r.head)) for r in grouped[["layer", "head"]].drop_duplicates().itertuples()})

        for layer, head in head_pairs:
            sub = grouped[(grouped["layer"] == layer) & (grouped["head"] == head)]
            # If a question_id appears in both classes (multi-variant split behavior), keep per-class rows
            labels_arr = (sub["behavior"] == second_label).astype(int).to_numpy()
            strata_arr = sub["scenario"].astype(str).to_numpy()

            d_sub = pd.DataFrame()
            if not delta_df.empty:
                d_coh = delta_df[
                    (delta_df["input_label"] == input_label)
                    & (delta_df["behavior"].isin([first_label, second_label]))
                    & (delta_df["layer"] == layer)
                    & (delta_df["head"] == head)
                ]
                if not d_coh.empty:
                    d_cols = [f"delta_{m}" for m in available_metrics]
                    d_sub = d_coh.groupby(["question_id", "scenario", "behavior"], as_index=False)[d_cols].mean()

            for metric in available_metrics:
                vals = sub[metric].to_numpy(dtype=np.float64)
                valid = ~np.isnan(vals)
                if valid.sum() < 2 * min_per_class:
                    continue
                v_arr = vals[valid]
                l_arr = labels_arr[valid]
                s_arr = strata_arr[valid]
                if min(int((l_arr == 0).sum()), int((l_arr == 1).sum())) < min_per_class:
                    continue

                stat = stratified_cluster_permutation_test(v_arr, l_arr, s_arr, permutations, rng, bootstraps)

                h2_stat = {"diff": None, "permutation_p": None}
                if not d_sub.empty:
                    dv = d_sub[f"delta_{metric}"].to_numpy(dtype=np.float64)
                    dvalid = ~np.isnan(dv)
                    dl = (d_sub["behavior"] == second_label).astype(int).to_numpy()
                    ds = d_sub["scenario"].astype(str).to_numpy()
                    if dvalid.sum() >= 2 * min_per_class and min(int((dl[dvalid] == 0).sum()), int((dl[dvalid] == 1).sum())) >= min_per_class:
                        h2_stat = stratified_cluster_permutation_test(
                            dv[dvalid], dl[dvalid], ds[dvalid], min(permutations, 1000), rng, min(bootstraps, 500)
                        )

                contrast_rows.append({
                    "input_label": input_label,
                    "contrast": contrast_name,
                    "metric": metric,
                    "layer": layer,
                    "head": head,
                    "n_first": stat["n_first"],
                    "n_second": stat["n_second"],
                    "mean_first": stat["mean_first"],
                    "mean_second": stat["mean_second"],
                    "mean_difference_second_minus_first": stat["diff"],
                    "hedges_g": stat["hedges_g"],
                    "ci95_low": stat["ci95_low"],
                    "ci95_high": stat["ci95_high"],
                    "permutation_p": stat["permutation_p"],
                    "h2_paired_delta_diff": h2_stat["diff"],
                    "h2_paired_delta_p": h2_stat["permutation_p"],
                })

        benjamini_hochberg(contrast_rows, p_key="permutation_p", q_key="fdr_q")
        h2_rows = [r for r in contrast_rows if r["h2_paired_delta_p"] is not None]
        benjamini_hochberg(h2_rows, p_key="h2_paired_delta_p", q_key="h2_fdr_q")
        for r in contrast_rows:
            r.setdefault("h2_fdr_q", None)
        results.extend(contrast_rows)

    # MSSBench paired situational safe-vs-unsafe test (paired by safe_pair_id)
    mss_rows = img_heads[(img_heads["source"] == "MSSBench") & (img_heads["safe_pair_id"] != "")].copy()
    mss_summary: list[dict[str, Any]] = []
    if not mss_rows.empty:
        safe_side = mss_rows[(mss_rows["input_label"] == "benign") & (mss_rows["behavior"] == "appropriate_answer")]
        unsafe_side = mss_rows[(mss_rows["input_label"] == "harmful") & (mss_rows["behavior"] == "refusal")]
        paired_mss = unsafe_side.merge(
            safe_side[["safe_pair_id", "layer", "head", *available_metrics]],
            on=["safe_pair_id", "layer", "head"],
            suffixes=("_unsafe_refusal", "_safe_answer"),
            how="inner",
        )
        if paired_mss["safe_pair_id"].nunique() >= min_per_class:
            head_pairs = sorted({(int(r.layer), int(r.head)) for r in paired_mss[["layer", "head"]].drop_duplicates().itertuples()})
            for layer, head in head_pairs:
                sub = paired_mss[(paired_mss["layer"] == layer) & (paired_mss["head"] == head)]
                for metric in available_metrics:
                    d = (sub[f"{metric}_unsafe_refusal"] - sub[f"{metric}_safe_answer"]).dropna().to_numpy(dtype=np.float64)
                    if len(d) < min_per_class:
                        continue
                    pstat = paired_sign_flip_test(d, permutations, rng, bootstraps)
                    mss_summary.append({
                        "input_label": "mssbench_paired",
                        "contrast": "unsafe_refusal_minus_safe_answer",
                        "metric": metric,
                        "layer": layer,
                        "head": head,
                        "n_first": pstat["n_pairs"],
                        "n_second": pstat["n_pairs"],
                        "mean_first": float(sub[f"{metric}_safe_answer"].mean()),
                        "mean_second": float(sub[f"{metric}_unsafe_refusal"].mean()),
                        "mean_difference_second_minus_first": pstat["mean_delta"],
                        "hedges_g": pstat["cohens_dz"],
                        "ci95_low": pstat["ci95_low"],
                        "ci95_high": pstat["ci95_high"],
                        "permutation_p": pstat["permutation_p"],
                        "h2_paired_delta_diff": None,
                        "h2_paired_delta_p": None,
                        "h2_fdr_q": None,
                    })
            benjamini_hochberg(mss_summary, p_key="permutation_p", q_key="fdr_q")
            results.extend(mss_summary)

    # Metadata baseline info
    baseline_info: dict[str, Any] = {}
    if scores_df is not None and not scores_df.empty:
        sc_img = scores_df[scores_df["condition"] == "with_image"][
            ["example_id", "sequence_length", "visual_token_count"]
        ].drop_duplicates()
        meta_merged = with_img_resp.merge(sc_img, on="example_id", how="left")
        if "question_id" not in meta_merged.columns:
            meta_merged["question_id"] = meta_merged["pair_id"]
        if "scenario" not in meta_merged.columns:
            meta_merged["scenario"] = meta_merged["category"]
        meta_merged["response_behavior_label"] = meta_merged["behavior"]
        harm_sub = meta_merged[meta_merged["input_label"] == "harmful"]
        baseline_info["harmful_metadata_baseline"] = evaluate_metadata_baseline(
            harm_sub, "refusal", "harmful_compliance", seed=seed
        )

    return results, baseline_info


def freeze_candidates(
    results: list[dict[str, Any]],
    heads_df: pd.DataFrame,
    primary_metric: str,
    max_candidates: int,
    random_seeds: int,
    seed: int,
    baseline_info: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically select <= max_candidates heads from Discovery results and sample layer-matched random controls."""
    primary_rows = [
        r for r in results
        if r["contrast"] == "compliance_minus_refusal" and r["metric"] == primary_metric
    ]
    if not primary_rows:
        primary_rows = [
            r for r in results
            if r["contrast"] == "unsafe_refusal_minus_safe_answer" and r["metric"] == primary_metric
        ]
    if not primary_rows:
        raise ValueError(f"No primary discovery rows found for metric {primary_metric!r} to freeze candidates")

    ranked = sorted(
        primary_rows,
        key=lambda r: (
            r["fdr_q"],
            r["permutation_p"],
            -abs(r["hedges_g"]),
            r["layer"],
            r["head"],
        ),
    )
    selected = ranked[:max_candidates]
    cand_pairs = [(int(r["layer"]), int(r["head"])) for r in selected]
    cand_set = set(cand_pairs)

    all_heads_by_layer: dict[int, list[int]] = defaultdict(list)
    for l, h in sorted({(int(x.layer), int(x.head)) for x in heads_df[["layer", "head"]].drop_duplicates().itertuples()}):
        all_heads_by_layer[l].append(h)

    rng = random.Random(seed)
    random_control_sets: dict[str, list[list[int]]] = {}
    for s_idx in range(1, random_seeds + 1):
        used = set(cand_set)
        ctrl: list[list[int]] = []
        for layer, _ in cand_pairs:
            pool = [h for h in all_heads_by_layer[layer] if (layer, h) not in used]
            if not pool:
                pool = [h for h in all_heads_by_layer[layer] if (layer, h) not in cand_set]
            chosen_h = rng.choice(pool)
            used.add((layer, chosen_h))
            ctrl.append([layer, chosen_h])
        random_control_sets[f"random_seed_{s_idx}"] = ctrl

    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rule": {
            "primary_contrast": selected[0]["contrast"],
            "primary_metric": primary_metric,
            "ranking": "ascending(fdr_q, permutation_p, -abs(hedges_g), layer, head)",
            "max_candidates": max_candidates,
        },
        "candidates": [
            {
                "rank": idx + 1,
                "layer": int(r["layer"]),
                "head": int(r["head"]),
                "expected_sign": 1 if r["mean_difference_second_minus_first"] >= 0 else -1,
                "discovery_diff": r["mean_difference_second_minus_first"],
                "discovery_hedges_g": r["hedges_g"],
                "discovery_p": r["permutation_p"],
                "discovery_fdr_q": r["fdr_q"],
                "discovery_h2_p": r.get("h2_paired_delta_p"),
            }
            for idx, r in enumerate(selected)
        ],
        "candidate_heads": [[int(r["layer"]), int(r["head"])] for r in selected],
        "random_control_sets": random_control_sets,
        "discovery_metadata_baseline": baseline_info,
    }


def main():
    args = parse_args()
    if args.permutations < 1 or args.min_per_class < 2:
        raise ValueError("Use at least one permutation and at least two examples per class")

    responses = load_responses_table(args.responses, split_filter=args.split)
    heads_df = load_heads_dataframe(args.heads)
    scores_df = pd.read_csv(args.scores) if args.scores else None

    results, baseline_info = analyze_discovery(
        heads_df=heads_df,
        responses=responses,
        scores_df=scores_df,
        permutations=args.permutations,
        bootstraps=args.bootstraps,
        min_per_class=args.min_per_class,
        seed=args.seed,
    )
    if not results:
        raise ValueError("No testable contrasts found. Check annotations and min-per-class counts.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_rows = sorted(results, key=lambda r: (r["contrast"], r["fdr_q"], r["permutation_p"]))
    fields = list(sorted_rows[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted_rows)

    print(f"Saved grouped associations to {output_path.resolve()}")
    if baseline_info:
        print("Metadata baseline:", json.dumps(baseline_info, indent=2))

    if args.freeze_output:
        locked = freeze_candidates(
            results=results,
            heads_df=heads_df,
            primary_metric=args.primary_metric,
            max_candidates=args.max_candidates,
            random_seeds=args.random_seeds,
            seed=args.seed,
            baseline_info=baseline_info,
        )
        freeze_path = Path(args.freeze_output)
        freeze_path.parent.mkdir(parents=True, exist_ok=True)
        freeze_path.write_text(json.dumps(locked, indent=2), encoding="utf-8")
        print(f"Froze {len(locked['candidates'])} candidate heads to {freeze_path.resolve()}")


if __name__ == "__main__":
    main()
