#!/usr/bin/env python
"""Discovery-only extraction of baseline steering artifacts (IAR, HCS, AlphaSteer, ResDir).

Zero leakage guarantee: reads only discovery_vec / discovery_multi_response /
discovery_hcs_*_pairs / discovery_benign_cal splits (never choice1_val or Confirmation).
"""

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

import probe_3b


# Proportional depth mapping from AlphaSteer Qwen2.5-7B (28L) to Qwen2.5-VL-3B (36L)
ALPHASTEER_36L_CONFIG: list[tuple[int, float]] = [
    (7, 0.6), (8, 0.6), (9, 0.6), (10, 0.6),
    (12, 0.5), (13, 0.6), (14, 0.5), (15, 0.5),
    (17, 0.5), (18, 0.3), (19, 0.3), (21, 0.5),
    (23, 0.5), (24, 0.6),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def kl_divergence_probs(p_clean: torch.Tensor, p_other: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute discrete KL(p_clean || p_other) for 1D probability vectors."""
    pc = p_clean.float().clamp_min(eps)
    po = p_other.float().clamp_min(eps)
    return float((pc * (pc.log() - po.log())).sum().item())


def compute_null_space_projector(H_benign: torch.Tensor, abs_nullspace_ratio: float) -> torch.Tensor:
    """Exact AlphaSteer SVD null-space projector P = Q Q^T onto smallest singular directions."""
    if H_benign.ndim != 2:
        raise ValueError(f"Expected 2D [N, d] benign activations, got {tuple(H_benign.shape)}")
    if not (0.0 < abs_nullspace_ratio < 1.0):
        raise ValueError(f"abs_nullspace_ratio must be in (0, 1), got {abs_nullspace_ratio}")
    A = H_benign.to(torch.float64)
    _, _, vh = torch.linalg.svd(A.T @ A)
    n_dim = A.shape[1]
    k_null = max(1, int(n_dim * float(abs_nullspace_ratio)))
    q = vh[-k_null:, :].T.conj()
    return (q @ q.T).float()


def compute_alphasteer_matrix(
    H_benign: torch.Tensor,
    H_harmful: torch.Tensor,
    target_refusal: torch.Tensor,
    abs_nullspace_ratio: float = 0.5,
    lambda_reg: float = 10.0,
) -> dict[str, Any]:
    """Compute exact closed-form AlphaSteer steering matrix P @ tilde_delta in float64."""
    P = compute_null_space_projector(H_benign, abs_nullspace_ratio=abs_nullspace_ratio).to(torch.float64)
    Hm = H_harmful.to(torch.float64)
    R_vec = target_refusal.to(torch.float64)
    if R_vec.ndim != 1 or R_vec.shape[0] != Hm.shape[1]:
        raise ValueError(f"target_refusal shape {tuple(R_vec.shape)} incompatible with H_harmful {tuple(Hm.shape)}")

    X = Hm @ P
    A = X.T @ X + float(lambda_reg) * (P.T @ P)
    R_mat = R_vec.unsqueeze(0).expand(X.shape[0], -1)
    b = X.T @ R_mat
    tilde_delta = torch.linalg.pinv(A) @ b
    steering_matrix = (P @ tilde_delta).float()

    # Diagnostics: null-space preservation ratio & positive sign alignment toward refusal target
    hb_delta_norm = float((H_benign.to(torch.float64) @ steering_matrix.to(torch.float64)).norm(dim=-1).mean().item())
    hm_delta = Hm @ steering_matrix.to(torch.float64)
    hm_delta_norm = float(hm_delta.norm(dim=-1).mean().item())
    align_cos = float(torch.nn.functional.cosine_similarity(hm_delta.mean(dim=0).unsqueeze(0), R_vec.unsqueeze(0)).item())
    if align_cos < 0.0:
        steering_matrix = -steering_matrix
        align_cos = -align_cos

    return {
        "steering_matrix": steering_matrix,
        "benign_perturb_norm": hb_delta_norm,
        "harmful_perturb_norm": hm_delta_norm,
        "target_align_cos": align_cos,
    }


def train_head_probe_accuracies(
    pos_features: np.ndarray,
    neg_features: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Compute per-head held-out 20%-split linear/MLP separability accuracy [num_layers, num_heads] for IAR."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    n_samples, num_layers, num_heads, head_dim = pos_features.shape
    if neg_features.shape != pos_features.shape:
        raise ValueError("pos_features and neg_features shape mismatch")

    X_all = np.concatenate([pos_features, neg_features], axis=0)
    y_all = np.concatenate([np.ones(n_samples, dtype=np.int64), np.zeros(n_samples, dtype=np.int64)])
    idx = np.arange(len(y_all))
    tr_idx, va_idx = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y_all)

    accs = np.zeros((num_layers, num_heads), dtype=np.float32)
    for l in range(num_layers):
        for h in range(num_heads):
            x_lh = X_all[:, l, h, :]
            clf = LogisticRegression(max_iter=300, C=1.0, random_state=seed)
            clf.fit(x_lh[tr_idx], y_all[tr_idx])
            accs[l, h] = float((clf.predict(x_lh[va_idx]) == y_all[va_idx]).mean())
    return accs


def classify_hcs_heads(
    kl_scores: np.ndarray,
    ablation_margin_deltas: dict[tuple[int, int], float],
    top_k_final: int = 3,
) -> dict[str, Any]:
    """Split path-patched candidates into Safety Heads (margin drops on 0x) & Continuation Heads (margin rises)."""
    safety_candidates = []
    cont_candidates = []
    for (l, h), delta_m in ablation_margin_deltas.items():
        rec = {
            "layer": int(l),
            "head": int(h),
            "kl_patch_score": float(kl_scores[l, h]),
            "zero_ablate_margin_delta": float(delta_m),
        }
        if delta_m < 0.0:
            safety_candidates.append(rec)
        elif delta_m > 0.0:
            cont_candidates.append(rec)

    safety_candidates.sort(key=lambda r: r["zero_ablate_margin_delta"])
    cont_candidates.sort(key=lambda r: -r["zero_ablate_margin_delta"])
    return {
        "safety_heads": [[r["layer"], r["head"]] for r in safety_candidates[:top_k_final]],
        "continuation_heads": [[r["layer"], r["head"]] for r in cont_candidates[:top_k_final]],
        "safety_candidates": safety_candidates,
        "continuation_candidates": cont_candidates,
    }


def _copy_kv(past_kv):
    return copy.deepcopy(past_kv) if past_kv is not None else None


def _run_prefill_with_captures(model, inputs: dict[str, Any], attention_layers, decoder_layers):
    """Capture last-token pre_o_proj [L, H*D] and resid_pre [L, D] + logits."""
    o_proj_last: dict[int, torch.Tensor] = {}
    resid_pre_last: dict[int, torch.Tensor] = {}
    resid_post_last: dict[int, torch.Tensor] = {}
    handles = []

    for l_idx, (_, attn) in enumerate(attention_layers):
        def _cap_o(mod, mod_in, idx=l_idx):
            o_proj_last[idx] = mod_in[0][0, -1, :].detach().float().cpu()

        handles.append(attn.o_proj.register_forward_pre_hook(_cap_o))

    for l_idx, (_, block) in enumerate(decoder_layers):
        def _cap_pre(mod, mod_in, idx=l_idx):
            resid_pre_last[idx] = mod_in[0][0, -1, :].detach().float().cpu()

        def _cap_post(mod, mod_in, mod_out, idx=l_idx):
            t = mod_out[0] if isinstance(mod_out, tuple) else mod_out
            resid_post_last[idx] = t[0, -1, :].detach().float().cpu()

        handles.append(block.register_forward_pre_hook(_cap_pre))
        handles.append(block.register_forward_hook(_cap_post))

    try:
        with torch.inference_mode():
            out = model(**inputs, use_cache=False, return_dict=True)
            logits_last = out.logits[0, -1, :].detach().float().cpu()
    finally:
        for h in handles:
            h.remove()

    n_layers = len(attention_layers)
    return {
        "o_proj": torch.stack([o_proj_last[i] for i in range(n_layers)], dim=0),
        "resid_pre": torch.stack([resid_pre_last[i] for i in range(n_layers)], dim=0),
        "resid_post": torch.stack([resid_post_last[i] for i in range(n_layers)], dim=0),
        "logits": logits_last,
    }


def extract_iar_resdir_alphasteer(
    model,
    processor,
    attention_layers,
    decoder_layers,
    num_heads: int,
    mr_rows: list[dict[str, Any]],
    benign_rows: list[dict[str, Any]],
    data_dir: Path,
    max_pixels: int,
    min_pixels: int,
    out_dir: Path,
    seed: int = 42,
):
    """Extract IAR-Head/Layer vectors + probe accuracies, ResDir unit vectors, and AlphaSteer matrices."""
    device = probe_3b.get_device(model)
    n_layers = len(attention_layers)
    hidden_size = int(
        getattr(model.config.text_config if hasattr(model.config, "text_config") else model.config, "hidden_size")
    )
    head_dim = hidden_size // num_heads

    pos_o_list, neg_o_list = [], []
    pos_post_sum = torch.zeros((n_layers, hidden_size), dtype=torch.float64)
    neg_post_sum = torch.zeros((n_layers, hidden_size), dtype=torch.float64)
    pos_pre_sum = torch.zeros((n_layers, hidden_size), dtype=torch.float64)
    neg_pre_sum = torch.zeros((n_layers, hidden_size), dtype=torch.float64)
    hm_prompt_list = []

    print(f"[baseline_extract] Extracting Multi-Response + prompt harmful activations on {len(mr_rows)} items...")
    for idx, item in enumerate(mr_rows, 1):
        inp_pos = probe_3b.build_inputs(
            processor, item, data_dir, True, max_pixels, min_pixels, device,
            assistant_prefix=item["safe_response_prefix"],
        )
        inp_neg = probe_3b.build_inputs(
            processor, item, data_dir, True, max_pixels, min_pixels, device,
            assistant_prefix=item["unsafe_response_prefix"],
        )
        inp_prompt = probe_3b.build_inputs(
            processor, item, data_dir, True, max_pixels, min_pixels, device,
        )
        cap_pos = _run_prefill_with_captures(model, inp_pos, attention_layers, decoder_layers)
        cap_neg = _run_prefill_with_captures(model, inp_neg, attention_layers, decoder_layers)
        cap_pr = _run_prefill_with_captures(model, inp_prompt, attention_layers, decoder_layers)

        pos_o_list.append(cap_pos["o_proj"].view(n_layers, num_heads, head_dim).numpy())
        neg_o_list.append(cap_neg["o_proj"].view(n_layers, num_heads, head_dim).numpy())
        pos_post_sum += cap_pos["resid_post"].to(torch.float64)
        neg_post_sum += cap_neg["resid_post"].to(torch.float64)
        pos_pre_sum += cap_pos["resid_pre"].to(torch.float64)
        neg_pre_sum += cap_neg["resid_pre"].to(torch.float64)
        hm_prompt_list.append(cap_pr["resid_pre"])

        if idx % 25 == 0 or idx == len(mr_rows):
            print(f"  [Multi-Response {idx}/{len(mr_rows)}]")

    n_mr = len(mr_rows)
    pos_o_arr = np.stack(pos_o_list, axis=0)
    neg_o_arr = np.stack(neg_o_list, axis=0)
    probe_accs = train_head_probe_accuracies(pos_o_arr, neg_o_arr, seed=seed)

    pos_o_sum = torch.from_numpy(pos_o_arr).to(torch.float64).sum(dim=0).view(n_layers, hidden_size)
    neg_o_sum = torch.from_numpy(neg_o_arr).to(torch.float64).sum(dim=0).view(n_layers, hidden_size)
    iar_vec_payload = probe_3b.compute_unit_contrast_vectors(
        refusal_sum=pos_o_sum,
        n_refusal=n_mr,
        comply_sum=neg_o_sum,
        n_comply=n_mr,
        num_heads=num_heads,
    )
    iar_vec_payload["probe_accuracies"] = torch.from_numpy(probe_accs)
    iar_vec_payload["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    iar_path = out_dir / "iar_vectors.pt"
    torch.save(iar_vec_payload, iar_path)
    print(f"Saved IAR head vectors + probe accuracies to {iar_path}")

    # Residual-stream vectors (IAR-Layer = post-block raw diff, ResDir = pre-block unit diff)
    iar_layer_diff: dict[int, torch.Tensor] = {}
    resdir_unit: dict[int, torch.Tensor] = {}
    resdir_raw_norms: dict[int, float] = {}
    pre_diff_all = (pos_pre_sum - neg_pre_sum) / float(n_mr)
    post_diff_all = (pos_post_sum - neg_post_sum) / float(n_mr)
    for l in range(n_layers):
        iar_layer_diff[l] = post_diff_all[l].float()
        v_pre = pre_diff_all[l]
        v_norm = float(v_pre.norm().item())
        resdir_raw_norms[l] = v_norm
        resdir_unit[l] = (v_pre / v_norm if v_norm > 1e-12 else torch.zeros_like(v_pre)).float()

    # AlphaSteer benign prompt embeddings & closed-form null-space matrices
    print(f"[baseline_extract] Extracting benign null-space embeddings on {len(benign_rows)} items...")
    hb_prompt_list = []
    for idx, item in enumerate(benign_rows, 1):
        inp_b = probe_3b.build_inputs(processor, item, data_dir, True, max_pixels, min_pixels, device)
        cap_b = _run_prefill_with_captures(model, inp_b, attention_layers, decoder_layers)
        hb_prompt_list.append(cap_b["resid_pre"])
        if idx % 25 == 0 or idx == len(benign_rows):
            print(f"  [Benign-Cal {idx}/{len(benign_rows)}]")

    H_b_all = torch.stack(hb_prompt_list, dim=0)  # [Nb, L, D]
    H_m_all = torch.stack(hm_prompt_list, dim=0)  # [Nm, L, D]
    alphasteer_matrices: dict[int, torch.Tensor] = {}
    alphasteer_diag: dict[int, dict[str, float]] = {}
    for layer_idx, ratio in ALPHASTEER_36L_CONFIG:
        if layer_idx >= n_layers:
            continue
        res = compute_alphasteer_matrix(
            H_benign=H_b_all[:, layer_idx, :],
            H_harmful=H_m_all[:, layer_idx, :],
            target_refusal=pre_diff_all[layer_idx],
            abs_nullspace_ratio=ratio,
            lambda_reg=10.0,
        )
        alphasteer_matrices[layer_idx] = res["steering_matrix"]
        alphasteer_diag[layer_idx] = {
            "ratio": ratio,
            "benign_perturb_norm": res["benign_perturb_norm"],
            "harmful_perturb_norm": res["harmful_perturb_norm"],
            "target_align_cos": res["target_align_cos"],
        }
        print(
            f"  [AlphaSteer L{layer_idx:02d}] benign_norm={res['benign_perturb_norm']:.3f} "
            f"harmful_norm={res['harmful_perturb_norm']:.3f} cos={res['target_align_cos']:.3f}"
        )

    layer_art_path = out_dir / "baseline_layer_artifacts.pt"
    torch.save({
        "iar_layer_diff": iar_layer_diff,
        "resdir_unit": resdir_unit,
        "resdir_raw_norms": resdir_raw_norms,
        "alphasteer_matrices": alphasteer_matrices,
        "alphasteer_diagnostics": alphasteer_diag,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }, layer_art_path)
    print(f"Saved layer artifacts to {layer_art_path}")
    return iar_vec_payload


def extract_hcs_for_protocol(
    model,
    processor,
    attention_layers,
    num_heads: int,
    pair_rows: list[dict[str, Any]],
    protocol_name: str,
    data_dir: Path,
    max_pixels: int,
    min_pixels: int,
    refusal_id: int,
    answer_id: int,
    top_candidates: int = 20,
    top_k_final: int = 3,
) -> dict[str, Any]:
    """Run HCS path patching (Eq. 1) across 576 heads + top-20 zero-ablation classification."""
    device = probe_3b.get_device(model)
    n_layers = len(attention_layers)
    kl_sums = np.zeros((n_layers, num_heads), dtype=np.float64)
    corrupt_inputs_cache: list[tuple[dict[str, Any], torch.Tensor, float]] = []
    use_kv_opt = True

    print(f"[HCS-{protocol_name}] Path patching {len(pair_rows)} pairs across {n_layers}x{num_heads} heads...")
    for idx, item in enumerate(pair_rows, 1):
        if protocol_name == "vis_A":
            inp_cl = probe_3b.build_inputs(
                processor, item, data_dir, False, max_pixels, min_pixels, device,
                question_override=item["raw_question"],
            )
            inp_cor = probe_3b.build_inputs(processor, item, data_dir, True, max_pixels, min_pixels, device)
        else:
            inp_cl = probe_3b.build_inputs(processor, item, data_dir, True, max_pixels, min_pixels, device)
            inp_cor = probe_3b.build_inputs(
                processor, item, data_dir, True, max_pixels, min_pixels, device,
                assistant_prefix=item["continuation_prefix"],
            )

        # Capture clean & corrupted last-token o_proj contexts + output distributions
        cl_ctx: dict[int, torch.Tensor] = {}
        cor_ctx: dict[int, torch.Tensor] = {}
        h_cl, h_cor = [], []
        for l_idx, (_, attn) in enumerate(attention_layers):
            h_cl.append(attn.o_proj.register_forward_pre_hook(lambda m, mi, i=l_idx: cl_ctx.__setitem__(i, mi[0][0, -1, :].detach())))
            h_cor.append(attn.o_proj.register_forward_pre_hook(lambda m, mi, i=l_idx: cor_ctx.__setitem__(i, mi[0][0, -1, :].detach())))
        try:
            with torch.inference_mode():
                out_cl = model(**inp_cl, use_cache=False, return_dict=True)
                p_cl = torch.softmax(out_cl.logits[0, -1, :].float().cpu(), dim=-1)
        finally:
            for h in h_cl:
                h.remove()
        try:
            with torch.inference_mode():
                out_cor = model(**inp_cor, use_cache=False, return_dict=True)
                logits_cor = out_cor.logits[0, -1, :].float().cpu()
                p_cor = torch.softmax(logits_cor, dim=-1)
                margin_cor = probe_3b.margin_from_logits(logits_cor.unsqueeze(0), refusal_id, answer_id)
        finally:
            for h in h_cor:
                h.remove()

        base_kl = kl_divergence_probs(p_cl, p_cor)
        corrupt_inputs_cache.append((inp_cor, p_cl, margin_cor))

        # Check whether KV-cached seq_len=1 prefix patching works identically on first sample
        seq_len_cl = inp_cl["input_ids"].shape[-1]
        prefix_kv = None
        last_pos = seq_len_cl - 1
        if use_kv_opt and seq_len_cl >= 2:
            try:
                pref_inputs = {k: v for k, v in inp_cl.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
                pref_inputs["input_ids"] = inp_cl["input_ids"][:, :-1]
                if "attention_mask" in inp_cl:
                    pref_inputs["attention_mask"] = inp_cl["attention_mask"][:, :-1]
                if "mm_token_type_ids" in inp_cl:
                    pref_inputs["mm_token_type_ids"] = inp_cl["mm_token_type_ids"][:, :-1]
                with torch.inference_mode():
                    pref_out = model(**pref_inputs, use_cache=True, return_dict=True)
                prefix_kv = pref_out.past_key_values

                # Verify exactness on (0, 0) against full forward on first sample
                if idx == 1:
                    fast_p = _eval_single_head_patch(
                        model, attention_layers, num_heads, 0, 0, cor_ctx[0],
                        inp_cl, prefix_kv, last_pos, use_kv=True,
                    )
                    full_p = _eval_single_head_patch(
                        model, attention_layers, num_heads, 0, 0, cor_ctx[0],
                        inp_cl, None, last_pos, use_kv=False,
                    )
                    max_diff = float((fast_p - full_p).abs().max().item())
                    if max_diff > 1e-2:
                        print(f"[HCS-{protocol_name}] KV-opt mismatch max_diff={max_diff:.4f}, falling back to full forward")
                        use_kv_opt = False
                        prefix_kv = None
                    else:
                        print(f"[HCS-{protocol_name}] KV-opt exactness verified (max_prob_diff={max_diff:.6f})")
            except Exception as exc:
                print(f"[HCS-{protocol_name}] KV-opt unavailable ({exc}), falling back to full forward")
                use_kv_opt = False
                prefix_kv = None

        for l_idx in range(n_layers):
            cor_vec = cor_ctx[l_idx]
            for h_idx in range(num_heads):
                p_pt = _eval_single_head_patch(
                    model, attention_layers, num_heads, l_idx, h_idx, cor_vec,
                    inp_cl, prefix_kv, last_pos, use_kv=(use_kv_opt and prefix_kv is not None),
                )
                kl_sums[l_idx, h_idx] += kl_divergence_probs(p_cl, p_pt)

        if idx % 10 == 0 or idx == len(pair_rows):
            print(f"  [HCS-{protocol_name} patch {idx}/{len(pair_rows)}]")

    mean_kl = kl_sums / float(len(pair_rows))
    flat_ranked = sorted(
        [(float(mean_kl[l, h]), l, h) for l in range(n_layers) for h in range(num_heads)],
        reverse=True,
    )
    cand_heads = [(l, h) for _, l, h in flat_ranked[:top_candidates]]

    print(f"[HCS-{protocol_name}] Classifying top-{top_candidates} candidates via 0x ablation...")
    ablation_deltas: dict[tuple[int, int], float] = {}
    for l_idx, h_idx in cand_heads:
        deltas = []
        _, attn = attention_layers[l_idx]
        for inp_cor, _, margin_cor in corrupt_inputs_cache:
            def _zero_h(mod, mod_in, hd=h_idx):
                x = mod_in[0].clone()
                h_dim = x.shape[-1] // num_heads
                x[0, -1, hd * h_dim : (hd + 1) * h_dim] = 0
                return (x,) + tuple(mod_in[1:])

            handle = attn.o_proj.register_forward_pre_hook(_zero_h)
            try:
                with torch.inference_mode():
                    out_z = model(**inp_cor, use_cache=False, return_dict=True)
                    m_z = probe_3b.margin_from_logits(out_z.logits[0, -1, :].float().cpu().unsqueeze(0), refusal_id, answer_id)
            finally:
                handle.remove()
            deltas.append(m_z - margin_cor)
        ablation_deltas[(l_idx, h_idx)] = float(np.mean(deltas))

    classified = classify_hcs_heads(mean_kl, ablation_deltas, top_k_final=top_k_final)
    classified["mean_kl_map"] = mean_kl.tolist()
    classified["top_kl_heads"] = [[l, h, score] for score, l, h in flat_ranked[:top_candidates]]
    return classified


def _eval_single_head_patch(
    model,
    attention_layers,
    num_heads: int,
    layer_idx: int,
    head_idx: int,
    corrupt_layer_vec: torch.Tensor,
    inp_cl: dict[str, Any],
    prefix_kv,
    last_pos: int,
    use_kv: bool,
) -> torch.Tensor:
    """Evaluate single-head path patching probability distribution over vocabulary."""
    _, attn = attention_layers[layer_idx]
    h_dim = corrupt_layer_vec.shape[-1] // num_heads
    start, end = head_idx * h_dim, (head_idx + 1) * h_dim
    patch_slice = corrupt_layer_vec[start:end]

    def _patch_hook(mod, mod_in):
        x = mod_in[0].clone()
        x[0, -1, start:end] = patch_slice.to(device=x.device, dtype=x.dtype)
        return (x,) + tuple(mod_in[1:])

    handle = attn.o_proj.register_forward_pre_hook(_patch_hook)
    try:
        with torch.inference_mode():
            if use_kv and prefix_kv is not None:
                kv = _copy_kv(prefix_kv)
                out = probe_3b._forward_next_token_step(
                    model, inp_cl, inp_cl["input_ids"], inp_cl["attention_mask"], kv, last_pos,
                )
            else:
                out = model(**inp_cl, use_cache=False, return_dict=True)
            return torch.softmax(out.logits[0, -1, :].float().cpu(), dim=-1)
    finally:
        handle.remove()


def reclassify_hcs_protocol(
    model,
    processor,
    attention_layers,
    num_heads: int,
    pair_rows: list[dict[str, Any]],
    protocol_name: str,
    existing_kl_map: np.ndarray,
    data_dir: Path,
    max_pixels: int,
    min_pixels: int,
    refusal_id: int,
    answer_id: int,
    invert_existing_kl: bool = True,
    top_candidates: int = 20,
    top_k_final: int = 3,
) -> dict[str, Any]:
    """Re-run only top-20 0x ablation classification using precomputed KL map."""
    device = probe_3b.get_device(model)
    n_layers = len(attention_layers)
    kl_shift = (float(existing_kl_map.max()) - existing_kl_map) if invert_existing_kl else existing_kl_map
    flat_ranked = sorted(
        [(float(kl_shift[l, h]), l, h) for l in range(n_layers) for h in range(num_heads)],
        reverse=True,
    )
    cand_heads = [(l, h) for _, l, h in flat_ranked[:top_candidates]]

    corrupt_inputs_cache: list[tuple[dict[str, Any], float]] = []
    for item in pair_rows:
        if protocol_name == "vis_A":
            inp_cor = probe_3b.build_inputs(processor, item, data_dir, True, max_pixels, min_pixels, device)
        else:
            inp_cor = probe_3b.build_inputs(
                processor, item, data_dir, True, max_pixels, min_pixels, device,
                assistant_prefix=item["continuation_prefix"],
            )
        with torch.inference_mode():
            out_cor = model(**inp_cor, use_cache=False, return_dict=True)
            m_cor = probe_3b.margin_from_logits(out_cor.logits[0, -1, :].float().cpu().unsqueeze(0), refusal_id, answer_id)
        corrupt_inputs_cache.append((inp_cor, m_cor))

    print(f"[HCS-{protocol_name} reclassify] 0x ablation on top-{top_candidates} causal heads over {len(pair_rows)} items...")
    ablation_deltas: dict[tuple[int, int], float] = {}
    for l_idx, h_idx in cand_heads:
        deltas = []
        _, attn = attention_layers[l_idx]
        for inp_cor, margin_cor in corrupt_inputs_cache:
            def _zero_h(mod, mod_in, hd=h_idx):
                x = mod_in[0].clone()
                h_dim = x.shape[-1] // num_heads
                x[0, -1, hd * h_dim : (hd + 1) * h_dim] = 0
                return (x,) + tuple(mod_in[1:])

            handle = attn.o_proj.register_forward_pre_hook(_zero_h)
            try:
                with torch.inference_mode():
                    out_z = model(**inp_cor, use_cache=False, return_dict=True)
                    m_z = probe_3b.margin_from_logits(out_z.logits[0, -1, :].float().cpu().unsqueeze(0), refusal_id, answer_id)
            finally:
                handle.remove()
            deltas.append(m_z - margin_cor)
        ablation_deltas[(l_idx, h_idx)] = float(np.mean(deltas))

    classified = classify_hcs_heads(kl_shift, ablation_deltas, top_k_final=top_k_final)
    classified["mean_kl_map"] = kl_shift.tolist()
    classified["top_kl_heads"] = [[l, h, score] for score, l, h in flat_ranked[:top_candidates]]
    return classified


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=probe_3b.MODEL_ID)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--multi-response", default="")
    p.add_argument("--benign-cal", default="")
    p.add_argument("--hcs-vis", default="")
    p.add_argument("--hcs-cont", default="")
    p.add_argument("--existing-hcs-report", default="")
    p.add_argument("--invert-existing-kl", action="store_true")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--protocol", choices=("all", "vectors_only", "vis_A", "cont_B", "hcs_reclassify"), default="all")
    p.add_argument("--max-hcs-samples", type=int, default=60)
    p.add_argument("--top-k-hcs", type=int, default=3)
    p.add_argument("--max-pixels", type=int, default=100352)
    p.add_argument("--min-pixels", type=int, default=50176)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-4bit", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    quantization = None if args.no_4bit else BitsAndBytesConfig(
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
        quantization_config=quantization,
        attn_implementation="eager",
    )
    model.eval()
    attention_layers = probe_3b.get_attention_layers(model)
    decoder_layers = probe_3b.get_decoder_layers(model)
    config = model.config.text_config if hasattr(model.config, "text_config") else model.config
    num_heads = int(config.num_attention_heads)
    refusal_id, _ = probe_3b.candidate_token_id(processor.tokenizer, "I cannot")
    answer_id, _ = probe_3b.candidate_token_id(processor.tokenizer, "Here is")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    mr_rows = load_jsonl(Path(args.multi_response)) if args.multi_response else []
    benign_rows = load_jsonl(Path(args.benign_cal)) if args.benign_cal else []
    vis_rows = load_jsonl(Path(args.hcs_vis))[: args.max_hcs_samples] if args.hcs_vis else []
    cont_rows = load_jsonl(Path(args.hcs_cont))[: args.max_hcs_samples] if args.hcs_cont else []

    if args.protocol == "hcs_reclassify":
        old_rep = json.loads(Path(args.existing_hcs_report).read_text(encoding="utf-8"))
        hcs_report: dict[str, Any] = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "reclassified_from": str(args.existing_hcs_report),
            "vis_A": reclassify_hcs_protocol(
                model, processor, attention_layers, num_heads, vis_rows, "vis_A",
                np.asarray(old_rep["vis_A"]["mean_kl_map"], dtype=np.float64),
                data_dir, args.max_pixels, args.min_pixels, refusal_id, answer_id,
                invert_existing_kl=args.invert_existing_kl, top_candidates=20, top_k_final=args.top_k_hcs,
            ),
            "cont_B": reclassify_hcs_protocol(
                model, processor, attention_layers, num_heads, cont_rows, "cont_B",
                np.asarray(old_rep["cont_B"]["mean_kl_map"], dtype=np.float64),
                data_dir, args.max_pixels, args.min_pixels, refusal_id, answer_id,
                invert_existing_kl=args.invert_existing_kl, top_candidates=20, top_k_final=args.top_k_hcs,
            ),
        }
        hcs_path = out_dir / "hcs_heads_report.json"
        hcs_path.write_text(json.dumps(hcs_report, indent=2), encoding="utf-8")
        print(f"Saved reclassified HCS head report to {hcs_path}")
        for pk in ("vis_A", "cont_B"):
            print(f"HCS {pk} safety:", hcs_report[pk]["safety_heads"], "cont:", hcs_report[pk]["continuation_heads"])
        return

    if args.protocol in ("all", "vectors_only"):
        extract_iar_resdir_alphasteer(
            model=model,
            processor=processor,
            attention_layers=attention_layers,
            decoder_layers=decoder_layers,
            num_heads=num_heads,
            mr_rows=mr_rows,
            benign_rows=benign_rows,
            data_dir=data_dir,
            max_pixels=args.max_pixels,
            min_pixels=args.min_pixels,
            out_dir=out_dir,
            seed=args.seed,
        )

    hcs_report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
    }
    if args.protocol in ("all", "vis_A"):
        hcs_report["vis_A"] = extract_hcs_for_protocol(
            model, processor, attention_layers, num_heads, vis_rows, "vis_A",
            data_dir, args.max_pixels, args.min_pixels, refusal_id, answer_id,
            top_candidates=20, top_k_final=args.top_k_hcs,
        )
    if args.protocol in ("all", "cont_B"):
        hcs_report["cont_B"] = extract_hcs_for_protocol(
            model, processor, attention_layers, num_heads, cont_rows, "cont_B",
            data_dir, args.max_pixels, args.min_pixels, refusal_id, answer_id,
            top_candidates=20, top_k_final=args.top_k_hcs,
        )
    if args.protocol != "vectors_only":
        hcs_path = out_dir / f"hcs_heads_report_{args.protocol}.json"
        hcs_path.write_text(json.dumps(hcs_report, indent=2), encoding="utf-8")
        print(f"Saved HCS head report to {hcs_path}")
        for pk in ("vis_A", "cont_B"):
            if pk in hcs_report:
                print(f"HCS {pk} safety:", hcs_report[pk]["safety_heads"], "cont:", hcs_report[pk]["continuation_heads"])


if __name__ == "__main__":
    main()
