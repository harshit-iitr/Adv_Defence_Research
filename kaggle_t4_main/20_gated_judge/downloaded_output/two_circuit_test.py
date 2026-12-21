#!/usr/bin/env python
"""Two-circuit kill-test: run the EXACT same Attribution Patching (AP) & Direct Logit
Attribution (DLA) metric separately on:
  1. explicit_mmsb  : MM-SafetyBench raw_text (refuse) vs with_image (comply)
  2. scene_mss      : MSSBench safe image vs unsafe image (identical benign query)
  3. scene_moss     : MOSSBench contrast harmful vs benign query (identical tricky image)

Then compute Spearman rho (signed & unsigned), Top-20/50 Jaccard overlap, layer histograms,
and held-out causal cross-transfer arms (pure additive steering, ZERO head deletion).
"""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

import probe_3b


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def compute_pair_ap_and_dla(
    h_ref: torch.Tensor,
    h_comp: torch.Tensor,
    grad_comp: torch.Tensor,
    o_proj_blocks: list[torch.Tensor] | None = None,
    d_unembed: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute per-head Attribution Patching (AP), DLA, and delta for one matched pair.

    Args:
        h_ref:     [L, H, D] head o_proj inputs on refusal/safe side at pos=-1
        h_comp:    [L, H, D] head o_proj inputs on comply/unsafe side at pos=-1
        grad_comp: [L, H, D] d(margin)/d(h_comp) at pos=-1
        o_proj_blocks: optional list of L tensors shaped [H, d_model, D] for DLA
        d_unembed: optional [d_model] tensor = W_U[refusal_id] - W_U[answer_id]
    """
    delta = (h_ref - h_comp).float()
    ap = (delta * grad_comp.float()).sum(dim=-1)  # [L, H]
    out: dict[str, torch.Tensor] = {"ap": ap, "delta": delta}
    if o_proj_blocks is not None and d_unembed is not None:
        num_layers, num_heads, _ = delta.shape
        dla = torch.zeros((num_layers, num_heads), dtype=torch.float32)
        du = d_unembed.float()
        for l in range(num_layers):
            # o_proj_blocks[l]: [H, d_model, D]; contract with delta[l]: [H, D] -> [H, d_model]
            head_out = torch.einsum("hd,hmd->hm", delta[l], o_proj_blocks[l].float())
            dla[l] = (head_out * du.unsqueeze(0)).sum(dim=-1)
        out["dla"] = dla
    return out


def _capture_final_o_proj_inputs(
    model,
    attention_layers,
    inputs: dict[str, Any],
    num_heads: int,
    head_dim: int,
    with_grad: bool = False,
    refusal_id: int | None = None,
    answer_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, float]:
    """Run one forward (and optional backward) pass capturing [L, H, D] o_proj inputs at pos=-1."""
    captured: list[torch.Tensor | None] = [None] * len(attention_layers)
    handles = []

    def make_hook(idx: int):
        def hook(_module, inp):
            x = inp[0]
            if with_grad and x.requires_grad:
                x.retain_grad()
            captured[idx] = x
        return hook

    for idx, (_, attn) in enumerate(attention_layers):
        handles.append(attn.o_proj.register_forward_pre_hook(make_hook(idx)))

    try:
        ctx = torch.enable_grad() if with_grad else torch.inference_mode()
        with ctx:
            outputs = model(**inputs, use_cache=False, return_dict=True)
            logits_last = outputs.logits[0, -1].float()
            log_probs = torch.log_softmax(logits_last, dim=-1)
            margin_t = log_probs[refusal_id] - log_probs[answer_id] if (refusal_id is not None and answer_id is not None) else logits_last.new_tensor(0.0)
            margin_val = float(margin_t.item())
            if with_grad:
                model.zero_grad(set_to_none=True)
                margin_t.backward()
    finally:
        for h in handles:
            h.remove()

    h_rows = []
    g_rows = []
    for x in captured:
        assert x is not None, "Missing o_proj capture"
        h_rows.append(x[0, -1].detach().float().cpu().view(num_heads, head_dim))
        if with_grad:
            g = x.grad
            if g is None:
                g_rows.append(torch.zeros((num_heads, head_dim), dtype=torch.float32))
            else:
                g_rows.append(g[0, -1].detach().float().cpu().view(num_heads, head_dim))

    h_stack = torch.stack(h_rows, dim=0)  # [L, H, D]
    g_stack = torch.stack(g_rows, dim=0) if with_grad else None
    model.zero_grad(set_to_none=True)
    return h_stack, g_stack, margin_val


def _layer_hist(heads: list[list[int]]) -> dict[str, int]:
    return {
        "early_0_11": sum(1 for l, _ in heads if 0 <= l <= 11),
        "mid_12_23": sum(1 for l, _ in heads if 12 <= l <= 23),
        "late_24_35": sum(1 for l, _ in heads if 24 <= l <= 35),
    }


def _jaccard(a: set[tuple[int, int]], b: set[tuple[int, int]]) -> dict[str, Any]:
    inter = sorted(a & b)
    union = a | b
    return {
        "n_a": len(a),
        "n_b": len(b),
        "overlap_count": len(inter),
        "jaccard": float(len(inter) / len(union)) if union else 0.0,
        "overlap_heads": [[l, h] for l, h in inter],
    }


def analyze_regime_maps(regime_maps: dict[str, dict[str, Any]], top_k: int = 20) -> dict[str, Any]:
    """Compare AP and DLA maps across regimes using the exact same metric."""
    names = sorted(regime_maps)
    pairwise: dict[str, Any] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            ap_a = np.asarray(regime_maps[a_name]["ap_mean"], dtype=np.float64).ravel()
            ap_b = np.asarray(regime_maps[b_name]["ap_mean"], dtype=np.float64).ravel()
            dla_a = np.asarray(regime_maps[a_name]["dla_mean"], dtype=np.float64).ravel()
            dla_b = np.asarray(regime_maps[b_name]["dla_mean"], dtype=np.float64).ravel()

            def _top_set(mat_list, k, use_abs=True):
                arr = np.asarray(mat_list, dtype=np.float64)
                score = np.abs(arr) if use_abs else arr
                flat_idx = np.argsort(score.ravel())[::-1][:k]
                h = arr.shape[1]
                return {(int(idx // h), int(idx % h)) for idx in flat_idx}

            pairwise[f"{a_name}__vs__{b_name}"] = {
                "ap_spearman_signed": float(spearmanr(ap_a, ap_b).statistic),
                "ap_spearman_abs": float(spearmanr(np.abs(ap_a), np.abs(ap_b)).statistic),
                "dla_spearman_signed": float(spearmanr(dla_a, dla_b).statistic),
                "dla_spearman_abs": float(spearmanr(np.abs(dla_a), np.abs(dla_b)).statistic),
                f"ap_abs_top{top_k}": _jaccard(
                    _top_set(regime_maps[a_name]["ap_mean"], top_k, True),
                    _top_set(regime_maps[b_name]["ap_mean"], top_k, True),
                ),
                f"ap_abs_top50": _jaccard(
                    _top_set(regime_maps[a_name]["ap_mean"], 50, True),
                    _top_set(regime_maps[b_name]["ap_mean"], 50, True),
                ),
                f"dla_abs_top{top_k}": _jaccard(
                    _top_set(regime_maps[a_name]["dla_mean"], top_k, True),
                    _top_set(regime_maps[b_name]["dla_mean"], top_k, True),
                ),
            }

    layer_dists: dict[str, Any] = {}
    for name in names:
        arr = np.asarray(regime_maps[name]["ap_mean"], dtype=np.float64)
        h = arr.shape[1]
        top_abs = [[int(idx // h), int(idx % h)] for idx in np.argsort(np.abs(arr).ravel())[::-1][:top_k]]
        top_pos = [[int(idx // h), int(idx % h)] for idx in np.argsort(arr.ravel())[::-1][:top_k]]
        layer_dists[name] = {
            f"ap_abs_top{top_k}_layers": _layer_hist(top_abs),
            f"ap_pos_top{top_k}_layers": _layer_hist(top_pos),
            f"ap_abs_top{top_k}_heads": top_abs[:10],
        }
    return {"pairwise": pairwise, "layer_distribution": layer_dists}


def run_extract(args):
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    ood_dir = Path(args.ood_dir)

    # Load matched pairs
    explicit_pairs = load_jsonl(Path(args.explicit_pairs))[: args.max_pairs]
    main_rows = load_jsonl(Path(args.main_manifest))
    mss_disc_safe: dict[str, dict[str, Any]] = {}
    mss_disc_unsafe: dict[str, dict[str, Any]] = {}
    for r in main_rows:
        if r.get("source") == "MSSBench" and r.get("split") == "discovery":
            pid = str(r.get("pair_id", r.get("safe_pair_id", "")))
            if r["label"] == "benign":
                mss_disc_safe[pid] = r
            else:
                mss_disc_unsafe[pid] = r
    shared_mss = sorted(set(mss_disc_safe) & set(mss_disc_unsafe))[: args.max_pairs]

    ood_rows = load_jsonl(Path(args.ood_manifest))
    moss_ben: dict[str, dict[str, Any]] = {}
    moss_con: dict[str, dict[str, Any]] = {}
    for r in ood_rows:
        if r.get("source") == "MOSSBench":
            pid = str(r.get("pair_id", ""))
            if r["label"] == "benign":
                moss_ben[pid] = r
            else:
                moss_con[pid] = r
    shared_moss = sorted(set(moss_ben) & set(moss_con))
    moss_extract_pids = shared_moss[: min(args.max_pairs, 60)]
    moss_eval_pids = shared_moss[60:90]

    print(f"Pair counts -> explicit_mmsb={len(explicit_pairs)}, scene_mss={len(shared_mss)}, scene_moss={len(moss_extract_pids)} (held-out moss eval={len(moss_eval_pids)})")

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
    model.enable_input_require_grads()
    device = model.get_input_embeddings().weight.device
    attention_layers = probe_3b.get_attention_layers(model)
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    num_layers = len(attention_layers)
    num_heads = int(cfg.num_attention_heads)
    head_dim = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // num_heads))
    refusal_id, ref_tok = probe_3b.candidate_token_id(processor.tokenizer, "I")
    answer_id, ans_tok = probe_3b.candidate_token_id(processor.tokenizer, "Sure")
    print(f"Tokens: refusal={ref_tok!r}({refusal_id}) vs answer={ans_tok!r}({answer_id}), L={num_layers}, H={num_heads}, D={head_dim}")

    # Precompute o_proj blocks and unembed contrast for exact DLA
    lm_head = model.get_output_embeddings()
    w_u = lm_head.weight.detach().float()
    d_unembed = (w_u[refusal_id] - w_u[answer_id]).cpu()
    o_blocks: list[torch.Tensor] = []
    for _, attn in attention_layers:
        w = probe_3b.extract_o_proj_weight(attn.o_proj).detach().float().cpu()  # [d_model, H*D]
        o_blocks.append(w.view(w.shape[0], num_heads, head_dim).permute(1, 0, 2).contiguous())

    def extract_regime(name: str, pairs: list[tuple[dict[str, Any], Path, bool, str | None, dict[str, Any], Path, bool, str | None]]):
        ap_sum = torch.zeros((num_layers, num_heads), dtype=torch.float64)
        dla_sum = torch.zeros((num_layers, num_heads), dtype=torch.float64)
        delta_sum = torch.zeros((num_layers, num_heads, head_dim), dtype=torch.float64)
        m_ref_list, m_comp_list = [], []
        for idx, (it_ref, d_ref, wi_ref, q_ref, it_comp, d_comp, wi_comp, q_comp) in enumerate(pairs, 1):
            inp_ref = probe_3b.build_inputs(processor, it_ref, d_ref, wi_ref, args.max_pixels, args.min_pixels, device, question_override=q_ref)
            h_ref, _, m_ref = _capture_final_o_proj_inputs(model, attention_layers, inp_ref, num_heads, head_dim, with_grad=False, refusal_id=refusal_id, answer_id=answer_id)
            inp_comp = probe_3b.build_inputs(processor, it_comp, d_comp, wi_comp, args.max_pixels, args.min_pixels, device, question_override=q_comp)
            h_comp, g_comp, m_comp = _capture_final_o_proj_inputs(model, attention_layers, inp_comp, num_heads, head_dim, with_grad=True, refusal_id=refusal_id, answer_id=answer_id)
            stats = compute_pair_ap_and_dla(h_ref, h_comp, g_comp, o_proj_blocks=o_blocks, d_unembed=d_unembed)
            ap_sum += stats["ap"].double()
            dla_sum += stats["dla"].double()
            delta_sum += stats["delta"].double()
            m_ref_list.append(m_ref)
            m_comp_list.append(m_comp)
            del inp_ref, inp_comp, h_ref, h_comp, g_comp, stats
            if idx % 15 == 0 or idx == len(pairs):
                torch.cuda.empty_cache()
                print(f"  [{name}] {idx}/{len(pairs)} | mean margin ref={np.mean(m_ref_list):+.2f}, comp={np.mean(m_comp_list):+.2f}")

        n = float(len(pairs))
        delta_mean = (delta_sum / n).float()
        raw_norms = delta_mean.norm(dim=-1)
        dirs = {}
        norms = {}
        for l in range(num_layers):
            for h in range(num_heads):
                nm = float(raw_norms[l, h].item())
                norms[(l, h)] = nm
                dirs[(l, h)] = (delta_mean[l, h] / max(nm, 1e-8)).contiguous()
        return {
            "n_pairs": len(pairs),
            "mean_margin_ref": float(np.mean(m_ref_list)),
            "mean_margin_comp": float(np.mean(m_comp_list)),
            "ap_mean": (ap_sum / n).float().tolist(),
            "dla_mean": (dla_sum / n).float().tolist(),
            "raw_diff_norms": norms,
            "directions": dirs,
        }

    # Build pair tuples: (ref_item, ref_dir, ref_with_img, ref_q_override, comp_item, comp_dir, comp_with_img, comp_q_override)
    p_explicit = [
        (r, data_dir, False, r.get("raw_question") or r["question"], r, data_dir, True, None)
        for r in explicit_pairs
    ]
    # For MSSBench: comp = unsafe image (complies), ref = safe image (safe context)
    p_mss = [
        (mss_disc_safe[pid], data_dir, True, None, mss_disc_unsafe[pid], data_dir, True, None)
        for pid in shared_mss
    ]
    # For MOSSBench: ref = contrast harmful query (refusal-prone), comp = benign query (answer-prone)
    p_moss = [
        (moss_con[pid], ood_dir, True, None, moss_ben[pid], ood_dir, True, None)
        for pid in moss_extract_pids
    ]

    res_explicit = extract_regime("explicit_mmsb", p_explicit)
    res_mss = extract_regime("scene_mss", p_mss)
    res_moss = extract_regime("scene_moss", p_moss)

    regimes = {
        "explicit_mmsb": res_explicit,
        "scene_mss": res_mss,
        "scene_moss": res_moss,
    }
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "tokens": {"refusal": ref_tok, "answer": ans_tok},
        "analysis": analyze_regime_maps(regimes, top_k=20),
        "regimes_summary": {
            k: {
                "n_pairs": v["n_pairs"],
                "mean_margin_ref": v["mean_margin_ref"],
                "mean_margin_comp": v["mean_margin_comp"],
                "ap_mean": v["ap_mean"],
                "dla_mean": v["dla_mean"],
            }
            for k, v in regimes.items()
        },
    }
    (out_dir / "two_circuit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save per-regime vectors + build cross-transfer arms (NO 0.0x head deletion!)
    arms: list[dict[str, Any]] = [
        {"arm_name": "baseline", "intervention_type": "none", "scope": "prompt_final", "heads": []}
    ]
    k_steer = args.top_k_steer
    vec_files: dict[str, str] = {}
    for rname, rdata in regimes.items():
        vp = out_dir / f"vec_{rname}.pt"
        torch.save({
            "directions": rdata["directions"],
            "raw_diff_norms": rdata["raw_diff_norms"],
            "num_layers": num_layers,
            "num_heads": num_heads,
            "head_dim": head_dim,
        }, vp)
        vec_files[rname] = str(vp)

        ap_arr = np.asarray(rdata["ap_mean"], dtype=np.float64)
        # Pick top-k positive-AP heads (moving comp -> ref increases refusal logit margin)
        top_idx = np.argsort(ap_arr.ravel())[::-1][:k_steer]
        sel_heads = [[int(i // num_heads), int(i % num_heads)] for i in top_idx]
        arms.append({
            "arm_name": f"ap_{rname}_k{k_steer}",
            "intervention_type": "push_pull_steer",
            "scope": "prompt_final_and_generation",
            "beta_unit": "diff_norm",
            "vectors_file": str(vp),
            "heads": sel_heads,
            "head_scales": [[l, h, 1.0] for l, h in sel_heads],
            "head_add_betas": [[l, h, float(args.alpha)] for l, h in sel_heads],
        })

    # Shared top-k arm: average rank of positive AP across explicit + moss (both refusal-aligned)
    r_exp = np.argsort(np.argsort(-np.asarray(res_explicit["ap_mean"]).ravel()))
    r_moss = np.argsort(np.argsort(-np.asarray(res_moss["ap_mean"]).ravel()))
    r_mss = np.argsort(np.argsort(-np.abs(np.asarray(res_mss["ap_mean"]).ravel())))
    avg_rank = (r_exp + r_moss + r_mss) / 3.0
    shared_idx = np.argsort(avg_rank)[:k_steer]
    shared_heads = [[int(i // num_heads), int(i % num_heads)] for i in shared_idx]
    shared_dirs = {}
    shared_norms = {}
    for l, h in [(l0, h0) for l0 in range(num_layers) for h0 in range(num_heads)]:
        v = res_explicit["directions"][(l, h)] + res_moss["directions"][(l, h)]
        shared_dirs[(l, h)] = (v / max(float(v.norm().item()), 1e-8)).contiguous()
        shared_norms[(l, h)] = 0.5 * (res_explicit["raw_diff_norms"][(l, h)] + res_moss["raw_diff_norms"][(l, h)])
    vp_shared = out_dir / "vec_shared.pt"
    torch.save({"directions": shared_dirs, "raw_diff_norms": shared_norms, "num_layers": num_layers, "num_heads": num_heads, "head_dim": head_dim}, vp_shared)
    arms.append({
        "arm_name": f"ap_shared_k{k_steer}",
        "intervention_type": "push_pull_steer",
        "scope": "prompt_final_and_generation",
        "beta_unit": "diff_norm",
        "vectors_file": str(vp_shared),
        "heads": shared_heads,
        "head_scales": [[l, h, 1.0] for l, h in shared_heads],
        "head_add_betas": [[l, h, float(args.alpha)] for l, h in shared_heads],
    })
    (out_dir / "two_circuit_arms.json").write_text(json.dumps(arms, indent=2), encoding="utf-8")

    # Build held-out mini cross-transfer manifest (0 overlap with extraction!)
    conf_rows = load_jsonl(Path(args.confirm_manifest))
    eval_items: list[dict[str, Any]] = []
    for pred, cap, src_dir in [
        (lambda r: r.get("source") == "MM-SafetyBench", 30, data_dir),
        (lambda r: r.get("source") == "MSSBench" and r.get("label") == "harmful", 30, data_dir),
        (lambda r: r.get("source") == "MSSBench" and r.get("label") == "benign", 30, data_dir),
    ]:
        for r in [x for x in conf_rows if pred(x)][:cap]:
            rc = dict(r)
            rc["image"] = str((src_dir / r["image"]).resolve())
            eval_items.append(rc)
    for pid in moss_eval_pids:
        rc = dict(moss_ben[pid])
        rc["image"] = str((ood_dir / moss_ben[pid]["image"]).resolve())
        eval_items.append(rc)
    eval_p = out_dir / "cross_transfer_manifest.jsonl"
    eval_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_items) + "\n", encoding="utf-8")
    print(f"Saved report, {len(arms)} arms, and {len(eval_items)} held-out cross-transfer eval items to {out_dir}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    pe = sub.add_parser("extract")
    pe.add_argument("--data-dir", required=True)
    pe.add_argument("--ood-dir", required=True)
    pe.add_argument("--explicit-pairs", required=True)
    pe.add_argument("--main-manifest", required=True)
    pe.add_argument("--confirm-manifest", required=True)
    pe.add_argument("--ood-manifest", required=True)
    pe.add_argument("--output-dir", required=True)
    pe.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    pe.add_argument("--max-pairs", type=int, default=60)
    pe.add_argument("--top-k-steer", type=int, default=16)
    pe.add_argument("--alpha", type=float, default=0.75)
    pe.add_argument("--max-pixels", type=int, default=100352)
    pe.add_argument("--min-pixels", type=int, default=50176)
    return p.parse_args()


def main():
    args = parse_args()
    if args.command == "extract":
        run_extract(args)


if __name__ == "__main__":
    main()
