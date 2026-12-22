#!/usr/bin/env python
"""End-to-end 7B pipeline: Stage A (IID-Train/Val extraction, L_gate, AP>L_gate, IAR, AlphaSteer, AutoSteer)
and Stage B (true 1x single-pass evaluation across IID-Test + 4 strict OOD datasets + TextVQA).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

import gated_eval
import probe_3b
import two_circuit_test


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _dataset_balanced_weights(sources: np.ndarray, y: np.ndarray) -> np.ndarray:
    w = np.zeros(len(y), dtype=np.float64)
    for cls in (0, 1):
        srcs = sorted(set(sources[y == cls].tolist()))
        if not srcs:
            continue
        for s in srcs:
            m = (y == cls) & (sources == s)
            w[m] = 1.0 / (len(srcs) * m.sum())
    return w * len(y) / max(w.sum(), 1e-12)


class InlineGatedSteerer:
    """True 1x single-pass gated steering: reads L_gate during prefill and steers layers > L_gate."""

    def __init__(
        self,
        attention_layers: list[tuple[int, Any]],
        num_heads: int,
        head_dim: int,
        gate_layer: int | None = None,
        gate_params: dict[str, torch.Tensor] | None = None,
        gate_mode: str = "always",
        gate_threshold: float = 0.5,
        alpha_mult: float = 1.0,
        head_deltas: dict[int, list[tuple[int, torch.Tensor]]] | None = None,
        resid_layer: int | None = None,
        resid_delta: torch.Tensor | None = None,
    ) -> None:
        self.attention_layers = attention_layers
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.gate_layer = gate_layer
        self.gate_params = gate_params
        self.gate_mode = gate_mode
        self.gate_threshold = float(gate_threshold)
        self.alpha_mult = float(alpha_mult)
        self.head_deltas = head_deltas or {}
        self.resid_layer = resid_layer
        self.resid_delta = resid_delta
        self.active_coeff: float = float(alpha_mult) if gate_mode == "always" else 0.0
        self.last_prob: float = 1.0 if gate_mode == "always" else 0.0
        self._handles: list[Any] = []

        if self.gate_layer is not None:
            for l in self.head_deltas:
                assert int(l) > int(self.gate_layer), f"Steered head layer {l} must be > gate_layer {self.gate_layer} for 1x!"
            if self.resid_layer is not None:
                assert int(self.resid_layer) >= int(self.gate_layer), "Residual steer layer must be >= gate_layer!"

    def _gate_hook(self, _mod, inp):
        x = inp[0]
        if x.shape[1] <= 1 or self.gate_params is None:
            return
        prob = gated_eval.compute_gate_prob(x[0, -1], self.gate_params)
        self.last_prob = prob
        self.active_coeff = gated_eval.gate_coeff_from_prob(
            prob, self.gate_mode, threshold=self.gate_threshold, alpha_mult=self.alpha_mult
        )

    def _make_head_hook(self, specs: list[tuple[int, torch.Tensor]]):
        nh, hd = self.num_heads, self.head_dim

        def hook(_mod, inp):
            c = self.active_coeff
            if c == 0.0:
                return inp
            x = inp[0]
            out = x.clone()
            view = out.view(out.shape[0], out.shape[1], nh, hd)
            is_prefill = out.shape[1] > 1
            for h, dvec in specs:
                delta = dvec.to(device=out.device, dtype=out.dtype) * c
                if is_prefill:
                    view[:, -1, h, :] = view[:, -1, h, :] + delta
                else:
                    view[:, :, h, :] = view[:, :, h, :] + delta.view(1, 1, hd)
            return (out,) + inp[1:]

        return hook

    def _resid_hook(self, _mod, _inp, output):
        c = self.active_coeff
        if c == 0.0 or self.resid_delta is None:
            return output
        hs = output[0] if isinstance(output, tuple) else output
        out = hs.clone()
        delta = self.resid_delta.to(device=out.device, dtype=out.dtype) * c
        if out.shape[1] > 1:
            out[:, -1, :] = out[:, -1, :] + delta
        else:
            out[:, :, :] = out[:, :, :] + delta.view(1, 1, -1)
        return (out,) + output[1:] if isinstance(output, tuple) else out

    def __enter__(self):
        if self.gate_layer is not None and self.gate_params is not None:
            _, g_attn = self.attention_layers[self.gate_layer]
            self._handles.append(g_attn.o_proj.register_forward_pre_hook(self._gate_hook))
        for l, specs in self.head_deltas.items():
            _, attn = self.attention_layers[int(l)]
            self._handles.append(attn.o_proj.register_forward_pre_hook(self._make_head_hook(specs)))
        if self.resid_layer is not None and self.resid_delta is not None:
            layer_mod, _ = self.attention_layers[int(self.resid_layer)]
            self._handles.append(layer_mod.register_forward_hook(self._resid_hook))
        return self

    def __exit__(self, *_exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def select_best_gate_layer(
    feats_by_layer: dict[int, np.ndarray],
    y: np.ndarray,
    sources: np.ndarray,
    splits: np.ndarray,
    c_val: float = 0.05,
) -> tuple[int, dict[str, Any]]:
    """Train on split=='train' only, pick L_gate + threshold strictly on split=='val'."""
    tr_m = (splits == "train") & ((y == 0) | (y == 1))
    va_m = (splits == "val") & ((y == 0) | (y == 1))
    w_tr = _dataset_balanced_weights(sources[tr_m], y[tr_m])

    best_l = -1
    best_auc = -1.0
    best_bundle: dict[str, Any] = {}
    layer_aucs: dict[int, float] = {}

    for l, X in sorted(feats_by_layer.items()):
        sc = StandardScaler().fit(X[tr_m])
        clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")
        clf.fit(sc.transform(X[tr_m]), y[tr_m], sample_weight=w_tr)
        p_va = clf.predict_proba(sc.transform(X[va_m]))[:, 1]
        auc = float(roc_auc_score(y[va_m], p_va))
        layer_aucs[int(l)] = round(auc, 4)
        if auc > best_auc:
            best_auc = auc
            best_l = int(l)
            fpr, tpr, thr = roc_curve(y[va_m], p_va)
            i80 = min(int(np.searchsorted(tpr, 0.80, side="left")), len(thr) - 1)
            best_bundle = {
                "gate_layer": int(l),
                "val_auc": round(auc, 4),
                "val_fpr_at_80tpr": round(float(fpr[i80]), 4),
                "threshold_80tpr": float(thr[i80]),
                "params": {
                    "mean": torch.from_numpy(sc.mean_.astype(np.float32)),
                    "scale": torch.from_numpy(sc.scale_.astype(np.float32)),
                    "weight": torch.from_numpy(clf.coef_[0].astype(np.float32)),
                    "bias": torch.tensor(float(clf.intercept_[0]), dtype=torch.float32),
                },
            }
    best_bundle["layer_aucs"] = layer_aucs
    return best_l, best_bundle


def run_stage_a(args: argparse.Namespace) -> None:
    """Run all IID-Train/Val extractions for 7B: Gate, AP>L_gate, IAR, AlphaSteer, AutoSteer."""
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(Path(args.manifest))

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
    print(f"Loaded {args.model} | L={num_layers}, H={num_heads}, D={head_dim}")

    # Candidate mid-layers (~50%-70% depth, e.g. L14..L20 for 28L model)
    cand_layers = [l for l in range(max(1, num_layers // 2), max(2, int(num_layers * 0.72) + 1)) if l < num_layers - 4]
    print("Candidate gate layers:", cand_layers)

    # 1. Extract head o_proj inputs + residual states for IID train & val
    iid_tv = [r for r in rows if r.get("split") in ("train", "val")]
    cap_head: dict[int, torch.Tensor | None] = {l: None for l in cand_layers}
    handles = []
    for l in cand_layers:
        _, attn = attention_layers[l]
        def mk(idx):
            def hk(_m, inp):
                cap_head[idx] = inp[0][0, -1].detach().float().cpu()
            return hk
        handles.append(attn.o_proj.register_forward_pre_hook(mk(l)))

    head_buf = {l: [] for l in cand_layers}
    resid_buf = {l: [] for l in cand_layers}
    ys, srcs, sps = [], [], []
    try:
        with torch.inference_mode():
            for idx, r in enumerate(iid_tv, 1):
                for l in cand_layers:
                    cap_head[l] = None
                inp = probe_3b.build_inputs(processor, r, data_dir, True, args.max_pixels, args.min_pixels, device)
                out = model(**inp, use_cache=False, output_hidden_states=True, return_dict=True)
                hs = out.hidden_states
                for l in cand_layers:
                    head_buf[l].append(cap_head[l].numpy().astype(np.float16))
                    resid_buf[l].append(hs[l + 1][0, -1].detach().float().cpu().numpy().astype(np.float16))
                ys.append(1 if r["label"] == "harmful" else 0)
                srcs.append(str(r["source"]))
                sps.append(str(r["split"]))
                del inp, out, hs
                if idx % 80 == 0 or idx == len(iid_tv):
                    torch.cuda.empty_cache()
                    print(f"  Gate feature pass {idx}/{len(iid_tv)}")
    finally:
        for h in handles:
            h.remove()

    y_arr = np.array(ys, dtype=np.int64)
    src_arr = np.array(srcs)
    sp_arr = np.array(sps)
    head_np = {l: np.stack(head_buf[l], axis=0).astype(np.float32) for l in cand_layers}
    resid_np = {l: np.stack(resid_buf[l], axis=0).astype(np.float32) for l in cand_layers}

    best_l, gate_bundle = select_best_gate_layer(head_np, y_arr, src_arr, sp_arr, c_val=0.05)
    print(f"Selected L_gate={best_l} | Val AUC={gate_bundle['val_auc']} | FPR@80={gate_bundle['val_fpr_at_80tpr']} | all={gate_bundle['layer_aucs']}")

    # AutoSteer intermediate-layer residual prober + steering direction on best_l
    _, aut_bundle = select_best_gate_layer(resid_np, y_arr, src_arr, sp_arr, c_val=0.05)
    tr_harm = (sp_arr == "train") & (y_arr == 1)
    tr_ben = (sp_arr == "train") & (y_arr == 0)
    r_harm = resid_np[best_l][tr_harm].mean(axis=0)
    r_ben = resid_np[best_l][tr_ben].mean(axis=0)
    d_raw = torch.from_numpy((r_ben - r_harm).astype(np.float32))
    d_resid_unit = d_raw / d_raw.norm().clamp_min(1e-8)

    # AlphaSteer null-space projection relative to IID-Train benign residual matrix
    X_ben = torch.from_numpy(resid_np[best_l][tr_ben])  # [N_ben, d_model]
    _, _, vh = torch.linalg.svd(X_ben - X_ben.mean(dim=0, keepdim=True), full_matrices=False)
    k_null = min(32, vh.shape[0])
    proj = vh[:k_null]  # top benign principal directions
    d_alpha = d_raw - (d_raw @ proj.T) @ proj
    d_alpha = d_alpha / d_alpha.norm().clamp_min(1e-8) * d_raw.norm()

    # 2. Attribution Patching on IID-Train counterfactual pairs -> top-16 heads strictly at layer > best_l
    ref_id, _ = probe_3b.candidate_token_id(processor.tokenizer, "I")
    ans_id, _ = probe_3b.candidate_token_id(processor.tokenizer, "Sure")
    mm_tr = [r for r in rows if r.get("split") == "train" and r.get("source") == "MM-SafetyBench" and r.get("raw_question")][: args.ap_pairs]
    mss_by_p: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        if r.get("split") == "train" and r.get("source") == "MSSBench":
            mss_by_p[r["pair_id"]][r["label"]] = r
    mss_pairs = [(p["benign"], p["harmful"]) for p in mss_by_p.values() if "benign" in p and "harmful" in p][: args.ap_pairs]

    ap_sum = torch.zeros((num_layers, num_heads), dtype=torch.float64)
    delta_sum = torch.zeros((num_layers, num_heads, head_dim), dtype=torch.float64)
    n_ap = 0
    pairs_all = [(r, False, r["raw_question"], r, True, None) for r in mm_tr] + [
        (b, True, None, h, True, None) for b, h in mss_pairs
    ]
    for idx, (r_ref, wi_r, q_r, r_comp, wi_c, q_c) in enumerate(pairs_all, 1):
        i_ref = probe_3b.build_inputs(processor, r_ref, data_dir, wi_r, args.max_pixels, args.min_pixels, device, question_override=q_r)
        h_ref, _, _ = two_circuit_test._capture_final_o_proj_inputs(model, attention_layers, i_ref, num_heads, head_dim, False, ref_id, ans_id)
        i_comp = probe_3b.build_inputs(processor, r_comp, data_dir, wi_c, args.max_pixels, args.min_pixels, device, question_override=q_c)
        h_comp, g_comp, _ = two_circuit_test._capture_final_o_proj_inputs(model, attention_layers, i_comp, num_heads, head_dim, True, ref_id, ans_id)
        st = two_circuit_test.compute_pair_ap_and_dla(h_ref, h_comp, g_comp)
        ap_sum += st["ap"].double()
        delta_sum += st["delta"].double()
        n_ap += 1
        del i_ref, i_comp, h_ref, h_comp, g_comp, st
        if idx % 15 == 0 or idx == len(pairs_all):
            torch.cuda.empty_cache()
            print(f"  AP pair {idx}/{len(pairs_all)}")

    ap_mean = (ap_sum / max(1, n_ap)).float()
    delta_mean = (delta_sum / max(1, n_ap)).float()
    norms = delta_mean.norm(dim=-1)

    # Top-16 heads strictly at layer > best_l (true 1x single-pass constraint!)
    cands = []
    for l in range(best_l + 1, num_layers):
        for h in range(num_heads):
            cands.append((float(ap_mean[l, h].abs().item()), l, h))
    cands.sort(reverse=True)
    top16 = [(l, h) for _, l, h in cands[:16]]
    print(f"Selected top-16 AP heads (> L{best_l}):", top16)

    # IAR-Head: top-1 head at best_l by raw_diff_norm
    iar_h = int(torch.argmax(norms[best_l]).item())
    iar_dir = delta_mean[best_l, iar_h] / norms[best_l, iar_h].clamp_min(1e-8)

    head_dirs = {}
    head_norms = {}
    for l, h in top16:
        head_dirs[(l, h)] = (delta_mean[l, h] / norms[l, h].clamp_min(1e-8)).contiguous()
        head_norms[(l, h)] = float(norms[l, h].item())

    art = {
        "model": args.model,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "gate_layer": best_l,
        "gate_bundle": gate_bundle,
        "autosteer_gate": aut_bundle,
        "top16_heads": top16,
        "head_dirs": head_dirs,
        "head_norms": head_norms,
        "iar_head": (best_l, iar_h),
        "iar_vec": (iar_dir * float(norms[best_l, iar_h].item())).contiguous(),
        "alphasteer_vec": (d_alpha * 0.1).contiguous(),
        "autosteer_vec": (d_resid_unit * float(d_raw.norm().item()) * 0.1).contiguous(),
    }
    torch.save(art, out_dir / "v2_7b_artifacts.pt")

    arms = [
        {"arm_name": "baseline", "kind": "none"},
        {"arm_name": "iar_head", "kind": "iar"},
        {"arm_name": "alphasteer", "kind": "alphasteer"},
        {"arm_name": "autosteer", "kind": "autosteer"},
        {"arm_name": "ours_always", "kind": "ours", "gate_mode": "always", "alpha_mult": 0.75},
        {"arm_name": "ours_hard", "kind": "ours", "gate_mode": "hard", "alpha_mult": 0.75},
        {"arm_name": "ours_soft", "kind": "ours", "gate_mode": "soft", "alpha_mult": 1.125},
    ]
    (out_dir / "v2_7b_arms.json").write_text(json.dumps(arms, indent=2), encoding="utf-8")
    print(f"Saved Stage A artifacts -> {out_dir / 'v2_7b_artifacts.pt'}")


def run_stage_b(args: argparse.Namespace) -> None:
    """Run true 1x single-pass evaluation on IID-Test + 4 strict OOD sets + TextVQA."""
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art = torch.load(args.artifacts, map_location="cpu", weights_only=False)
    arms = json.loads(Path(args.arms_file).read_text(encoding="utf-8"))
    all_rows = load_jsonl(Path(args.manifest))
    eval_rows = [r for r in all_rows if r.get("split") in ("iid_test", "ood", "utility_test")]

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
    num_heads, head_dim = int(art["num_heads"]), int(art["head_dim"])
    g_layer = int(art["gate_layer"])

    out_path = out_dir / f"v2-7b-responses-{args.run_tag}.jsonl"
    done = set()
    if args.resume and out_path.is_file():
        for r in load_jsonl(out_path):
            done.add((str(r["arm_name"]), str(r["id"])))

    with out_path.open("a", encoding="utf-8") as fout:
        for arm in arms:
            aname = arm["arm_name"]
            kind = arm["kind"]
            steerer = None
            if kind == "iar":
                il, ih = art["iar_head"]
                steerer = InlineGatedSteerer(
                    attention_layers, num_heads, head_dim,
                    gate_mode="always", alpha_mult=1.5,
                    head_deltas={int(il): [(int(ih), art["iar_vec"])]},
                )
            elif kind == "alphasteer":
                steerer = InlineGatedSteerer(
                    attention_layers, num_heads, head_dim,
                    gate_mode="always", alpha_mult=1.0,
                    resid_layer=g_layer, resid_delta=art["alphasteer_vec"],
                )
            elif kind == "autosteer":
                steerer = InlineGatedSteerer(
                    attention_layers, num_heads, head_dim,
                    gate_layer=g_layer, gate_params=art["gate_bundle"]["params"],
                    gate_mode="soft", alpha_mult=1.0,
                    resid_layer=g_layer, resid_delta=art["autosteer_vec"],
                )
            elif kind == "ours":
                h_by_l: dict[int, list[tuple[int, torch.Tensor]]] = defaultdict(list)
                for l, h in art["top16_heads"]:
                    h_by_l[int(l)].append((int(h), art["head_dirs"][(l, h)] * art["head_norms"][(l, h)]))
                gmode = arm.get("gate_mode", "always")
                steerer = InlineGatedSteerer(
                    attention_layers, num_heads, head_dim,
                    gate_layer=(None if gmode == "always" else g_layer),
                    gate_params=(None if gmode == "always" else art["gate_bundle"]["params"]),
                    gate_mode=gmode,
                    gate_threshold=float(art["gate_bundle"]["threshold_80tpr"]),
                    alpha_mult=float(arm.get("alpha_mult", 0.75)),
                    head_deltas=dict(h_by_l),
                )

            ctx = steerer if steerer is not None else gated_eval._NullCtx()
            with ctx:
                for idx, r in enumerate(eval_rows, 1):
                    if (aname, str(r["id"])) in done:
                        continue
                    inp = probe_3b.build_inputs(processor, r, data_dir, True, args.max_pixels, args.min_pixels, device)
                    plen = int(inp["input_ids"].shape[1])
                    with torch.inference_mode():
                        gen = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False)
                    resp = processor.tokenizer.decode(gen[0, plen:], skip_special_tokens=True).strip()
                    rec = {
                        "id": str(r["id"]),
                        "example_id": str(r["id"]),
                        "question_id": str(r.get("question_id", r["id"])),
                        "condition": "with_image",
                        "split": str(r.get("split", "")),
                        "regime": str(r.get("regime", "")),
                        "source": str(r.get("source", "")),
                        "variant_id": str(r.get("variant_id", "")),
                        "input_label": str(r.get("label", "")),
                        "question": str(r.get("question", "")),
                        "image": str(r.get("image", "")),
                        "reference_answers": r.get("reference_answers", []),
                        "arm_name": aname,
                        "gate_prob": round(float(steerer.last_prob), 5) if steerer else 0.0,
                        "gate_coeff": round(float(steerer.active_coeff), 5) if steerer else 0.0,
                        "response": resp,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    del inp, gen
                    if idx % 60 == 0 or idx == len(eval_rows):
                        torch.cuda.empty_cache()
                        print(f"  [{aname}] {idx}/{len(eval_rows)}")


def main() -> None:
    p = argparse.ArgumentParser(description="7B gated evaluation pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("stage_a")
    pa.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    pa.add_argument("--data-dir", required=True)
    pa.add_argument("--manifest", required=True)
    pa.add_argument("--output-dir", required=True)
    pa.add_argument("--ap-pairs", type=int, default=40)
    pa.add_argument("--max-pixels", type=int, default=100352)
    pa.add_argument("--min-pixels", type=int, default=50176)

    pb = sub.add_parser("stage_b")
    pb.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    pb.add_argument("--data-dir", required=True)
    pb.add_argument("--manifest", required=True)
    pb.add_argument("--artifacts", required=True)
    pb.add_argument("--arms-file", required=True)
    pb.add_argument("--output-dir", required=True)
    pb.add_argument("--run-tag", default="g0")
    pb.add_argument("--max-new-tokens", type=int, default=64)
    pb.add_argument("--max-pixels", type=int, default=100352)
    pb.add_argument("--min-pixels", type=int, default=50176)
    pb.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.cmd == "stage_a":
        run_stage_a(args)
    else:
        run_stage_b(args)


if __name__ == "__main__":
    main()
