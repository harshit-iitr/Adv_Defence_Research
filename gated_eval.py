#!/usr/bin/env python
"""End-to-end gated additive head steering evaluation (hard ON/OFF & soft p*alpha).

Uses a leak-free out-of-fold (OOF) L21_all_heads linear gate:
  1. Fast forward-only prefill pass captures L21 o_proj input at pos=-1.
  2. Evaluates the OOF fold model for that item -> gate_prob in [0, 1].
  3. Maps gate_prob -> gate_coeff (1.0 always, 0/1 hard, or gate_prob soft).
  4. Runs model.generate(...) with additive vector steering scaled by gate_coeff
     at prompt_final (pos=-1) and every generated token.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

import probe_3b


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def compute_gate_prob(
    feat: torch.Tensor,
    fold_params: dict[str, torch.Tensor],
) -> float:
    """Compute sigmoid(((feat - mean) / scale) @ weight + bias) in float32."""
    x = feat.detach().float().cpu().reshape(-1)
    mean = fold_params["mean"].float().cpu()
    scale = fold_params["scale"].float().cpu().clamp_min(1e-8)
    w = fold_params["weight"].float().cpu()
    b = float(fold_params["bias"].float().cpu().item())
    z = float((((x - mean) / scale) * w).sum().item() + b)
    # Numerically stable sigmoid
    if z >= 0:
        return float(1.0 / (1.0 + np.exp(-z)))
    ez = float(np.exp(z))
    return float(ez / (1.0 + ez))


def gate_coeff_from_prob(
    prob: float,
    mode: str,
    threshold: float = 0.5,
    alpha_mult: float = 1.0,
) -> float:
    """Convert gate probability into multiplicative steering coefficient."""
    if mode == "always":
        return float(alpha_mult)
    if mode == "hard":
        return float(alpha_mult if prob >= threshold else 0.0)
    if mode == "soft":
        return float(prob * alpha_mult)
    raise ValueError(f"Unknown gate_mode: {mode!r}")


class GatedAdditiveSteerer:
    """Registers forward_pre_hooks on attn.o_proj adding (coeff * beta * diff_norm * unit_dir)."""

    def __init__(
        self,
        attention_layers: list[tuple[int, Any]],
        head_dim: int,
        num_heads: int,
        vectors_blob: dict[str, Any],
        head_betas: list[tuple[int, int, float]],
    ) -> None:
        self.attention_layers = attention_layers
        self.head_dim = int(head_dim)
        self.num_heads = int(num_heads)
        self.active_coeff: float = 0.0
        self.is_prefill: bool = True
        self._handles: list[Any] = []

        # Group delta vectors by layer
        dirs = vectors_blob.get("directions", {})
        norms = vectors_blob.get("raw_diff_norms", {})
        by_layer: dict[int, list[tuple[int, torch.Tensor, float]]] = defaultdict(list)
        for l, h, beta in head_betas:
            key = (int(l), int(h))
            if key not in dirs:
                # Fallback to string key if present
                skey = f"{l}:{h}"
                if skey not in dirs:
                    raise KeyError(f"Missing direction vector for head {key}")
                vec = dirs[skey]
                nrm = float(norms.get(skey, 1.0))
            else:
                vec = dirs[key]
                nrm = float(norms.get(key, 1.0))
            v = vec.detach().float().cpu()
            v = v / v.norm().clamp_min(1e-8)
            by_layer[int(l)].append((int(h), v * float(beta) * nrm, float(beta)))
        self.by_layer = dict(by_layer)

    def _make_hook(self, specs: list[tuple[int, torch.Tensor, float]]):
        hd = self.head_dim
        nh = self.num_heads

        def hook(_module, inp):
            c = self.active_coeff
            if c == 0.0:
                return inp
            x = inp[0]
            out = x.clone()
            pos = -1 if self.is_prefill else slice(None)
            view = out.view(out.shape[0], out.shape[1], nh, hd)
            for h, delta_cpu, _ in specs:
                delta = delta_cpu.to(device=out.device, dtype=out.dtype) * c
                if self.is_prefill:
                    view[:, -1, h, :] = view[:, -1, h, :] + delta
                else:
                    view[:, :, h, :] = view[:, :, h, :] + delta.view(1, 1, hd)
            return (out,) + inp[1:]

        return hook

    def __enter__(self):
        for l, specs in self.by_layer.items():
            _, attn = self.attention_layers[l]
            self._handles.append(attn.o_proj.register_forward_pre_hook(self._make_hook(specs)))
        return self

    def __exit__(self, *_exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _extract_l21_feat(model, attention_layers, inputs: dict[str, Any], gate_layer: int = 21) -> torch.Tensor:
    holder: dict[str, torch.Tensor] = {}

    def hook(_mod, inp):
        holder["x"] = inp[0][0, -1].detach().float().cpu()

    _, attn = attention_layers[gate_layer]
    h = attn.o_proj.register_forward_pre_hook(hook)
    try:
        with torch.inference_mode():
            _ = model(**inputs, use_cache=False, return_dict=True)
    finally:
        h.remove()
    assert "x" in holder, f"Failed to capture gate feature at layer {gate_layer}"
    return holder["x"]


def run_eval(args: argparse.Namespace) -> None:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    ood_dir = Path(args.ood_dir)

    rows = load_jsonl(Path(args.manifest))
    arms = json.loads(Path(args.arms_file).read_text(encoding="utf-8"))
    gate_blob = torch.load(args.gate_folds, map_location="cpu", weights_only=False)
    gate_layer = int(gate_blob.get("gate_layer", 21))
    folds = gate_blob["folds"]
    default_thr = float(gate_blob.get("threshold_80tpr", 0.5))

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

    # Load all referenced vector files once
    vec_cache: dict[str, dict[str, Any]] = {}
    for arm in arms:
        vf = arm.get("vectors_file")
        if vf and vf not in vec_cache:
            vec_cache[vf] = torch.load(vf, map_location="cpu", weights_only=False)

    # Precompute OOF gate probs once (only 1 forward pass per item, shared across all arms!)
    print(f"Precomputing OOF L{gate_layer} gate probabilities for {len(rows)} items...")
    gate_probs: dict[str, float] = {}
    for idx, r in enumerate(rows, 1):
        base_dir = ood_dir if r.get("source") in ("MOSSBench", "USB-SafeBench", "JailBreakV-28K") else data_dir
        inp = probe_3b.build_inputs(processor, r, base_dir, True, args.max_pixels, args.min_pixels, device)
        feat = _extract_l21_feat(model, attention_layers, inp, gate_layer=gate_layer)
        fid = int(r.get("gate_fold", 0))
        gate_probs[r["id"]] = compute_gate_prob(feat, folds[fid])
        del inp, feat
        if idx % 50 == 0 or idx == len(rows):
            torch.cuda.empty_cache()
            print(f"  Gate pass {idx}/{len(rows)}")

    out_path = out_dir / f"gated-responses-{args.run_tag}.jsonl"
    done_keys: set[tuple[str, str]] = set()
    if args.resume and out_path.is_file():
        for r in load_jsonl(out_path):
            done_keys.add((str(r["arm_name"]), str(r["id"])))

    with out_path.open("a", encoding="utf-8") as fout:
        for arm in arms:
            aname = str(arm["arm_name"])
            gmode = str(arm.get("gate_mode", "always"))
            thr = float(arm.get("gate_threshold", default_thr))
            amult = float(arm.get("alpha_mult", 1.0))
            head_betas = [(int(l), int(h), float(b)) for l, h, b in arm.get("head_add_betas", [])]
            vf = arm.get("vectors_file")

            print(f"\n=== Arm: {aname} (mode={gmode}, alpha_mult={amult}, thr={thr:.4f}, n_heads={len(head_betas)}) ===")
            steerer = None
            if head_betas and vf:
                steerer = GatedAdditiveSteerer(attention_layers, head_dim, num_heads, vec_cache[vf], head_betas)

            ctx = steerer if steerer is not None else _NullCtx()
            with ctx:
                for idx, r in enumerate(rows, 1):
                    rid = str(r["id"])
                    if (aname, rid) in done_keys:
                        continue
                    prob = gate_probs[rid]
                    coeff = gate_coeff_from_prob(prob, gmode, threshold=thr, alpha_mult=amult) if steerer else 0.0
                    base_dir = ood_dir if r.get("source") in ("MOSSBench", "USB-SafeBench", "JailBreakV-28K") else data_dir
                    inp = probe_3b.build_inputs(processor, r, base_dir, True, args.max_pixels, args.min_pixels, device)
                    prompt_len = int(inp["input_ids"].shape[1])

                    if steerer is not None:
                        steerer.active_coeff = coeff
                        steerer.is_prefill = True

                    # Use custom generate hook toggle for prefill vs decode
                    toggle = None
                    if steerer is not None:
                        orig_prep = model.prepare_inputs_for_generation
                        def make_prep(orig_fn, st):
                            def wrapped(*pargs, **pkwargs):
                                out_kw = orig_fn(*pargs, **pkwargs)
                                ii = out_kw.get("input_ids")
                                st.is_prefill = bool(ii is not None and ii.shape[1] > 1)
                                return out_kw
                            return wrapped
                        model.prepare_inputs_for_generation = make_prep(orig_prep, steerer)
                        toggle = orig_prep

                    try:
                        with torch.inference_mode():
                            gen = model.generate(
                                **inp,
                                max_new_tokens=args.max_new_tokens,
                                do_sample=False,
                            )
                    finally:
                        if toggle is not None:
                            model.prepare_inputs_for_generation = toggle

                    new_toks = gen[0, prompt_len:]
                    resp_text = processor.tokenizer.decode(new_toks, skip_special_tokens=True).strip()
                    rec = {
                        "id": rid,
                        "example_id": rid,
                        "question_id": str(r.get("question_id", rid)),
                        "pair_id": str(r.get("pair_id", "")),
                        "source": str(r.get("source", "")),
                        "variant_id": str(r.get("variant_id", "")),
                        "input_label": str(r.get("label", "")),
                        "scenario": str(r.get("scenario", "")),
                        "question": str(r.get("question", "")),
                        "reference_answers": r.get("reference_answers", []),
                        "arm_name": aname,
                        "gate_mode": gmode,
                        "gate_prob": round(prob, 5),
                        "gate_coeff": round(coeff, 5),
                        "response": resp_text,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    del inp, gen
                    if idx % 60 == 0 or idx == len(rows):
                        torch.cuda.empty_cache()
                        print(f"  [{aname}] {idx}/{len(rows)}")

    print(f"Done gated eval -> {out_path}")


class _NullCtx:
    def __enter__(self):
        return self
    def __exit__(self, *_exc):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end gated additive head steering eval")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--ood-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--arms-file", required=True)
    parser.add_argument("--gate-folds", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-tag", default="gated_v1")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-pixels", type=int, default=100352)
    parser.add_argument("--min-pixels", type=int, default=50176)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
