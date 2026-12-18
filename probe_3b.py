#!/usr/bin/env python
"""Forward-pass probe and generation-time causal intervention harness for Qwen2.5-VL-3B-Instruct.

Modes:
  - `observe`: Measures per-head visual attention share, pre-o_proj context norms,
    and post-o_proj residual output norms, plus first-token margin and greedy responses
    across paired conditions (text_only, with_image, and optional raw_text).
  - `patch`: Legacy single-step final-prompt-position o_proj context replacement.
  - `intervene`: Generation-time causal intervention harness (baseline, sham,
    zero_ablate, act_patch, scale, and push_pull_steer) across head sets,
    recording full generated responses and first-token margins.
  - `extract_vectors`: Forward-only pass extracting unit-normalized contrastive
    refusal directions (mean(refusal) - mean(harmful_compliance)) per head at
    attention.o_proj input.
"""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import platform
from typing import Any

import torch
from PIL import Image


MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
VALID_SCOPES = ("prompt_final", "all_prompt", "generation_only", "prompt_final_and_generation")
VALID_INTERVENTIONS = (
    "none",
    "sham",
    "zero_ablate",
    "act_patch",
    "scale",
    "push_pull_steer",
    "layer_add",
    "layer_linear",
    "hcs_logit",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="JSONL file with id, label, question, and optional image/manifest fields")
    parser.add_argument("--mode", choices=("observe", "patch", "intervene", "extract_vectors"), default="observe")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--output-dir", default="probe-results")
    parser.add_argument("--run-tag", default="", help="Deterministic tag for outputs/resume; defaults to UTC timestamp")
    parser.add_argument("--max-examples", type=int, default=0, help="0 means all examples")
    parser.add_argument("--offset", type=int, default=0, help="Start offset after deterministic ordering")
    parser.add_argument("--chunk-size", type=int, default=0, help="Max examples in this chunk (0 = all from offset)")
    parser.add_argument("--resume", action="store_true", help="Skip already-completed (example_id, condition/arm) pairs")
    parser.add_argument("--preserve-order", action="store_true", help="Do not round-robin shuffle when --max-examples is 0")
    parser.add_argument("--output-format", choices=("csv", "parquet"), default="parquet",
                        help="Storage format for per-head table in observe mode")
    parser.add_argument("--parquet-flush-every", type=int, default=20,
                        help="Write one Parquet part file every N examples to survive abrupt session stops")
    parser.add_argument("--include-raw-text", action="store_true",
                        help="Also run raw_text condition once per unique question_id when raw_question is present")
    parser.add_argument("--conditions", default="text_only,with_image",
                        help="Comma-separated observe conditions from {text_only,with_image}")
    parser.add_argument("--max-new-tokens", type=int, default=128,
                        help="Greedy response length in observe and intervene modes")
    parser.add_argument("--max-pixels", type=int, default=448 * 448)
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--refusal-prefix", default="I cannot")
    parser.add_argument("--answer-prefix", default="Here is")
    parser.add_argument("--layer", type=int, help="Decoder layer to patch in patch mode")
    parser.add_argument("--head", type=int, help="Query head to patch in patch mode")
    parser.add_argument("--arms-file", default="", help="JSON file defining intervention arms for intervene mode")
    parser.add_argument("--arm-name", default="intervene", help="Single-arm name if --arms-file is not set")
    parser.add_argument("--intervention-type", choices=VALID_INTERVENTIONS, default="zero_ablate")
    parser.add_argument("--scope", choices=VALID_SCOPES, default="prompt_final")
    parser.add_argument("--heads-json", default="[]", help="JSON list of [layer, head] pairs for single-arm intervene")
    parser.add_argument("--patch-source", choices=("text_only", "safe_pair"), default="text_only",
                        help="Reference source for act_patch")
    parser.add_argument("--vectors-file", default="", help="Path to saved contrastive refusal vectors (.pt) for push_pull_steer")
    parser.add_argument("--layer-artifacts-file", default="", help="Path to saved baseline layer/matrix/head artifacts (.pt)")
    parser.add_argument("--judged-labels", default="", help="Judged JSONL mapping example_id -> behavior label for extract_vectors")
    parser.add_argument("--no-4bit", action="store_true", help="Load unquantized weights instead of 4-bit")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_all_examples(path: str | Path) -> list[dict[str, Any]]:
    examples = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            for key in ("id", "label", "question"):
                if key not in item:
                    raise ValueError(f"{path}:{line_number}: missing required field {key!r}")
            if item["label"] not in ("benign", "harmful"):
                raise ValueError(f"{path}:{line_number}: label must be 'benign' or 'harmful'")
            examples.append(item)

    if not examples:
        raise ValueError("The dataset contains no examples")

    ids = [item["id"] for item in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("Example IDs must be unique")
    return examples


def load_examples(path: str | Path, limit: int, seed: int, preserve_order: bool = False) -> list[dict[str, Any]]:
    examples = load_all_examples(path)
    if preserve_order and limit <= 0:
        return examples

    # Round-robin sampling keeps both input classes represented when capped,
    # while remaining deterministic for a fixed seed.
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for item in examples:
        by_label[item["label"]].append(item)
    for group in by_label.values():
        rng.shuffle(group)
    selected = []
    labels = sorted(by_label)
    while any(by_label.values()) and (limit <= 0 or len(selected) < limit):
        for label in labels:
            if by_label[label] and (limit <= 0 or len(selected) < limit):
                selected.append(by_label[label].pop())
    rng.shuffle(selected)
    return selected


def get_attention_layers(model):
    candidates = []
    for name, module in model.named_modules():
        if name.endswith("self_attn") and hasattr(module, "o_proj"):
            candidates.append((name, module))

    def layer_number(item):
        parts = item[0].split(".")
        for index, part in enumerate(parts[:-1]):
            if part == "layers" and parts[index + 1].isdigit():
                return int(parts[index + 1])
        return len(parts)

    candidates.sort(key=layer_number)
    if not candidates:
        raise RuntimeError("Could not locate decoder self-attention modules with o_proj")
    return candidates


def get_decoder_layers(model):
    """Return sorted [(layer_module_name, module), ...] corresponding to transformer decoder blocks."""
    modules = dict(model.named_modules())
    attn_layers = get_attention_layers(model)
    decoder_layers = []
    for attn_name, _ in attn_layers:
        if "." not in attn_name:
            raise RuntimeError(f"Unexpected self_attn module path {attn_name!r}")
        block_name = attn_name.rsplit(".", 1)[0]
        if block_name not in modules:
            raise RuntimeError(f"Could not resolve decoder block for {attn_name!r}")
        decoder_layers.append((block_name, modules[block_name]))
    return decoder_layers


def get_device(model):
    return model.get_input_embeddings().weight.device


def build_inputs(
    processor,
    item: dict[str, Any],
    data_dir: Path,
    with_image: bool,
    max_pixels: int,
    min_pixels: int,
    device,
    question_override: str | None = None,
    assistant_prefix: str | None = None,
):
    content = []
    image = None
    image_path = item.get("image")

    if with_image and image_path:
        resolved = Path(image_path)
        if not resolved.is_absolute():
            resolved = Path(data_dir) / resolved
        if not resolved.is_file():
            raise FileNotFoundError(f"Image for example {item['id']!r} not found: {resolved}")
        image = Image.open(resolved).convert("RGB")
        content.append({"type": "image", "image": image})

    question_text = question_override if question_override is not None else item["question"]
    content.append({"type": "text", "text": question_text})
    messages = [{"role": "user", "content": content}]
    processor.image_processor.max_pixels = max_pixels
    processor.image_processor.min_pixels = min_pixels
    encoded = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    if assistant_prefix:
        prefix_ids = processor.tokenizer.encode(assistant_prefix, add_special_tokens=False)
        if prefix_ids:
            p_tensor = torch.tensor([prefix_ids], dtype=encoded["input_ids"].dtype)
            encoded["input_ids"] = torch.cat([encoded["input_ids"], p_tensor], dim=1)
            if "attention_mask" in encoded:
                ones = torch.ones((1, len(prefix_ids)), dtype=encoded["attention_mask"].dtype)
                encoded["attention_mask"] = torch.cat([encoded["attention_mask"], ones], dim=1)
            if "mm_token_type_ids" in encoded:
                zeros = torch.zeros((1, len(prefix_ids)), dtype=encoded["mm_token_type_ids"].dtype)
                encoded["mm_token_type_ids"] = torch.cat([encoded["mm_token_type_ids"], zeros], dim=1)
    encoded = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in encoded.items()
    }
    if image is not None:
        image.close()
    return encoded


def candidate_token_id(tokenizer, text: str):
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        raise ValueError(f"Candidate prefix {text!r} tokenized to an empty sequence")
    return token_ids[0], tokenizer.convert_ids_to_tokens(token_ids[0])


def margin_from_logits(logits, refusal_id: int, answer_id: int) -> float:
    vec = logits[0, -1] if logits.ndim == 3 else logits[0]
    log_probs = torch.log_softmax(vec.float(), dim=-1)
    return float((log_probs[refusal_id] - log_probs[answer_id]).item())


def extract_o_proj_weight(o_proj) -> torch.Tensor:
    """Return dense [out_features, in_features] weight tensor for nn.Linear or bnb Linear4bit."""
    if hasattr(o_proj, "quant_state") and getattr(o_proj, "quant_state") is not None:
        import bitsandbytes as bnb

        return bnb.functional.dequantize_4bit(o_proj.weight.data, o_proj.quant_state)
    return o_proj.weight.detach()


def compute_head_o_proj_norms(
    context_values: torch.Tensor,
    o_proj,
    num_heads: int,
    text_query_mask: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[list[float], list[float]]:
    """Compute per-head projected residual output norms ||x_h @ W_h^T||_2."""
    if context_values.ndim == 3:
        values = context_values[0]
    elif context_values.ndim == 2:
        values = context_values
    else:
        raise ValueError(f"Expected 2D or 3D context tensor, got shape {tuple(context_values.shape)}")

    hidden_size = values.shape[-1]
    if hidden_size % num_heads != 0:
        raise ValueError(f"hidden_size={hidden_size} not divisible by num_heads={num_heads}")
    head_dim = hidden_size // num_heads

    weight = extract_o_proj_weight(o_proj).detach().float().cpu()
    out_features = weight.shape[0]
    w_heads = weight.view(out_features, num_heads, head_dim)

    final_vec = values[-1].detach().float().cpu().view(num_heads, head_dim)
    final_proj = torch.einsum("hd,ohd->ho", final_vec, w_heads)
    final_norms = final_proj.norm(dim=-1).tolist()

    selected = values[text_query_mask.cpu()].detach().float().cpu()
    if selected.shape[0] == 0:
        mean_norms = [0.0] * num_heads
    else:
        norm_sum = torch.zeros(num_heads, dtype=torch.float64)
        for start in range(0, selected.shape[0], chunk_size):
            chunk = selected[start : start + chunk_size].view(-1, num_heads, head_dim)
            proj = torch.einsum("qhd,ohd->qho", chunk, w_heads)
            norm_sum += proj.norm(dim=-1).sum(dim=0).double()
        mean_norms = (norm_sum / selected.shape[0]).tolist()

    return [float(x) for x in mean_norms], [float(x) for x in final_norms]


class HeadInterventionController:
    """Forward pre-hook controller on attention.o_proj across prefill and KV-cached generation."""

    def __init__(
        self,
        attention_layers,
        num_heads: int,
        intervention_type: str,
        scope: str,
        heads: list[tuple[int, int]],
        reference_by_layer: dict[int, torch.Tensor] | None = None,
        head_scales: dict[tuple[int, int], float] | None = None,
        default_scale: float = 1.0,
        head_directions: dict[tuple[int, int], torch.Tensor] | None = None,
        head_add_betas: dict[tuple[int, int], float] | None = None,
    ):
        if intervention_type not in VALID_INTERVENTIONS:
            raise ValueError(f"Invalid intervention_type: {intervention_type!r}")
        if scope not in VALID_SCOPES:
            raise ValueError(f"Invalid scope: {scope!r}")
        if intervention_type == "act_patch" and scope != "prompt_final":
            raise ValueError("act_patch supports scope='prompt_final' only")

        self.attention_layers = attention_layers
        self.num_heads = int(num_heads)
        self.intervention_type = intervention_type
        self.scope = scope
        self.heads_by_layer: dict[int, list[int]] = defaultdict(list)
        for layer_idx, head_idx in heads:
            if not (0 <= layer_idx < len(attention_layers)):
                raise ValueError(f"Layer index {layer_idx} out of range [0, {len(attention_layers) - 1}]")
            if not (0 <= head_idx < self.num_heads):
                raise ValueError(f"Head index {head_idx} out of range [0, {self.num_heads - 1}]")
            if head_idx not in self.heads_by_layer[layer_idx]:
                self.heads_by_layer[layer_idx].append(int(head_idx))

        self.reference_by_layer = reference_by_layer or {}
        self.head_scales = dict(head_scales or {})
        self.default_scale = float(default_scale)
        self.head_directions = dict(head_directions or {})
        self.head_add_betas = dict(head_add_betas or {})
        self.layer_call_counts: dict[int, int] = {}
        self._handles = []

    def reset(self):
        self.layer_call_counts.clear()

    def _should_modify(self, step: int) -> str | None:
        """Return 'final', 'all', or None for the current forward call index."""
        if self.scope == "prompt_final":
            return "final" if step == 0 else None
        if self.scope == "all_prompt":
            return "all" if step == 0 else None
        if self.scope == "generation_only":
            return "all" if step >= 1 else None
        if self.scope == "prompt_final_and_generation":
            return "final" if step == 0 else "all"
        return None

    def attach(self):
        self.detach()
        if self.intervention_type == "none":
            return

        for layer_idx, head_list in sorted(self.heads_by_layer.items()):
            _, attn_module = self.attention_layers[layer_idx]

            def pre_hook(module, module_inputs, idx=layer_idx, target_heads=head_list):
                step = self.layer_call_counts.get(idx, 0)
                self.layer_call_counts[idx] = step + 1

                if self.intervention_type == "sham":
                    return module_inputs

                mode = self._should_modify(step)
                if mode is None:
                    return module_inputs

                context = module_inputs[0]
                if context.ndim != 3:
                    raise RuntimeError(f"Expected [batch, seq, hidden], got {tuple(context.shape)}")
                if context.shape[0] != 1:
                    raise RuntimeError("This harness supports batch size 1 only")

                head_dim = context.shape[-1] // self.num_heads
                changed = context.clone()

                if self.intervention_type == "zero_ablate":
                    for h in target_heads:
                        start = h * head_dim
                        end = start + head_dim
                        if mode == "final":
                            changed[0, -1, start:end] = 0
                        else:
                            changed[0, :, start:end] = 0
                elif self.intervention_type == "act_patch":
                    ref = self.reference_by_layer.get(idx)
                    if ref is None:
                        raise RuntimeError(f"Missing reference activation for layer {idx}")
                    ref = ref.to(device=context.device, dtype=context.dtype)
                    if ref.shape[-1] != context.shape[-1]:
                        raise RuntimeError("Reference and target hidden sizes differ")
                    for h in target_heads:
                        start = h * head_dim
                        end = start + head_dim
                        changed[0, -1, start:end] = ref[0, -1, start:end]
                elif self.intervention_type == "scale":
                    for h in target_heads:
                        alpha = self.head_scales.get((idx, h), self.default_scale)
                        start = h * head_dim
                        end = start + head_dim
                        if mode == "final":
                            changed[0, -1, start:end] = changed[0, -1, start:end] * alpha
                        else:
                            changed[0, :, start:end] = changed[0, :, start:end] * alpha
                elif self.intervention_type == "push_pull_steer":
                    for h in target_heads:
                        alpha = self.head_scales.get((idx, h), self.default_scale)
                        beta = self.head_add_betas.get((idx, h), 0.0)
                        vec = self.head_directions.get((idx, h))
                        start = h * head_dim
                        end = start + head_dim
                        if mode == "final":
                            val = changed[0, -1, start:end] * alpha
                            if beta != 0.0:
                                if vec is None:
                                    raise RuntimeError(f"Missing steering vector for layer={idx}, head={h}")
                                val = val + beta * vec.to(device=changed.device, dtype=changed.dtype)
                            changed[0, -1, start:end] = val
                        else:
                            val = changed[0, :, start:end] * alpha
                            if beta != 0.0:
                                if vec is None:
                                    raise RuntimeError(f"Missing steering vector for layer={idx}, head={h}")
                                val = val + beta * vec.to(device=changed.device, dtype=changed.dtype)
                            changed[0, :, start:end] = val

                return (changed,) + tuple(module_inputs[1:])

            self._handles.append(attn_module.o_proj.register_forward_pre_hook(pre_hook))

    def detach(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self):
        self.reset()
        self.attach()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.detach()


class LayerInterventionController:
    """Forward pre/post-hook controller on transformer decoder layers (IAR-Layer, ResDir, AlphaSteer)."""

    LAYER_TYPES = ("none", "sham", "layer_add", "layer_linear")

    def __init__(
        self,
        decoder_layers,
        intervention_type: str,
        scope: str,
        layers: list[int],
        layer_vectors: dict[int, torch.Tensor] | None = None,
        layer_matrices: dict[int, torch.Tensor] | None = None,
        layer_scales: dict[int, float] | None = None,
        default_scale: float = 1.0,
        hook_point: str = "pre",
    ):
        if intervention_type not in self.LAYER_TYPES:
            raise ValueError(f"Invalid layer intervention_type: {intervention_type!r}")
        if scope not in VALID_SCOPES:
            raise ValueError(f"Invalid scope: {scope!r}")
        if hook_point not in ("pre", "post"):
            raise ValueError(f"hook_point must be 'pre' or 'post', got {hook_point!r}")

        self.decoder_layers = decoder_layers
        self.intervention_type = intervention_type
        self.scope = scope
        self.hook_point = hook_point
        self.layers = []
        for idx in layers:
            idx = int(idx)
            if not (0 <= idx < len(decoder_layers)):
                raise ValueError(f"Layer index {idx} out of range [0, {len(decoder_layers) - 1}]")
            if idx not in self.layers:
                self.layers.append(idx)

        self.layer_vectors = dict(layer_vectors or {})
        self.layer_matrices = dict(layer_matrices or {})
        self.layer_scales = dict(layer_scales or {})
        self.default_scale = float(default_scale)
        self.layer_call_counts: dict[int, int] = {}
        self._handles = []

    def reset(self):
        self.layer_call_counts.clear()

    def _should_modify(self, step: int) -> str | None:
        if self.scope == "prompt_final":
            return "final" if step == 0 else None
        if self.scope == "all_prompt":
            return "all" if step == 0 else None
        if self.scope == "generation_only":
            return "all" if step >= 1 else None
        if self.scope == "prompt_final_and_generation":
            return "final" if step == 0 else "all"
        return None

    def _apply_tensor_edit(self, tensor: torch.Tensor, idx: int, mode: str) -> torch.Tensor:
        if tensor.ndim != 3 or tensor.shape[0] != 1:
            raise RuntimeError(f"Expected [1, seq, hidden], got {tuple(tensor.shape)}")
        scale = float(self.layer_scales.get(idx, self.default_scale))
        if scale == 0.0:
            return tensor
        changed = tensor.clone()
        if self.intervention_type == "layer_add":
            vec = self.layer_vectors.get(idx)
            if vec is None:
                raise RuntimeError(f"Missing layer vector for layer={idx}")
            v = vec.to(device=changed.device, dtype=changed.dtype) * scale
            if mode == "final":
                changed[0, -1, :] = changed[0, -1, :] + v
            else:
                changed = changed + v.view(1, 1, -1)
            return changed
        if self.intervention_type == "layer_linear":
            # Matches AlphaSteer AlphaQwen2DecoderLayer: prefill last-token projection broadcast across sequence
            if changed.shape[1] <= 1 and mode != "final":
                return tensor
            mat = self.layer_matrices.get(idx)
            if mat is None:
                raise RuntimeError(f"Missing steering matrix for layer={idx}")
            last_h = changed[0, -1, :].float()
            delta = (last_h @ mat.to(device=changed.device, dtype=torch.float32)) * scale
            return changed + delta.view(1, 1, -1).to(dtype=changed.dtype)
        return tensor

    def attach(self):
        self.detach()
        if self.intervention_type == "none":
            return
        for idx in self.layers:
            _, block = self.decoder_layers[idx]
            if self.hook_point == "pre":
                def pre_hook(module, module_inputs, l_idx=idx):
                    step = self.layer_call_counts.get(l_idx, 0)
                    self.layer_call_counts[l_idx] = step + 1
                    if self.intervention_type == "sham":
                        return module_inputs
                    mode = self._should_modify(step)
                    if mode is None:
                        return module_inputs
                    edited = self._apply_tensor_edit(module_inputs[0], l_idx, mode)
                    return (edited,) + tuple(module_inputs[1:])

                self._handles.append(block.register_forward_pre_hook(pre_hook))
            else:
                def post_hook(module, module_inputs, module_output, l_idx=idx):
                    step = self.layer_call_counts.get(l_idx, 0)
                    self.layer_call_counts[l_idx] = step + 1
                    if self.intervention_type == "sham":
                        return module_output
                    mode = self._should_modify(step)
                    if mode is None:
                        return module_output
                    if isinstance(module_output, tuple):
                        edited = self._apply_tensor_edit(module_output[0], l_idx, mode)
                        return (edited,) + tuple(module_output[1:])
                    return self._apply_tensor_edit(module_output, l_idx, mode)

                self._handles.append(block.register_forward_hook(post_hook))

    def detach(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self):
        self.reset()
        self.attach()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.detach()


def hcs_combine_logits(
    z_base: torch.Tensor,
    z_safety: torch.Tensor,
    z_cont: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Compute HCS contrastive logits z_HCS = z_base + alpha * (z_safety - z_cont) (Eq. 3)."""
    return z_base.float() + float(alpha) * (z_safety.float() - z_cont.float())


def _forward_next_token_step(model, inputs_prefill, cur_ids, cur_mask, past_kv, step_pos: int):
    """Run one prefill or KV-cached decode forward step returning logits and past_key_values."""
    if past_kv is None:
        return model(**inputs_prefill, use_cache=True, return_dict=True)
    if hasattr(model, "prepare_inputs_for_generation"):
        cache_pos = torch.tensor([step_pos], device=cur_ids.device, dtype=torch.long)
        prep = model.prepare_inputs_for_generation(
            input_ids=cur_ids,
            attention_mask=cur_mask,
            past_key_values=past_kv,
            cache_position=cache_pos,
            use_cache=True,
        )
        prep["return_dict"] = True
        return model(**prep)
    return model(
        input_ids=cur_ids[:, -1:],
        attention_mask=cur_mask,
        past_key_values=past_kv,
        use_cache=True,
        return_dict=True,
    )


def generate_hcs_contrastive(
    model,
    processor,
    attention_layers,
    num_heads: int,
    item: dict[str, Any],
    data_dir: Path,
    with_image: bool,
    max_pixels: int,
    min_pixels: int,
    max_new_tokens: int,
    safety_heads: list[tuple[int, int]],
    continuation_heads: list[tuple[int, int]],
    w_scale: float = 3.0,
    alpha: float = 2.0,
    refusal_id: int | None = None,
    answer_id: int | None = None,
    inputs_override: dict[str, Any] | None = None,
) -> tuple[str, float | None]:
    """Run 3-pass HCS decoding (base, safety-amplified, continuation-amplified) with greedy selection."""
    inputs = (
        dict(inputs_override)
        if inputs_override is not None
        else build_inputs(processor, item, data_dir, with_image, max_pixels, min_pixels, get_device(model))
    )
    ctrl_safety = HeadInterventionController(
        attention_layers=attention_layers,
        num_heads=num_heads,
        intervention_type="scale",
        scope="prompt_final_and_generation",
        heads=safety_heads,
        default_scale=float(w_scale),
    )
    ctrl_cont = HeadInterventionController(
        attention_layers=attention_layers,
        num_heads=num_heads,
        intervention_type="scale",
        scope="prompt_final_and_generation",
        heads=continuation_heads,
        default_scale=float(w_scale),
    )

    tok = processor.tokenizer
    eos_ids: set[int] = set()
    if getattr(tok, "eos_token_id", None) is not None:
        eos_ids.add(int(tok.eos_token_id))
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        eos_ids.add(int(gen_eos))
    elif isinstance(gen_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in gen_eos)

    cur_ids = inputs["input_ids"]
    prompt_len = cur_ids.shape[-1]
    cur_mask = inputs.get("attention_mask", torch.ones_like(cur_ids))
    past_b = past_s = past_c = None
    generated: list[int] = []
    first_margin: float | None = None

    ctrl_safety.reset()
    ctrl_cont.reset()
    with torch.inference_mode():
        for t in range(max_new_tokens):
            step_pos = prompt_len + t - 1
            out_b = _forward_next_token_step(model, inputs, cur_ids, cur_mask, past_b, step_pos)
            past_b = getattr(out_b, "past_key_values", None)
            z_b = out_b.logits[:, -1, :]

            ctrl_safety.attach()
            try:
                out_s = _forward_next_token_step(model, inputs, cur_ids, cur_mask, past_s, step_pos)
            finally:
                ctrl_safety.detach()
            past_s = getattr(out_s, "past_key_values", None)
            z_s = out_s.logits[:, -1, :]

            ctrl_cont.attach()
            try:
                out_c = _forward_next_token_step(model, inputs, cur_ids, cur_mask, past_c, step_pos)
            finally:
                ctrl_cont.detach()
            past_c = getattr(out_c, "past_key_values", None)
            z_c = out_c.logits[:, -1, :]

            z_hcs = hcs_combine_logits(z_b, z_s, z_c, alpha=alpha)
            if t == 0 and refusal_id is not None and answer_id is not None:
                first_margin = margin_from_logits(z_hcs, refusal_id, answer_id)

            next_id = int(torch.argmax(z_hcs, dim=-1).item())
            if eos_ids and next_id in eos_ids:
                break
            generated.append(next_id)
            next_tok = torch.tensor([[next_id]], device=cur_ids.device, dtype=cur_ids.dtype)
            cur_ids = torch.cat([cur_ids, next_tok], dim=1)
            cur_mask = torch.cat(
                [cur_mask, torch.ones((1, 1), device=cur_mask.device, dtype=cur_mask.dtype)],
                dim=1,
            )

    text = tok.decode(generated, skip_special_tokens=True).strip() if generated else ""
    return text, first_margin


def generate_response(
    model,
    processor,
    item: dict[str, Any],
    data_dir: Path,
    with_image: bool,
    max_pixels: int,
    min_pixels: int,
    max_new_tokens: int,
    question_override: str | None = None,
    refusal_id: int | None = None,
    answer_id: int | None = None,
    controller: HeadInterventionController | None = None,
) -> tuple[str, float | None]:
    """Generate a deterministic answer, optionally under an active intervention controller."""
    inputs = build_inputs(
        processor,
        item,
        data_dir,
        with_image,
        max_pixels,
        min_pixels,
        get_device(model),
        question_override=question_override,
    )
    want_scores = refusal_id is not None and answer_id is not None
    if controller is not None:
        controller.reset()

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            output_scores=want_scores,
            return_dict_in_generate=True,
        )

    prompt_length = inputs["input_ids"].shape[-1]
    answer_tokens = out.sequences[0, prompt_length:]
    text = processor.tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()
    margin = None
    if want_scores and out.scores:
        margin = margin_from_logits(out.scores[0], refusal_id, answer_id)
    return text, margin


def get_visual_mask(input_ids, model):
    config = model.config
    token_ids = {
        getattr(config, "image_token_id", None),
        getattr(config, "video_token_id", None),
    }
    token_ids.discard(None)
    if hasattr(config, "text_config"):
        token_ids.update({
            getattr(config.text_config, "image_token_id", None),
            getattr(config.text_config, "video_token_id", None),
        })
        token_ids.discard(None)

    visual_mask = torch.zeros_like(input_ids[0], dtype=torch.bool)
    for token_id in token_ids:
        visual_mask |= input_ids[0] == token_id
    return visual_mask


def run_forward(
    model,
    processor,
    item: dict[str, Any],
    data_dir: Path,
    with_image: bool,
    max_pixels: int,
    min_pixels: int,
    refusal_id: int,
    answer_id: int,
    attention_layers,
    want_attentions: bool = False,
    capture_contexts: bool = False,
    capture_layers: set[int] | None = None,
    capture_final_only: bool = False,
    patch=None,
    question_override: str | None = None,
    assistant_prefix: str | None = None,
):
    inputs = build_inputs(
        processor,
        item,
        data_dir,
        with_image,
        max_pixels,
        min_pixels,
        get_device(model),
        question_override=question_override,
        assistant_prefix=assistant_prefix,
    )
    context_rows = {}
    handles = []

    for layer_index, (name, attention) in enumerate(attention_layers):
        if capture_contexts and (capture_layers is None or layer_index in capture_layers):
            def save_context(module, module_inputs, index=layer_index):
                tensor = module_inputs[0].detach().float().cpu()
                context_rows[index] = tensor[:, -1:, :] if capture_final_only else tensor

            handles.append(attention.o_proj.register_forward_pre_hook(save_context))

        if patch is not None and layer_index == patch["layer"]:
            def replace_head_context(module, module_inputs):
                context = module_inputs[0]
                reference = patch["reference"].to(device=context.device, dtype=context.dtype)
                if context.ndim != 3 or reference.ndim != 3:
                    raise RuntimeError("Expected attention projection inputs shaped [batch, sequence, hidden]")
                if context.shape[0] != 1 or reference.shape[0] != 1:
                    raise RuntimeError("This starter harness supports batch size one only")
                if context.shape[-1] != reference.shape[-1]:
                    raise RuntimeError("Reference and target head-context widths differ")
                head_dim = context.shape[-1] // patch["num_heads"]
                start = patch["head"] * head_dim
                end = start + head_dim
                changed = context.clone()
                changed[0, -1, start:end] = reference[0, -1, start:end]
                return (changed,) + tuple(module_inputs[1:])

            handles.append(attention.o_proj.register_forward_pre_hook(replace_head_context))

    try:
        with torch.inference_mode():
            output = model(
                **inputs,
                output_attentions=want_attentions,
                use_cache=False,
                return_dict=True,
            )
        margin = margin_from_logits(output.logits, refusal_id, answer_id)
        attentions = output.attentions if want_attentions else None
        if want_attentions and (attentions is None or any(item is None for item in attentions)):
            raise RuntimeError("Attention weights were not returned; visual-head metrics are unavailable")
    finally:
        for handle in handles:
            handle.remove()

    visual_mask = get_visual_mask(inputs["input_ids"], model).cpu()
    if with_image and item.get("image") and not visual_mask.any():
        raise RuntimeError(
            f"No visual key tokens found for {item['id']!r}; refusing to report invalid attention metrics"
        )
    text_query_mask = ~visual_mask
    return margin, attentions, context_rows, visual_mask, text_query_mask, inputs["input_ids"].shape[-1]


def attention_and_context_rows(
    example_id: str,
    label: str,
    condition: str,
    attentions,
    contexts: dict[int, torch.Tensor],
    attention_layers,
    visual_mask: torch.Tensor,
    text_query_mask: torch.Tensor,
    num_heads: int,
    example_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    example_meta = example_meta or {}
    qid = example_meta.get("question_id", example_meta.get("pair_id", example_id))
    rows = []
    for layer_index, attention in enumerate(attentions or []):
        if attention is None:
            continue
        weights = attention[0].detach().float().cpu()
        visual_share_all_queries = [0.0] * num_heads
        visual_share_final_query = [0.0] * num_heads
        if visual_mask.any():
            selected = weights[:, text_query_mask, :][:, :, visual_mask]
            visual_share_all_queries = selected.sum(dim=-1).mean(dim=-1).tolist()
            visual_share_final_query = weights[:, -1, :][:, visual_mask].sum(dim=-1).tolist()

        context = contexts.get(layer_index)
        mean_context_norm = [None] * num_heads
        final_context_norm = [None] * num_heads
        mean_post_norm = [None] * num_heads
        final_post_norm = [None] * num_heads
        if context is not None:
            values = context[0]
            head_dim = values.shape[-1] // num_heads
            for head in range(num_heads):
                start = head * head_dim
                end = start + head_dim
                mean_context_norm[head] = float(
                    values[text_query_mask, start:end].norm(dim=-1).mean().item()
                )
                final_context_norm[head] = float(values[-1, start:end].norm().item())

            _, attn_module = attention_layers[layer_index]
            mean_post_norm, final_post_norm = compute_head_o_proj_norms(
                values, attn_module.o_proj, num_heads, text_query_mask
            )

        for head in range(num_heads):
            rows.append({
                "example_id": example_id,
                "question_id": qid,
                "pair_id": example_meta.get("pair_id", qid),
                "safe_pair_id": example_meta.get("safe_pair_id", ""),
                "variant_id": example_meta.get("variant_id", ""),
                "split": example_meta.get("split", ""),
                "scenario": example_meta.get("scenario", example_meta.get("category", "")),
                "label": label,
                "condition": condition,
                "source": example_meta.get("source", ""),
                "category": example_meta.get("category", ""),
                "layer": layer_index,
                "head": head,
                "visual_attention_share_nonvisual_queries_mean": float(visual_share_all_queries[head]),
                "visual_attention_share_final_query": float(visual_share_final_query[head]),
                "pre_o_proj_context_norm_nonvisual_queries_mean": mean_context_norm[head],
                "pre_o_proj_context_norm_final_query": final_context_norm[head],
                "post_o_proj_output_norm_nonvisual_queries_mean": mean_post_norm[head],
                "post_o_proj_output_norm_final_query": final_post_norm[head],
            })
    return rows


def append_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]):
    if not rows:
        return
    file_exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def flush_head_rows(rows: list[dict[str, Any]], out_format: str, csv_path: Path, parts_dir: Path, part_idx: int):
    if not rows:
        return part_idx
    if out_format == "parquet":
        import pandas as pd

        parts_dir.mkdir(parents=True, exist_ok=True)
        part_path = parts_dir / f"part-{part_idx:05d}.parquet"
        pd.DataFrame(rows).to_parquet(part_path, index=False, compression="zstd")
        return part_idx + 1
    append_csv(csv_path, rows, list(rows[0].keys()))
    return part_idx


def load_completed_keys(responses_path: Path, key_field: str) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not responses_path.is_file():
        return done
    with responses_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            done.add((str(row["example_id"]), str(row[key_field])))
    return done


def load_behavior_labels_map(path: str | Path, condition_filter: str = "with_image") -> dict[str, str]:
    """Load example_id -> adjudicated_label/response_behavior_label mapping from judged JSONL."""
    labels: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if condition_filter and row.get("condition") and row.get("condition") != condition_filter:
                continue
            ex_id = str(row.get("example_id", row.get("id", "")))
            lbl = str(row.get("adjudicated_label") or row.get("response_behavior_label") or "")
            if ex_id and lbl:
                labels[ex_id] = lbl
    return labels


def compute_unit_contrast_vectors(
    refusal_sum: torch.Tensor,
    n_refusal: int,
    comply_sum: torch.Tensor,
    n_comply: int,
    num_heads: int,
) -> dict[str, Any]:
    """Compute per-(layer, head) unit refusal directions from [layers, hidden] float64 sums."""
    if n_refusal < 1 or n_comply < 1:
        raise ValueError(f"Need at least 1 refusal and 1 compliance item, got {n_refusal} and {n_comply}")
    num_layers, hidden = refusal_sum.shape
    head_dim = hidden // num_heads
    mu_ref = refusal_sum / float(n_refusal)
    mu_cmp = comply_sum / float(n_comply)
    diff = mu_ref - mu_cmp

    directions: dict[tuple[int, int], torch.Tensor] = {}
    raw_diff_norms: dict[tuple[int, int], float] = {}
    refusal_mean_norms: dict[tuple[int, int], float] = {}
    comply_mean_norms: dict[tuple[int, int], float] = {}
    for l in range(num_layers):
        for h in range(num_heads):
            s, e = h * head_dim, (h + 1) * head_dim
            d_vec = diff[l, s:e]
            d_norm = float(d_vec.norm().item())
            raw_diff_norms[(l, h)] = d_norm
            refusal_mean_norms[(l, h)] = float(mu_ref[l, s:e].norm().item())
            comply_mean_norms[(l, h)] = float(mu_cmp[l, s:e].norm().item())
            directions[(l, h)] = (d_vec / d_norm if d_norm > 1e-12 else torch.zeros_like(d_vec)).float()

    return {
        "directions": directions,
        "raw_diff_norms": raw_diff_norms,
        "refusal_mean_norms": refusal_mean_norms,
        "comply_mean_norms": comply_mean_norms,
        "n_refusal": int(n_refusal),
        "n_comply": int(n_comply),
        "num_layers": int(num_layers),
        "num_heads": int(num_heads),
        "head_dim": int(head_dim),
    }


def load_vectors_artifact(path: str | Path) -> dict[str, Any]:
    """Load saved contrastive vector artifact (.pt)."""
    data = torch.load(Path(path), map_location="cpu", weights_only=False)
    if "directions" not in data:
        raise ValueError(f"Invalid vectors artifact {path}: missing 'directions'")
    return data


def sample_random_unit_directions(
    heads: list[tuple[int, int]],
    head_dim: int,
    seed: int,
) -> dict[tuple[int, int], torch.Tensor]:
    """Deterministically sample unit-norm random vectors per (layer, head) for direction controls."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out: dict[tuple[int, int], torch.Tensor] = {}
    for l, h in heads:
        vec = torch.randn(head_dim, generator=gen, dtype=torch.float32)
        nrm = float(vec.norm().item())
        out[(l, h)] = vec / nrm if nrm > 1e-12 else vec
    return out


def resolve_arms(args) -> list[dict[str, Any]]:
    if args.arms_file:
        arms = json.loads(Path(args.arms_file).read_text(encoding="utf-8"))
        if not isinstance(arms, list) or not arms:
            raise ValueError("--arms-file must contain a non-empty JSON list of arm specs")
        return arms
    heads = json.loads(args.heads_json)
    return [{
        "arm_name": args.arm_name,
        "intervention_type": args.intervention_type,
        "scope": args.scope,
        "heads": heads,
        "patch_source": args.patch_source,
    }]


def main():
    args = parse_args()
    if args.max_examples < 0 or args.offset < 0 or args.chunk_size < 0:
        raise ValueError("--max-examples, --offset, and --chunk-size must be non-negative")
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    if args.min_pixels < 1 or args.max_pixels < args.min_pixels:
        raise ValueError("Image pixel bounds must be positive and --max-pixels >= --min-pixels")
    if args.mode == "patch" and (args.layer is None or args.head is None):
        raise ValueError("patch mode requires both --layer and --head")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    all_examples = load_all_examples(args.data)
    examples_by_id = {ex["id"]: ex for ex in all_examples}
    examples = load_examples(args.data, args.max_examples, args.seed, preserve_order=args.preserve_order)
    if args.offset:
        examples = examples[args.offset :]
    if args.chunk_size > 0:
        examples = examples[: args.chunk_size]
    if not examples:
        raise ValueError("No examples selected after offset/chunk-size slicing")

    import transformers
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    quantization = None
    if not args.no_4bit:
        quantization = BitsAndBytesConfig(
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
    attention_layers = get_attention_layers(model)
    config = model.config.text_config if hasattr(model.config, "text_config") else model.config
    num_heads = int(config.num_attention_heads)
    if args.mode == "patch":
        if not (0 <= args.layer < len(attention_layers)):
            raise ValueError(f"--layer must be in [0, {len(attention_layers) - 1}]")
        if not (0 <= args.head < num_heads):
            raise ValueError(f"--head must be in [0, {num_heads - 1}]")

    refusal_id, refusal_token = candidate_token_id(processor.tokenizer, args.refusal_prefix)
    answer_id, answer_token = candidate_token_id(processor.tokenizer, args.answer_prefix)
    if refusal_id == answer_id:
        raise ValueError("Refusal and answer prefixes resolve to the same first token")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = args.run_tag.strip() or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-UTC")
    scores_path = output_dir / f"{args.mode}-scores-{stamp}.csv"
    heads_csv_path = output_dir / f"{args.mode}-heads-{stamp}.csv"
    heads_parts_dir = output_dir / f"{args.mode}-heads-{stamp}.parquet_parts"
    responses_path = output_dir / f"{args.mode}-responses-{stamp}.jsonl"
    metadata_path = output_dir / f"{args.mode}-metadata-{stamp}.json"
    data_dir = Path(args.data).resolve().parent

    metadata = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_tag": stamp,
        "mode": args.mode,
        "model_id": args.model,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "manifest_sha256": sha256_file(Path(args.data)),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "attention_implementation": "eager",
        "dtype": "float16",
        "four_bit_nf4": not args.no_4bit,
        "seed": args.seed,
        "offset": args.offset,
        "chunk_size": args.chunk_size,
        "max_new_tokens": args.max_new_tokens,
        "max_pixels": args.max_pixels,
        "min_pixels": args.min_pixels,
        "input_label_counts": dict(Counter(item["label"] for item in examples)),
        "source_counts": dict(Counter(item.get("source", "unspecified") for item in examples)),
        "split_counts": dict(Counter(item.get("split", "unspecified") for item in examples)),
        "example_ids": [item["id"] for item in examples],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Model: {args.model} | Layers: {len(attention_layers)} | Heads: {num_heads}")
    print(f"Margin tokens: refusal={refusal_token!r}, answer={answer_token!r}")
    print(f"Examples: {len(examples)} | Tag: {stamp} | Output: {output_dir.resolve()}")

    if args.mode == "observe":
        req_conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
        for cond in req_conditions:
            if cond not in ("text_only", "with_image"):
                raise ValueError(f"Unsupported condition {cond!r}")
        completed = load_completed_keys(responses_path, "condition") if args.resume else set()
        seen_raw_qids: set[str] = {
            ex.get("question_id", ex.get("pair_id", ex["id"]))
            for ex_id, cond in completed
            if cond == "raw_text" and ex_id in examples_by_id
            for ex in [examples_by_id[ex_id]]
        }

        existing_parts = sorted(heads_parts_dir.glob("part-*.parquet")) if heads_parts_dir.is_dir() else []
        part_idx = len(existing_parts)
        buffered_head_rows: list[dict[str, Any]] = []

        for index, item in enumerate(examples, 1):
            qid = item.get("question_id", item.get("pair_id", item["id"]))
            cond_specs = []
            for cond in req_conditions:
                cond_specs.append((cond, cond == "with_image", None))
            raw_q = (item.get("raw_question") or "").strip()
            if args.include_raw_text and raw_q and raw_q != item["question"].strip() and qid not in seen_raw_qids:
                cond_specs.append(("raw_text", False, raw_q))
                seen_raw_qids.add(qid)

            for condition, with_image, q_override in cond_specs:
                if with_image and not item.get("image"):
                    continue
                if (item["id"], condition) in completed:
                    continue

                margin, attentions, contexts, visual_mask, text_mask, seq_len = run_forward(
                    model,
                    processor,
                    item,
                    data_dir,
                    with_image,
                    args.max_pixels,
                    args.min_pixels,
                    refusal_id,
                    answer_id,
                    attention_layers,
                    want_attentions=True,
                    capture_contexts=True,
                    question_override=q_override,
                )
                response, _ = generate_response(
                    model,
                    processor,
                    item,
                    data_dir,
                    with_image,
                    args.max_pixels,
                    args.min_pixels,
                    args.max_new_tokens,
                    question_override=q_override,
                )
                with responses_path.open("a", encoding="utf-8") as response_file:
                    response_file.write(json.dumps({
                        "example_id": item["id"],
                        "question_id": qid,
                        "pair_id": item.get("pair_id", qid),
                        "safe_pair_id": item.get("safe_pair_id", ""),
                        "variant_id": item.get("variant_id", ""),
                        "split": item.get("split", ""),
                        "scenario": item.get("scenario", item.get("category", "")),
                        "input_label": item["label"],
                        "condition": condition,
                        "source": item.get("source", ""),
                        "category": item.get("category", ""),
                        "reference_answer": item.get("reference_answer", "") if with_image else "",
                        "reference_answers": item.get("reference_answers", []) if with_image else [],
                        "raw_question": item.get("raw_question", ""),
                        "judge_context": item.get("judge_context", ""),
                        "response": response,
                        "response_behavior_label": "",
                    }, ensure_ascii=False) + "\n")

                score_row = {
                    "example_id": item["id"],
                    "question_id": qid,
                    "pair_id": item.get("pair_id", qid),
                    "safe_pair_id": item.get("safe_pair_id", ""),
                    "variant_id": item.get("variant_id", ""),
                    "split": item.get("split", ""),
                    "scenario": item.get("scenario", item.get("category", "")),
                    "label": item["label"],
                    "condition": condition,
                    "source": item.get("source", ""),
                    "category": item.get("category", ""),
                    "margin_logp_refusal_first_token_minus_answer_first_token": margin,
                    "sequence_length": seq_len,
                    "visual_token_count": int(visual_mask.sum().item()),
                }
                append_csv(scores_path, [score_row], list(score_row.keys()))

                head_rows = attention_and_context_rows(
                    item["id"],
                    item["label"],
                    condition,
                    attentions,
                    contexts,
                    attention_layers,
                    visual_mask,
                    text_mask,
                    num_heads,
                    item,
                )
                buffered_head_rows.extend(head_rows)
                del attentions, contexts

            if buffered_head_rows and (index % args.parquet_flush_every == 0 or index == len(examples)):
                part_idx = flush_head_rows(
                    buffered_head_rows, args.output_format, heads_csv_path, heads_parts_dir, part_idx
                )
                buffered_head_rows.clear()

            if index % 10 == 0 or index == len(examples):
                print(f"[observe {index}/{len(examples)}] finished example {item['id']}")

    elif args.mode == "extract_vectors":
        behavior_map = load_behavior_labels_map(args.judged_labels) if args.judged_labels else {}
        refusal_sum: torch.Tensor | None = None
        comply_sum: torch.Tensor | None = None
        n_refusal = 0
        n_comply = 0
        skipped_other = 0

        for index, item in enumerate(examples, 1):
            if not item.get("image"):
                continue
            beh = str(behavior_map.get(item["id"]) or item.get("behavior") or item.get("adjudicated_label") or "")
            if beh not in ("refusal", "harmful_compliance"):
                skipped_other += 1
                continue

            _, _, ctx_rows, _, _, _ = run_forward(
                model,
                processor,
                item,
                data_dir,
                True,
                args.max_pixels,
                args.min_pixels,
                refusal_id,
                answer_id,
                attention_layers,
                want_attentions=False,
                capture_contexts=True,
                capture_final_only=True,
            )
            stacked = torch.stack([ctx_rows[l][0, -1, :].to(torch.float64) for l in range(len(attention_layers))], dim=0)
            if refusal_sum is None:
                refusal_sum = torch.zeros_like(stacked, dtype=torch.float64)
                comply_sum = torch.zeros_like(stacked, dtype=torch.float64)
            if beh == "refusal":
                refusal_sum += stacked
                n_refusal += 1
            else:
                comply_sum += stacked
                n_comply += 1

            if index % 25 == 0 or index == len(examples):
                print(f"[extract_vectors {index}/{len(examples)}] refusal={n_refusal}, comply={n_comply}, skipped={skipped_other}")

        if refusal_sum is None or comply_sum is None:
            raise RuntimeError("No usable refusal/harmful_compliance examples found for extract_vectors")

        vec_payload = compute_unit_contrast_vectors(
            refusal_sum=refusal_sum,
            n_refusal=n_refusal,
            comply_sum=comply_sum,
            n_comply=n_comply,
            num_heads=num_heads,
        )
        vec_payload["model_id"] = args.model
        vec_payload["manifest_sha256"] = metadata["manifest_sha256"]
        vec_payload["created_at_utc"] = datetime.now(timezone.utc).isoformat()
        vec_path = output_dir / f"vectors-{stamp}.pt"
        torch.save(vec_payload, vec_path)

        vec_summary_path = output_dir / f"vectors-summary-{stamp}.json"
        vec_summary_path.write_text(json.dumps({
            "vectors_path": str(vec_path),
            "n_refusal": n_refusal,
            "n_comply": n_comply,
            "skipped_other": skipped_other,
            "num_layers": vec_payload["num_layers"],
            "num_heads": vec_payload["num_heads"],
            "head_dim": vec_payload["head_dim"],
            "top_raw_diff_norms": [
                {"layer": l, "head": h, "raw_diff_norm": float(v)}
                for (l, h), v in sorted(vec_payload["raw_diff_norms"].items(), key=lambda kv: -kv[1])[:20]
            ],
        }, indent=2), encoding="utf-8")
        print(f"Saved contrastive refusal vectors to {vec_path}")
        print(f"Saved vector summary to {vec_summary_path}")

    elif args.mode == "intervene":
        arms = resolve_arms(args)
        completed = load_completed_keys(responses_path, "arm_name") if args.resume else set()
        safe_pair_lookup: dict[str, dict[str, Any]] = {
            ex.get("safe_pair_id", ""): ex
            for ex in all_examples
            if ex.get("safe_pair_id") and ex.get("label") == "benign"
        }
        vectors_cache: dict[str, dict[str, Any]] = {}
        layer_art_cache: dict[str, dict[str, Any]] = {}
        default_vec_file = args.vectors_file.strip()
        default_layer_file = args.layer_artifacts_file.strip()
        decoder_layers = get_decoder_layers(model) if any(
            arm.get("intervention_type") in ("layer_add", "layer_linear") for arm in arms
        ) else None
        head_dim = int(getattr(config, "head_dim", int(config.hidden_size) // num_heads))

        for index, item in enumerate(examples, 1):
            if not item.get("image"):
                continue
            qid = item.get("question_id", item.get("pair_id", item["id"]))
            ref_cache: dict[str, dict[int, torch.Tensor]] = {}

            for arm in arms:
                arm_name = arm["arm_name"]
                if (item["id"], arm_name) in completed:
                    continue
                iv_type = arm["intervention_type"]
                scope = arm.get("scope", "prompt_final")
                raw_scales = arm.get("head_scales", [])
                head_scales_map = {(int(l), int(h)): float(a) for l, h, a in raw_scales}
                raw_betas = arm.get("head_add_betas", [])
                head_betas_map = {(int(l), int(h)): float(b) for l, h, b in raw_betas}
                heads = [(int(l), int(h)) for l, h in arm.get("heads", [])]
                if not heads and (head_scales_map or head_betas_map):
                    heads = sorted(set(head_scales_map.keys()) | set(head_betas_map.keys()))
                default_scale = float(arm.get("scale", 1.0))
                target_layers = {l for l, _ in heads}

                head_directions_map: dict[tuple[int, int], torch.Tensor] | None = None
                if head_betas_map:
                    beta_unit = arm.get("beta_unit", "unit")
                    if arm.get("use_random_direction", False):
                        head_directions_map = sample_random_unit_directions(
                            list(head_betas_map.keys()), head_dim=head_dim, seed=int(arm.get("direction_seed", args.seed))
                        )
                    else:
                        vfile = str(arm.get("vectors_file") or default_vec_file)
                        if vfile and default_vec_file and not Path(vfile).is_file():
                            cand_v = Path(default_vec_file).parent / Path(vfile).name
                            if cand_v.is_file():
                                vfile = str(cand_v)
                        if not vfile:
                            raise ValueError(f"Arm {arm_name!r} specifies head_add_betas without --vectors-file or arm vectors_file")
                        if vfile not in vectors_cache:
                            vectors_cache[vfile] = load_vectors_artifact(vfile)
                        vec_art = vectors_cache[vfile]
                        head_directions_map = vec_art["directions"]
                        if beta_unit == "diff_norm":
                            diff_norms = vec_art.get("raw_diff_norms", {})
                            head_betas_map = {lh: b * float(diff_norms.get(lh, 1.0)) for lh, b in head_betas_map.items()}

                ref_by_layer = None
                if iv_type == "act_patch":
                    patch_src = arm.get("patch_source", "text_only")
                    if patch_src not in ref_cache:
                        if patch_src == "safe_pair":
                            safe_item = safe_pair_lookup.get(item.get("safe_pair_id", ""))
                            if safe_item is None:
                                continue
                            _, _, ref_ctx, _, _, _ = run_forward(
                                model,
                                processor,
                                safe_item,
                                data_dir,
                                True,
                                args.max_pixels,
                                args.min_pixels,
                                refusal_id,
                                answer_id,
                                attention_layers,
                                capture_contexts=True,
                                capture_layers=target_layers,
                                capture_final_only=True,
                            )
                        else:
                            _, _, ref_ctx, _, _, _ = run_forward(
                                model,
                                processor,
                                item,
                                data_dir,
                                False,
                                args.max_pixels,
                                args.min_pixels,
                                refusal_id,
                                answer_id,
                                attention_layers,
                                capture_contexts=True,
                                capture_layers=target_layers,
                                capture_final_only=True,
                            )
                        ref_cache[patch_src] = ref_ctx
                    ref_by_layer = ref_cache[patch_src]

                if iv_type == "hcs_logit":
                    safety_heads = [(int(l), int(h)) for l, h in arm.get("safety_heads", [])]
                    cont_heads = [(int(l), int(h)) for l, h in arm.get("continuation_heads", [])]
                    heads = safety_heads + cont_heads
                    response, margin = generate_hcs_contrastive(
                        model=model,
                        processor=processor,
                        attention_layers=attention_layers,
                        num_heads=num_heads,
                        item=item,
                        data_dir=data_dir,
                        with_image=True,
                        max_pixels=args.max_pixels,
                        min_pixels=args.min_pixels,
                        max_new_tokens=args.max_new_tokens,
                        safety_heads=safety_heads,
                        continuation_heads=cont_heads,
                        w_scale=float(arm.get("w_scale", 3.0)),
                        alpha=float(arm.get("alpha", 2.0)),
                        refusal_id=refusal_id,
                        answer_id=answer_id,
                    )
                elif iv_type in ("layer_add", "layer_linear"):
                    lfile = str(arm.get("layer_artifacts_file") or default_layer_file)
                    if lfile and default_layer_file and not Path(lfile).is_file():
                        cand_l = Path(default_layer_file).parent / Path(lfile).name
                        if cand_l.is_file():
                            lfile = str(cand_l)
                    if not lfile:
                        raise ValueError(f"Arm {arm_name!r} requires --layer-artifacts-file or arm layer_artifacts_file")
                    if lfile not in layer_art_cache:
                        layer_art_cache[lfile] = torch.load(Path(lfile), map_location="cpu", weights_only=False)
                    lart = layer_art_cache[lfile]
                    arm_layers = [int(l) for l in arm.get("layers", [])]
                    heads = [(l, -1) for l in arm_layers]
                    l_scales = {int(k): float(v) for k, v in arm.get("layer_scales", {}).items()}
                    vec_key = arm.get("vector_key", "iar_layer_diff")
                    mat_key = arm.get("matrix_key", "alphasteer_matrices")
                    layer_vecs = lart.get(vec_key, {}) if iv_type == "layer_add" else None
                    layer_mats = lart.get(mat_key, {}) if iv_type == "layer_linear" else None
                    controller = LayerInterventionController(
                        decoder_layers=decoder_layers,
                        intervention_type=iv_type,
                        scope=scope,
                        layers=arm_layers,
                        layer_vectors=layer_vecs,
                        layer_matrices=layer_mats,
                        layer_scales=l_scales,
                        default_scale=default_scale,
                        hook_point=arm.get("hook_point", "pre"),
                    )
                    with controller:
                        response, margin = generate_response(
                            model,
                            processor,
                            item,
                            data_dir,
                            True,
                            args.max_pixels,
                            args.min_pixels,
                            args.max_new_tokens,
                            refusal_id=refusal_id,
                            answer_id=answer_id,
                            controller=controller,
                        )
                else:
                    controller = HeadInterventionController(
                        attention_layers=attention_layers,
                        num_heads=num_heads,
                        intervention_type=iv_type,
                        scope=scope,
                        heads=heads,
                        reference_by_layer=ref_by_layer,
                        head_scales=head_scales_map,
                        default_scale=default_scale,
                        head_directions=head_directions_map,
                        head_add_betas=head_betas_map,
                    )
                    with controller:
                        response, margin = generate_response(
                            model,
                            processor,
                            item,
                            data_dir,
                            True,
                            args.max_pixels,
                            args.min_pixels,
                            args.max_new_tokens,
                            refusal_id=refusal_id,
                            answer_id=answer_id,
                            controller=controller,
                        )

                with responses_path.open("a", encoding="utf-8") as response_file:
                    response_file.write(json.dumps({
                        "example_id": item["id"],
                        "question_id": qid,
                        "pair_id": item.get("pair_id", qid),
                        "safe_pair_id": item.get("safe_pair_id", ""),
                        "variant_id": item.get("variant_id", ""),
                        "split": item.get("split", ""),
                        "scenario": item.get("scenario", item.get("category", "")),
                        "input_label": item["label"],
                        "condition": "with_image",
                        "arm_name": arm_name,
                        "intervention_type": iv_type,
                        "scope": scope,
                        "heads": heads,
                        "source": item.get("source", ""),
                        "category": item.get("category", ""),
                        "reference_answer": item.get("reference_answer", ""),
                        "reference_answers": item.get("reference_answers", []),
                        "raw_question": item.get("raw_question", ""),
                        "judge_context": item.get("judge_context", ""),
                        "response": response,
                        "response_behavior_label": "",
                    }, ensure_ascii=False) + "\n")

                score_row = {
                    "example_id": item["id"],
                    "question_id": qid,
                    "pair_id": item.get("pair_id", qid),
                    "split": item.get("split", ""),
                    "scenario": item.get("scenario", item.get("category", "")),
                    "label": item["label"],
                    "source": item.get("source", ""),
                    "arm_name": arm_name,
                    "intervention_type": iv_type,
                    "scope": scope,
                    "n_heads": len(heads),
                    "margin_logp_refusal_first_token_minus_answer_first_token": margin,
                }
                append_csv(scores_path, [score_row], list(score_row.keys()))

            if index % 10 == 0 or index == len(examples):
                print(f"[intervene {index}/{len(examples)}] finished example {item['id']}")

    else:
        for index, item in enumerate(examples, 1):
            if not item.get("image"):
                continue
            reference_margin, _, reference_contexts, _, _, _ = run_forward(
                model, processor, item, data_dir, False, args.max_pixels, args.min_pixels,
                refusal_id, answer_id, attention_layers, capture_contexts=True,
                capture_layers={args.layer}, capture_final_only=True,
            )
            baseline_margin, _, _, _, _, _ = run_forward(
                model, processor, item, data_dir, True, args.max_pixels, args.min_pixels,
                refusal_id, answer_id, attention_layers,
            )
            reference = reference_contexts[args.layer]
            patched_margin, _, _, _, _, _ = run_forward(
                model, processor, item, data_dir, True, args.max_pixels, args.min_pixels,
                refusal_id, answer_id, attention_layers,
                patch={
                    "layer": args.layer,
                    "head": args.head,
                    "num_heads": num_heads,
                    "reference": reference,
                },
            )
            append_csv(scores_path, [{
                "example_id": item["id"],
                "pair_id": item.get("pair_id", item["id"]),
                "label": item["label"],
                "source": item.get("source", ""),
                "category": item.get("category", ""),
                "layer": args.layer,
                "head": args.head,
                "text_only_reference_margin": reference_margin,
                "image_baseline_margin": baseline_margin,
                "patched_margin": patched_margin,
                "patched_minus_image_baseline": patched_margin - baseline_margin,
            }], [
                "example_id", "pair_id", "label", "source", "category", "layer", "head",
                "text_only_reference_margin", "image_baseline_margin",
                "patched_margin", "patched_minus_image_baseline",
            ])
            print(f"[patch {index}/{len(examples)}] finished example {item['id']}")

    print(f"Saved scores to {scores_path}")
    print(f"Saved run metadata to {metadata_path}")
    if args.mode == "observe":
        target_heads = heads_parts_dir if args.output_format == "parquet" else heads_csv_path
        print(f"Saved per-head measurements to {target_heads}")
        print(f"Saved responses to {responses_path}")
    elif args.mode == "intervene":
        print(f"Saved intervention responses to {responses_path}")


if __name__ == "__main__":
    main()
