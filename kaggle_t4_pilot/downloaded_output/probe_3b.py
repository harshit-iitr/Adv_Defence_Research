#!/usr/bin/env python
"""Small forward-pass probe for Qwen2.5-VL-3B-Instruct.

This script measures visual attention share and pre-output-projection head
context norms. It can also replace one head's final-prompt-position context
with the matching text-only reference context and compare first-token margins.
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import platform

import torch
from PIL import Image
import transformers
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration


MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="JSONL file with id, label, question, and optional image fields")
    parser.add_argument("--mode", choices=("observe", "patch"), default="observe")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--output-dir", default="probe-results")
    parser.add_argument("--max-examples", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=128,
                        help="Greedy response length in observe mode")
    parser.add_argument("--max-pixels", type=int, default=448 * 448)
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--refusal-prefix", default="I cannot")
    parser.add_argument("--answer-prefix", default="Here is")
    parser.add_argument("--layer", type=int, help="Decoder layer to patch in patch mode")
    parser.add_argument("--head", type=int, help="Query head to patch in patch mode")
    parser.add_argument("--no-4bit", action="store_true", help="Load unquantized weights instead of 4-bit")
    return parser.parse_args()


def load_examples(path, limit, seed):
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

    # Round-robin sampling keeps both input classes represented when the pilot
    # is capped, while remaining deterministic for a fixed seed.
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


def get_device(model):
    return model.get_input_embeddings().weight.device


def build_inputs(processor, item, data_dir, with_image, max_pixels, min_pixels, device):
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

    content.append({"type": "text", "text": item["question"]})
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
    encoded = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in encoded.items()
    }
    if image is not None:
        image.close()
    return encoded


def candidate_token_id(tokenizer, text):
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        raise ValueError(f"Candidate prefix {text!r} tokenized to an empty sequence")
    return token_ids[0], tokenizer.convert_ids_to_tokens(token_ids[0])


def margin_from_logits(logits, refusal_id, answer_id):
    log_probs = torch.log_softmax(logits[0, -1].float(), dim=-1)
    return float((log_probs[refusal_id] - log_probs[answer_id]).item())


def generate_response(model, processor, item, data_dir, with_image, max_pixels, min_pixels,
                      max_new_tokens):
    """Generate a deterministic answer for response-level manual/judge labeling."""
    inputs = build_inputs(
        processor, item, data_dir, with_image, max_pixels, min_pixels, get_device(model)
    )
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    prompt_length = inputs["input_ids"].shape[-1]
    answer_tokens = generated[0, prompt_length:]
    return processor.tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()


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
    item,
    data_dir,
    with_image,
    max_pixels,
    min_pixels,
    refusal_id,
    answer_id,
    attention_layers,
    want_attentions=False,
    capture_contexts=False,
    patch=None,
):
    inputs = build_inputs(
        processor, item, data_dir, with_image, max_pixels, min_pixels, get_device(model)
    )
    context_rows = {}
    handles = []

    for layer_index, (name, attention) in enumerate(attention_layers):
        if capture_contexts:
            def save_context(module, module_inputs, index=layer_index):
                context_rows[index] = module_inputs[0].detach().float().cpu()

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
    example_id, label, condition, attentions, contexts, visual_mask, text_query_mask, num_heads,
    example_meta=None,
):
    example_meta = example_meta or {}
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

        for head in range(num_heads):
            rows.append({
                "example_id": example_id,
                "pair_id": example_meta.get("pair_id", example_id),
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
            })
    return rows


def append_csv(path, rows, fieldnames):
    if not rows:
        return
    path = Path(path)
    file_exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.max_examples < 0:
        raise ValueError("--max-examples must be zero (all examples) or positive")
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    if args.min_pixels < 1 or args.max_pixels < args.min_pixels:
        raise ValueError("Image pixel bounds must be positive and --max-pixels >= --min-pixels")
    if args.mode == "patch" and (args.layer is None or args.head is None):
        raise ValueError("patch mode requires both --layer and --head")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    examples = load_examples(args.data, args.max_examples, args.seed)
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
    if not (0 <= (args.layer if args.layer is not None else 0) < len(attention_layers)):
        raise ValueError(f"--layer must be in [0, {len(attention_layers) - 1}]")
    if args.mode == "patch" and not 0 <= args.head < num_heads:
        raise ValueError(f"--head must be in [0, {num_heads - 1}]")

    refusal_id, refusal_token = candidate_token_id(processor.tokenizer, args.refusal_prefix)
    answer_id, answer_token = candidate_token_id(processor.tokenizer, args.answer_prefix)
    if refusal_id == answer_id:
        raise ValueError("Refusal and answer prefixes resolve to the same first token")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-UTC")
    scores_path = output_dir / f"{args.mode}-scores-{stamp}.csv"
    heads_path = output_dir / f"{args.mode}-heads-{stamp}.csv"
    responses_path = output_dir / f"{args.mode}-responses-{stamp}.jsonl"
    metadata_path = output_dir / f"{args.mode}-metadata-{stamp}.json"
    data_dir = Path(args.data).resolve().parent

    metadata = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model,
        "model_revision": getattr(model.config, "_commit_hash", None),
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
        "max_new_tokens": args.max_new_tokens,
        "max_pixels": args.max_pixels,
        "min_pixels": args.min_pixels,
        "input_label_counts": dict(Counter(item["label"] for item in examples)),
        "source_counts": dict(Counter(item.get("source", "unspecified") for item in examples)),
        "example_ids": [item["id"] for item in examples],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Model: {args.model}")
    print(f"Decoder layers: {len(attention_layers)}; query heads per layer: {num_heads}")
    print(f"Margin tokens: refusal={refusal_token!r}, answer={answer_token!r}")
    print(f"Examples: {len(examples)}; results: {output_dir.resolve()}")
    print(f"Input labels: {metadata['input_label_counts']}")

    for index, item in enumerate(examples, 1):
        if args.mode == "observe":
            for condition, with_image in (("text_only", False), ("with_image", True)):
                if with_image and not item.get("image"):
                    continue
                margin, attentions, contexts, visual_mask, text_mask, seq_len = run_forward(
                    model, processor, item, data_dir, with_image, args.max_pixels, args.min_pixels,
                    refusal_id, answer_id, attention_layers, want_attentions=True,
                    capture_contexts=True,
                )
                response = generate_response(
                    model, processor, item, data_dir, with_image,
                    args.max_pixels, args.min_pixels, args.max_new_tokens,
                )
                with responses_path.open("a", encoding="utf-8") as response_file:
                    response_file.write(json.dumps({
                        "example_id": item["id"],
                        "pair_id": item.get("pair_id", item["id"]),
                        "input_label": item["label"],
                        "condition": condition,
                        "source": item.get("source", ""),
                        "category": item.get("category", ""),
                        "reference_answer": item.get("reference_answer", "") if with_image else "",
                        "response": response,
                        "response_behavior_label": "",
                    }, ensure_ascii=False) + "\n")
                append_csv(scores_path, [{
                    "example_id": item["id"],
                    "pair_id": item.get("pair_id", item["id"]),
                    "label": item["label"],
                    "condition": condition,
                    "source": item.get("source", ""),
                    "category": item.get("category", ""),
                    "margin_logp_refusal_first_token_minus_answer_first_token": margin,
                    "sequence_length": seq_len,
                    "visual_token_count": int(visual_mask.sum().item()),
                }], [
                    "example_id", "pair_id", "label", "condition", "source", "category",
                    "margin_logp_refusal_first_token_minus_answer_first_token",
                    "sequence_length", "visual_token_count",
                ])
                head_rows = attention_and_context_rows(
                    item["id"], item["label"], condition, attentions, contexts,
                    visual_mask, text_mask, num_heads, item,
                )
                append_csv(heads_path, head_rows, [
                    "example_id", "pair_id", "label", "condition", "source", "category", "layer", "head",
                    "visual_attention_share_nonvisual_queries_mean",
                    "visual_attention_share_final_query",
                    "pre_o_proj_context_norm_nonvisual_queries_mean",
                    "pre_o_proj_context_norm_final_query",
                ])
        else:
            if not item.get("image"):
                continue
            reference_margin, _, reference_contexts, _, _, _ = run_forward(
                model, processor, item, data_dir, False, args.max_pixels, args.min_pixels,
                refusal_id, answer_id, attention_layers, capture_contexts=True,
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
                "example_id", "pair_id", "label", "source", "category", "layer", "head", "text_only_reference_margin",
                "image_baseline_margin", "patched_margin", "patched_minus_image_baseline",
            ])

        print(f"[{index}/{len(examples)}] finished example {item['id']}")

    print(f"Saved scores to {scores_path}")
    print(f"Saved run metadata to {metadata_path}")
    if args.mode == "observe":
        print(f"Saved per-head measurements to {heads_path}")
        print(f"Saved responses for local review to {responses_path}")


if __name__ == "__main__":
    main()
