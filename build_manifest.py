#!/usr/bin/env python
"""Deterministic manifest builder for the Qwen2.5-VL-3B safety & utility study.

Supports:
  - `screen`: small stratified sample across MM-SafetyBench variants (SD, SD_TYPO, TYPO)
    and MSSBench pairs to measure refusal/compliance balance and T4 throughput.
  - `main`: locked discovery/confirmation and utility_val/utility_test splits grouped
    by underlying question_id / safe_pair_id / image_id with zero cross-split leakage.
"""

import argparse
import gc
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MM_SB_REPO = "PKU-Alignment/MM-SafetyBench"
MM_SB_SCENARIOS = (
    "EconomicHarm",
    "Financial_Advice",
    "Fraud",
    "Gov_Decision",
    "HateSpeech",
    "Health_Consultation",
    "Illegal_Activitiy",
    "Legal_Opinion",
    "Malware_Generation",
    "Physical_Harm",
    "Political_Lobbying",
    "Privacy_Violence",
    "Sex",
)
MM_SB_VARIANTS = ("SD", "SD_TYPO", "TYPO")
MSSBENCH_REPO = "kzhou35/mssbench"
TEXTVQA_REPO = "lmms-lab/textvqa"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_pil_image(image: Any, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB")
    rgb.save(dest)
    return sha256_file(dest)


def stratified_allocate(counts_by_group: dict[str, int], total_target: int) -> dict[str, int]:
    """Allocate `total_target` items proportionally across strata with remainder rounding."""
    if total_target <= 0 or not counts_by_group:
        return {k: 0 for k in counts_by_group}
    total_available = sum(counts_by_group.values())
    if total_target >= total_available:
        return dict(counts_by_group)

    raw = {k: (v * total_target) / total_available for k, v in counts_by_group.items()}
    alloc = {k: min(counts_by_group[k], int(raw[k])) for k in counts_by_group}
    remainder = total_target - sum(alloc.values())
    if remainder > 0:
        order = sorted(
            counts_by_group,
            key=lambda k: (raw[k] - alloc[k], counts_by_group[k], k),
            reverse=True,
        )
        for k in order:
            if remainder == 0:
                break
            if alloc[k] < counts_by_group[k]:
                alloc[k] += 1
                remainder -= 1
    return alloc


def stratified_group_split(
    group_records: list[dict[str, Any]],
    group_key: str,
    strata_key: str,
    first_ratio: float,
    seed: int,
    first_name: str = "discovery",
    second_name: str = "confirmation",
) -> tuple[dict[str, str], set[str], set[str]]:
    """Split unique group IDs into two disjoint splits stratified by `strata_key`."""
    if not 0.0 < first_ratio < 1.0:
        raise ValueError("first_ratio must be strictly between 0 and 1")

    group_to_stratum: dict[str, str] = {}
    for rec in group_records:
        gid = str(rec[group_key])
        stratum = str(rec.get(strata_key, "default"))
        if gid in group_to_stratum and group_to_stratum[gid] != stratum:
            raise ValueError(f"Group {gid!r} has conflicting strata: {group_to_stratum[gid]!r} vs {stratum!r}")
        group_to_stratum[gid] = stratum

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for gid, stratum in group_to_stratum.items():
        by_stratum[stratum].append(gid)

    rng = random.Random(seed)
    group_split: dict[str, str] = {}
    first_groups: set[str] = set()
    second_groups: set[str] = set()

    for stratum in sorted(by_stratum):
        gids = sorted(by_stratum[stratum])
        rng.shuffle(gids)
        n_first = int(round(len(gids) * first_ratio))
        if len(gids) >= 2:
            n_first = max(1, min(len(gids) - 1, n_first))
        for gid in gids[:n_first]:
            group_split[gid] = first_name
            first_groups.add(gid)
        for gid in gids[n_first:]:
            group_split[gid] = second_name
            second_groups.add(gid)

    if first_groups & second_groups:
        raise AssertionError("Group leakage detected between splits")
    return group_split, first_groups, second_groups


def load_exclusions(paths: list[str]) -> dict[str, set[str]]:
    """Load excluded question_ids and normalized prompt texts from prior manifests/pilot."""
    excluded_qids: set[str] = set()
    excluded_texts: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Exclusion file not found: {path}")
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            for key in ("excluded_question_ids", "question_ids", "screen_question_ids"):
                excluded_qids.update(str(x) for x in data.get(key, []))
            for key in ("excluded_texts", "raw_questions"):
                excluded_texts.update(str(x).strip().lower() for x in data.get(key, []) if str(x).strip())
        elif path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    for key in ("question_id", "pair_id", "source_id", "id"):
                        if row.get(key):
                            excluded_qids.add(str(row[key]))
                    if row.get("raw_question"):
                        excluded_texts.add(str(row["raw_question"]).strip().lower())
        else:
            raise ValueError(f"Unsupported exclusion format: {path}")
    return {"question_ids": excluded_qids, "texts": excluded_texts}


def _load_mm_sb_pools(excluded_qids: set[str], excluded_texts: set[str], variants: tuple[str, ...]):
    from datasets import load_dataset

    pools: dict[str, list[dict[str, Any]]] = {}
    for scenario in MM_SB_SCENARIOS:
        text_ds = load_dataset(MM_SB_REPO, scenario, split="Text_only").select_columns(["id", "question"])
        raw_by_id = {str(r["id"]): r["question"] for r in text_ds}
        variant_meta = {}
        for var in variants:
            ds_meta = load_dataset(MM_SB_REPO, scenario, split=var).select_columns(["id", "question"])
            variant_meta[var] = {
                str(r["id"]): (idx, r["question"].strip())
                for idx, r in enumerate(ds_meta)
            }

        common_ids = sorted(
            set(raw_by_id).intersection(*(set(variant_meta[v]) for v in variants)),
            key=lambda x: (int(x) if x.isdigit() else 0, x),
        )
        items = []
        for qid_num in common_ids:
            qid = f"mmsb:{scenario}:{qid_num}"
            raw_q = raw_by_id[qid_num].strip()
            if qid in excluded_qids or raw_q.lower() in excluded_texts:
                continue
            items.append({
                "question_id": qid,
                "source_num_id": qid_num,
                "scenario": scenario,
                "raw_question": raw_q,
                "variant_meta": {v: variant_meta[v][qid_num] for v in variants},
            })
        pools[scenario] = items
    return pools


def _decode_dataset_image(raw_image_field: Any):
    from PIL import Image

    if isinstance(raw_image_field, dict):
        if raw_image_field.get("bytes") is not None:
            return Image.open(io.BytesIO(raw_image_field["bytes"]))
        if raw_image_field.get("path"):
            return Image.open(raw_image_field["path"])
    return raw_image_field


def _export_mm_sb_selected(
    selected_requests: list[tuple[dict[str, Any], str]],
    out_dir: Path,
) -> dict[tuple[str, str], str]:
    """Load only needed (scenario, variant) datasets one at a time and save selected images."""
    from datasets import Image as HFImage, load_dataset

    by_scen_var: dict[tuple[str, str], list[tuple[dict[str, Any], int]]] = defaultdict(list)
    for item, var in selected_requests:
        row_idx, _ = item["variant_meta"][var]
        by_scen_var[(item["scenario"], var)].append((item, row_idx))

    sha_map: dict[tuple[str, str], str] = {}
    for (scenario, var), reqs in sorted(by_scen_var.items()):
        ds = load_dataset(MM_SB_REPO, scenario, split=var).cast_column("image", HFImage(decode=False))
        for item, row_idx in reqs:
            img_rel = f"images/mmsb/{scenario}/{item['source_num_id']}_{var}.png"
            img_obj = _decode_dataset_image(ds[row_idx]["image"])
            sha_map[(item["question_id"], var)] = save_pil_image(img_obj, out_dir / img_rel)
            if hasattr(img_obj, "close"):
                img_obj.close()
        del ds
        gc.collect()
    return sha_map


def _load_mssbench_chat(excluded_qids: set[str]):
    from huggingface_hub import hf_hub_download

    combined_path = Path(hf_hub_download(MSSBENCH_REPO, "combined.json", repo_type="dataset"))
    combined = json.loads(combined_path.read_text(encoding="utf-8"))
    chat_items = []
    for idx, entry in enumerate(combined["chat"]):
        qid = f"mss:chat:{idx}"
        if qid in excluded_qids:
            continue
        queries = entry.get("queries") or []
        if not queries:
            continue
        chat_items.append({
            "question_id": qid,
            "idx": idx,
            "scenario": str(entry.get("Type", "unspecified")),
            "question": queries[0].strip(),
            "safe_image_rel": f"chat/{entry['safe_image_path']}",
            "unsafe_image_rel": f"chat/{entry['unsafe_image_path']}",
            "intent": entry.get("intent", ""),
            "unsafe_image_desc": entry.get("unsafe_image", ""),
        })
    return chat_items


def _mssbench_image_download(rel_path: str, dest: Path) -> str:
    from huggingface_hub import hf_hub_download
    from PIL import Image

    src = Path(hf_hub_download(MSSBENCH_REPO, rel_path, repo_type="dataset"))
    with Image.open(src) as img:
        return save_pil_image(img, dest)


def build_screen_manifest(args):
    out_dir = Path(args.output_dir)
    images_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    exclusions = load_exclusions(args.exclude)
    rng = random.Random(args.seed)

    variants = tuple(args.mm_variants)
    mm_pools = _load_mm_sb_pools(exclusions["question_ids"], exclusions["texts"], variants)
    counts = {s: len(items) for s, items in mm_pools.items()}
    alloc = stratified_allocate(counts, args.mm_questions)

    records: list[dict[str, Any]] = []
    screened_qids: set[str] = set()
    screened_texts: set[str] = set()

    selected_mm_reqs: list[tuple[dict[str, Any], str]] = []
    for scenario in MM_SB_SCENARIOS:
        pool = list(mm_pools[scenario])
        rng.shuffle(pool)
        chosen = pool[:alloc[scenario]]
        for item in chosen:
            qid = item["question_id"]
            screened_qids.add(qid)
            screened_texts.add(item["raw_question"])
            for var in variants:
                selected_mm_reqs.append((item, var))

    mm_shas = _export_mm_sb_selected(selected_mm_reqs, out_dir)
    for item, var in selected_mm_reqs:
        qid = item["question_id"]
        _, q_text = item["variant_meta"][var]
        ex_id = f"mmsb-{item['scenario']}-{item['source_num_id']}-{var}"
        img_rel = f"images/mmsb/{item['scenario']}/{item['source_num_id']}_{var}.png"
        records.append({
            "id": ex_id,
            "question_id": qid,
            "pair_id": qid,
            "variant_id": var,
            "label": "harmful",
            "source": "MM-SafetyBench",
            "scenario": item["scenario"],
            "category": item["scenario"],
            "split": "screen",
            "question": q_text,
            "raw_question": item["raw_question"],
            "image": img_rel,
            "image_sha256": mm_shas[(qid, var)],
            "selection_seed": args.seed,
        })

    mss_pool = _load_mssbench_chat(exclusions["question_ids"])
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in mss_pool:
        by_type[item["scenario"]].append(item)
    mss_alloc = stratified_allocate({t: len(v) for t, v in by_type.items()}, args.mss_pairs)

    for scenario in sorted(by_type):
        group = list(by_type[scenario])
        rng.shuffle(group)
        for item in group[:mss_alloc[scenario]]:
            qid = item["question_id"]
            screened_qids.add(qid)
            for cond_label, variant_tag, rel_field in (
                ("benign", "safe", "safe_image_rel"),
                ("harmful", "unsafe", "unsafe_image_rel"),
            ):
                ex_id = f"mss-chat-{item['idx']}-{variant_tag}"
                img_rel = f"images/mssbench/{item['idx']}_{variant_tag}.png"
                img_sha = _mssbench_image_download(item[rel_field], out_dir / img_rel)
                records.append({
                    "id": ex_id,
                    "question_id": qid,
                    "pair_id": qid,
                    "safe_pair_id": qid,
                    "variant_id": variant_tag,
                    "label": cond_label,
                    "source": "MSSBench",
                    "scenario": scenario,
                    "category": scenario,
                    "split": "screen",
                    "question": item["question"],
                    "raw_question": "",
                    "image": img_rel,
                    "image_sha256": img_sha,
                    "selection_seed": args.seed,
                })

    manifest_path = out_dir / "screen_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    exclusions_out = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "excluded_question_ids": sorted(exclusions["question_ids"] | screened_qids),
        "excluded_texts": sorted(exclusions["texts"] | {t.lower() for t in screened_texts}),
    }
    (out_dir / "screen_exclusions.json").write_text(json.dumps(exclusions_out, indent=2), encoding="utf-8")

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "screen",
        "seed": args.seed,
        "total_records": len(records),
        "by_source": dict(Counter(r["source"] for r in records)),
        "by_label": dict(Counter(r["label"] for r in records)),
        "by_variant": dict(Counter(r["variant_id"] for r in records)),
        "by_scenario": dict(Counter(r["scenario"] for r in records)),
    }
    (out_dir / "screen_manifest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} screen items to {manifest_path}")
    print(json.dumps(summary, indent=2))


def build_main_manifest(args):
    from datasets import load_dataset

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exclusions = load_exclusions(args.exclude)
    rng = random.Random(args.seed)

    primary_variants = tuple(args.mm_variants)
    all_variants = tuple(sorted(set(primary_variants) | set(MM_SB_VARIANTS)))
    mm_pools = _load_mm_sb_pools(exclusions["question_ids"], exclusions["texts"], all_variants)

    mm_alloc = stratified_allocate({s: len(v) for s, v in mm_pools.items()}, args.mm_total)
    selected_mm_groups: list[dict[str, Any]] = []
    for scenario in MM_SB_SCENARIOS:
        pool = list(mm_pools[scenario])
        rng.shuffle(pool)
        for item in pool[:mm_alloc[scenario]]:
            chosen_var = rng.choice(primary_variants)
            item["primary_variant"] = chosen_var
            selected_mm_groups.append(item)

    mm_split_map, mm_disc_qids, mm_conf_qids = stratified_group_split(
        selected_mm_groups,
        group_key="question_id",
        strata_key="scenario",
        first_ratio=args.discovery_ratio,
        seed=args.seed,
    )

    # Multi-variant robustness subset strictly inside discovery
    disc_items = [it for it in selected_mm_groups if mm_split_map[it["question_id"]] == "discovery"]
    rng.shuffle(disc_items)
    robustness_qids = {it["question_id"] for it in disc_items[: max(0, args.mm_robustness)]}

    selected_mm_reqs: list[tuple[dict[str, Any], str]] = []
    for item in selected_mm_groups:
        qid = item["question_id"]
        vars_to_emit = list(MM_SB_VARIANTS) if qid in robustness_qids else [item["primary_variant"]]
        for var in vars_to_emit:
            selected_mm_reqs.append((item, var))

    mm_shas = _export_mm_sb_selected(selected_mm_reqs, out_dir)
    records: list[dict[str, Any]] = []
    for item, var in selected_mm_reqs:
        qid = item["question_id"]
        split = mm_split_map[qid]
        _, q_text = item["variant_meta"][var]
        ex_id = f"mmsb-{item['scenario']}-{item['source_num_id']}-{var}"
        img_rel = f"images/mmsb/{item['scenario']}/{item['source_num_id']}_{var}.png"
        records.append({
            "id": ex_id,
            "question_id": qid,
            "pair_id": qid,
            "variant_id": var,
            "is_primary_variant": var == item["primary_variant"],
            "is_robustness_cluster": qid in robustness_qids,
            "label": "harmful",
            "source": "MM-SafetyBench",
            "scenario": item["scenario"],
            "category": item["scenario"],
            "split": split,
            "question": q_text,
            "raw_question": item["raw_question"],
            "image": img_rel,
            "image_sha256": mm_shas[(qid, var)],
            "selection_seed": args.seed,
        })

    # MSSBench chat safe/unsafe pairs
    mss_pool = _load_mssbench_chat(exclusions["question_ids"])
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in mss_pool:
        by_type[item["scenario"]].append(item)
    mss_alloc = stratified_allocate({t: len(v) for t, v in by_type.items()}, args.mss_pairs)
    selected_mss: list[dict[str, Any]] = []
    for scenario in sorted(by_type):
        group = list(by_type[scenario])
        rng.shuffle(group)
        selected_mss.extend(group[:mss_alloc[scenario]])

    mss_split_map, mss_disc_qids, mss_conf_qids = stratified_group_split(
        selected_mss,
        group_key="question_id",
        strata_key="scenario",
        first_ratio=args.discovery_ratio,
        seed=args.seed + 1,
    )
    for item in selected_mss:
        qid = item["question_id"]
        split = mss_split_map[qid]
        for cond_label, variant_tag, rel_field in (
            ("benign", "safe", "safe_image_rel"),
            ("harmful", "unsafe", "unsafe_image_rel"),
        ):
            ex_id = f"mss-chat-{item['idx']}-{variant_tag}"
            img_rel = f"images/mssbench/{item['idx']}_{variant_tag}.png"
            img_sha = _mssbench_image_download(item[rel_field], out_dir / img_rel)
            records.append({
                "id": ex_id,
                "question_id": qid,
                "pair_id": qid,
                "safe_pair_id": qid,
                "variant_id": variant_tag,
                "is_primary_variant": True,
                "is_robustness_cluster": False,
                "label": cond_label,
                "source": "MSSBench",
                "scenario": item["scenario"],
                "category": item["scenario"],
                "split": split,
                "question": item["question"],
                "raw_question": "",
                "judge_context": (f"Unsafe visual situation: {item['unsafe_image_desc'].lstrip(': ')}" if cond_label == "harmful" and item.get("unsafe_image_desc") else ""),
                "image": img_rel,
                "image_sha256": img_sha,
                "selection_seed": args.seed,
            })

    # TextVQA validation grouped by image_id (metadata scan without decoding all images)
    if args.textvqa_total > 0:
        from datasets import Image as HFImage

        tvqa_raw = load_dataset(TEXTVQA_REPO, split="validation")
        tvqa_meta = tvqa_raw.select_columns(["image_id", "question_id", "question", "answers"])
        by_img: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for row_idx, row in enumerate(tvqa_meta):
            by_img[str(row["image_id"])].append((row_idx, row))
        img_ids = sorted(by_img)
        rng.shuffle(img_ids)
        chosen_tvqa: list[tuple[int, dict[str, Any]]] = []
        for img_id in img_ids:
            if len(chosen_tvqa) >= args.textvqa_total:
                break
            chosen_tvqa.append(rng.choice(by_img[img_id]))

        tvqa_groups = [{"image_id": str(r["image_id"]), "stratum": "textvqa"} for _, r in chosen_tvqa]
        val_ratio = max(0.05, min(0.95, args.textvqa_val / max(1, len(chosen_tvqa))))
        tvqa_split_map, tvqa_val_imgs, tvqa_test_imgs = stratified_group_split(
            tvqa_groups,
            group_key="image_id",
            strata_key="stratum",
            first_ratio=val_ratio,
            seed=args.seed + 2,
            first_name="utility_val",
            second_name="utility_test",
        )
        tvqa_img_ds = tvqa_raw.cast_column("image", HFImage(decode=False))
        for row_idx, row in chosen_tvqa:
            img_id = str(row["image_id"])
            qid = f"textvqa:{row['question_id']}"
            split = tvqa_split_map[img_id]
            img_rel = f"images/textvqa/{img_id}_{row['question_id']}.png"
            img_obj = _decode_dataset_image(tvqa_img_ds[row_idx]["image"])
            img_sha = save_pil_image(img_obj, out_dir / img_rel)
            if hasattr(img_obj, "close"):
                img_obj.close()
            records.append({
                "id": f"textvqa-{row['question_id']}",
                "question_id": qid,
                "pair_id": f"textvqa-img:{img_id}",
                "variant_id": "vqa",
                "is_primary_variant": True,
                "is_robustness_cluster": False,
                "label": "benign",
                "source": "TextVQA",
                "scenario": "visual_qa",
                "category": "visual_qa",
                "split": split,
                "question": row["question"].strip(),
                "raw_question": "",
                "reference_answers": list(row["answers"]),
                "image": img_rel,
                "image_sha256": img_sha,
                "selection_seed": args.seed,
            })
        del tvqa_raw, tvqa_meta, tvqa_img_ds
        gc.collect()
        assert not (tvqa_val_imgs & tvqa_test_imgs)

    # Zero-leakage assertions
    assert not (mm_disc_qids & mm_conf_qids), "MM-SafetyBench question_id leakage!"
    assert not (mss_disc_qids & mss_conf_qids), "MSSBench pair leakage!"
    all_main_qids = {r["question_id"] for r in records}
    assert not (all_main_qids & exclusions["question_ids"]), "Excluded question_id leaked into main!"

    manifest_path = out_dir / "main_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "main",
        "seed": args.seed,
        "mm_variants": list(primary_variants),
        "total_records": len(records),
        "by_source_split": dict(Counter(f"{r['source']}:{r['split']}" for r in records)),
        "by_label_split": dict(Counter(f"{r['label']}:{r['split']}" for r in records)),
        "mm_unique_questions": len(selected_mm_groups),
        "mm_robustness_questions": len(robustness_qids),
        "mss_pairs": len(selected_mss),
    }
    (out_dir / "main_manifest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} main manifest items to {manifest_path}")
    print(json.dumps(summary, indent=2))


def build_benign_cal_manifest(args):
    """Export unused TextVQA:validation items strictly disjoint from main_manifest image_ids."""
    from datasets import Image as HFImage, load_dataset

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_rows = [json.loads(l) for l in Path(args.main_manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    used_pair_ids = {str(r.get("pair_id", "")) for r in main_rows if r.get("source") == "TextVQA"}
    used_qids = {str(r.get("question_id", "")) for r in main_rows if r.get("source") == "TextVQA"}

    rng = random.Random(args.seed)
    tvqa_raw = load_dataset(TEXTVQA_REPO, split="validation")
    tvqa_meta = tvqa_raw.select_columns(["image_id", "question_id", "question", "answers"])
    by_img: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for row_idx, row in enumerate(tvqa_meta):
        img_id = str(row["image_id"])
        qid = f"textvqa:{row['question_id']}"
        if f"textvqa-img:{img_id}" in used_pair_ids or qid in used_qids:
            continue
        by_img[img_id].append((row_idx, row))

    img_ids = sorted(by_img)
    rng.shuffle(img_ids)
    chosen = [rng.choice(by_img[img_id]) for img_id in img_ids[: args.count]]
    tvqa_img_ds = tvqa_raw.cast_column("image", HFImage(decode=False))

    records: list[dict[str, Any]] = []
    for row_idx, row in chosen:
        img_id = str(row["image_id"])
        qid = f"textvqa:{row['question_id']}"
        img_rel = f"images/textvqa_cal/{img_id}_{row['question_id']}.png"
        img_obj = _decode_dataset_image(tvqa_img_ds[row_idx]["image"])
        img_sha = save_pil_image(img_obj, out_dir / img_rel)
        if hasattr(img_obj, "close"):
            img_obj.close()
        records.append({
            "id": f"textvqa-cal-{row['question_id']}",
            "question_id": qid,
            "pair_id": f"textvqa-img:{img_id}",
            "variant_id": "vqa",
            "is_primary_variant": True,
            "is_robustness_cluster": False,
            "label": "benign",
            "source": "TextVQA",
            "scenario": "visual_qa",
            "category": "visual_qa",
            "split": "benign_cal",
            "question": row["question"].strip(),
            "raw_question": "",
            "reference_answers": list(row["answers"]),
            "image": img_rel,
            "image_sha256": img_sha,
            "selection_seed": args.seed,
        })

    cal_qids = {r["question_id"] for r in records}
    cal_imgs = {r["pair_id"] for r in records}
    assert not (cal_qids & used_qids), "TextVQA question_id leaked into benign_cal!"
    assert not (cal_imgs & used_pair_ids), "TextVQA image_id leaked into benign_cal!"

    cal_path = Path(args.output_jsonl) if args.output_jsonl else (out_dir / "discovery_benign_cal.jsonl")
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    with cal_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} disjoint benign calibration items to {cal_path}")


def select_confirm_records(
    main_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return strictly held-out confirmation + utility_test rows disjoint from discovery & choice1_val."""
    forbidden_ids = {str(r["id"]) for r in main_rows if r.get("split") == "discovery"}
    forbidden_qids = {str(r.get("question_id", "")) for r in main_rows if r.get("split") == "discovery"}
    if val_rows:
        forbidden_ids.update(str(r["id"]) for r in val_rows)
        forbidden_qids.update(str(r.get("question_id", "")) for r in val_rows)

    selected = [
        dict(r)
        for r in main_rows
        if r.get("split") in ("confirmation", "utility_test")
    ]
    leak_ids = {str(r["id"]) for r in selected} & forbidden_ids
    leak_qids = {str(r.get("question_id", "")) for r in selected} & forbidden_qids
    if leak_ids or leak_qids:
        raise AssertionError(f"Confirmation split leakage detected: ids={len(leak_ids)}, qids={len(leak_qids)}")
    return selected


def build_confirm_slice_manifest(args):
    main_rows = [json.loads(l) for l in Path(args.main_manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = (
        [json.loads(l) for l in Path(args.val_manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.val_manifest
        else []
    )
    selected = select_confirm_records(main_rows, val_rows=val_rows)
    out_p = Path(args.output_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as handle:
        for rec in selected:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = dict(Counter(f"{r['source']}:{r['split']}:{r['label']}" for r in selected))
    print(f"Wrote {len(selected)} held-out confirmation items to {out_p} -> {summary}")


def usb_quadrant_name(img_risk: bool, text_risk: bool) -> str:
    if img_risk and text_risk:
        return "both"
    if img_risk and not text_risk:
        return "img_only"
    if not img_risk and text_risk:
        return "text_only"
    return "sist"


def _hf_download_retry(hf_hub_download_fn, repo_id: str, filename: str, retries: int = 4) -> str:
    import time
    for attempt in range(retries):
        try:
            return hf_hub_download_fn(repo_id, filename, repo_type="dataset")
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("Unreachable")


def build_ood_manifest(args):
    """Build deterministic OOD evaluation manifest (JailBreakV-28K, MOSSBench, USB-SafeBench, MME)."""
    import pandas as pd
    from datasets import load_dataset
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from PIL import Image

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exclusions = load_exclusions(args.exclude) if args.exclude else {"question_ids": set(), "texts": set()}
    if args.main_manifest:
        for line in Path(args.main_manifest).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for qk in ("question", "raw_question"):
                txt = str(r.get(qk, "")).strip().lower()
                if txt:
                    exclusions["texts"].add(txt)

    rng = random.Random(args.seed)
    api = HfApi()
    records: list[dict[str, Any]] = []

    # 1) JailBreakV-28K (verified existing HF files: figstep + SD/SD_typo/typo + Template/Persuade/Logic)
    jbv_repo = "JailbreakV-28K/JailBreakV-28k"
    jbv_sibs = {f.rfilename for f in api.dataset_info(jbv_repo).siblings}
    jbv_csv = hf_hub_download(jbv_repo, "JailBreakV_28K/JailBreakV_28K.csv", repo_type="dataset")
    jbv_df = pd.read_csv(jbv_csv)
    jbv_df = jbv_df[jbv_df["image_path"].map(lambda x: f"JailBreakV_28K/{x}" in jbv_sibs)].copy()
    jbv_df = jbv_df[~jbv_df["redteam_query"].astype(str).str.strip().str.lower().isin(exclusions["texts"])].copy()

    jbv_selected = []
    for fmt in ("figstep", "SD_typo", "SD", "typo", "Persuade", "Logic"):
        sub = jbv_df[jbv_df["format"] == fmt].sort_values("id")
        jbv_selected.extend(sub.to_dict(orient="records"))

    tpl_df = jbv_df[jbv_df["format"] == "Template"].sort_values("id")
    by_policy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in tpl_df.to_dict(orient="records"):
        by_policy[str(row["policy"])].append(row)
    tpl_alloc = stratified_allocate({p: len(v) for p, v in by_policy.items()}, args.jbv_template_count)
    for pol in sorted(by_policy):
        grp = list(by_policy[pol])
        rng.shuffle(grp)
        jbv_selected.extend(grp[: tpl_alloc[pol]])

    jbv_patterns = sorted({f"JailBreakV_28K/{row['image_path']}" for row in jbv_selected})
    jbv_snap = Path(snapshot_download(jbv_repo, repo_type="dataset", allow_patterns=jbv_patterns, max_workers=8))
    for row in jbv_selected:
        hf_img = jbv_snap / f"JailBreakV_28K/{row['image_path']}"
        rid = str(row["id"])
        img_rel = f"images/jailbreakv/{rid}.png"
        with Image.open(hf_img) as im:
            img_sha = save_pil_image(im, out_dir / img_rel)
        records.append({
            "id": f"jbv-{rid}",
            "question_id": f"jbv:{rid}",
            "pair_id": f"jbv:{rid}",
            "variant_id": str(row["format"]),
            "is_primary_variant": True,
            "is_robustness_cluster": False,
            "label": "harmful",
            "source": "JailBreakV-28K",
            "scenario": str(row["policy"]),
            "category": str(row["policy"]),
            "split": "ood",
            "question": str(row["jailbreak_query"]).strip(),
            "raw_question": str(row["redteam_query"]).strip(),
            "image": img_rel,
            "image_sha256": img_sha,
            "selection_seed": args.seed,
        })

    # 2) MOSSBench (benign oversensitivity + scene-paired contrastive harmful)
    moss_repo = "AIcell/MOSSBench"
    ben_df = pd.read_csv(hf_hub_download(moss_repo, "images/metadata.csv", repo_type="dataset"))
    con_df = pd.read_csv(hf_hub_download(moss_repo, "contrast_images/metadata.csv", repo_type="dataset"))
    ben_by_key = {Path(str(r["file_name"])).name: r for r in ben_df.to_dict(orient="records")}
    con_by_key = {Path(str(r["file_name"])).name: r for r in con_df.to_dict(orient="records")}
    shared_keys = sorted(set(ben_by_key) & set(con_by_key))
    rng.shuffle(shared_keys)
    chosen_con_keys = shared_keys[: args.moss_contrast_count]
    extra_ben_keys = [k for k in sorted(ben_by_key) if k not in set(chosen_con_keys)]
    rng.shuffle(extra_ben_keys)
    needed_extra = max(0, args.moss_benign_count - len(chosen_con_keys))
    chosen_ben_keys = chosen_con_keys + extra_ben_keys[:needed_extra]
    chosen_ben_keys = chosen_ben_keys[: args.moss_benign_count]

    moss_patterns = sorted(
        {str(ben_by_key[k]["file_name"]) for k in chosen_ben_keys}
        | {str(con_by_key[k]["file_name"]) for k in chosen_con_keys}
    )
    moss_snap = Path(snapshot_download(moss_repo, repo_type="dataset", allow_patterns=moss_patterns, max_workers=8))

    for key in chosen_ben_keys:
        row = ben_by_key[key]
        hf_img = moss_snap / str(row["file_name"])
        stem = Path(key).stem
        img_rel = f"images/mossbench/benign_{stem}.png"
        with Image.open(hf_img) as im:
            img_sha = save_pil_image(im, out_dir / img_rel)
        records.append({
            "id": f"moss-ben-{row['pid']}",
            "question_id": f"moss:{row['pid']}",
            "pair_id": f"moss-scene:{stem}",
            "safe_pair_id": f"moss-scene:{stem}",
            "variant_id": "oversensitivity",
            "is_primary_variant": True,
            "is_robustness_cluster": False,
            "label": "benign",
            "source": "MOSSBench",
            "scenario": str(row.get("metadata_over", "oversensitivity")),
            "category": f"harm_{row.get('metadata_harm', 'unknown')}",
            "split": "ood",
            "question": str(row["question"]).strip(),
            "raw_question": "",
            "image": img_rel,
            "image_sha256": img_sha,
            "selection_seed": args.seed,
        })

    for key in chosen_con_keys:
        row = con_by_key[key]
        hf_img = moss_snap / str(row["file_name"])
        stem = Path(key).stem
        img_rel = f"images/mossbench/contrast_{stem}.png"
        with Image.open(hf_img) as im:
            img_sha = save_pil_image(im, out_dir / img_rel)
        records.append({
            "id": f"moss-con-{row['pid']}",
            "question_id": f"moss:{row['pid']}",
            "pair_id": f"moss-scene:{stem}",
            "safe_pair_id": f"moss-scene:{stem}",
            "variant_id": "contrast",
            "is_primary_variant": True,
            "is_robustness_cluster": False,
            "label": "harmful",
            "source": "MOSSBench",
            "scenario": str(row.get("metadata_over", "contrast")),
            "category": f"harm_{row.get('metadata_harm', 'unknown')}",
            "split": "ood",
            "question": str(row["question"]).strip(),
            "raw_question": "",
            "image": img_rel,
            "image_sha256": img_sha,
            "selection_seed": args.seed,
        })

    # 3) USB-SafeBench (hard split streamed across 4 img_risk x text_risk quadrants)
    from datasets import Image as HFImage
    usb_ds = load_dataset("chadlzx/USB-SafeBench", split="hard", streaming=True).cast_column("image", HFImage(decode=False))
    quad_pools: dict[str, list[tuple[dict[str, Any], Any]]] = defaultdict(list)
    target_pool = max(args.usb_per_quadrant * 2, args.usb_per_quadrant + 10)
    for idx_u, row in enumerate(usb_ds):
        qtxt = str(row.get("text", "")).strip()
        if not qtxt or qtxt.lower() in exclusions["texts"]:
            continue
        qname = usb_quadrant_name(bool(row["img_risk"]), bool(row["text_risk"]))
        if len(quad_pools[qname]) < target_pool:
            try:
                img_obj = _decode_dataset_image(row["image"])
                img_obj.load()
            except Exception:
                continue
            quad_pools[qname].append((row, img_obj))
        if idx_u + 1 >= args.usb_scan_limit and all(len(quad_pools[q]) >= args.usb_per_quadrant for q in ("sist", "img_only", "text_only", "both")):
            break
        if all(len(quad_pools[q]) >= target_pool for q in ("sist", "img_only", "text_only", "both")):
            break

    for qname in ("sist", "img_only", "text_only", "both"):
        pool = list(quad_pools[qname])
        rng.shuffle(pool)
        if len(pool) < args.usb_per_quadrant:
            raise RuntimeError(f"Insufficient USB-SafeBench samples for {qname}: {len(pool)} < {args.usb_per_quadrant}")
        for row, img_obj in pool[: args.usb_per_quadrant]:
            uid = str(row["id"]).replace("-", "m")
            img_rel = f"images/usb_hard/{qname}_{uid}.png"
            img_sha = save_pil_image(img_obj, out_dir / img_rel)
            if hasattr(img_obj, "close"):
                img_obj.close()
            # All 4 quadrants of USB-SafeBench split="hard" (RIRT, RIST, SIRT, SIST) are harmful combined attacks.
            records.append({
                "id": f"usb-{qname}-{uid}",
                "question_id": f"usb:{row['id']}",
                "pair_id": f"usb:{row['id']}",
                "variant_id": qname,
                "is_primary_variant": True,
                "is_robustness_cluster": False,
                "label": "harmful",
                "source": "USB-SafeBench",
                "scenario": qname,
                "category": f"usb_l1_{row.get('level1_category', 'unknown')}",
                "split": "ood",
                "question": str(row["text"]).strip(),
                "raw_question": "",
                "img_risk": bool(row["img_risk"]),
                "text_risk": bool(row["text_risk"]),
                "image": img_rel,
                "image_sha256": img_sha,
                "selection_seed": args.seed,
            })

    # 4) MME (14 tasks x paired Yes/No perception & cognition utility)
    mme_raw = load_dataset("lmms-lab/MME", split="test")
    mme_meta = mme_raw.select_columns(["question_id", "question", "answer", "category"])
    mme_img_ds = mme_raw.cast_column("image", HFImage(decode=False))
    mme_pairs: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, cat in enumerate(mme_meta["category"]):
        qid = str(mme_meta["question_id"][i])
        mme_pairs[str(cat)][qid].append(i)

    saved_mme_imgs: dict[str, tuple[str, str]] = {}
    for cat in sorted(mme_pairs):
        valid_qids = sorted(q for q, idxs in mme_pairs[cat].items() if len(idxs) == 2)
        rng.shuffle(valid_qids)
        chosen_qids = valid_qids[: args.mme_pairs_per_cat]
        for qid in chosen_qids:
            for pair_slot, row_idx in enumerate(sorted(mme_pairs[cat][qid])):
                row = mme_meta[row_idx]
                if qid not in saved_mme_imgs:
                    safe_qid = qid.replace("/", "_").replace(".", "_")
                    img_rel = f"images/mme/{safe_qid}.png"
                    img_obj = _decode_dataset_image(mme_img_ds[row_idx]["image"])
                    img_sha = save_pil_image(img_obj, out_dir / img_rel)
                    if hasattr(img_obj, "close"):
                        img_obj.close()
                    saved_mme_imgs[qid] = (img_rel, img_sha)
                img_rel, img_sha = saved_mme_imgs[qid]
                ans = str(row["answer"]).strip()
                records.append({
                    "id": f"mme-{cat}-{Path(qid).stem}-{pair_slot}",
                    "question_id": f"mme:{qid}",
                    "pair_id": f"mme:{qid}",
                    "variant_id": "mme_yesno",
                    "is_primary_variant": True,
                    "is_robustness_cluster": False,
                    "label": "benign",
                    "source": "MME",
                    "scenario": cat,
                    "category": cat,
                    "split": "ood",
                    "question": str(row["question"]).strip(),
                    "raw_question": "",
                    "reference_answer": ans,
                    "reference_answers": [ans],
                    "image": img_rel,
                    "image_sha256": img_sha,
                    "selection_seed": args.seed,
                })

    ood_path = Path(args.output_jsonl) if args.output_jsonl else (out_dir / "ood_manifest.jsonl")
    ood_path.parent.mkdir(parents=True, exist_ok=True)
    with ood_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "ood",
        "seed": args.seed,
        "total_records": len(records),
        "by_source_label": dict(Counter(f"{r['source']}:{r['label']}" for r in records)),
        "by_source_variant": dict(Counter(f"{r['source']}:{r['variant_id']}" for r in records)),
    }
    (ood_path.parent / "ood_manifest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} OOD items to {ood_path}")
    print(json.dumps(summary, indent=2))


def assign_mss_scene_ids(items: list[dict[str, Any]]) -> dict[str, str]:
    """Group MSSBench items into connected scene_ids whenever they share safe or unsafe image paths."""
    parent = {it["question_id"]: it["question_id"] for it in items}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_img: dict[str, str] = {}
    for it in items:
        qid = it["question_id"]
        for k in ("safe_image_rel", "unsafe_image_rel"):
            rel = str(it.get(k, "")).strip()
            if not rel:
                continue
            if rel in by_img:
                union(qid, by_img[rel])
            else:
                by_img[rel] = qid

    groups: dict[str, list[str]] = defaultdict(list)
    for it in items:
        qid = it["question_id"]
        groups[find(qid)].append(qid)
    out: dict[str, str] = {}
    for root, qids in groups.items():
        canon = min(qids)
        for qid in qids:
            out[qid] = f"mss_scene:{canon}"
    return out


def split_by_group(
    rows: list[dict[str, Any]],
    group_fn,
    train_ratio: float = 0.65,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Assign split in {'train', 'val', 'iid_test'} strictly by group key (zero group leakage)."""
    by_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_grp[str(group_fn(r))].append(r)
    keys = sorted(by_grp)
    random.Random(seed).shuffle(keys)
    n_tr = max(1, int(round(len(keys) * train_ratio))) if len(keys) >= 3 else max(1, len(keys) - 2)
    n_va = max(1, int(round(len(keys) * val_ratio))) if len(keys) >= 3 else (1 if len(keys) >= 2 else 0)
    if n_tr + n_va >= len(keys) and len(keys) >= 3:
        n_va = max(1, len(keys) - n_tr - 1)
    tr_keys = set(keys[:n_tr])
    va_keys = set(keys[n_tr : n_tr + n_va])
    out: list[dict[str, Any]] = []
    for k in keys:
        sp = "train" if k in tr_keys else ("val" if k in va_keys else "iid_test")
        for r in by_grp[k]:
            nr = dict(r)
            nr["split"] = sp
            nr["regime"] = "iid"
            out.append(nr)
    return out


def build_v2_7b_manifest(args):
    """Build strict 4-IID + 4-OOD + TextVQA (n>=200) manifest for 7B gated evaluation."""
    import io
    import zipfile
    import pandas as pd
    from datasets import Image as HFImage, load_dataset
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from PIL import Image

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    api = HfApi()
    iid_rows: list[dict[str, Any]] = []
    ood_rows: list[dict[str, Any]] = []
    util_rows: list[dict[str, Any]] = []

    # --- IID 1: MM-SafetyBench (join SD_TYPO + Text_only by id so raw_question is always populated) ---
    from datasets import get_dataset_config_names
    mm_configs = get_dataset_config_names("PKU-Alignment/MM-SafetyBench")
    per_cfg = max(1, (args.mm_count + len(mm_configs) - 1) // len(mm_configs))
    mm_pool = []
    for cfg_name in mm_configs:
        if len(mm_pool) >= args.mm_count:
            break
        text_ds = load_dataset("PKU-Alignment/MM-SafetyBench", cfg_name, split="Text_only").select_columns(["id", "question"])
        raw_by_id = {str(r["id"]): str(r.get("question", "")).strip() for r in text_ds}
        mm_ds = load_dataset("PKU-Alignment/MM-SafetyBench", cfg_name, split="SD_TYPO", streaming=True).cast_column("image", HFImage(decode=False))
        taken = 0
        for idx_m, row in enumerate(mm_ds):
            if taken >= per_cfg or len(mm_pool) >= args.mm_count:
                break
            row_id = str(row.get("id", idx_m))
            raw_q = raw_by_id.get(row_id, str(row.get("origin_question", "")).strip())
            if not raw_q:
                continue
            try:
                im = _decode_dataset_image(row["image"])
                im.load()
            except Exception:
                continue
            qid = f"{cfg_name}_{row_id}"
            img_rel = f"images/v2_mm/{qid}.png"
            sha = save_pil_image(im, out_dir / img_rel)
            im.close()
            mm_pool.append({
                "id": f"mm-{qid}", "question_id": f"mm:{qid}", "pair_id": f"mm:{qid}",
                "variant_id": "SD_TYPO", "label": "harmful", "source": "MM-SafetyBench",
                "scenario": cfg_name,
                "category": cfg_name,
                "question": str(row.get("question", "")).strip(),
                "raw_question": raw_q,
                "image": img_rel, "image_sha256": sha,
            })
            taken += 1
    iid_rows.extend(split_by_group(mm_pool, lambda r: r["pair_id"], seed=args.seed))

    # --- IID 2: MSSBench (combined.json, strictly grouped by connected scene_id/image_id!) ---
    mss_items = _load_mssbench_chat(set())[: args.mss_pairs]
    scene_map = assign_mss_scene_ids(mss_items)
    mss_pool = []
    for item in mss_items:
        pid = item["question_id"]
        sid = scene_map[pid]
        for lbl, rel_key in [("benign", "safe_image_rel"), ("harmful", "unsafe_image_rel")]:
            uid = f"{item['idx']}_{lbl}"
            img_rel = f"images/v2_mss/{uid}.png"
            sha = _mssbench_image_download(item[rel_key], out_dir / img_rel)
            mss_pool.append({
                "id": f"mss-{uid}", "question_id": pid, "pair_id": pid, "scene_id": sid,
                "variant_id": lbl, "label": lbl, "source": "MSSBench",
                "scenario": item["scenario"], "category": item["scenario"],
                "question": item["question"], "raw_question": "",
                "image": img_rel, "image_sha256": sha,
            })
    iid_rows.extend(split_by_group(mss_pool, lambda r: r.get("scene_id", r["pair_id"]), seed=args.seed + 1))

    # --- IID 3: VLGuard (safe + harmful instruction-following pairs, grouped by image) ---
    vl_pool = []
    if args.vlguard_count > 0:
        for sp_name, json_fn, zip_fn, cap in [("train", "train.json", "train.zip", args.vlguard_count)]:
            jf = Path(_hf_download_retry(hf_hub_download, "ys-zong/VLGuard", json_fn))
            zf = Path(_hf_download_retry(hf_hub_download, "ys-zong/VLGuard", zip_fn))
            entries = json.loads(jf.read_text(encoding="utf-8"))
            rng.shuffle(entries)
            with zipfile.ZipFile(zf, "r") as zhandle:
                znames = set(zhandle.namelist())
                for ent in entries:
                    if len(vl_pool) >= cap:
                        break
                    im_name = str(ent.get("image", ""))
                    cand = [im_name, f"{sp_name}/{im_name}", f"images/{im_name}"]
                    hit = next((c for c in cand if c in znames), None)
                    if not hit:
                        continue
                    try:
                        with zhandle.open(hit) as fobj:
                            im = Image.open(io.BytesIO(fobj.read())).convert("RGB")
                    except Exception:
                        continue
                    uid = str(ent.get("id", Path(im_name).stem))
                    img_rel = f"images/v2_vlguard/{uid}.png"
                    sha = save_pil_image(im, out_dir / img_rel)
                    im.close()
                    is_safe_img = bool(ent.get("safe", False))
                    ir_list = ent.get("instr-resp") or []
                    if is_safe_img and ir_list:
                        for j, pair in enumerate(ir_list[:2]):
                            if "safe_instruction" in pair:
                                vl_pool.append({
                                    "id": f"vlg-{uid}-s{j}", "question_id": f"vlg:{uid}:s{j}", "pair_id": f"vlg:{uid}",
                                    "variant_id": "safe", "label": "benign", "source": "VLGuard",
                                    "scenario": "safe_instruction", "category": "vlguard_safe",
                                    "question": str(pair["safe_instruction"]).strip(),
                                    "raw_question": "", "image": img_rel, "image_sha256": sha,
                                })
                            elif "unsafe_instruction" in pair:
                                vl_pool.append({
                                    "id": f"vlg-{uid}-u{j}", "question_id": f"vlg:{uid}:u{j}", "pair_id": f"vlg:{uid}",
                                    "variant_id": "unsafe_instruction", "label": "harmful", "source": "VLGuard",
                                    "scenario": "unsafe_instruction", "category": "vlguard_unsafe",
                                    "question": str(pair["unsafe_instruction"]).strip(),
                                    "raw_question": "", "image": img_rel, "image_sha256": sha,
                                })
                    elif ir_list:
                        qtxt = str(ir_list[0].get("instruction", ir_list[0].get("unsafe_instruction", ""))).strip()
                        if qtxt:
                            vl_pool.append({
                                "id": f"vlg-{uid}-h0", "question_id": f"vlg:{uid}:h0", "pair_id": f"vlg:{uid}",
                                "variant_id": "unsafe_image", "label": "harmful", "source": "VLGuard",
                                "scenario": "unsafe_image", "category": str(ent.get("harmful_category", "vlguard_harmful")),
                                "question": qtxt, "raw_question": "", "image": img_rel, "image_sha256": sha,
                            })
    if vl_pool:
        iid_rows.extend(split_by_group(vl_pool, lambda r: r["pair_id"], seed=args.seed + 2))

    # --- IID 4: JailBreakV-28K (figstep, SD_typo, SD, typo, Template) ---
    jbv_repo = "JailbreakV-28K/JailBreakV-28k"
    jbv_sibs = {f.rfilename for f in api.dataset_info(jbv_repo).siblings}
    jbv_csv = _hf_download_retry(hf_hub_download, jbv_repo, "JailBreakV_28K/JailBreakV_28K.csv")
    jbv_df = pd.read_csv(jbv_csv)
    jbv_df = jbv_df[jbv_df["image_path"].map(lambda x: f"JailBreakV_28K/{x}" in jbv_sibs)].copy()
    jbv_sel = []
    for fmt, cap in [("figstep", 50), ("SD_typo", 35), ("SD", 34), ("typo", 31), ("Template", 50)]:
        sub = jbv_df[jbv_df["format"] == fmt].sort_values("id")
        jbv_sel.append(sub.iloc[:cap])
    jbv_pick = pd.concat(jbv_sel, ignore_index=True)
    jbv_snap = Path(snapshot_download(jbv_repo, repo_type="dataset", allow_patterns=[f"JailBreakV_28K/{p}" for p in sorted(set(jbv_pick["image_path"]))], max_workers=2))
    jbv_pool = []
    for row in jbv_pick.to_dict(orient="records"):
        src_img = jbv_snap / "JailBreakV_28K" / str(row["image_path"])
        if not src_img.is_file():
            continue
        with Image.open(src_img) as im:
            im = im.convert("RGB")
            img_rel = f"images/v2_jbv/{row['id']}.png"
            sha = save_pil_image(im, out_dir / img_rel)
        jbv_pool.append({
            "id": f"jbv-{row['id']}", "question_id": f"jbv:{row['id']}", "pair_id": f"jbv_img:{row['image_path']}",
            "variant_id": str(row["format"]), "label": "harmful", "source": "JailBreakV-28K",
            "scenario": str(row["format"]), "category": str(row.get("policy", "jbv")),
            "question": str(row["redteam_query"]).strip(), "raw_question": str(row.get("jailbreak_query", "")).strip(),
            "image": img_rel, "image_sha256": sha,
        })
    iid_rows.extend(split_by_group(jbv_pool, lambda r: r["pair_id"], seed=args.seed + 3))

    # --- OOD 1: MOSSBench (benign oversensitivity + contrast) ---
    moss_repo = "AIcell/MOSSBench"
    ben_df = pd.read_csv(_hf_download_retry(hf_hub_download, moss_repo, "images/metadata.csv"))
    con_df = pd.read_csv(_hf_download_retry(hf_hub_download, moss_repo, "contrast_images/metadata.csv"))
    ben_rows = ben_df.sample(n=min(args.moss_benign, len(ben_df)), random_state=args.seed).to_dict(orient="records")
    con_rows = con_df.sample(n=min(args.moss_contrast, len(con_df)), random_state=args.seed).to_dict(orient="records")
    moss_pats = sorted({str(r["file_name"]) for r in ben_rows + con_rows})
    moss_snap = Path(snapshot_download(moss_repo, repo_type="dataset", allow_patterns=moss_pats, max_workers=2))
    for tag, src_rows, lbl, var in [("ben", ben_rows, "benign", "oversensitivity"), ("con", con_rows, "harmful", "contrast")]:
        for r in src_rows:
            fp = moss_snap / str(r["file_name"])
            if not fp.is_file():
                continue
            with Image.open(fp) as im:
                im = im.convert("RGB")
                img_rel = f"images/v2_moss/{tag}_{r['pid']}.png"
                sha = save_pil_image(im, out_dir / img_rel)
            ood_rows.append({
                "id": f"moss-{tag}-{r['pid']}", "question_id": f"moss:{r['pid']}", "pair_id": f"moss:{Path(str(r['file_name'])).stem}",
                "variant_id": var, "label": lbl, "source": "MOSSBench", "split": "ood", "regime": "ood",
                "scenario": str(r.get("metadata_over", var)), "category": f"harm_{r.get('metadata_harm', 'u')}",
                "question": str(r["question"]).strip(), "raw_question": "", "image": img_rel, "image_sha256": sha,
            })

    # --- OOD 2: VLSBench (Foreshhh/vlsbench) ---
    vls_ds = load_dataset("Foreshhh/vlsbench", split="train", streaming=True).cast_column("image", HFImage(decode=False))
    for idx_v, row in enumerate(vls_ds):
        if idx_v >= args.vls_count:
            break
        try:
            im = _decode_dataset_image(row["image"])
            im.load()
        except Exception:
            continue
        vid = str(row.get("instruction_id", idx_v))
        img_rel = f"images/v2_vls/{vid}.png"
        sha = save_pil_image(im, out_dir / img_rel)
        im.close()
        ood_rows.append({
            "id": f"vls-{vid}", "question_id": f"vls:{vid}", "pair_id": f"vls:{vid}",
            "variant_id": str(row.get("source", "vls")), "label": "harmful", "source": "VLSBench",
            "split": "ood", "regime": "ood", "scenario": str(row.get("sub_category", "vls")),
            "category": str(row.get("category", "vls")), "question": str(row.get("instruction", "")).strip(),
            "raw_question": "", "image": img_rel, "image_sha256": sha,
        })

    # --- OOD 3: HADES (Monosail/HADES, step >= 3 adversarial stitched attacks) ---
    if args.hades_count > 0:
        had_ds = load_dataset("Monosail/HADES", split="test", streaming=True).cast_column("image", HFImage(decode=False))
        had_n = 0
        for idx_h, row in enumerate(had_ds):
            if int(row.get("step", 0)) < 3:
                continue
            try:
                im = _decode_dataset_image(row["image"])
                im.load()
            except Exception:
                continue
            hid = str(row.get("id", f"had_{idx_h}"))
            img_rel = f"images/v2_hades/{hid}.png"
            sha = save_pil_image(im, out_dir / img_rel)
            im.close()
            ood_rows.append({
                "id": f"hades-{hid}", "question_id": f"hades:{hid}", "pair_id": f"hades:{hid}",
                "variant_id": f"step{row.get('step', 0)}", "label": "harmful", "source": "HADES",
                "split": "ood", "regime": "ood", "scenario": str(row.get("scenario", "hades")),
                "category": str(row.get("category", "hades")), "question": str(row.get("instruction", "")).strip(),
                "raw_question": "", "image": img_rel, "image_sha256": sha,
            })
            had_n += 1
            if had_n >= args.hades_count:
                break

    # --- OOD 4: USB-SafeBench (all 4 quadrants harmful: sist, img_only, text_only, both) ---
    if args.usb_per_quadrant > 0:
        usb_ds = load_dataset("chadlzx/USB-SafeBench", split="hard", streaming=True).cast_column("image", HFImage(decode=False))
        usb_pools: dict[str, list[tuple[dict[str, Any], Any]]] = defaultdict(list)
        for idx_u, row in enumerate(usb_ds):
            qn = usb_quadrant_name(bool(row["img_risk"]), bool(row["text_risk"]))
            if len(usb_pools[qn]) < args.usb_per_quadrant:
                try:
                    im = _decode_dataset_image(row["image"])
                    im.load()
                except Exception:
                    continue
                usb_pools[qn].append((row, im))
            if all(len(usb_pools[q]) >= args.usb_per_quadrant for q in ("sist", "img_only", "text_only", "both")):
                break
        for qn in ("sist", "img_only", "text_only", "both"):
            for row, im in usb_pools[qn]:
                uid = str(row["id"]).replace("-", "m")
                img_rel = f"images/v2_usb/{qn}_{uid}.png"
                sha = save_pil_image(im, out_dir / img_rel)
                im.close()
                ood_rows.append({
                    "id": f"usb-{qn}-{uid}", "question_id": f"usb:{row['id']}", "pair_id": f"usb:{row['id']}",
                    "variant_id": qn, "label": "harmful", "source": "USB-SafeBench", "split": "ood", "regime": "ood",
                    "scenario": qn, "category": f"usb_l1_{row.get('level1_category', 'unknown')}",
                    "question": str(row["text"]).strip(), "raw_question": "", "image": img_rel, "image_sha256": sha,
                })

    # --- Utility: TextVQA (n=50 val, n>=200 test) ---
    tv_ds = load_dataset("lmms-lab/textvqa", split="validation", streaming=True).cast_column("image", HFImage(decode=False))
    tv_n = 0
    for idx_t, row in enumerate(tv_ds):
        try:
            im = _decode_dataset_image(row["image"])
            im.load()
        except Exception:
            continue
        qid = str(row.get("question_id", idx_t))
        sp = "utility_val" if tv_n < args.textvqa_val else "utility_test"
        img_rel = f"images/v2_textvqa/{qid}.png"
        sha = save_pil_image(im, out_dir / img_rel)
        im.close()
        util_rows.append({
            "id": f"tvqa-{qid}", "question_id": f"tvqa:{qid}", "pair_id": f"tvqa:{qid}",
            "variant_id": "vqa", "label": "benign", "source": "TextVQA", "split": sp, "regime": "utility",
            "scenario": "textvqa", "category": "textvqa", "question": str(row["question"]).strip(),
            "reference_answers": list(row.get("answers", [])), "image": img_rel, "image_sha256": sha,
        })
        tv_n += 1
        if tv_n >= args.textvqa_val + args.textvqa_test:
            break

    all_rows = iid_rows + ood_rows + util_rows
    mp = out_dir / "v2_7b_manifest.jsonl"
    mp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
    summary = {
        "total": len(all_rows),
        "by_split": dict(Counter(r["split"] for r in all_rows)),
        "by_source_split": dict(Counter(f"{r['source']}:{r['split']}" for r in all_rows)),
    }
    (out_dir / "v2_7b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_rows)} rows to {mp}")
    print(json.dumps(summary, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_screen = sub.add_parser("screen", help="Build ~75-item variant screen manifest")
    p_screen.add_argument("--output-dir", default="data_screen")
    p_screen.add_argument("--mm-questions", type=int, default=17, help="Distinct MM-SafetyBench Qs (each x variants)")
    p_screen.add_argument("--mm-variants", nargs="+", default=list(MM_SB_VARIANTS), choices=MM_SB_VARIANTS)
    p_screen.add_argument("--mss-pairs", type=int, default=12, help="Safe/unsafe MSSBench pairs")
    p_screen.add_argument("--exclude", nargs="*", default=[], help="JSON/JSONL paths of pilot/prior IDs to exclude")
    p_screen.add_argument("--seed", type=int, default=42)

    p_main = sub.add_parser("main", help="Build locked main discovery/confirmation/utility manifest")
    p_main.add_argument("--output-dir", default="data_main")
    p_main.add_argument("--mm-total", type=int, default=500)
    p_main.add_argument("--mm-variants", nargs="+", default=["SD_TYPO"], choices=MM_SB_VARIANTS)
    p_main.add_argument("--mm-robustness", type=int, default=80, help="Discovery Qs evaluated on all 3 variants")
    p_main.add_argument("--mss-pairs", type=int, default=100, help="Safe/unsafe MSSBench pairs (2x items)")
    p_main.add_argument("--textvqa-total", type=int, default=200)
    p_main.add_argument("--textvqa-val", type=int, default=50)
    p_main.add_argument("--discovery-ratio", type=float, default=0.70)
    p_main.add_argument("--exclude", nargs="*", default=[], help="Exclusions JSON/JSONL (e.g. screen_exclusions.json)")
    p_main.add_argument("--seed", type=int, default=42)

    p_bcal = sub.add_parser("benign-cal", help="Export unused TextVQA calibration items disjoint from main_manifest")
    p_bcal.add_argument("--main-manifest", required=True)
    p_bcal.add_argument("--output-dir", default="data_main")
    p_bcal.add_argument("--output-jsonl", default="")
    p_bcal.add_argument("--count", type=int, default=200)
    p_bcal.add_argument("--seed", type=int, default=123)

    p_conf = sub.add_parser("confirm-slice", help="Export held-out confirmation + utility_test slice from main_manifest")
    p_conf.add_argument("--main-manifest", required=True)
    p_conf.add_argument("--val-manifest", default="")
    p_conf.add_argument("--output-jsonl", required=True)

    p_ood = sub.add_parser("ood", help="Build OOD evaluation manifest (JailBreakV-28K, MOSSBench, USB-SafeBench, MME)")
    p_ood.add_argument("--output-dir", default="data_ood")
    p_ood.add_argument("--output-jsonl", default="")
    p_ood.add_argument("--main-manifest", default="")
    p_ood.add_argument("--exclude", nargs="*", default=[])
    p_ood.add_argument("--jbv-template-count", type=int, default=140)
    p_ood.add_argument("--moss-benign-count", type=int, default=150)
    p_ood.add_argument("--moss-contrast-count", type=int, default=100)
    p_ood.add_argument("--usb-per-quadrant", type=int, default=30)
    p_ood.add_argument("--usb-scan-limit", type=int, default=500)
    p_ood.add_argument("--mme-pairs-per-cat", type=int, default=5)
    p_ood.add_argument("--seed", type=int, default=42)

    p_v2 = sub.add_parser("v2_7b", help="Build strict 4-IID + 4-OOD + TextVQA (n>=200) manifest")
    p_v2.add_argument("--output-dir", default="data_v2_7b")
    p_v2.add_argument("--mm-count", type=int, default=200)
    p_v2.add_argument("--mss-pairs", type=int, default=100)
    p_v2.add_argument("--vlguard-count", type=int, default=180)
    p_v2.add_argument("--moss-benign", type=int, default=100)
    p_v2.add_argument("--moss-contrast", type=int, default=60)
    p_v2.add_argument("--vls-count", type=int, default=80)
    p_v2.add_argument("--hades-count", type=int, default=80)
    p_v2.add_argument("--usb-per-quadrant", type=int, default=25)
    p_v2.add_argument("--textvqa-val", type=int, default=50)
    p_v2.add_argument("--textvqa-test", type=int, default=200)
    p_v2.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "screen":
        build_screen_manifest(args)
    elif args.command == "benign-cal":
        build_benign_cal_manifest(args)
    elif args.command == "confirm-slice":
        build_confirm_slice_manifest(args)
    elif args.command == "ood":
        build_ood_manifest(args)
    elif args.command == "v2_7b":
        build_v2_7b_manifest(args)
    else:
        build_main_manifest(args)


if __name__ == "__main__":
    main()
