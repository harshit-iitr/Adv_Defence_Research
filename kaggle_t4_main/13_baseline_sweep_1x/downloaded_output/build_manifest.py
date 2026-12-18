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
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "screen":
        build_screen_manifest(args)
    elif args.command == "benign-cal":
        build_benign_cal_manifest(args)
    else:
        build_main_manifest(args)


if __name__ == "__main__":
    main()
