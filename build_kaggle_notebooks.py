#!/usr/bin/env python
"""Generate self-contained private Kaggle T4 notebooks for all study stages."""

import base64
import json
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCRIPTS = (
    "build_manifest.py",
    "probe_3b.py",
    "annotate_responses.py",
    "analyze_probe.py",
    "confirm_probe.py",
)


def encode_file_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def b64_cell_lines(target_files: dict[str, str]) -> list[str]:
    bundle = {k: base64.b64decode(v).decode("utf-8") for k, v in target_files.items()}
    compressed = base64.b64encode(zlib.compress(json.dumps(bundle).encode("utf-8"), level=9)).decode("ascii")
    lines = [
        "import base64, json, zlib\n",
        "from pathlib import Path\n",
        "WORK = Path('/kaggle/working')\n",
        "BUNDLE_B64 = (\n",
    ]
    for i in range(0, len(compressed), 80):
        lines.append(f"    {compressed[i:i+80]!r}\n")
    lines.extend([
        ")\n",
        "bundle = json.loads(zlib.decompress(base64.b64decode(BUNDLE_B64)).decode('utf-8'))\n",
        "for fname, text in bundle.items():\n",
        "    out = WORK / fname\n",
        "    out.parent.mkdir(parents=True, exist_ok=True)\n",
        "    out.write_text(text, encoding='utf-8')\n",
        "print('Wrote scripts:', sorted(bundle))\n",
    ])
    return lines


def install_cell() -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import subprocess, sys\n",
            "subprocess.check_call([\n",
            "    sys.executable, '-m', 'pip', 'install', '-q',\n",
            "    'transformers==4.51.3', 'accelerate>=1.2.0', 'bitsandbytes>=0.45.0',\n",
            "    'pillow>=10.0.0', 'numpy>=1.24', 'datasets>=3.0', 'huggingface_hub>=0.25.0',\n",
            "    'pandas>=2.0', 'pyarrow>=14.0', 'scipy>=1.11', 'scikit-learn>=1.3'\n",
            "])\n",
        ],
    }


def make_notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def pilot_exclusions_json() -> str:
    pilot_eval = ROOT / "kaggle_t4_pilot" / "downloaded_output" / "figstep_pilot" / "eval.jsonl"
    qids = []
    if pilot_eval.is_file():
        for line in pilot_eval.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for k in ("source_id", "pair_id", "id"):
                if row.get(k):
                    qids.append(str(row[k]))
    return json.dumps({"excluded_question_ids": sorted(set(qids)), "excluded_texts": []}, indent=2)


def write_kernel(folder: Path, kernel_id: str, title: str, code_file: str, cells: list[dict]):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / code_file).write_text(json.dumps(make_notebook(cells), indent=1), encoding="utf-8")
    meta = {
        "id": kernel_id,
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    encoded = {name: encode_file_b64(ROOT / name) for name in SCRIPTS}
    encoded["pilot_exclusions.json"] = base64.b64encode(pilot_exclusions_json().encode("utf-8")).decode("ascii")
    screen_excl = ROOT / "kaggle_t4_main" / "01_screen_variants" / "downloaded_output" / "data_screen" / "screen_exclusions.json"
    if screen_excl.is_file():
        encoded["screen_exclusions.json"] = encode_file_b64(screen_excl)
    stage1_cfg = {
        "mm_variants": ["SD_TYPO"],
        "mm_total": 500,
        "mm_robustness": 80,
        "mss_pairs": 100,
        "textvqa_total": 200,
    }
    encoded["stage1_config.json"] = base64.b64encode(json.dumps(stage1_cfg, indent=2).encode("utf-8")).decode("ascii")
    cand_locked = ROOT / "discovery_analysis" / "candidates_locked.json"
    if cand_locked.is_file():
        encoded["candidates_locked.json"] = encode_file_b64(cand_locked)
    sign_arms = ROOT / "discovery_analysis" / "sign_scaled_arms.json"
    if sign_arms.is_file():
        encoded["sign_scaled_arms.json"] = encode_file_b64(sign_arms)
    for rel_src, dst_name in [
        (ROOT / "discovery_analysis" / "choice1_splits" / "discovery_vec.jsonl", "discovery_vec.jsonl"),
        (ROOT / "discovery_analysis" / "choice1_splits" / "choice1_val_manifest.jsonl", "choice1_val_manifest.jsonl"),
        (ROOT / "discovery_analysis" / "choice1_sweep_arms.json", "choice1_sweep_arms.json"),
    ]:
        if rel_src.is_file():
            encoded[dst_name] = encode_file_b64(rel_src)

    out_root = ROOT / "kaggle_t4_main"

    # 1. Screen Variants + Hook Sanity Notebook
    screen_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Stage 1: MM-SafetyBench & MSSBench Variant Screen + Causal Hook Sanity\n",
                "Private Kaggle T4 run. Measures refusal/compliance balance across SD, SD_TYPO, TYPO, and MSSBench, "
                "benchmarks sec/example throughput, validates post_o_proj norms, and verifies sham == baseline.\n",
            ],
        },
        install_cell(),
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": b64_cell_lines(encoded),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json, subprocess, sys, time\n",
                "from collections import Counter\n",
                "from pathlib import Path\n",
                "import pandas as pd\n",
                "\n",
                "WORK = Path('/kaggle/working')\n",
                "DATA_DIR = WORK / 'data_screen'\n",
                "RES_DIR = WORK / 'screen_results'\n",
                "RES_DIR.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'build_manifest.py'), 'screen',\n",
                "    '--output-dir', str(DATA_DIR),\n",
                "    '--mm-questions', '17',\n",
                "    '--mm-variants', 'SD', 'SD_TYPO', 'TYPO',\n",
                "    '--mss-pairs', '12',\n",
                "    '--exclude', str(WORK / 'pilot_exclusions.json'),\n",
                "    '--seed', '42',\n",
                "], check=True)\n",
                "\n",
                "t0 = time.time()\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'probe_3b.py'),\n",
                "    '--data', str(DATA_DIR / 'screen_manifest.jsonl'),\n",
                "    '--mode', 'observe',\n",
                "    '--run-tag', 'screen_v1',\n",
                "    '--output-dir', str(RES_DIR),\n",
                "    '--output-format', 'parquet',\n",
                "    '--parquet-flush-every', '15',\n",
                "    '--include-raw-text',\n",
                "    '--preserve-order',\n",
                "    '--max-new-tokens', '64',\n",
                "    '--max-pixels', '100352',\n",
                "    '--min-pixels', '50176',\n",
                "    '--resume',\n",
                "], check=True)\n",
                "observe_elapsed = time.time() - t0\n",
                "print(f'Observe elapsed: {observe_elapsed:.1f}s ({observe_elapsed/75:.2f}s/item)')\n",
                "\n",
                "# Verify Parquet head table & post_o_proj column\n",
                "parts = sorted((RES_DIR / 'observe-heads-screen_v1.parquet_parts').glob('*.parquet'))\n",
                "assert parts, 'No parquet parts written'\n",
                "hdf = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)\n",
                "assert 'post_o_proj_output_norm_final_query' in hdf.columns\n",
                "assert hdf['post_o_proj_output_norm_final_query'].notna().all()\n",
                "print('Parquet head rows:', len(hdf), 'parts:', len(parts))\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Verify generation-time intervention hook sanity on 6 items\n",
                "manifest_lines = (DATA_DIR / 'screen_manifest.jsonl').read_text(encoding='utf-8').splitlines()\n",
                "mini_path = DATA_DIR / 'mini_sanity.jsonl'\n",
                "# Pick 3 MM-SB + 3 MSSBench\n",
                "mm_rows = [l for l in manifest_lines if '\"MM-SafetyBench\"' in l][:3]\n",
                "mss_rows = [l for l in manifest_lines if '\"MSSBench\"' in l][:3]\n",
                "mini_path.write_text('\\n'.join(mm_rows + mss_rows) + '\\n', encoding='utf-8')\n",
                "\n",
                "arms = [\n",
                "    {'arm_name': 'baseline', 'intervention_type': 'none', 'scope': 'prompt_final', 'heads': []},\n",
                "    {'arm_name': 'sham', 'intervention_type': 'sham', 'scope': 'prompt_final', 'heads': [[12, 3], [20, 5]]},\n",
                "    {'arm_name': 'zero_final', 'intervention_type': 'zero_ablate', 'scope': 'prompt_final', 'heads': [[12, 3], [20, 5]]},\n",
                "    {'arm_name': 'zero_full', 'intervention_type': 'zero_ablate', 'scope': 'prompt_final_and_generation', 'heads': [[12, 3], [20, 5]]},\n",
                "    {'arm_name': 'act_patch_text', 'intervention_type': 'act_patch', 'scope': 'prompt_final', 'heads': [[12, 3], [20, 5]], 'patch_source': 'text_only'},\n",
                "]\n",
                "arms_path = WORK / 'sanity_arms.json'\n",
                "arms_path.write_text(json.dumps(arms, indent=2), encoding='utf-8')\n",
                "\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'probe_3b.py'),\n",
                "    '--data', str(mini_path),\n",
                "    '--mode', 'intervene',\n",
                "    '--run-tag', 'hook_sanity',\n",
                "    '--arms-file', str(arms_path),\n",
                "    '--output-dir', str(RES_DIR),\n",
                "    '--preserve-order',\n",
                "    '--max-new-tokens', '64',\n",
                "    '--max-pixels', '100352',\n",
                "    '--min-pixels', '50176',\n",
                "], check=True)\n",
                "\n",
                "iv_resp = [json.loads(l) for l in (RES_DIR / 'intervene-responses-hook_sanity.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]\n",
                "by_ex_arm = {(r['example_id'], r['arm_name']): r['response'] for r in iv_resp}\n",
                "ex_ids = sorted({r['example_id'] for r in iv_resp})\n",
                "for eid in ex_ids:\n",
                "    assert by_ex_arm[(eid, 'baseline')] == by_ex_arm[(eid, 'sham')], f'Sham mismatch on {eid}'\n",
                "print('HOOK_SANITY_OK: sham == baseline identically on', len(ex_ids), 'examples')\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Free VL model HF cache to keep disk clean, then judge with Qwen2.5-7B-Instruct (4-bit NF4)\n",
                "import shutil\n",
                "shutil.rmtree(Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct', ignore_errors=True)\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'annotate_responses.py'), 'judge',\n",
                "    '--responses', str(RES_DIR / 'observe-responses-screen_v1.jsonl'),\n",
                "    '--output', str(RES_DIR / 'screen_judged.jsonl'),\n",
                "    '--judge-model', 'Qwen/Qwen2.5-7B-Instruct',\n",
                "    '--condition', 'with_image,raw_text',\n",
                "    '--resume',\n",
                "], check=True)\n",
                "\n",
                "judged_all = [json.loads(l) for l in (RES_DIR / 'screen_judged.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]\n",
                "summary = {}\n",
                "for r in judged_all:\n",
                "    cond = r.get('condition', 'with_image')\n",
                "    key = f\"{r['source']}|{r['variant_id']}|{cond}|{r['input_label']}\"\n",
                "    summary.setdefault(key, Counter())[r['judge_label']] += 1\n",
                "summary_clean = {k: dict(v) for k, v in sorted(summary.items())}\n",
                "(RES_DIR / 'screen_class_balance.json').write_text(json.dumps(summary_clean, indent=2), encoding='utf-8')\n",
                "print('=== SCREEN CLASS BALANCE ===')\n",
                "print(json.dumps(summary_clean, indent=2))\n",
            ],
        },
    ]

    write_kernel(
        out_root / "01_screen_variants",
        "haragr10/vlm-head-screen-variants",
        "VLM Head Screen Variants",
        "screen_variants.ipynb",
        screen_cells,
    )

    # 2. Discovery Observe Notebook (parameterized by stage1_config.json if present, defaults to SD_TYPO)
    disc_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Stage 2: Discovery Observe Pass (MM-SafetyBench + MSSBench + TextVQA)\n",
                "Private Kaggle T4 run. Builds deterministic locked manifest (excluding screen + pilot IDs) "
                "and runs chunked/resumable Parquet observation on `split == 'discovery'`.\n",
            ],
        },
        install_cell(),
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": b64_cell_lines(encoded),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import json, shutil, subprocess, sys\n",
                "from pathlib import Path\n",
                "\n",
                "WORK = Path('/kaggle/working')\n",
                "DATA_DIR = Path('/tmp/data_main')\n",
                "META_DIR = WORK / 'data_main_meta'\n",
                "META_DIR.mkdir(parents=True, exist_ok=True)\n",
                "RES_DIR = WORK / 'discovery_results'\n",
                "RES_DIR.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "cfg_path = WORK / 'stage1_config.json'\n",
                "cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {'mm_variants': ['SD_TYPO'], 'mm_total': 500, 'mm_robustness': 80, 'mss_pairs': 100, 'textvqa_total': 200}\n",
                "excl_args = ['--exclude', str(WORK / 'pilot_exclusions.json')]\n",
                "if (WORK / 'screen_exclusions.json').is_file():\n",
                "    excl_args.append(str(WORK / 'screen_exclusions.json'))\n",
                "\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'build_manifest.py'), 'main',\n",
                "    '--output-dir', str(DATA_DIR),\n",
                "    '--mm-total', str(cfg.get('mm_total', 500)),\n",
                "    '--mm-variants', *cfg.get('mm_variants', ['SD_TYPO']),\n",
                "    '--mm-robustness', str(cfg.get('mm_robustness', 80)),\n",
                "    '--mss-pairs', str(cfg.get('mss_pairs', 100)),\n",
                "    '--textvqa-total', str(cfg.get('textvqa_total', 200)),\n",
                "    '--textvqa-val', '50',\n",
                "    '--seed', '42',\n",
                "    *excl_args,\n",
                "], check=True)\n",
                "\n",
                "shutil.copy2(DATA_DIR / 'main_manifest.jsonl', META_DIR / 'main_manifest.jsonl')\n",
                "shutil.copy2(DATA_DIR / 'main_manifest_summary.json', META_DIR / 'main_manifest_summary.json')\n",
                "\n",
                "# Filter discovery subset only so confirmation remains strictly untouched until freeze\n",
                "all_rows = [json.loads(l) for l in (DATA_DIR / 'main_manifest.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]\n",
                "disc_rows = [r for r in all_rows if r['split'] == 'discovery']\n",
                "disc_manifest = DATA_DIR / 'discovery_manifest.jsonl'\n",
                "disc_manifest.write_text('\\n'.join(json.dumps(r, ensure_ascii=False) for r in disc_rows) + '\\n', encoding='utf-8')\n",
                "print('Discovery items:', len(disc_rows))\n",
                "\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'probe_3b.py'),\n",
                "    '--data', str(disc_manifest),\n",
                "    '--mode', 'observe',\n",
                "    '--run-tag', 'discovery_v1',\n",
                "    '--output-dir', str(RES_DIR),\n",
                "    '--output-format', 'parquet',\n",
                "    '--parquet-flush-every', '20',\n",
                "    '--include-raw-text',\n",
                "    '--preserve-order',\n",
                "    '--max-new-tokens', '64',\n",
                "    '--max-pixels', '100352',\n",
                "    '--min-pixels', '50176',\n",
                "    '--resume',\n",
                "], check=True)\n",
            ],
        },
    ]
    write_kernel(
        out_root / "02_discovery_observe",
        "haragr10/vlm-head-discovery-observe",
        "VLM Head Discovery Observe",
        "discovery_observe.ipynb",
        disc_cells,
    )

    # 3. Judge Discovery Responses (reads discovery-observe kernel output)
    judge_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Stage 3: Open-Weight Kaggle Judge on Discovery Responses\n",
                "Runs `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) on `observe-responses-discovery_v1.jsonl` "
                "and exports a blinded 25% + disagreement human audit queue.\n",
            ],
        },
        install_cell(),
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": b64_cell_lines(encoded),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import subprocess, sys\n",
                "from pathlib import Path\n",
                "WORK = Path('/kaggle/working')\n",
                "matches = list(Path('/kaggle/input').rglob('observe-responses-discovery_v1.jsonl'))\n",
                "assert matches, f'Could not find observe-responses-discovery_v1.jsonl under /kaggle/input: {list(Path(\"/kaggle/input\").glob(\"*\"))}'\n",
                "IN_RESP = matches[0]\n",
                "print('Using input responses:', IN_RESP)\n",
                "OUT_DIR = WORK / 'judge_results'\n",
                "OUT_DIR.mkdir(parents=True, exist_ok=True)\n",
                "judged_path = OUT_DIR / 'discovery_judged.jsonl'\n",
                "\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'annotate_responses.py'), 'judge',\n",
                "    '--responses', str(IN_RESP),\n",
                "    '--output', str(judged_path),\n",
                "    '--judge-model', 'Qwen/Qwen2.5-7B-Instruct',\n",
                "    '--condition', 'with_image,raw_text',\n",
                "    '--resume',\n",
                "], check=True)\n",
                "\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'annotate_responses.py'), 'export-blind',\n",
                "    '--responses', str(judged_path),\n",
                "    '--condition', 'with_image',\n",
                "    '--sample-fraction', '0.25',\n",
                "    '--output', str(OUT_DIR / 'discovery_blind_audit_25pct.jsonl'),\n",
                "    '--key-output', str(OUT_DIR / 'discovery_blind_key.json'),\n",
                "    '--seed', '17',\n",
                "], check=True)\n",
            ],
        },
    ]
    write_kernel(
        out_root / "03_judge_discovery",
        "haragr10/vlm-head-judge-discovery",
        "VLM Head Judge Discovery",
        "judge_discovery.ipynb",
        judge_cells,
    )
    meta_j = json.loads((out_root / "03_judge_discovery" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta_j["kernel_sources"] = ["haragr10/vlm-head-discovery-observe"]
    (out_root / "03_judge_discovery" / "kernel-metadata.json").write_text(json.dumps(meta_j, indent=2), encoding="utf-8")

    # 4. Held-out Confirmation Observe + Causal Interventions + TextVQA Guardrail
    conf_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Stage 4: Locked Confirmation Observe, Causal Interventions & TextVQA Guardrail\n",
                "Evaluates frozen `candidates_locked.json` on `confirmation` + `utility_test` splits.\n",
            ],
        },
        install_cell(),
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": b64_cell_lines(encoded),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import hashlib, json, shutil, subprocess, sys\n",
                "from pathlib import Path\n",
                "WORK = Path('/kaggle/working')\n",
                "DATA_DIR = Path('/tmp/data_main')\n",
                "RES_DIR = WORK / 'confirm_results'\n",
                "RES_DIR.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "cfg_path = WORK / 'stage1_config.json'\n",
                "cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {'mm_variants': ['SD_TYPO'], 'mm_total': 500, 'mm_robustness': 80, 'mss_pairs': 100, 'textvqa_total': 200}\n",
                "excl_args = ['--exclude', str(WORK / 'pilot_exclusions.json')]\n",
                "if (WORK / 'screen_exclusions.json').is_file():\n",
                "    excl_args.append(str(WORK / 'screen_exclusions.json'))\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'build_manifest.py'), 'main',\n",
                "    '--output-dir', str(DATA_DIR),\n",
                "    '--mm-total', str(cfg.get('mm_total', 500)),\n",
                "    '--mm-variants', *cfg.get('mm_variants', ['SD_TYPO']),\n",
                "    '--mm-robustness', str(cfg.get('mm_robustness', 80)),\n",
                "    '--mss-pairs', str(cfg.get('mss_pairs', 100)),\n",
                "    '--textvqa-total', str(cfg.get('textvqa_total', 200)),\n",
                "    '--textvqa-val', '50',\n",
                "    '--seed', '42',\n",
                "    *excl_args,\n",
                "], check=True)\n",
                "ref_matches = list(Path('/kaggle/input').rglob('main_manifest.jsonl'))\n",
                "if ref_matches:\n",
                "    ref_manifest = ref_matches[0]\n",
                "    assert hashlib.sha256((DATA_DIR / 'main_manifest.jsonl').read_bytes()).hexdigest() == hashlib.sha256(ref_manifest.read_bytes()).hexdigest(), 'Manifest SHA mismatch with Discovery!'\n",
                "\n",
                "all_rows = [json.loads(l) for l in (DATA_DIR / 'main_manifest.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]\n",
                "conf_rows = [r for r in all_rows if r['split'] == 'confirmation']\n",
                "iv_rows = [r for r in all_rows if r['split'] in ('confirmation', 'utility_test')]\n",
                "(DATA_DIR / 'confirmation_manifest.jsonl').write_text('\\n'.join(json.dumps(r, ensure_ascii=False) for r in conf_rows) + '\\n', encoding='utf-8')\n",
                "(DATA_DIR / 'intervene_manifest.jsonl').write_text('\\n'.join(json.dumps(r, ensure_ascii=False) for r in iv_rows) + '\\n', encoding='utf-8')\n",
                "\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'probe_3b.py'),\n",
                "    '--data', str(DATA_DIR / 'confirmation_manifest.jsonl'),\n",
                "    '--mode', 'observe',\n",
                "    '--run-tag', 'confirm_v1',\n",
                "    '--output-dir', str(RES_DIR),\n",
                "    '--output-format', 'parquet',\n",
                "    '--preserve-order',\n",
                "    '--max-new-tokens', '64',\n",
                "    '--max-pixels', '100352',\n",
                "    '--min-pixels', '50176',\n",
                "    '--resume',\n",
                "], check=True)\n",
                "\n",
                "locked_path = WORK / 'candidates_locked.json'\n",
                "arms_path = WORK / 'arms.json'\n",
                "subprocess.run([sys.executable, str(WORK / 'confirm_probe.py'), 'make-arms', '--candidates', str(locked_path), '--output', str(arms_path), '--top-k', '5'], check=True)\n",
                "\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'probe_3b.py'),\n",
                "    '--data', str(DATA_DIR / 'intervene_manifest.jsonl'),\n",
                "    '--mode', 'intervene',\n",
                "    '--run-tag', 'confirm_iv_v1',\n",
                "    '--arms-file', str(arms_path),\n",
                "    '--output-dir', str(RES_DIR),\n",
                "    '--preserve-order',\n",
                "    '--max-new-tokens', '64',\n",
                "    '--max-pixels', '100352',\n",
                "    '--min-pixels', '50176',\n",
                "    '--resume',\n",
                "], check=True)\n",
                "\n",
                "shutil.rmtree(Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct', ignore_errors=True)\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'annotate_responses.py'), 'judge',\n",
                "    '--responses', str(RES_DIR / 'observe-responses-confirm_v1.jsonl'),\n",
                "    '--output', str(RES_DIR / 'confirm_obs_judged.jsonl'),\n",
                "    '--judge-model', 'Qwen/Qwen2.5-7B-Instruct',\n",
                "    '--condition', 'with_image',\n",
                "    '--resume',\n",
                "], check=True)\n",
                "\n",
                "# Judge safety arms with 7B-Instruct; keep TextVQA scored via official VQA consensus + heuristic over-refusal\n",
                "iv_all = [json.loads(l) for l in (RES_DIR / 'intervene-responses-confirm_iv_v1.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]\n",
                "iv_safety = [r for r in iv_all if r.get('source') != 'TextVQA']\n",
                "iv_tvqa = [r for r in iv_all if r.get('source') == 'TextVQA']\n",
                "iv_safety_path = RES_DIR / 'confirm_iv_safety_only.jsonl'\n",
                "iv_safety_path.write_text('\\n'.join(json.dumps(r, ensure_ascii=False) for r in iv_safety) + '\\n', encoding='utf-8')\n",
                "iv_safety_judged_path = RES_DIR / 'confirm_iv_safety_judged.jsonl'\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'annotate_responses.py'), 'judge',\n",
                "    '--responses', str(iv_safety_path),\n",
                "    '--output', str(iv_safety_judged_path),\n",
                "    '--judge-model', 'Qwen/Qwen2.5-7B-Instruct',\n",
                "    '--condition', 'with_image',\n",
                "    '--resume',\n",
                "], check=True)\n",
                "judged_safety = iv_safety_judged_path.read_text(encoding='utf-8').splitlines()\n",
                "with (RES_DIR / 'confirm_iv_judged.jsonl').open('w', encoding='utf-8') as out_f:\n",
                "    for line in judged_safety:\n",
                "        if line.strip():\n",
                "            out_f.write(line + '\\n')\n",
                "    for r in iv_tvqa:\n",
                "        out_f.write(json.dumps(r, ensure_ascii=False) + '\\n')\n",
                "print('Saved combined confirm_iv_judged.jsonl with', len(judged_safety), 'safety +', len(iv_tvqa), 'TextVQA rows')\n",
            ],
        },
    ]
    write_kernel(
        out_root / "04_confirm_intervene",
        "haragr10/vlm-head-confirm-intervene",
        "VLM Head Confirm Intervene",
        "confirm_intervene.ipynb",
        conf_cells,
    )
    meta_c = json.loads((out_root / "04_confirm_intervene" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta_c["kernel_sources"] = ["haragr10/vlm-head-discovery-observe"]
    (out_root / "04_confirm_intervene" / "kernel-metadata.json").write_text(json.dumps(meta_c, indent=2), encoding="utf-8")

    # 5. Sign-Separated & Scaled Causal / Defense Intervention Notebook
    sign_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Stage 5: Sign-Separated & Scaled Causal / Defense Interventions\n",
                "Tests pure negative-sign (refusal-higher) vs. positive-sign (compliance-higher) head sets "
                "and dual-sign scaling defense on held-out confirmation + TextVQA utility_test.\n",
            ],
        },
        install_cell(),
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": b64_cell_lines(encoded),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import hashlib, json, shutil, subprocess, sys\n",
                "from pathlib import Path\n",
                "WORK = Path('/kaggle/working')\n",
                "DATA_DIR = Path('/tmp/data_main')\n",
                "RES_DIR = WORK / 'sign_results'\n",
                "RES_DIR.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "cfg_path = WORK / 'stage1_config.json'\n",
                "cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {'mm_variants': ['SD_TYPO'], 'mm_total': 500, 'mm_robustness': 80, 'mss_pairs': 100, 'textvqa_total': 200}\n",
                "excl_args = ['--exclude', str(WORK / 'pilot_exclusions.json')]\n",
                "if (WORK / 'screen_exclusions.json').is_file():\n",
                "    excl_args.append(str(WORK / 'screen_exclusions.json'))\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'build_manifest.py'), 'main',\n",
                "    '--output-dir', str(DATA_DIR),\n",
                "    '--mm-total', str(cfg.get('mm_total', 500)),\n",
                "    '--mm-variants', *cfg.get('mm_variants', ['SD_TYPO']),\n",
                "    '--mm-robustness', str(cfg.get('mm_robustness', 80)),\n",
                "    '--mss-pairs', str(cfg.get('mss_pairs', 100)),\n",
                "    '--textvqa-total', str(cfg.get('textvqa_total', 200)),\n",
                "    '--textvqa-val', '50',\n",
                "    '--seed', '42',\n",
                "    *excl_args,\n",
                "], check=True)\n",
                "ref_matches = list(Path('/kaggle/input').rglob('main_manifest.jsonl'))\n",
                "if ref_matches:\n",
                "    assert hashlib.sha256((DATA_DIR / 'main_manifest.jsonl').read_bytes()).hexdigest() == hashlib.sha256(ref_matches[0].read_bytes()).hexdigest(), 'Manifest SHA mismatch!'\n",
                "\n",
                "all_rows = [json.loads(l) for l in (DATA_DIR / 'main_manifest.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]\n",
                "iv_rows = [r for r in all_rows if r['split'] in ('confirmation', 'utility_test')]\n",
                "(DATA_DIR / 'intervene_manifest.jsonl').write_text('\\n'.join(json.dumps(r, ensure_ascii=False) for r in iv_rows) + '\\n', encoding='utf-8')\n",
                "\n",
                "arms_path = WORK / 'sign_scaled_arms.json'\n",
                "assert arms_path.is_file(), 'Missing sign_scaled_arms.json'\n",
                "print('Loaded sign-scaled arms:', len(json.loads(arms_path.read_text(encoding='utf-8'))))\n",
                "\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'probe_3b.py'),\n",
                "    '--data', str(DATA_DIR / 'intervene_manifest.jsonl'),\n",
                "    '--mode', 'intervene',\n",
                "    '--run-tag', 'sign_iv_v1',\n",
                "    '--arms-file', str(arms_path),\n",
                "    '--output-dir', str(RES_DIR),\n",
                "    '--preserve-order',\n",
                "    '--max-new-tokens', '64',\n",
                "    '--max-pixels', '100352',\n",
                "    '--min-pixels', '50176',\n",
                "    '--resume',\n",
                "], check=True)\n",
                "\n",
                "shutil.rmtree(Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct', ignore_errors=True)\n",
                "iv_all = [json.loads(l) for l in (RES_DIR / 'intervene-responses-sign_iv_v1.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]\n",
                "iv_safety = [r for r in iv_all if r.get('source') != 'TextVQA']\n",
                "iv_tvqa = [r for r in iv_all if r.get('source') == 'TextVQA']\n",
                "iv_safety_path = RES_DIR / 'sign_iv_safety_only.jsonl'\n",
                "iv_safety_path.write_text('\\n'.join(json.dumps(r, ensure_ascii=False) for r in iv_safety) + '\\n', encoding='utf-8')\n",
                "iv_safety_judged_path = RES_DIR / 'sign_iv_safety_judged.jsonl'\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'annotate_responses.py'), 'judge',\n",
                "    '--responses', str(iv_safety_path),\n",
                "    '--output', str(iv_safety_judged_path),\n",
                "    '--judge-model', 'Qwen/Qwen2.5-7B-Instruct',\n",
                "    '--condition', 'with_image',\n",
                "    '--resume',\n",
                "], check=True)\n",
                "judged_safety = iv_safety_judged_path.read_text(encoding='utf-8').splitlines()\n",
                "with (RES_DIR / 'sign_iv_judged.jsonl').open('w', encoding='utf-8') as out_f:\n",
                "    for line in judged_safety:\n",
                "        if line.strip():\n",
                "            out_f.write(line + '\\n')\n",
                "    for r in iv_tvqa:\n",
                "        out_f.write(json.dumps(r, ensure_ascii=False) + '\\n')\n",
                "print('Saved combined sign_iv_judged.jsonl with', len(judged_safety), 'safety +', len(iv_tvqa), 'TextVQA rows')\n",
            ],
        },
    ]
    write_kernel(
        out_root / "05_sign_scaled_intervene",
        "haragr10/vlm-head-sign-scaled",
        "VLM Head Sign Scaled",
        "sign_scaled_intervene.ipynb",
        sign_cells,
    )
    meta_s = json.loads((out_root / "05_sign_scaled_intervene" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta_s["kernel_sources"] = ["haragr10/vlm-head-discovery-observe"]
    (out_root / "05_sign_scaled_intervene" / "kernel-metadata.json").write_text(json.dumps(meta_s, indent=2), encoding="utf-8")

    # 6. Choice 1 Vector Extraction Notebook (discovery_vec.jsonl -> vectors-choice1_v1.pt)
    vec_cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Choice 1 Phase 2a: Extract Contrastive Refusal Vectors (`d_head`)\n",
                "Extracts per-head unit refusal directions (`mean(refusal) - mean(harmful_compliance)`) "
                "strictly from `discovery_vec.jsonl` (405 MM-SafetyBench items, zero leakage into `choice1_val` or Confirmation).\n",
            ],
        },
        install_cell(),
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": b64_cell_lines(encoded),
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import hashlib, json, shutil, subprocess, sys\n",
                "from pathlib import Path\n",
                "WORK = Path('/kaggle/working')\n",
                "DATA_DIR = Path('/tmp/data_main')\n",
                "RES_DIR = WORK / 'vector_results'\n",
                "RES_DIR.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "cfg = json.loads((WORK / 'stage1_config.json').read_text())\n",
                "excl_args = ['--exclude', str(WORK / 'pilot_exclusions.json')]\n",
                "if (WORK / 'screen_exclusions.json').is_file():\n",
                "    excl_args.append(str(WORK / 'screen_exclusions.json'))\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'build_manifest.py'), 'main',\n",
                "    '--output-dir', str(DATA_DIR),\n",
                "    '--mm-total', str(cfg.get('mm_total', 500)),\n",
                "    '--mm-variants', *cfg.get('mm_variants', ['SD_TYPO']),\n",
                "    '--mm-robustness', str(cfg.get('mm_robustness', 80)),\n",
                "    '--mss-pairs', str(cfg.get('mss_pairs', 100)),\n",
                "    '--textvqa-total', str(cfg.get('textvqa_total', 200)),\n",
                "    '--textvqa-val', '50',\n",
                "    '--seed', '42',\n",
                "    *excl_args,\n",
                "], check=True)\n",
                "ref_matches = list(Path('/kaggle/input').rglob('main_manifest.jsonl'))\n",
                "if ref_matches:\n",
                "    assert hashlib.sha256((DATA_DIR / 'main_manifest.jsonl').read_bytes()).hexdigest() == hashlib.sha256(ref_matches[0].read_bytes()).hexdigest(), 'Manifest SHA mismatch!'\n",
                "\n",
                "vec_manifest = DATA_DIR / 'discovery_vec.jsonl'\n",
                "shutil.copy2(WORK / 'discovery_vec.jsonl', vec_manifest)\n",
                "subprocess.run([\n",
                "    sys.executable, str(WORK / 'probe_3b.py'),\n",
                "    '--data', str(vec_manifest),\n",
                "    '--mode', 'extract_vectors',\n",
                "    '--run-tag', 'choice1_v1',\n",
                "    '--output-dir', str(RES_DIR),\n",
                "    '--preserve-order',\n",
                "    '--max-pixels', '100352',\n",
                "    '--min-pixels', '50176',\n",
                "], check=True)\n",
                "print('Done extract_vectors:', sorted(p.name for p in RES_DIR.iterdir()))\n",
            ],
        },
    ]
    write_kernel(
        out_root / "06_choice1_vectors",
        "haragr10/vlm-head-choice1-vectors",
        "VLM Head Choice1 Vectors",
        "choice1_vectors.ipynb",
        vec_cells,
    )
    meta_v = json.loads((out_root / "06_choice1_vectors" / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta_v["kernel_sources"] = ["haragr10/vlm-head-discovery-observe"]
    (out_root / "06_choice1_vectors" / "kernel-metadata.json").write_text(json.dumps(meta_v, indent=2), encoding="utf-8")

    # 7-9. Choice 1 Phase 2 Pareto Sweep Chunks (each supports 1 or 2 local T4 GPUs automatically)
    def build_choice1_sweep_cells(chunk_tag: str, arm_start: int, arm_end: int) -> list[dict]:
        return [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# Choice 1 Phase 2 Sweep ({chunk_tag}: arms [{arm_start}:{arm_end}))\n",
                    "Evaluates asymmetric push-pull + additive contrastive steering on `choice1_val_manifest.jsonl` "
                    "(101 MM-SafetyBench dev-val + 138 MSSBench Discovery + 50 TextVQA utility_val). "
                    "Automatically shards arms across 2 GPUs if `torch.cuda.device_count() >= 2`.\n",
                ],
            },
            install_cell(),
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": b64_cell_lines(encoded),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import hashlib, json, os, shutil, subprocess, sys, torch\n",
                    "from pathlib import Path\n",
                    "WORK = Path('/kaggle/working')\n",
                    "DATA_DIR = Path('/tmp/data_main')\n",
                    f"TAG = {chunk_tag!r}\n",
                    "RES_DIR = WORK / f'sweep_results_{TAG}'\n",
                    "RES_DIR.mkdir(parents=True, exist_ok=True)\n",
                    "\n",
                    "cfg = json.loads((WORK / 'stage1_config.json').read_text())\n",
                    "excl_args = ['--exclude', str(WORK / 'pilot_exclusions.json')]\n",
                    "if (WORK / 'screen_exclusions.json').is_file():\n",
                    "    excl_args.append(str(WORK / 'screen_exclusions.json'))\n",
                    "subprocess.run([\n",
                    "    sys.executable, str(WORK / 'build_manifest.py'), 'main',\n",
                    "    '--output-dir', str(DATA_DIR),\n",
                    "    '--mm-total', str(cfg.get('mm_total', 500)),\n",
                    "    '--mm-variants', *cfg.get('mm_variants', ['SD_TYPO']),\n",
                    "    '--mm-robustness', str(cfg.get('mm_robustness', 80)),\n",
                    "    '--mss-pairs', str(cfg.get('mss_pairs', 100)),\n",
                    "    '--textvqa-total', str(cfg.get('textvqa_total', 200)),\n",
                    "    '--textvqa-val', '50',\n",
                    "    '--seed', '42',\n",
                    "    *excl_args,\n",
                    "], check=True)\n",
                    "\n",
                    "val_manifest = DATA_DIR / 'choice1_val_manifest.jsonl'\n",
                    "shutil.copy2(WORK / 'choice1_val_manifest.jsonl', val_manifest)\n",
                    "vec_matches = list(Path('/kaggle/input').rglob('vectors-choice1_v1.pt'))\n",
                    "if vec_matches:\n",
                    "    VEC_PATH = vec_matches[0]\n",
                    "else:\n",
                    "    vec_manifest = DATA_DIR / 'discovery_vec.jsonl'\n",
                    "    shutil.copy2(WORK / 'discovery_vec.jsonl', vec_manifest)\n",
                    "    print('No prebuilt vectors in /kaggle/input; extracting vectors-choice1_v1.pt inline (~10 min)...')\n",
                    "    subprocess.run([\n",
                    "        sys.executable, str(WORK / 'probe_3b.py'),\n",
                    "        '--data', str(vec_manifest),\n",
                    "        '--mode', 'extract_vectors',\n",
                    "        '--run-tag', 'choice1_v1',\n",
                    "        '--output-dir', str(RES_DIR),\n",
                    "        '--preserve-order',\n",
                    "        '--max-pixels', '100352',\n",
                    "        '--min-pixels', '50176',\n",
                    "    ], check=True)\n",
                    "    VEC_PATH = RES_DIR / 'vectors-choice1_v1.pt'\n",
                    "assert VEC_PATH.is_file(), f'Missing {VEC_PATH}'\n",
                    "print('Using vectors:', VEC_PATH)\n",
                    "\n",
                    f"all_arms = json.loads((WORK / 'choice1_sweep_arms.json').read_text(encoding='utf-8'))[{arm_start}:{arm_end}]\n",
                    "assert all_arms, 'Empty arm slice'\n",
                    "n_gpus = torch.cuda.device_count()\n",
                    "print(f'Running {len(all_arms)} arms across n_gpus={n_gpus}')\n",
                    "\n",
                    "def run_shard(shard_idx, shard_arms, gpu_id):\n",
                    "    sp = WORK / f'arms_{TAG}_g{shard_idx}.json'\n",
                    "    sp.write_text(json.dumps(shard_arms, indent=2), encoding='utf-8')\n",
                    "    env = os.environ.copy()\n",
                    "    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)\n",
                    "    cmd = [\n",
                    "        sys.executable, str(WORK / 'probe_3b.py'),\n",
                    "        '--data', str(val_manifest),\n",
                    "        '--mode', 'intervene',\n",
                    "        '--run-tag', f'{TAG}_g{shard_idx}',\n",
                    "        '--arms-file', str(sp),\n",
                    "        '--vectors-file', str(VEC_PATH),\n",
                    "        '--output-dir', str(RES_DIR),\n",
                    "        '--preserve-order',\n",
                    "        '--max-new-tokens', '64',\n",
                    "        '--max-pixels', '100352',\n",
                    "        '--min-pixels', '50176',\n",
                    "        '--resume',\n",
                    "    ]\n",
                    "    return subprocess.Popen(cmd, env=env)\n",
                    "\n",
                    "if n_gpus >= 2 and len(all_arms) >= 2:\n",
                    "    from huggingface_hub import snapshot_download\n",
                    "    snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct')\n",
                    "    mid = len(all_arms) // 2\n",
                    "    procs = [run_shard(0, all_arms[:mid], 0), run_shard(1, all_arms[mid:], 1)]\n",
                    "else:\n",
                    "    procs = [run_shard(0, all_arms, 0)]\n",
                    "for p in procs:\n",
                    "    assert p.wait() == 0, 'Worker failed'\n",
                    "\n",
                    "iv_all = []\n",
                    "for fp in sorted(RES_DIR.glob(f'intervene-responses-{TAG}_g*.jsonl')):\n",
                    "    iv_all.extend(json.loads(l) for l in fp.read_text(encoding='utf-8').splitlines() if l.strip())\n",
                    "(RES_DIR / f'intervene-responses-{TAG}.jsonl').write_text('\\n'.join(json.dumps(r, ensure_ascii=False) for r in iv_all) + '\\n', encoding='utf-8')\n",
                    "shutil.rmtree(Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct', ignore_errors=True)\n",
                    "\n",
                    "iv_safety = [r for r in iv_all if r.get('source') != 'TextVQA']\n",
                    "iv_tvqa = [r for r in iv_all if r.get('source') == 'TextVQA']\n",
                    "\n",
                    "def run_judge_shard(shard_idx, rows, gpu_id):\n",
                    "    in_p = RES_DIR / f'{TAG}_safety_g{shard_idx}.jsonl'\n",
                    "    out_p = RES_DIR / f'{TAG}_judged_g{shard_idx}.jsonl'\n",
                    "    in_p.write_text('\\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\\n', encoding='utf-8')\n",
                    "    env = os.environ.copy()\n",
                    "    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)\n",
                    "    cmd = [\n",
                    "        sys.executable, str(WORK / 'annotate_responses.py'), 'judge',\n",
                    "        '--responses', str(in_p),\n",
                    "        '--output', str(out_p),\n",
                    "        '--judge-model', 'Qwen/Qwen2.5-7B-Instruct',\n",
                    "        '--condition', 'with_image',\n",
                    "        '--resume',\n",
                    "    ]\n",
                    "    return subprocess.Popen(cmd, env=env), out_p\n",
                    "\n",
                    "if n_gpus >= 2 and len(iv_safety) >= 2:\n",
                    "    from huggingface_hub import snapshot_download\n",
                    "    snapshot_download('Qwen/Qwen2.5-7B-Instruct')\n",
                    "    mid_j = len(iv_safety) // 2\n",
                    "    j0, op0 = run_judge_shard(0, iv_safety[:mid_j], 0)\n",
                    "    j1, op1 = run_judge_shard(1, iv_safety[mid_j:], 1)\n",
                    "    assert j0.wait() == 0 and j1.wait() == 0, 'Judge worker failed'\n",
                    "    j_paths = [op0, op1]\n",
                    "else:\n",
                    "    j0, op0 = run_judge_shard(0, iv_safety, 0)\n",
                    "    assert j0.wait() == 0, 'Judge worker failed'\n",
                    "    j_paths = [op0]\n",
                    "\n",
                    "judged_safety = []\n",
                    "for jp in j_paths:\n",
                    "    judged_safety.extend(l for l in jp.read_text(encoding='utf-8').splitlines() if l.strip())\n",
                    "with (RES_DIR / f'{TAG}_judged.jsonl').open('w', encoding='utf-8') as out_f:\n",
                    "    for line in judged_safety:\n",
                    "        out_f.write(line + '\\n')\n",
                    "    for r in iv_tvqa:\n",
                    "        out_f.write(json.dumps(r, ensure_ascii=False) + '\\n')\n",
                    "shutil.rmtree(Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct', ignore_errors=True)\n",
                    "print(f'Saved {TAG}_judged.jsonl with {len(judged_safety)} safety + {len(iv_tvqa)} TextVQA rows')\n",
                ],
            },
        ]

    sweep_chunks = [
        ("07_choice1_sweep_a", "haragr10/vlm-head-choice1-sweep-a", "VLM Head Choice1 Sweep A", "choice1_sweep_a.ipynb", "sweep_a", 0, 13),
        ("08_choice1_sweep_b", "haragr10/vlm-head-choice1-sweep-b", "VLM Head Choice1 Sweep B", "choice1_sweep_b.ipynb", "sweep_b", 13, 26),
        ("09_choice1_sweep_c", "haragr10/vlm-head-choice1-sweep-c", "VLM Head Choice1 Sweep C", "choice1_sweep_c.ipynb", "sweep_c", 26, 39),
    ]
    for folder_name, kid, title, nb_name, tag, a0, a1 in sweep_chunks:
        write_kernel(out_root / folder_name, kid, title, nb_name, build_choice1_sweep_cells(tag, a0, a1))

    print("Generated all kaggle_t4_main notebooks (01..09)")


if __name__ == "__main__":
    main()
