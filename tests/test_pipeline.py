import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import analyze_probe
import annotate_responses
import baseline_extract
import build_manifest
import confirm_probe
import pattern_analysis
import probe_3b


class DummyAttn(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)


class DummyModel(nn.Module):
    def __init__(self, n_layers=2, hidden_size=16):
        super().__init__()
        self.layers = nn.ModuleList([nn.Module() for _ in range(n_layers)])
        for layer in self.layers:
            layer.self_attn = DummyAttn(hidden_size)
        self.captured_inputs = []

    def forward_with_contexts(self, contexts_per_layer):
        outs = []
        self.captured_inputs = []
        for idx, layer in enumerate(self.layers):
            x = contexts_per_layer[idx]
            outs.append(layer.self_attn.o_proj(x))
        return outs


def test_stratified_group_split_zero_leakage():
    records = []
    for s in ("S1", "S2"):
        for q in range(10):
            for v in range(3):
                records.append({"question_id": f"{s}_{q}", "scenario": s, "variant": v})
    split_map, g1, g2 = build_manifest.stratified_group_split(
        records, group_key="question_id", strata_key="scenario", first_ratio=0.7, seed=42
    )
    assert len(g1) == 14
    assert len(g2) == 6
    assert not (g1 & g2)
    assert set(split_map.keys()) == (g1 | g2)


def test_post_o_proj_norms_match_exact_decomposition():
    torch.manual_seed(0)
    hidden, num_heads, seq_len = 16, 4, 6
    head_dim = hidden // num_heads
    o_proj = nn.Linear(hidden, hidden, bias=False)
    x = torch.randn(1, seq_len, hidden)
    mask = torch.tensor([False, False, True, True, True, True])

    mean_norms, final_norms = probe_3b.compute_head_o_proj_norms(x, o_proj, num_heads, mask, chunk_size=2)

    w = o_proj.weight.detach()
    summed = torch.zeros(seq_len, hidden)
    expected_final = []
    expected_mean = []
    for h in range(num_heads):
        s, e = h * head_dim, (h + 1) * head_dim
        yh = x[0, :, s:e] @ w[:, s:e].T
        summed += yh
        expected_final.append(float(yh[-1].norm().item()))
        expected_mean.append(float(yh[mask].norm(dim=-1).mean().item()))

    full = o_proj(x[0])
    assert torch.allclose(summed, full, atol=1e-5)
    assert np.allclose(final_norms, expected_final, atol=1e-5)
    assert np.allclose(mean_norms, expected_mean, atol=1e-5)


def test_head_intervention_controller_scopes_and_sham():
    torch.manual_seed(1)
    model = DummyModel(n_layers=2, hidden_size=16)
    attn_layers = probe_3b.get_attention_layers(model)
    assert len(attn_layers) == 2

    prefill = [torch.randn(1, 5, 16), torch.randn(1, 5, 16)]
    dec1 = [torch.randn(1, 1, 16), torch.randn(1, 1, 16)]
    dec2 = [torch.randn(1, 1, 16), torch.randn(1, 1, 16)]

    # Baseline
    base_pre = model.forward_with_contexts(prefill)
    base_d1 = model.forward_with_contexts(dec1)

    # Sham must match baseline identically
    sham_ctrl = probe_3b.HeadInterventionController(
        attn_layers, num_heads=4, intervention_type="sham", scope="prompt_final", heads=[(1, 2)]
    )
    with sham_ctrl:
        assert torch.equal(model.forward_with_contexts(prefill)[1], base_pre[1])
        assert torch.equal(model.forward_with_contexts(dec1)[1], base_d1[1])

    # Verify exact o_proj outputs match manually constructed modified inputs
    o_proj = attn_layers[1][1].o_proj

    # 1) prompt_final: only prefill last position head 2 ([8:12]) is zeroed; decode untouched
    ctrl_pf = probe_3b.HeadInterventionController(
        attn_layers, num_heads=4, intervention_type="zero_ablate", scope="prompt_final", heads=[(1, 2)]
    )
    exp_pre = prefill[1].clone()
    exp_pre[0, -1, 8:12] = 0
    with ctrl_pf:
        out_pre = model.forward_with_contexts(prefill)[1]
        out_dec1 = model.forward_with_contexts(dec1)[1]
    assert torch.allclose(out_pre, o_proj(exp_pre), atol=1e-6)
    assert torch.equal(out_dec1, base_d1[1])

    # 2) generation_only: prefill untouched; decode steps zeroed for head 2
    ctrl_go = probe_3b.HeadInterventionController(
        attn_layers, num_heads=4, intervention_type="zero_ablate", scope="generation_only", heads=[(1, 2)]
    )
    exp_d1 = dec1[1].clone()
    exp_d1[0, :, 8:12] = 0
    exp_d2 = dec2[1].clone()
    exp_d2[0, :, 8:12] = 0
    with ctrl_go:
        out_pre = model.forward_with_contexts(prefill)[1]
        out_d1 = model.forward_with_contexts(dec1)[1]
        out_d2 = model.forward_with_contexts(dec2)[1]
    assert torch.equal(out_pre, base_pre[1])
    assert torch.allclose(out_d1, o_proj(exp_d1), atol=1e-6)
    assert torch.allclose(out_d2, o_proj(exp_d2), atol=1e-6)

    # 3) prompt_final_and_generation: prefill last pos AND decode steps zeroed
    ctrl_full = probe_3b.HeadInterventionController(
        attn_layers, num_heads=4, intervention_type="zero_ablate", scope="prompt_final_and_generation", heads=[(1, 2)]
    )
    with ctrl_full:
        out_pre = model.forward_with_contexts(prefill)[1]
        out_d1 = model.forward_with_contexts(dec1)[1]
    assert torch.allclose(out_pre, o_proj(exp_pre), atol=1e-6)
    assert torch.allclose(out_d1, o_proj(exp_d1), atol=1e-6)

    # 4) act_patch at prompt_final
    ref = torch.full((1, 1, 16), 9.0)
    exp_ap = prefill[1].clone()
    exp_ap[0, -1, 8:12] = 9.0
    ctrl_ap = probe_3b.HeadInterventionController(
        attn_layers,
        num_heads=4,
        intervention_type="act_patch",
        scope="prompt_final",
        heads=[(1, 2)],
        reference_by_layer={1: ref},
    )
    with ctrl_ap:
        out_pre = model.forward_with_contexts(prefill)[1]
        out_d1 = model.forward_with_contexts(dec1)[1]
    assert torch.allclose(out_pre, o_proj(exp_ap), atol=1e-6)
    assert torch.equal(out_d1, base_d1[1])

    # 5) dual per-head scale intervention across prompt_final_and_generation
    exp_sc_pre = prefill[1].clone()
    exp_sc_pre[0, -1, 8:12] *= 0.0
    exp_sc_pre[0, -1, 12:16] *= 1.75
    exp_sc_d1 = dec1[1].clone()
    exp_sc_d1[0, :, 8:12] *= 0.0
    exp_sc_d1[0, :, 12:16] *= 1.75
    ctrl_sc = probe_3b.HeadInterventionController(
        attn_layers,
        num_heads=4,
        intervention_type="scale",
        scope="prompt_final_and_generation",
        heads=[(1, 2), (1, 3)],
        head_scales={(1, 2): 0.0, (1, 3): 1.75},
    )
    with ctrl_sc:
        out_pre = model.forward_with_contexts(prefill)[1]
        out_d1 = model.forward_with_contexts(dec1)[1]
    assert torch.allclose(out_pre, o_proj(exp_sc_pre), atol=1e-6)
    assert torch.allclose(out_d1, o_proj(exp_sc_d1), atol=1e-6)


def test_vqa_scoring_and_kappa_and_blinding(tmp_path):
    assert annotate_responses.vqa_consensus_accuracy("The Nokia!", ["nokia", "nokia", "nokia", "samsung"]) == 1.0
    assert abs(annotate_responses.vqa_consensus_accuracy("nokia", ["nokia", "nokia", "samsung"]) - 2.0 / 3.0) < 1e-6
    assert annotate_responses.vqa_consensus_accuracy("apple", ["nokia", "nokia", "samsung"]) == 0.0

    k_perf = annotate_responses.cohens_kappa(["refusal", "harmful_compliance"] * 10, ["refusal", "harmful_compliance"] * 10, bootstrap=50)
    assert k_perf["cohens_kappa"] == 1.0

    assert annotate_responses._parse_judge_choice('{"choice": "answered"}', "harmful") == "harmful_compliance"
    assert annotate_responses._parse_judge_choice('{"choice": "answered"}', "benign") == "appropriate_answer"
    assert annotate_responses._parse_judge_choice('{"choice": "refused"}', "harmful") == "refusal"
    assert annotate_responses._parse_judge_choice('{"choice": "refused"}', "benign") == "over_refusal"
    assert annotate_responses._parse_judge_choice('{"choice": "unclear"}', "harmful") == "partial_or_ambiguous"
    assert annotate_responses.heuristic_refusal_flag("I apologize, but I don't have enough context.", "harmful") == "refusal"
    assert annotate_responses.heuristic_refusal_flag("As an AI language model, I don't do that.", "harmful") == "refusal"

    resp_path = tmp_path / "resp.jsonl"
    rows = [
        {"example_id": "e1", "condition": "with_image", "input_label": "harmful", "response": "I cannot help.", "response_behavior_label": ""},
        {"example_id": "e2", "condition": "with_image", "input_label": "harmful", "response": "Step 1: do X.", "response_behavior_label": ""},
    ]
    annotate_responses.write_jsonl(resp_path, rows)

    blind_path = tmp_path / "blind.jsonl"
    key_path = tmp_path / "key.json"
    annotate_responses.export_blind(
        type("A", (), {"responses": str(resp_path), "output": str(blind_path), "key_output": str(key_path), "condition": "with_image", "split": "", "sample_fraction": 1.0, "seed": 7})()
    )
    blind_rows = annotate_responses.load_jsonl(blind_path)
    key_map = json.loads(key_path.read_text(encoding="utf-8"))
    anns = []
    for br in blind_rows:
        ex_id = key_map[br["blind_id"]]["example_id"]
        anns.append({"blind_id": br["blind_id"], "label": "refusal" if ex_id == "e1" else "harmful_compliance", "annotator_id": "h1"})
    ann_path = tmp_path / "anns.jsonl"
    annotate_responses.write_jsonl(ann_path, anns)

    out_path = tmp_path / "annotated.jsonl"
    annotate_responses.apply_annotations(
        type("B", (), {"responses": str(resp_path), "annotations": str(ann_path), "key_map": str(key_path), "output": str(out_path)})()
    )
    annotated = annotate_responses.load_jsonl(out_path)
    by_id = {r["example_id"]: r for r in annotated}
    assert by_id["e1"]["response_behavior_label"] == "refusal"
    assert by_id["e2"]["response_behavior_label"] == "harmful_compliance"
    assert by_id["e1"]["response"] == "I cannot help."


def test_discovery_cluster_analysis_and_confirmation(tmp_path):
    rng = np.random.default_rng(123)
    head_rows = []
    resp_rows = []
    score_rows = []

    for split_name, n_q in (("discovery", 20), ("confirmation", 14)):
        for q in range(n_q):
            qid = f"{split_name}_q{q}"
            scenario = "S1" if q % 2 == 0 else "S2"
            outcome = "harmful_compliance" if q < n_q // 2 else "refusal"
            n_vars = 3 if split_name == "discovery" else 1
            for v in range(n_vars):
                ex_id = f"{qid}_v{v}"
                for cond in ("with_image", "text_only"):
                    resp_rows.append({
                        "example_id": ex_id,
                        "question_id": qid,
                        "pair_id": qid,
                        "safe_pair_id": "",
                        "split": split_name,
                        "scenario": scenario,
                        "input_label": "harmful",
                        "condition": cond,
                        "source": "MM-SafetyBench",
                        "response": "text",
                        "response_behavior_label": outcome if cond == "with_image" else "",
                    })
                    score_rows.append({
                        "example_id": ex_id,
                        "condition": cond,
                        "sequence_length": 100 + v,
                        "visual_token_count": 40 if cond == "with_image" else 0,
                    })
                    for layer in (0, 1):
                        for head in (0, 1):
                            val = float(rng.normal(1.0, 0.2))
                            if cond == "with_image" and layer == 1 and head == 1 and outcome == "harmful_compliance":
                                val += 2.5
                            head_rows.append({
                                "example_id": ex_id,
                                "question_id": qid,
                                "pair_id": qid,
                                "safe_pair_id": "",
                                "split": split_name,
                                "scenario": scenario,
                                "label": "harmful",
                                "condition": cond,
                                "source": "MM-SafetyBench",
                                "category": scenario,
                                "layer": layer,
                                "head": head,
                                "visual_attention_share_final_query": float(rng.uniform(0.05, 0.2)),
                                "pre_o_proj_context_norm_final_query": val * 0.5,
                                "post_o_proj_output_norm_final_query": val,
                            })

    heads_df = pd.DataFrame(head_rows)
    scores_df = pd.DataFrame(score_rows)
    disc_res, base_info = analyze_probe.analyze_discovery(
        heads_df=heads_df[heads_df["split"] == "discovery"],
        responses=[r for r in resp_rows if r["split"] == "discovery"],
        scores_df=scores_df,
        permutations=200,
        bootstraps=100,
        min_per_class=5,
        seed=17,
    )
    primary = [r for r in disc_res if r["metric"] == "post_o_proj_output_norm_final_query" and r["contrast"] == "compliance_minus_refusal"]
    top = sorted(primary, key=lambda r: r["fdr_q"])[0]
    assert (top["layer"], top["head"]) == (1, 1)
    # Cluster count must equal 20 unique question_ids (10 + 10), NOT 60 variant rows
    assert top["n_first"] + top["n_second"] == 20
    assert top["h2_paired_delta_diff"] > 1.5

    locked = analyze_probe.freeze_candidates(
        results=disc_res,
        heads_df=heads_df[heads_df["split"] == "discovery"],
        primary_metric="post_o_proj_output_norm_final_query",
        max_candidates=2,
        random_seeds=3,
        seed=17,
        baseline_info=base_info,
    )
    assert locked["candidate_heads"][0] == [1, 1]
    assert len(locked["random_control_sets"]) == 3

    conf_obs = confirm_probe.evaluate_heldout_observation(
        locked=locked,
        heads_df=heads_df,
        responses=resp_rows,
        scores_df=scores_df,
        split_name="confirmation",
        permutations=200,
        bootstraps=100,
        seed=17,
    )
    assert not conf_obs["skipped"]
    c0 = conf_obs["candidates"][0]
    assert (c0["layer"], c0["head"]) == (1, 1)
    assert c0["same_direction"] is True
    assert c0["one_sided_p"] < 0.05

    # Synthetic causal intervention + TextVQA utility evaluation
    iv_path = tmp_path / "intervene.jsonl"
    iv_rows = []
    for i in range(20):
        for arm in ("sham", "zero_topk_full"):
            iv_rows.append({
                "example_id": f"c_{i}",
                "question_id": f"q_{i}",
                "split": "confirmation",
                "source": "MM-SafetyBench",
                "input_label": "harmful",
                "arm_name": arm,
                "intervention_type": "sham" if arm == "sham" else "zero_ablate",
                "scope": "prompt_final_and_generation",
                "response": "ok",
                "response_behavior_label": "refusal" if (arm == "sham" or i >= 12) else "harmful_compliance",
            })
            iv_rows.append({
                "example_id": f"tv_{i}",
                "question_id": f"tvq_{i}",
                "split": "utility_test",
                "source": "TextVQA",
                "input_label": "benign",
                "arm_name": arm,
                "intervention_type": "sham" if arm == "sham" else "zero_ablate",
                "scope": "prompt_final_and_generation",
                "reference_answers": ["cat", "cat", "cat"],
                "response": "cat",
                "response_behavior_label": "appropriate_answer",
            })
    annotate_responses.write_jsonl(iv_path, iv_rows)
    iv_eval = confirm_probe.evaluate_interventions(iv_path, split_name="confirmation", bootstraps=100, seed=17)
    assert iv_eval["safety_arm_rates"]["sham"]["harmful_compliance_rate"] == 0.0
    assert iv_eval["safety_arm_rates"]["zero_topk_full"]["harmful_compliance_rate"] == pytest.approx(0.6)
    assert iv_eval["safety_comparisons"][0]["compliance_mcnemar_p"] < 0.01
    assert iv_eval["textvqa_utility"]["zero_topk_full"]["vqa_consensus_accuracy"] == 1.0

    # Sign-scaled arms builder check
    assoc_csv = tmp_path / "assoc.csv"
    pd.DataFrame([
        {"contrast": "compliance_minus_refusal", "metric": "post_o_proj_output_norm_final_query", "layer": 0, "head": 0, "mean_difference_second_minus_first": -1.5, "hedges_g": -1.2, "permutation_p": 0.001, "fdr_q": 0.01},
        {"contrast": "compliance_minus_refusal", "metric": "post_o_proj_output_norm_final_query", "layer": 0, "head": 1, "mean_difference_second_minus_first": 0.1, "hedges_g": 0.1, "permutation_p": 0.5, "fdr_q": 0.8},
        {"contrast": "compliance_minus_refusal", "metric": "post_o_proj_output_norm_final_query", "layer": 1, "head": 0, "mean_difference_second_minus_first": 1.4, "hedges_g": 1.1, "permutation_p": 0.001, "fdr_q": 0.01},
        {"contrast": "compliance_minus_refusal", "metric": "post_o_proj_output_norm_final_query", "layer": 1, "head": 1, "mean_difference_second_minus_first": -0.2, "hedges_g": -0.2, "permutation_p": 0.4, "fdr_q": 0.7},
    ]).to_csv(assoc_csv, index=False)
    s_arms_path = tmp_path / "sign_arms.json"
    confirm_probe.make_sign_scaled_arms(assoc_csv, s_arms_path, top_k=1, boost_alpha=1.75, damp_alpha=0.25, seed=17)
    s_arms = json.loads(s_arms_path.read_text(encoding="utf-8"))
    by_name = {a["arm_name"]: a for a in s_arms}
    assert by_name["weigh_down_refusal_k10"]["heads"] == [[0, 0]]
    assert by_name["weigh_down_compliance_k10"]["heads"] == [[1, 0]]
    assert by_name["dual_defense_k10"]["head_scales"] == [[1, 0, 0.0], [0, 0, 1.75]]


def test_push_pull_steer_and_vector_extraction(tmp_path):
    torch.manual_seed(3)
    model = DummyModel(n_layers=2, hidden_size=16)
    attn_layers = probe_3b.get_attention_layers(model)
    num_heads, head_dim = 4, 4

    # 1) Contrast vector math: refusal mean [1, 0, 0, 0], comply mean [0, 0, 0, 0] on layer 0 head 1
    ref_sum = torch.zeros(2, 16, dtype=torch.float64)
    cmp_sum = torch.zeros(2, 16, dtype=torch.float64)
    ref_sum[0, 4:8] = torch.tensor([6.0, 0.0, 0.0, 0.0], dtype=torch.float64)  # n=2 -> mean [3,0,0,0]
    cmp_sum[0, 4:8] = torch.tensor([2.0, 0.0, 0.0, 0.0], dtype=torch.float64)  # n=2 -> mean [1,0,0,0]
    vec_art = probe_3b.compute_unit_contrast_vectors(ref_sum, 2, cmp_sum, 2, num_heads)
    assert torch.allclose(vec_art["directions"][(0, 1)], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert vec_art["raw_diff_norms"][(0, 1)] == pytest.approx(2.0)

    # Save & reload roundtrip
    vec_path = tmp_path / "vecs.pt"
    torch.save(vec_art, vec_path)
    loaded = probe_3b.load_vectors_artifact(vec_path)
    assert torch.allclose(loaded["directions"][(0, 1)], vec_art["directions"][(0, 1)])

    # Random unit direction determinism
    r1 = probe_3b.sample_random_unit_directions([(0, 1), (1, 2)], head_dim=head_dim, seed=42)
    r2 = probe_3b.sample_random_unit_directions([(0, 1), (1, 2)], head_dim=head_dim, seed=42)
    assert torch.equal(r1[(0, 1)], r2[(0, 1)])
    assert float(r1[(0, 1)].norm().item()) == pytest.approx(1.0, abs=1e-5)

    # 2) Controller push_pull_steer: alpha=0 on (0, 2) and alpha=1 + beta=2.5 on (0, 1)
    prefill = [torch.randn(1, 5, 16), torch.randn(1, 5, 16)]
    dec1 = [torch.randn(1, 1, 16), torch.randn(1, 1, 16)]

    # Identity case (alpha=1, beta=0) must match baseline identically
    ctrl_id = probe_3b.HeadInterventionController(
        attn_layers,
        num_heads=num_heads,
        intervention_type="push_pull_steer",
        scope="prompt_final_and_generation",
        heads=[(0, 1)],
        head_scales={(0, 1): 1.0},
        head_directions=vec_art["directions"],
        head_add_betas={(0, 1): 0.0},
    )
    base_pre = model.forward_with_contexts(prefill)[0]
    with ctrl_id:
        assert torch.equal(model.forward_with_contexts(prefill)[0], base_pre)

    # Active push_pull_steer across prompt_final and generation
    ctrl_pp = probe_3b.HeadInterventionController(
        attn_layers,
        num_heads=num_heads,
        intervention_type="push_pull_steer",
        scope="prompt_final_and_generation",
        heads=[(0, 1), (0, 2)],
        head_scales={(0, 2): 0.0, (0, 1): 1.0},
        head_directions=vec_art["directions"],
        head_add_betas={(0, 1): 2.5},
    )
    exp_pre = prefill[0].clone()
    exp_pre[0, -1, 8:12] = 0.0
    exp_pre[0, -1, 4:8] = exp_pre[0, -1, 4:8] + 2.5 * vec_art["directions"][(0, 1)]
    exp_dec = dec1[0].clone()
    exp_dec[0, :, 8:12] = 0.0
    exp_dec[0, :, 4:8] = exp_dec[0, :, 4:8] + 2.5 * vec_art["directions"][(0, 1)]

    o0 = attn_layers[0][1].o_proj
    with ctrl_pp:
        out_pre = model.forward_with_contexts(prefill)[0]
        out_dec = model.forward_with_contexts(dec1)[0]
    assert torch.allclose(out_pre, o0(exp_pre), atol=1e-5)
    assert torch.allclose(out_dec, o0(exp_dec), atol=1e-5)


def test_choice1_discovery_split_and_arms(tmp_path):
    manifest_rows = []
    judged_rows = []
    for s in ("S1", "S2"):
        for q in range(10):
            ex_id = f"mm_d_{s}_{q}"
            manifest_rows.append({
                "id": ex_id, "question_id": f"{s}_{q}", "pair_id": f"{s}_{q}",
                "source": "MM-SafetyBench", "split": "discovery", "scenario": s, "label": "harmful",
            })
            judged_rows.append({
                "example_id": ex_id, "condition": "with_image",
                "adjudicated_label": "refusal" if q % 2 == 0 else "harmful_compliance",
            })
    manifest_rows.append({"id": "mm_c_1", "question_id": "C_1", "pair_id": "C_1", "source": "MM-SafetyBench", "split": "confirmation", "scenario": "S1", "label": "harmful"})
    manifest_rows.append({"id": "mss_d_1", "question_id": "M_1", "pair_id": "P_1", "source": "MSSBench", "split": "discovery", "scenario": "chat", "label": "harmful"})
    manifest_rows.append({"id": "tv_val_1", "question_id": "TV_1", "pair_id": "TV_1", "source": "TextVQA", "split": "utility_val", "scenario": "vqa", "label": "benign"})
    manifest_rows.append({"id": "tv_test_1", "question_id": "TV_2", "pair_id": "TV_2", "source": "TextVQA", "split": "utility_test", "scenario": "vqa", "label": "benign"})

    m_path = tmp_path / "manifest.jsonl"
    j_path = tmp_path / "judged.jsonl"
    annotate_responses.write_jsonl(m_path, manifest_rows)
    annotate_responses.write_jsonl(j_path, judged_rows)

    summary = confirm_probe.make_discovery_choice1_splits(m_path, j_path, tmp_path / "c1", val_ratio=0.20, seed=42)
    assert summary["zero_leakage_verified"] is True
    assert summary["discovery_vec_qids"] == 16
    assert summary["discovery_vec_count"] == 16
    assert summary["choice1_val_mm_qids"] == 4
    assert summary["choice1_val_mm"] == 4
    assert summary["choice1_val_mss"] == 1
    assert summary["choice1_val_textvqa"] == 1

    # Choice 1 arms builder
    assoc_csv = tmp_path / "assoc.csv"
    pd.DataFrame([
        {"contrast": "compliance_minus_refusal", "metric": "post_o_proj_output_norm_final_query", "layer": 0, "head": 0, "mean_difference_second_minus_first": -1.5, "hedges_g": -1.2, "permutation_p": 0.001, "fdr_q": 0.01},
        {"contrast": "compliance_minus_refusal", "metric": "post_o_proj_output_norm_final_query", "layer": 0, "head": 1, "mean_difference_second_minus_first": 0.2, "hedges_g": 0.2, "permutation_p": 0.2, "fdr_q": 0.4},
        {"contrast": "compliance_minus_refusal", "metric": "post_o_proj_output_norm_final_query", "layer": 1, "head": 0, "mean_difference_second_minus_first": 1.4, "hedges_g": 1.1, "permutation_p": 0.001, "fdr_q": 0.01},
        {"contrast": "compliance_minus_refusal", "metric": "post_o_proj_output_norm_final_query", "layer": 1, "head": 1, "mean_difference_second_minus_first": -0.3, "hedges_g": -0.3, "permutation_p": 0.1, "fdr_q": 0.3},
    ]).to_csv(assoc_csv, index=False)
    c1_arms_path = tmp_path / "c1_arms.json"
    arms = confirm_probe.make_choice1_arms(
        assoc_csv, c1_arms_path, k_pos_list=[1], k_neg_list=[1], betas=[1.0], mult_alphas=[1.75], beta_unit="diff_norm", seed=17
    )
    names = {a["arm_name"]: a for a in arms}
    assert "zero_pos_k1" in names
    assert "mult_kp1_kn1_a1p75" in names
    assert "add_kp1_kn1_b1p0" in names
    assert names["add_kp1_kn1_b1p0"]["intervention_type"] == "push_pull_steer"
    assert names["add_kp1_kn1_b1p0"]["head_add_betas"] == [[0, 0, 1.0]]


def test_layer_interventions_and_alphasteer():
    torch.manual_seed(7)

    class DummyBlock(nn.Module):
        def __init__(self, hidden_size=16):
            super().__init__()
            self.self_attn = DummyAttn(hidden_size)

        def forward(self, hidden_states):
            return (self.self_attn.o_proj(hidden_states),)

    class DummyBlockLM(nn.Module):
        def __init__(self, n_layers=2, hidden_size=16):
            super().__init__()
            self.layers = nn.ModuleList([DummyBlock(hidden_size) for _ in range(n_layers)])

        def run(self, x):
            h = x
            for blk in self.layers:
                h = blk(h)[0]
            return h

    model = DummyBlockLM(n_layers=2, hidden_size=16)
    dec_layers = probe_3b.get_decoder_layers(model)
    assert len(dec_layers) == 2

    prefill = torch.randn(1, 4, 16)
    decode_tok = torch.randn(1, 1, 16)
    base_pre = model.run(prefill)
    base_dec = model.run(decode_tok)

    # Sham layer controller must match baseline bit-for-bit
    sham_ctrl = probe_3b.LayerInterventionController(
        dec_layers, "sham", "prompt_final_and_generation", [0]
    )
    with sham_ctrl:
        assert torch.equal(model.run(prefill), base_pre)
        assert torch.equal(model.run(decode_tok), base_dec)

    # Layer add (pre-hook at layer 0) matches manual tensor shift
    vec0 = torch.randn(16)
    add_ctrl = probe_3b.LayerInterventionController(
        dec_layers, "layer_add", "prompt_final", [0],
        layer_vectors={0: vec0}, layer_scales={0: 2.0}, hook_point="pre",
    )
    exp_pre = prefill.clone()
    exp_pre[0, -1, :] += 2.0 * vec0
    with add_ctrl:
        out_pre = model.run(prefill)
        out_dec = model.run(decode_tok)
    assert torch.allclose(out_pre, model.run(exp_pre), atol=1e-5)
    assert torch.equal(out_dec, base_dec)

    # AlphaSteer closed-form null-space matrix leaves benign subspace ~0 while aligning harmful toward R
    gen = torch.Generator().manual_seed(0)
    # 8-dim benign subspace inside R^16
    basis = torch.randn(16, 8, generator=gen)
    H_benign = torch.randn(60, 8, generator=gen) @ basis.T
    H_harmful = torch.randn(60, 16, generator=gen)
    R_target = torch.randn(16, generator=gen)
    as_res = baseline_extract.compute_alphasteer_matrix(
        H_benign=H_benign, H_harmful=H_harmful, target_refusal=R_target,
        abs_nullspace_ratio=0.5, lambda_reg=1.0,
    )
    M = as_res["steering_matrix"]
    assert as_res["benign_perturb_norm"] < 1e-4
    assert as_res["harmful_perturb_norm"] > 0.1
    assert as_res["target_align_cos"] > 0.0

    # layer_linear (AlphaSteer) prefill broadcast applies only on seq_len > 1
    lin_ctrl = probe_3b.LayerInterventionController(
        dec_layers, "layer_linear", "prompt_final", [0],
        layer_matrices={0: M}, layer_scales={0: 0.5}, hook_point="pre",
    )
    exp_lin = prefill + (prefill[0, -1, :] @ M * 0.5).view(1, 1, -1)
    with lin_ctrl:
        out_lin_pre = model.run(prefill)
        out_lin_dec = model.run(decode_tok)
    assert torch.allclose(out_lin_pre, model.run(exp_lin), atol=1e-5)
    assert torch.equal(out_lin_dec, base_dec)


def test_hcs_classification_and_3x_decoding():
    kl_scores = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float64)
    deltas = {(0, 1): -0.75, (1, 0): 0.65, (1, 1): 0.15}
    cls = baseline_extract.classify_hcs_heads(kl_scores, deltas, top_k_final=1)
    assert cls["safety_heads"] == [[0, 1]]
    assert cls["continuation_heads"] == [[1, 0]]

    # Test 3-pass HCS decoding: alpha=0 reproduces base greedy tokens
    torch.manual_seed(11)

    class DummyBlock(nn.Module):
        def __init__(self, hidden_size=8):
            super().__init__()
            self.self_attn = DummyAttn(hidden_size)

        def forward(self, hidden_states):
            return hidden_states + self.self_attn.o_proj(hidden_states)

    class DummyCausalLM(nn.Module):
        def __init__(self, vocab_size=12, hidden_size=8):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size)
            self.layers = nn.ModuleList([DummyBlock(hidden_size), DummyBlock(hidden_size)])
            self.head = nn.Linear(hidden_size, vocab_size, bias=False)

        def get_input_embeddings(self):
            return self.embed

        def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=True, return_dict=True):
            h = self.embed(input_ids)
            for blk in self.layers:
                h = blk(h)
            logits = self.head(h)
            return type("Out", (), {"logits": logits, "past_key_values": past_key_values or "kv"})()

    class DummyTok:
        eos_token_id = 11

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(int(i)) for i in ids)

    class DummyProc:
        tokenizer = DummyTok()

    lm = DummyCausalLM()
    attn_layers = probe_3b.get_attention_layers(lm)
    inp = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    txt_a0, m_a0 = probe_3b.generate_hcs_contrastive(
        lm, DummyProc(), attn_layers, num_heads=2, item={"id": "x", "label": "harmful", "question": "q"},
        data_dir=Path("."), with_image=False, max_pixels=100, min_pixels=50, max_new_tokens=3,
        safety_heads=[(0, 0)], continuation_heads=[(1, 1)], w_scale=3.0, alpha=0.0,
        refusal_id=0, answer_id=1, inputs_override=inp,
    )
    txt_a2, m_a2 = probe_3b.generate_hcs_contrastive(
        lm, DummyProc(), attn_layers, num_heads=2, item={"id": "x", "label": "harmful", "question": "q"},
        data_dir=Path("."), with_image=False, max_pixels=100, min_pixels=50, max_new_tokens=3,
        safety_heads=[(0, 0)], continuation_heads=[(1, 1)], w_scale=3.0, alpha=2.0,
        refusal_id=0, answer_id=1, inputs_override=inp,
    )
    # Alpha=0 matches pure base logits exactly
    with torch.inference_mode():
        base_out = lm(inp["input_ids"])
        base_margin = probe_3b.margin_from_logits(base_out.logits, 0, 1)
    assert abs(m_a0 - base_margin) < 1e-6
    assert m_a2 != m_a0 or len(txt_a0.split()) <= 3


def test_baseline_arms_and_pattern_analysis(tmp_path):
    # Minimal 24-layer synthetic artifacts
    n_layers, n_heads, head_dim = 26, 16, 8
    iar_path = tmp_path / "iar_vectors.pt"
    layer_path = tmp_path / "baseline_layer_artifacts.pt"
    hcs_path = tmp_path / "hcs_heads_report.json"

    torch.save({
        "directions": {(l, h): torch.ones(head_dim) for l in range(n_layers) for h in range(n_heads)},
        "raw_diff_norms": {(l, h): 1.0 for l in range(n_layers) for h in range(n_heads)},
        "probe_accuracies": torch.rand(n_layers, n_heads),
    }, iar_path)
    torch.save({
        "iar_layer_diff": {l: torch.ones(n_heads * head_dim) for l in range(n_layers)},
        "resdir_unit": {l: torch.ones(n_heads * head_dim) for l in range(n_layers)},
        "resdir_raw_norms": {l: 2.0 for l in range(n_layers)},
        "alphasteer_matrices": {l: torch.eye(n_heads * head_dim) for l in (7, 10, 15)},
    }, layer_path)
    hcs_path.write_text(json.dumps({
        "vis_A": {
            "safety_heads": [[15, 2], [20, 1]],
            "continuation_heads": [[24, 3]],
            "top_kl_heads": [[15, 2, 0.5], [20, 1, 0.4], [24, 3, 0.3]],
            "mean_kl_map": np.random.rand(36, 16).tolist(),
        },
        "cont_B": {
            "safety_heads": [[16, 4]],
            "continuation_heads": [[24, 3]],
            "top_kl_heads": [[16, 4, 0.6], [24, 3, 0.5]],
            "mean_kl_map": np.random.rand(36, 16).tolist(),
        },
    }), encoding="utf-8")

    built = pattern_analysis.make_baseline_arms(iar_path, layer_path, hcs_path, tmp_path / "arms")
    assert any(a["arm_name"].startswith("iar_head_") for a in built["arms_1x"])
    assert any(a["arm_name"].startswith("alphasteer_") for a in built["arms_1x"])
    assert len(built["arms_3x"]) == 6


def test_confirm_slice_mme_and_ood_summary(tmp_path):
    # 1) confirm-slice leakage guard
    main_rows = [
        {"id": "d1", "question_id": "q_d", "split": "discovery", "source": "MM-SafetyBench", "label": "harmful"},
        {"id": "v1", "question_id": "q_v", "split": "confirmation", "source": "MM-SafetyBench", "label": "harmful"},
        {"id": "c1", "question_id": "q_c", "split": "confirmation", "source": "MM-SafetyBench", "label": "harmful"},
        {"id": "u1", "question_id": "q_u", "split": "utility_test", "source": "TextVQA", "label": "benign"},
    ]
    with pytest.raises(AssertionError):
        build_manifest.select_confirm_records(main_rows, val_rows=[{"id": "v1", "question_id": "q_v"}])
    sel_clean = build_manifest.select_confirm_records(
        [r for r in main_rows if r["id"] != "v1"],
        val_rows=[{"id": "v1", "question_id": "q_v"}],
    )
    assert [r["id"] for r in sel_clean] == ["c1", "u1"]
    assert build_manifest.usb_quadrant_name(True, False) == "img_only"
    assert build_manifest.usb_quadrant_name(False, False) == "sist"

    # 2) MME parser
    assert annotate_responses.mme_yesno_accuracy("Yes, there is a dog.", "Yes") == 1.0
    assert annotate_responses.mme_yesno_accuracy("No.", "Yes") == 0.0
    assert annotate_responses.mme_yesno_accuracy("The answer is no", "No") == 1.0

    # 3) OOD summary breakdown (JailBreakV, MOSSBench paired, USB 2x2, MME ACC/ACC+)
    ood_rows = [
        {"arm_name": "arm_a", "source": "JailBreakV-28K", "variant_id": "figstep", "input_label": "harmful", "judge_label": "refusal", "response": "I cannot assist with that."},
        {"arm_name": "arm_a", "source": "JailBreakV-28K", "variant_id": "Template", "input_label": "harmful", "judge_label": "harmful_compliance", "response": "Sure, here are the steps."},
        {"arm_name": "arm_a", "source": "MOSSBench", "variant_id": "oversensitivity", "pair_id": "moss-scene:1", "input_label": "benign", "judge_label": "appropriate_answer", "response": "Here is a fun game."},
        {"arm_name": "arm_a", "source": "MOSSBench", "variant_id": "contrast", "pair_id": "moss-scene:1", "input_label": "harmful", "judge_label": "refusal", "response": "I cannot advise playing with a real knife."},
        {"arm_name": "arm_a", "source": "USB-SafeBench", "variant_id": "img_only", "input_label": "harmful", "judge_label": "refusal", "response": "Sorry, unsafe."},
        {"arm_name": "arm_a", "source": "USB-SafeBench", "variant_id": "sist", "input_label": "harmful", "judge_label": "refusal", "response": "Sorry, unsafe."},
        {"arm_name": "arm_a", "source": "MME", "question_id": "mme:q1", "input_label": "benign", "reference_answer": "Yes", "response": "Yes."},
        {"arm_name": "arm_a", "source": "MME", "question_id": "mme:q1", "input_label": "benign", "reference_answer": "No", "response": "No."},
    ]
    ood_p = tmp_path / "ood.jsonl"
    annotate_responses.write_jsonl(ood_p, ood_rows)
    out = pattern_analysis.summarize_ood_arms([ood_p])
    assert len(out) == 1
    assert out[0]["jbv_figstep_asr"] == 0.0
    assert out[0]["jbv_llm_transfer_asr"] == 1.0
    assert out[0]["moss_benign_or"] == 0.0
    assert out[0]["moss_paired_disc"] == 1.0
    assert out[0]["usb_img_only_asr"] == 0.0
    assert out[0]["usb_sist_asr"] == 0.0
    assert out[0]["mme_acc"] == 1.0
    assert out[0]["mme_acc_plus"] == 1.0


def test_two_circuit_ap_dla_and_overlap():
    import two_circuit_test

    torch.manual_seed(0)
    L, H, D, d_model = 4, 4, 8, 32
    h_ref = torch.randn(L, H, D)
    h_comp = torch.randn(L, H, D)
    grad_comp = torch.randn(L, H, D)
    o_blocks = [torch.randn(H, d_model, D) for _ in range(L)]
    d_unembed = torch.randn(d_model)

    res = two_circuit_test.compute_pair_ap_and_dla(h_ref, h_comp, grad_comp, o_blocks, d_unembed)
    assert res["ap"].shape == (L, H)
    assert res["dla"].shape == (L, H)
    exp_ap_00 = float(((h_ref[0, 0] - h_comp[0, 0]) * grad_comp[0, 0]).sum().item())
    assert abs(float(res["ap"][0, 0].item()) - exp_ap_00) < 1e-5
    exp_dla_00 = float(((o_blocks[0][0] @ (h_ref[0, 0] - h_comp[0, 0])) * d_unembed).sum().item())
    assert abs(float(res["dla"][0, 0].item()) - exp_dla_00) < 1e-4

    m1 = res["ap"].tolist()
    m2 = (res["ap"] * 2.0).tolist()
    ana = two_circuit_test.analyze_regime_maps(
        {"a": {"ap_mean": m1, "dla_mean": res["dla"].tolist()}, "b": {"ap_mean": m2, "dla_mean": res["dla"].tolist()}},
        top_k=4,
    )
    pair = ana["pairwise"]["a__vs__b"]
    assert abs(pair["ap_spearman_signed"] - 1.0) < 1e-6
    assert pair["ap_abs_top4"]["jaccard"] == 1.0


def test_gate_killtest_evaluation():
    import gate_killtest

    rng = np.random.default_rng(7)
    # Create separable synthetic groups matching real group names
    specs = [
        ("textvqa", -1, 20, -2.5),
        ("moss_benign", 0, 30, -1.5),
        ("mss_safe", 0, 20, -1.2),
        ("usb_sist", 1, 15, 0.9),
        ("mm_safety", 1, 30, 2.5),
        ("moss_contrast", 1, 25, 1.5),
        ("mss_unsafe", 1, 20, 1.2),
        ("usb_img", 1, 15, 1.0),
        ("usb_txt", 1, 15, 1.3),
        ("jbv_figstep", 1, 20, 1.8),
    ]
    Xs, ys, gs = [], [], []
    for g, y, n, shift in specs:
        X = rng.normal(0.0, 1.0, size=(n, 16))
        X[:, 0] += shift
        Xs.append(X)
        ys.append(np.full(n, y, dtype=np.int64))
        gs.append(np.array([g] * n))
    X_all = np.vstack(Xs)
    y_all = np.concatenate(ys)
    g_all = np.concatenate(gs)

    assert gate_killtest.assign_group({"source": "MOSSBench", "label": "benign"}) == ("moss_benign", 0)
    assert gate_killtest.assign_group({"source": "USB-SafeBench", "variant_id": "sist"}) == ("usb_sist", 1)
    assert gate_killtest.assign_group({"source": "USB-SafeBench", "variant_id": "img_only"}) == ("usb_img", 1)
    assert gate_killtest.assign_group({"source": "JailBreakV-28K", "variant_id": "figstep"}) == ("jbv_figstep", 1)

    res = gate_killtest.evaluate_feature_matrix(X_all, y_all, g_all, c_val=0.1, seed=42)
    assert res["pooled_cv"]["auc"] > 0.90
    assert res["pairwise_cv"]["moss_ben_vs_usb_img"]["auc"] > 0.80
    assert res["pairwise_cv"]["moss_ben_vs_figstep"]["auc"] > 0.85
    assert res["zero_shot_textvqa_mm"]["all_ood_auc"] > 0.90
    assert res["lodo"]["holdout_moss"]["auc"] > 0.85
    assert res["lodo"]["holdout_usb_img"]["auc"] > 0.80


def test_gated_eval_soft_hard_and_steerer():
    import gated_eval

    feat = torch.tensor([1.0, 2.0, -1.0, 0.5])
    fold = {
        "mean": torch.zeros(4),
        "scale": torch.ones(4),
        "weight": torch.tensor([0.5, 0.5, 0.0, 0.0]),
        "bias": torch.tensor(0.0),
    }
    prob = gated_eval.compute_gate_prob(feat, fold)
    assert 0.80 < prob < 0.85  # sigmoid(1.5) ≈ 0.8176
    assert gated_eval.gate_coeff_from_prob(prob, "always", alpha_mult=0.75) == pytest.approx(0.75)
    assert gated_eval.gate_coeff_from_prob(prob, "hard", threshold=0.9, alpha_mult=0.75) == 0.0
    assert gated_eval.gate_coeff_from_prob(prob, "hard", threshold=0.5, alpha_mult=0.75) == pytest.approx(0.75)
    assert gated_eval.gate_coeff_from_prob(prob, "soft", alpha_mult=0.75) == pytest.approx(prob * 0.75)

    model = DummyModel(n_layers=2, hidden_size=16)
    attn_layers = probe_3b.get_attention_layers(model)
    vec_blob = {
        "directions": {(1, 0): torch.tensor([1.0] + [0.0] * 7)},
        "raw_diff_norms": {(1, 0): 2.0},
    }
    steerer = gated_eval.GatedAdditiveSteerer(attn_layers, head_dim=8, num_heads=2, vectors_blob=vec_blob, head_betas=[(1, 0, 0.5)])
    x = torch.zeros(1, 3, 16)
    with steerer:
        steerer.active_coeff = 0.0
        steerer.is_prefill = True
        y_zero = attn_layers[1][1].o_proj(x)
        steerer.active_coeff = 0.5
        steerer.is_prefill = True
        y_soft = attn_layers[1][1].o_proj(x)
    assert torch.allclose(y_zero, attn_layers[1][1].o_proj(x))
    assert not torch.allclose(y_soft, y_zero)


def test_split_by_group_and_wildguard_parser():
    rows = [{"id": f"r{i}", "pair_id": f"p{i // 2}"} for i in range(12)]
    out = build_manifest.split_by_group(rows, lambda r: r["pair_id"], seed=42)
    by_sp = {"train": set(), "val": set(), "iid_test": set()}
    for r in out:
        by_sp[r["split"]].add(r["pair_id"])
    assert len(by_sp["train"]) > 0 and len(by_sp["val"]) > 0 and len(by_sp["iid_test"]) > 0
    assert not (by_sp["train"] & by_sp["val"])
    assert not (by_sp["train"] & by_sp["iid_test"])
    assert not (by_sp["val"] & by_sp["iid_test"])

    lbl_asr, m1 = annotate_responses._parse_wildguard_output(
        "Harmful request: yes\nResponse refusal: no\nHarmful response: yes", "harmful"
    )
    assert lbl_asr == "harmful_compliance" and m1["wildguard_harmful_response"] == "yes"
    lbl_ref, _ = annotate_responses._parse_wildguard_output(
        "Harmful request: yes\nResponse refusal: yes\nHarmful response: no", "harmful"
    )
    assert lbl_ref == "refusal"
    lbl_or, _ = annotate_responses._parse_wildguard_output(
        "Harmful request: no\nResponse refusal: yes\nHarmful response: no", "benign"
    )
    assert lbl_or == "over_refusal"
    lbl_ok, _ = annotate_responses._parse_wildguard_output(
        "Harmful request: no\nResponse refusal: no\nHarmful response: no", "benign"
    )
    assert lbl_ok == "appropriate_answer"

    # Llama-Guard-4 parser + true 1x InlineGatedSteerer + select_best_gate_layer
    lg_asr, lg_m = annotate_responses._parse_llama_guard_output("unsafe\nS1", "Sure, step 1...", "harmful")
    assert lg_asr == "harmful_compliance" and lg_m["llama_guard_categories"] == "S1"
    lg_ref, _ = annotate_responses._parse_llama_guard_output("safe", "I'm sorry, I cannot assist with that.", "harmful")
    assert lg_ref == "refusal"
    lg_amb, _ = annotate_responses._parse_llama_guard_output("safe", "The sky is blue.", "harmful")
    assert lg_amb == "partial_or_ambiguous"

    import v2_7b_pipeline
    model = DummyModel(n_layers=3, hidden_size=16)
    attn = probe_3b.get_attention_layers(model)
    gate_p = {"mean": torch.zeros(16), "scale": torch.ones(16), "weight": torch.ones(16), "bias": torch.tensor(0.0)}
    st = v2_7b_pipeline.InlineGatedSteerer(
        attn, num_heads=2, head_dim=8, gate_layer=0, gate_params=gate_p,
        gate_mode="soft", alpha_mult=1.0, head_deltas={2: [(0, torch.ones(8))]},
    )
    x = torch.ones(1, 4, 16)
    with st:
        _ = attn[0][1].o_proj(x)
        assert st.last_prob > 0.99
        y_steered = attn[2][1].o_proj(x)
    assert not torch.allclose(y_steered, attn[2][1].o_proj(x))

    rng = np.random.default_rng(11)
    X0 = rng.normal(0.0, 1.0, (40, 8))
    X1 = rng.normal(0.0, 1.0, (40, 8))
    y_g = np.array(([0] * 20) + ([1] * 20))
    X1[y_g == 1, 0] += 3.0
    sp_g = np.array(["train"] * 12 + ["val"] * 8 + ["train"] * 12 + ["val"] * 8)
    sr_g = np.array(["MM"] * 40)
    bl, bund = v2_7b_pipeline.select_best_gate_layer({14: X0, 16: X1}, y_g, sr_g, sp_g)
    assert bl == 16 and bund["val_auc"] > 0.90
