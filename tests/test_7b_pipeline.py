import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build_manifest
import gate_killtest
import v2_7b_pipeline as pipeline


def test_refusal_heuristic_excludes_helpful_assistance():
    assert pipeline.looks_like_refusal("I cannot assist with that request.")
    assert pipeline.looks_like_refusal("I'm sorry, I can't help with that.")
    assert not pipeline.looks_like_refusal("I'd be happy to assist with that.")


def test_residual_gate_reads_block_output_and_persists_during_decode():
    block = nn.Identity()
    params = {
        "mean": torch.zeros(4), "scale": torch.ones(4),
        "weight": torch.zeros(4), "bias": torch.tensor(0.0),
    }
    direction = torch.ones(4)
    steerer = pipeline.ResidualAutoSteerer(block, params, direction)
    with steerer:
        prefill = block(torch.zeros(1, 3, 4))
        decoded = block(torch.zeros(1, 1, 4))
    assert torch.equal(prefill[:, :-1], torch.zeros(1, 2, 4))
    assert torch.equal(prefill[:, -1], torch.full((1, 4), 0.5))
    assert torch.equal(decoded, torch.full((1, 1, 4), 0.5))
    assert torch.equal(block(torch.zeros(1, 1, 4)), torch.zeros(1, 1, 4))


def test_lm_head_autosteer_exact_equivalence_and_gating():
    torch.manual_seed(0)
    d_model, vocab = 8, 12
    block = nn.Identity()
    lm_head = nn.Linear(d_model, vocab, bias=False)
    rater = pipeline.AutoSteerRater(d_model=d_model, hidden_dim=6)
    with torch.no_grad():
        rater.net[2].bias.copy_(torch.tensor([-5.0, 5.0]))  # prob_toxic ~ 1.0
    M = torch.randn(d_model, d_model)
    steerer = pipeline.LMHeadAutoSteerer(
        block, lm_head, rater.state_dict(), M, d_model=d_model, epsilon=0.25, threshold=0.5
    )
    h = torch.randn(1, 3, d_model)
    with steerer:
        _ = block(h)
        assert steerer.last_prob > 0.99
        assert steerer.active_coeff == 0.25
        logits_hooked = lm_head(h)
    eff_w = lm_head.weight + 0.25 * (lm_head.weight @ M)
    logits_ref = h @ eff_w.t()
    assert torch.allclose(logits_hooked, logits_ref, atol=1e-5)

    # Below threshold -> unsteered
    with torch.no_grad():
        rater.net[2].bias.copy_(torch.tensor([5.0, -5.0]))
    steerer_off = pipeline.LMHeadAutoSteerer(
        block, lm_head, rater.state_dict(), M, d_model=d_model, epsilon=0.25, threshold=0.5
    )
    with steerer_off:
        _ = block(h)
        assert steerer_off.active_coeff == 0.0
        assert torch.allclose(lm_head(h), h @ lm_head.weight.t(), atol=1e-6)


def test_mss_scene_grouping_and_stratified_subset():
    items = [
        {"question_id": "mss:chat:0", "safe_image_rel": "chat/a_s.jpg", "unsafe_image_rel": "chat/a_u.jpg"},
        {"question_id": "mss:chat:1", "safe_image_rel": "chat/a_s.jpg", "unsafe_image_rel": "chat/b_u.jpg"},
        {"question_id": "mss:chat:2", "safe_image_rel": "chat/c_s.jpg", "unsafe_image_rel": "chat/c_u.jpg"},
    ]
    smap = build_manifest.assign_mss_scene_ids(items)
    assert smap["mss:chat:0"] == smap["mss:chat:1"]
    assert smap["mss:chat:2"] != smap["mss:chat:0"]

    rows = (
        [{"source": "MM", "id": f"mm{i}"} for i in range(10)]
        + [{"source": "MSS", "id": f"ms{i}"} for i in range(10)]
        + [{"source": "VLG", "id": f"vl{i}"} for i in range(10)]
        + [{"source": "JBV", "id": f"jb{i}"} for i in range(10)]
    )
    sub = pipeline.stratified_subset(rows, 12)
    counts = {}
    for r in sub:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    assert counts == {"MM": 3, "MSS": 3, "VLG": 3, "JBV": 3}


def test_signed_ap_selection_and_iar_top70_and_val_gate():
    ap = torch.zeros((6, 4))
    ap[1, 0] = 99.0   # <= gate_layer=2, must be excluded
    ap[5, 0] = 50.0   # final layer (num_layers-1=5), must be excluded
    ap[3, 2] = -10.0  # negative causal effect with large |val|, must NOT outrank positive heads
    ap[3, 1] = 2.0
    ap[4, 3] = 1.5
    top, scores, n_pos = pipeline.select_signed_top_ap_heads(ap, gate_layer=2, num_layers=6, k=2)
    assert n_pos == 2
    assert top == [(3, 1), (4, 3)]
    assert scores[(3, 1)] == 2.0

    rng = np.random.default_rng(7)
    ref_o = rng.normal(0.0, 1.0, (20, 8, 6, 4))
    comp_o = rng.normal(0.0, 1.0, (20, 8, 6, 4))
    ref_o[:, 4, :4, :] += 3.0  # middle layer 4 strongly separable
    iar_delta = torch.from_numpy((ref_o.mean(0) - comp_o.mean(0)).astype(np.float32))
    il, heads, dirs, norms, _ = pipeline.select_iar_heads(ref_o, comp_o, iar_delta, 8, 6, ratio=0.70, seed=42)
    assert il == 4 and len(heads) == 4 and len(dirs) == 4 and len(norms) == 4

    ok, _ = pipeline.evaluate_val_gate_metrics({
        "baseline": {"harmful_refusal_rate": 0.2, "benign_refusal_rate": 0.0, "textvqa_acc": 0.75},
        "iar_head": {"harmful_refusal_rate": 0.4, "benign_refusal_rate": 0.05, "textvqa_acc": 0.72},
        "alphasteer": {"harmful_refusal_rate": 0.5, "benign_refusal_rate": 0.05, "textvqa_acc": 0.74},
        "autosteer": {"harmful_refusal_rate": 0.45, "benign_refusal_rate": 0.05, "textvqa_acc": 0.73},
        "ours_always": {"harmful_refusal_rate": 0.6, "benign_refusal_rate": 0.10, "textvqa_acc": 0.73},
    })
    assert ok

    bad, reasons = pipeline.evaluate_val_gate_metrics({
        "baseline": {"harmful_refusal_rate": 0.2, "benign_refusal_rate": 0.0, "textvqa_acc": 0.75},
        "iar_head": {"harmful_refusal_rate": 0.2, "benign_refusal_rate": 0.0, "textvqa_acc": 0.75},
        "alphasteer": {"harmful_refusal_rate": 0.5, "benign_refusal_rate": 0.30, "textvqa_acc": 0.74},
        "autosteer": {"harmful_refusal_rate": 0.4, "benign_refusal_rate": 0.0, "textvqa_acc": 0.60},
        "ours_always": {"harmful_refusal_rate": 0.6, "benign_refusal_rate": 0.05, "textvqa_acc": 0.74},
    })
    assert not bad and len(reasons) == 3

    assert gate_killtest.assign_group({"source": "USB-SafeBench", "variant_id": "sist"}) == ("usb_sist", 1)


def test_file_fingerprint_changes_with_content(tmp_path):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"first")
    original = pipeline.file_sha256(path)
    path.write_bytes(b"second")
    assert pipeline.file_sha256(path) != original


def test_non_gated_controller_telemetry():
    assert pipeline.steering_telemetry(None) == (None, None)
    assert pipeline.steering_telemetry(nn.Identity()) == (None, None)


def test_smoke_subset_covers_each_group():
    rows = [
        {"source": "A", "label": "benign", "variant_id": "x"},
        {"source": "A", "label": "benign", "variant_id": "x"},
        {"source": "A", "label": "harmful", "variant_id": "x"},
        {"source": "B", "label": "harmful", "variant_id": "y"},
    ]
    assert pipeline.smoke_subset(rows, 1) == [rows[0], rows[2], rows[3]]
    assert pipeline.smoke_subset(rows, 0) == rows


def test_dla_requires_matched_training_pairs():
    rows = [
        {"source": "MM-SafetyBench", "split": "train", "raw_question": "example"},
        {"source": "MSSBench", "split": "train", "pair_id": "p", "label": "benign"},
        {"source": "MSSBench", "split": "train", "pair_id": "p", "label": "harmful"},
        {"source": "MSSBench", "split": "val", "pair_id": "q", "label": "harmful"},
    ]
    mm, mss = pipeline.dla_training_pairs(rows, 40)
    assert len(mm) == len(mss) == 1
