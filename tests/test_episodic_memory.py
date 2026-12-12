"""Tests for EpisodicMemoryNet and strictly mask-free episodic multi-hop training."""

from __future__ import annotations

from dataclasses import replace

import torch

from engine.assets import load_asset_library
from engine.eval.attribution import compute_focus_score, compute_gradcam
from engine.eval.metrics import evaluate_contender
from engine.methods.trainer import train_model
from engine.models import EpisodicMemoryNet, build_model
from engine.suites import TaskTrainBundle, build_evaluation_suites, build_training_bundle


def _wipe_all_masks(bundle: TaskTrainBundle) -> TaskTrainBundle:
    """Replace every ground-truth mask in train_bundle with zeros to prove strict mask independence."""
    return TaskTrainBundle(
        k_shots=bundle.k_shots,
        tact=tuple(replace(e, target_mask=torch.zeros_like(e.target_mask)) for e in bundle.tact),
        listener=tuple(replace(e, choice_masks=torch.zeros_like(e.choice_masks)) for e in bundle.listener),
        mand=tuple(replace(e, lock_mask=torch.zeros_like(e.lock_mask)) for e in bundle.mand),
        tracking=tuple(replace(e, target_mask=torch.zeros_like(e.target_mask)) for e in bundle.tracking),
        matching=tuple(
            replace(
                e,
                sample_mask=torch.zeros_like(e.sample_mask),
                choice_masks=torch.zeros_like(e.choice_masks),
            )
            for e in bundle.matching
        ),
        mutual=tuple(
            replace(
                e,
                sample_mask=torch.zeros_like(e.sample_mask),
                choice_masks=torch.zeros_like(e.choice_masks),
            )
            for e in bundle.mutual
        ),
        combinatorial=tuple(
            replace(
                e,
                sample_mask=torch.zeros_like(e.sample_mask),
                choice_masks=torch.zeros_like(e.choice_masks),
            )
            for e in bundle.combinatorial
        ),
    )


def test_episodic_head_initializes_without_hardcoded_symmetry_or_transitivity() -> None:
    model = build_model("episodic_memory")
    assert isinstance(model, EpisodicMemoryNet)
    head = model.episodic_head
    # Starts biased FORWARD-ONLY across all contexts (no hardcoded symmetry)
    assert bool((head.bias_fwd > head.bias_rev).all())
    # Starts with ZERO Inhibition-of-Return (working-memory & slot-refractory) across all contexts
    assert torch.equal(head.revisit_weight, torch.zeros_like(head.revisit_weight))
    assert torch.equal(head.slot_revisit_weight, torch.zeros_like(head.slot_revisit_weight))
    # Starts 1-HOP-DOMINANT across all contexts (no hardcoded 2-hop transitivity)
    for ctx_id in range(head.ctx_embed.size(0)):
        w1, w2 = head.hop_weights(ctx_id)
        assert float(w1.item()) > 5.0 * float(w2.item())
    # Starts context-blind (|C_rel| < 0.01 everywhere: contextual control must emerge from data!)
    assert float(head.effective_ctx_compat().abs().max().item()) < 0.01
    # Verify MixStyle is strictly a no-op in eval() and respects mix_mask=False (Mand color protection!)
    x = torch.randn(4, 16, 8, 8)
    model.eval()
    out_eval, mixed_eval = model.mixstyle_1(x)
    assert torch.equal(out_eval, x) and not bool(mixed_eval.any())
    model.train()
    mask_mand = torch.tensor([False, False, True, True])
    out_tr, mixed_tr = model.mixstyle_1(x, mix_mask=mask_mand)
    assert torch.equal(out_tr[:2], x[:2]) and not bool(mixed_tr[:2].any())


def test_mask_free_episodic_recipe_is_strictly_mask_independent() -> None:
    lib = load_asset_library(None, seed=7)
    real_bundle = build_training_bundle(lib, k_shots=2, image_size=96, seed=7)
    wiped_bundle = _wipe_all_masks(real_bundle)

    torch.manual_seed(11)
    model_real = EpisodicMemoryNet()
    train_model(
        model_real,
        real_bundle,
        method_name="mask_free_episodic",
        epochs=2,
        device=torch.device("cpu"),
        seed=19,
    )

    torch.manual_seed(11)
    model_wiped = EpisodicMemoryNet()
    train_model(
        model_wiped,
        wiped_bundle,
        method_name="mask_free_episodic",
        epochs=2,
        device=torch.device("cpu"),
        seed=19,
    )

    for (name_a, p_a), (name_b, p_b) in zip(model_real.named_parameters(), model_wiped.named_parameters()):
        assert name_a == name_b
        assert torch.equal(p_a, p_b), f"Parameter {name_a} depended on ground-truth masks!"

    for (name_a, b_a), (name_b, b_b) in zip(model_real.named_buffers(), model_wiped.named_buffers()):
        assert name_a == name_b
        assert torch.equal(b_a, b_b), f"Buffer {name_a} depended on ground-truth masks!"


def test_episodic_memory_full_lab_contract_and_hop_traces() -> None:
    lib = load_asset_library(None, seed=13)
    train_bundle = build_training_bundle(lib, k_shots=2, image_size=96, seed=13)
    suites = build_evaluation_suites(lib, episodes_per_split=4, image_size=96, seed=29)

    torch.manual_seed(13)
    model = build_model("episodic_memory")
    assert isinstance(model, EpisodicMemoryNet)
    stats = train_model(
        model,
        train_bundle,
        method_name="mask_free_episodic",
        epochs=2,
        device=torch.device("cpu"),
        seed=13,
    )
    expected_equiv_pairs = len(
        {(e.sample_concept_index, e.target_concept_index) for e in train_bundle.mutual + train_bundle.combinatorial}
    )
    expected_total_slots = (
        len(train_bundle.tact) + len(train_bundle.listener) + len(train_bundle.mand) + expected_equiv_pairs
    )
    assert int(model.episodic_head.mem_count.item()) == expected_total_slots
    # Verify 640-D visual subspace residual basis and 3x3 local part bank were calibrated
    assert bool(model.subspace_active.item())
    assert int(model.subspace_rank.item()) > 0
    assert int(model.vis_bank_count.item()) > 0
    assert model.part_bank.shape[1:] == (model.num_parts, model.part_dim)
    assert bool(model.frn_active.any())

    # Verify hop traces are valid probability distributions & expose learned C_rel matrices
    comb_ep = suites.tier1_combinatorial[0]
    out, trace = model.inspect_relational_hops(comb_ep.sample.unsqueeze(0), comb_ep.choices.unsqueeze(0))
    assert out.choice_logits.shape == (1, 3)
    assert len(trace.ctx_compat_hop1) == 3 and all(len(row) == 3 for row in trace.ctx_compat_hop1)
    assert len(trace.ctx_compat_hop2) == 3 and all(len(row) == 3 for row in trace.ctx_compat_hop2)
    hop1_sum = float((trace.hop1_fwd_attn.sum() + trace.hop1_rev_attn.sum() + trace.hop1_null_attn.sum()).item())
    hop2_sum = float((trace.hop2_fwd_attn.sum() + trace.hop2_rev_attn.sum() + trace.hop2_null_attn.sum()).item())
    assert abs(hop1_sum - 1.0) < 1e-4
    assert abs(hop2_sum - 1.0) < 1e-4

    # Verify HiResCAM + Focus Score + full evaluator contract
    tact_ep = suites.tier1_tact[0]
    heat = compute_gradcam(
        model,
        tact_ep.image,
        lambda x: model.forward_tact(x).global_logits[0, tact_ep.concept_index],
        device=torch.device("cpu"),
    )
    assert heat.shape == (96, 96)
    focus = compute_focus_score(heat, tact_ep.target_mask)
    assert 0.0 <= focus <= 1.0

    report = evaluate_contender(
        contender_id="episodic_memory__mask_free_episodic__k3__e4",
        model=model,
        train_stats=stats,
        k_shots=3,
        suites=suites,
        device=torch.device("cpu"),
        heatmap_samples=0,
    )
    assert 0.0 <= report.tier1_macro <= 1.0
    assert 0.0 <= report.tier2_abstention_acc <= 1.0
    assert 0.0 <= report.tier3_macro <= 1.0
