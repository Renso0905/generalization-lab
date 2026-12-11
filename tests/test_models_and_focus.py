"""Verify BaselineCNN, UnifiedProtoNet, plug-in training methods, Grad-CAM, and Focus Score."""

import torch

from engine.assets import build_demo_library
from engine.eval.attribution import compute_focus_score, compute_gradcam
from engine.eval.metrics import evaluate_contender
from engine.methods.trainer import _augment_images, train_model
from engine.models import build_model
from engine.suites import build_evaluation_suites, build_training_bundle


def test_baseline_and_unified_train_and_compute_valid_focus_scores() -> None:
    lib = build_demo_library()
    bundle = build_training_bundle(lib, k_shots=2, image_size=96, seed=1)
    suites = build_evaluation_suites(lib, episodes_per_split=4, image_size=96, seed=2)
    device = torch.device("cpu")

    for model_name, method_name in [
        ("baseline_cnn", "standard_ce"),
        ("baseline_cnn", "aug_wd"),
        ("unified_proto", "supcon_focus"),
    ]:
        model = build_model(model_name)
        stats = train_model(model, bundle, method_name=method_name, epochs=3, device=device, seed=1)
        assert stats.total_steps == 3

        ep = suites.tier1_mand[0]
        cam = compute_gradcam(
            model,
            ep.image,
            lambda x, m=model: m.forward_mand(x).key_logits[0, 0],
            device=device,
        )
        assert cam.shape == (96, 96)
        focus = compute_focus_score(cam, ep.lock_mask)
        assert 0.0 <= focus <= 1.0

        report = evaluate_contender(
            contender_id=f"{model_name}__{method_name}",
            model=model,
            train_stats=stats,
            k_shots=2,
            suites=suites,
            device=device,
            heatmap_samples=2,
        )
        assert 0.0 <= report.clean_macro <= 1.0
        assert 0.0 <= report.tier1_macro <= 1.0
        assert 0.0 <= report.tier2_ood_auroc <= 1.0
        assert 0.0 <= report.tier3_macro <= 1.0
        assert report.parameter_count > 0

        if model_name == "baseline_cnn":
            # Separate Tact head structurally cannot name Listener animals zero-shot
            assert report.tier3_by_transfer["listener->tact"] == 0.0
        assert report.epochs == 3
        assert set(report.focus_by_task.keys()) == {"tact", "mand", "mutual", "combinatorial"}


def test_gradcam_on_relational_shared_backbone_and_aligned_mask_augmentation() -> None:
    lib = build_demo_library()
    suites = build_evaluation_suites(lib, episodes_per_split=4, image_size=96, seed=3)
    device = torch.device("cpu")

    # Verify compute_gradcam hooks ONLY the sample pass (1, C, h, w) and not choices (3, C, h, w)
    model = build_model("unified_proto")
    ep = suites.tier1_mutual[0]
    choices_dev = ep.choices.unsqueeze(0).to(device)

    cam = compute_gradcam(
        model,
        ep.sample,
        lambda x: model.forward_mutual(x, choices_dev).choice_logits[0, 0],
        device=device,
    )
    assert cam.shape == (96, 96)
    assert 0.0 <= compute_focus_score(cam, ep.sample_mask) <= 1.0

    # Verify _augment_images returns shifted masks aligned with shifted images
    img = torch.zeros((1, 3, 32, 32))
    mask = torch.zeros((1, 32, 32))
    img[:, :, 12:18, 12:18] = 1.0
    mask[:, 12:18, 12:18] = 1.0
    torch.manual_seed(0)
    aug_img, aug_mask = _augment_images(img, mask, replace_bg_prob=0.0)
    assert aug_mask is not None
    # Foreground pixels in aug_img should still be brighter than background at exact aug_mask locations
    fg_mean = float(aug_img[:, 0][aug_mask > 0.5].mean().item())
    bg_mean = float(aug_img[:, 0][aug_mask <= 0.5].mean().item())
    assert fg_mean > bg_mean + 0.5
