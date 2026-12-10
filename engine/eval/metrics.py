"""Comprehensive evaluator for Clean, Tier 1, Tier 2, Tier 3, Focus Score, and Efficiency."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from engine.concepts import ALL_CONCEPT_IDS
from engine.eval.attribution import (
    HeatmapArtifact,
    compute_focus_score,
    compute_gradcam,
    save_cheating_strip_png,
)
from engine.methods.trainer import TrainStats
from engine.models.base import LabModel
from engine.suites import EvaluationSuites
from engine.tasks.base import (
    ListenerEpisode,
    MandEpisode,
    MatchingEpisode,
    TactEpisode,
    TrackingEpisode,
)

TRACKING_PASS_DIST = 0.16  # Normalized L2 distance threshold (~15px on 96x96 frame)


@dataclass(frozen=True)
class ContenderReport:
    """Serializable benchmark report for one (model, method, k_shots) contender."""

    contender_id: str
    model_name: str
    method_name: str
    k_shots: int
    parameter_count: int
    train_steps: int
    train_time_sec: float
    inference_ms_per_sample: float
    clean_macro: float
    tier1_macro: float
    generalization_gap: float
    trap_capture_rate: float
    tier2_abstention_acc: float
    tier2_ood_auroc: float
    tier3_macro: float
    mean_focus_score: float
    mand_lock_focus_score: float
    clean_by_task: dict[str, float]
    tier1_by_task: dict[str, float]
    tier2_by_task: dict[str, float]
    tier3_by_transfer: dict[str, float]
    heatmaps: list[dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _compute_auroc(in_scores: list[float], ood_scores: list[float]) -> float:
    """Exact Mann-Whitney U AUROC (1.0 = perfect novelty separation, 0.5 = random)."""
    if not in_scores or not ood_scores:
        return 0.5
    wins = 0.0
    ties = 0.0
    for ood in ood_scores:
        for ind in in_scores:
            if ood > ind:
                wins += 1.0
            elif ood == ind:
                ties += 0.5
    return (wins + ties) / float(len(in_scores) * len(ood_scores))


@torch.no_grad()
def _eval_tact(
    model: LabModel, eps: tuple[TactEpisode, ...], device: torch.device
) -> tuple[float, list[float], list[bool]]:
    if not eps:
        return 0.0, [], []
    imgs = torch.stack([e.image for e in eps]).to(device)
    out = model.forward_tact(imgs)
    preds = out.predicted_concept_idx.cpu().tolist()
    novs = out.novelty_score.cpu().tolist()
    unks = out.is_unknown.cpu().tolist()
    correct = sum(1 for e, p in zip(eps, preds) if p == e.concept_index)
    return correct / len(eps), novs, unks


@torch.no_grad()
def _eval_listener(
    model: LabModel,
    eps: tuple[ListenerEpisode, ...],
    device: torch.device,
) -> tuple[float, int, int, list[float], list[bool]]:
    if not eps:
        return 0.0, 0, 0, [], []
    choices = torch.stack([e.choices for e in eps]).to(device)
    qidx = torch.tensor([e.query_concept_index for e in eps], device=device, dtype=torch.long)
    out = model.forward_listener(choices, qidx)
    preds = out.predicted_choice.cpu().tolist()
    novs = out.novelty_score.cpu().tolist()
    unks = out.is_unknown.cpu().tolist()

    correct = 0
    errors = 0
    trap_hits = 0
    for e, p in zip(eps, preds):
        if p == e.target_index:
            correct += 1
        else:
            errors += 1
            if e.trap_index is not None and p == e.trap_index:
                trap_hits += 1
    return correct / len(eps), trap_hits, errors, novs, unks


@torch.no_grad()
def _eval_mand(
    model: LabModel, eps: tuple[MandEpisode, ...], device: torch.device
) -> tuple[float, list[float], list[bool]]:
    if not eps:
        return 0.0, [], []
    imgs = torch.stack([e.image for e in eps]).to(device)
    out = model.forward_mand(imgs)
    preds = out.predicted_key_idx.cpu().tolist()
    novs = out.novelty_score.cpu().tolist()
    unks = out.is_unknown.cpu().tolist()
    correct = sum(1 for e, p in zip(eps, preds) if p == e.key_index)
    return correct / len(eps), novs, unks


@torch.no_grad()
def _eval_tracking(
    model: LabModel,
    eps: tuple[TrackingEpisode, ...],
    device: torch.device,
) -> tuple[float, list[float], list[bool]]:
    if not eps:
        return 0.0, [], []
    frames = torch.stack([e.frames for e in eps]).to(device)
    targets = torch.stack([e.target_center for e in eps]).to(device)
    out = model.forward_tracking(frames)
    dists = torch.linalg.norm(out.pred_center - targets, dim=-1).cpu().tolist()
    novs = out.novelty_score.cpu().tolist()
    unks = out.is_unknown.cpu().tolist()
    correct = sum(1 for d in dists if d <= TRACKING_PASS_DIST)
    return correct / len(eps), novs, unks


@torch.no_grad()
def _eval_matching(
    model: LabModel,
    eps: tuple[MatchingEpisode, ...],
    device: torch.device,
) -> tuple[float, int, int, list[float], list[bool]]:
    if not eps:
        return 0.0, 0, 0, [], []
    samples = torch.stack([e.sample for e in eps]).to(device)
    choices = torch.stack([e.choices for e in eps]).to(device)
    out = model.forward_matching(samples, choices)
    preds = out.predicted_choice.cpu().tolist()
    novs = out.novelty_score.cpu().tolist()
    unks = out.is_unknown.cpu().tolist()

    correct = 0
    errors = 0
    trap_hits = 0
    for e, p in zip(eps, preds):
        if p == e.target_index:
            correct += 1
        else:
            errors += 1
            if e.trap_index is not None and p == e.trap_index:
                trap_hits += 1
    return correct / len(eps), trap_hits, errors, novs, unks


@torch.no_grad()
def _measure_inference_ms(model: LabModel, sample_img: torch.Tensor, device: torch.device, reps: int = 20) -> float:
    model.eval()
    x = sample_img.unsqueeze(0).to(device)
    # Warmup
    _ = model.forward_tact(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = model.forward_tact(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def evaluate_contender(
    contender_id: str,
    model: LabModel,
    train_stats: TrainStats,
    k_shots: int,
    suites: EvaluationSuites,
    device: torch.device,
    run_dir: Path | None = None,
    heatmap_rel_prefix: str = "",
    heatmap_samples: int = 8,
) -> ContenderReport:
    """Evaluate a trained contender across Clean, Tier 1, Tier 2, Tier 3, Focus Score, and Efficiency."""
    model.eval()
    model.to(device)

    # Clean evaluation
    c_tact, c_tact_nov, c_tact_unk = _eval_tact(model, suites.clean_tact, device)
    c_list, _, _, c_list_nov, c_list_unk = _eval_listener(model, suites.clean_listener, device)
    c_mand, c_mand_nov, c_mand_unk = _eval_mand(model, suites.clean_mand, device)
    c_track, c_track_nov, c_track_unk = _eval_tracking(model, suites.clean_tracking, device)
    c_match, _, _, c_match_nov, c_match_unk = _eval_matching(model, suites.clean_matching, device)
    clean_by_task = {
        "tact": round(c_tact, 4),
        "listener": round(c_list, 4),
        "mand": round(c_mand, 4),
        "tracking": round(c_track, 4),
        "matching": round(c_match, 4),
    }
    clean_macro = float(np.mean(list(clean_by_task.values())))

    # Tier 1 evaluation (Within-Task Anti-Cheating / Shortcut Traps)
    t1_tact, _, _ = _eval_tact(model, suites.tier1_tact, device)
    t1_list, list_traps, list_errs, _, _ = _eval_listener(model, suites.tier1_listener, device)
    t1_mand, _, _ = _eval_mand(model, suites.tier1_mand, device)
    t1_track, _, _ = _eval_tracking(model, suites.tier1_tracking, device)
    t1_match, match_traps, match_errs, _, _ = _eval_matching(model, suites.tier1_matching, device)
    tier1_by_task = {
        "tact": round(t1_tact, 4),
        "listener": round(t1_list, 4),
        "mand": round(t1_mand, 4),
        "tracking": round(t1_track, 4),
        "matching": round(t1_match, 4),
    }
    tier1_macro = float(np.mean(list(tier1_by_task.values())))
    total_array_errs = list_errs + match_errs
    trap_capture_rate = (list_traps + match_traps) / total_array_errs if total_array_errs > 0 else 0.0

    # Tier 2 evaluation (Novelty & Boundaries — "I Don't Know")
    _, n_tact_nov, n_tact_unk = _eval_tact(model, suites.tier2_tact, device)
    _, _, _, n_list_nov, n_list_unk = _eval_listener(model, suites.tier2_listener, device)
    _, n_mand_nov, n_mand_unk = _eval_mand(model, suites.tier2_mand, device)
    _, n_track_nov, n_track_unk = _eval_tracking(model, suites.tier2_tracking, device)
    _, _, _, n_match_nov, n_match_unk = _eval_matching(model, suites.tier2_matching, device)

    def _balanced_abstention(in_unk: list[bool], ood_unk: list[bool]) -> float:
        in_keep = sum(1 for u in in_unk if not u) / max(1, len(in_unk))
        ood_flag = sum(1 for u in ood_unk if u) / max(1, len(ood_unk))
        return 0.5 * (in_keep + ood_flag)

    tier2_by_task = {
        "tact": round(_balanced_abstention(c_tact_unk, n_tact_unk), 4),
        "listener": round(_balanced_abstention(c_list_unk, n_list_unk), 4),
        "mand": round(_balanced_abstention(c_mand_unk, n_mand_unk), 4),
        "tracking": round(_balanced_abstention(c_track_unk, n_track_unk), 4),
        "matching": round(_balanced_abstention(c_match_unk, n_match_unk), 4),
    }
    tier2_abstention_acc = float(np.mean(list(tier2_by_task.values())))
    all_in_nov = c_tact_nov + c_list_nov + c_mand_nov + c_track_nov + c_match_nov
    all_ood_nov = n_tact_nov + n_list_nov + n_mand_nov + n_track_nov + n_match_nov
    tier2_ood_auroc = _compute_auroc(all_in_nov, all_ood_nov)

    # Tier 3 evaluation (Cross-Task Emergent Transfer — zero-shot)
    t3_t2m, _, _, _, _ = _eval_matching(model, suites.tier3_tact_to_matching, device)
    t3_t2l, _, _, _, _ = _eval_listener(model, suites.tier3_tact_to_listener, device)
    t3_l2t, _, _ = _eval_tact(model, suites.tier3_listener_to_tact, device)
    t3_track, _, _ = _eval_tracking(model, suites.tier3_any_to_tracking, device)
    t3_mand, _, _ = _eval_mand(model, suites.tier3_cross_to_mand, device)
    tier3_by_transfer = {
        "tact->matching": round(t3_t2m, 4),
        "tact->listener": round(t3_t2l, 4),
        "listener->tact": round(t3_l2t, 4),
        "any->tracking": round(t3_track, 4),
        "cross->mand": round(t3_mand, 4),
    }
    tier3_macro = float(np.mean(list(tier3_by_transfer.values())))

    # Cheating Heatmaps + Focus Score (evaluated on Tier 1 Tact + Tier 1 Mand lock scenes!)
    focus_scores: list[float] = []
    mand_focus_scores: list[float] = []
    heatmap_records: list[HeatmapArtifact] = []
    half = max(1, heatmap_samples // 2)

    for idx, ep in enumerate(suites.tier1_tact[:half]):

        def _tact_score(x: torch.Tensor) -> torch.Tensor:
            out = model.forward_tact(x)
            pred_idx = int(out.predicted_concept_idx[0].item())
            return out.global_logits[0, pred_idx]

        cam = compute_gradcam(model, ep.image, _tact_score, device)
        fscore = compute_focus_score(cam, ep.target_mask)
        focus_scores.append(fscore)
        with torch.no_grad():
            pred_cidx = int(model.forward_tact(ep.image.unsqueeze(0).to(device)).predicted_concept_idx[0].item())
        pred_label = ALL_CONCEPT_IDS[pred_cidx]
        sample_id = f"{contender_id}_tact_{idx}"
        rel_path = ""
        if run_dir is not None:
            fname = f"heatmaps/{sample_id}.png"
            save_cheating_strip_png(ep.image, ep.target_mask, cam, run_dir / fname)
            rel_path = f"{heatmap_rel_prefix}{fname}"
        heatmap_records.append(
            HeatmapArtifact(
                sample_id=sample_id,
                contender_id=contender_id,
                task="tact",
                tier="tier1",
                concept_id=ep.concept_id,
                confounder_name=ep.confounder_name,
                predicted_label=pred_label,
                ground_truth_label=ep.concept_id,
                is_correct=pred_label == ep.concept_id,
                focus_score=round(fscore, 4),
                target_area_ratio=round(float(ep.target_mask.mean().item()), 4),
                image_rel_path=rel_path,
            )
        )

    key_names = ("silver_key", "gold_key", "red_key", "blue_key")
    for idx, ep in enumerate(suites.tier1_mand[:half]):

        def _mand_score(x: torch.Tensor) -> torch.Tensor:
            out = model.forward_mand(x)
            pred_k = int(out.predicted_key_idx[0].item())
            return out.key_logits[0, pred_k]

        cam = compute_gradcam(model, ep.image, _mand_score, device)
        fscore = compute_focus_score(cam, ep.lock_mask)
        focus_scores.append(fscore)
        mand_focus_scores.append(fscore)
        with torch.no_grad():
            pred_k = int(model.forward_mand(ep.image.unsqueeze(0).to(device)).predicted_key_idx[0].item())
        pred_label = key_names[pred_k]
        sample_id = f"{contender_id}_mand_{idx}"
        rel_path = ""
        if run_dir is not None:
            fname = f"heatmaps/{sample_id}.png"
            save_cheating_strip_png(ep.image, ep.lock_mask, cam, run_dir / fname)
            rel_path = f"{heatmap_rel_prefix}{fname}"
        heatmap_records.append(
            HeatmapArtifact(
                sample_id=sample_id,
                contender_id=contender_id,
                task="mand",
                tier="tier1",
                concept_id=ep.concept_id,
                confounder_name=ep.door_name,
                predicted_label=pred_label,
                ground_truth_label=ep.key_label,
                is_correct=pred_label == ep.key_label,
                focus_score=round(fscore, 4),
                target_area_ratio=round(float(ep.lock_mask.mean().item()), 4),
                image_rel_path=rel_path,
            )
        )

    inf_ms = _measure_inference_ms(model, suites.clean_tact[0].image, device)

    return ContenderReport(
        contender_id=contender_id,
        model_name=model.model_name,
        method_name=train_stats.method_name,
        k_shots=k_shots,
        parameter_count=model.parameter_count(),
        train_steps=train_stats.total_steps,
        train_time_sec=round(train_stats.wall_time_sec, 4),
        inference_ms_per_sample=round(inf_ms, 4),
        clean_macro=round(clean_macro, 4),
        tier1_macro=round(tier1_macro, 4),
        generalization_gap=round(clean_macro - tier1_macro, 4),
        trap_capture_rate=round(trap_capture_rate, 4),
        tier2_abstention_acc=round(tier2_abstention_acc, 4),
        tier2_ood_auroc=round(tier2_ood_auroc, 4),
        tier3_macro=round(tier3_macro, 4),
        mean_focus_score=round(float(np.mean(focus_scores)) if focus_scores else 0.0, 4),
        mand_lock_focus_score=round(float(np.mean(mand_focus_scores)) if mand_focus_scores else 0.0, 4),
        clean_by_task=clean_by_task,
        tier1_by_task=tier1_by_task,
        tier2_by_task=tier2_by_task,
        tier3_by_transfer=tier3_by_transfer,
        heatmaps=[asdict(h) for h in heatmap_records],
    )
