"""Comprehensive evaluator for Tasks 1-7 across Clean, Tier 1, Tier 2, Tier 3, Focus Score, and Efficiency."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from engine.concepts import ALL_CONCEPT_IDS, CONCEPT_TO_INDEX, train_concept_ids_for_task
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
    RelationalEpisode,
    TactEpisode,
    TrackingEpisode,
)

TRACKING_PASS_DIST = 0.16  # Normalized L2 distance threshold (~15px on 96x96 frame)


@dataclass(frozen=True)
class ContenderReport:
    """Serializable benchmark report for one (model, method, k_shots, epochs) checkpoint."""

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
    epochs: int = 0
    focus_by_task: dict[str, float] = field(default_factory=dict)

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
    model: LabModel,
    eps: tuple[TactEpisode, ...],
    device: torch.device,
    candidate_indices: torch.Tensor | None = None,
) -> tuple[float, list[float], list[bool]]:
    if not eps:
        return 0.0, [], []
    imgs = torch.stack([e.image for e in eps]).to(device)
    out = model.forward_tact(imgs, candidate_indices=candidate_indices)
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
def _eval_relational(
    model: LabModel,
    eps: tuple[RelationalEpisode, ...],
    task_name: str,
    device: torch.device,
) -> tuple[float, int, int, list[float], list[bool]]:
    if not eps:
        return 0.0, 0, 0, [], []
    samples = torch.stack([e.sample for e in eps]).to(device)
    choices = torch.stack([e.choices for e in eps]).to(device)
    out = (
        model.forward_mutual(samples, choices)
        if task_name == "mutual"
        else model.forward_combinatorial(samples, choices)
    )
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
    heatmap_samples: int = 12,
) -> ContenderReport:
    """Evaluate a trained contender across all 7 tasks, Tiers 1-3, Focus Score, and Efficiency."""
    model.eval()
    model.to(device)

    tact_candidate_idx = torch.tensor(
        [CONCEPT_TO_INDEX[c] for c in train_concept_ids_for_task("tact")],
        device=device,
        dtype=torch.long,
    )

    # Clean evaluation (Tasks 1-7)
    c_tact, c_tact_nov, c_tact_unk = _eval_tact(model, suites.clean_tact, device, candidate_indices=tact_candidate_idx)
    c_list, _, _, c_list_nov, c_list_unk = _eval_listener(model, suites.clean_listener, device)
    c_mand, c_mand_nov, c_mand_unk = _eval_mand(model, suites.clean_mand, device)
    c_track, c_track_nov, c_track_unk = _eval_tracking(model, suites.clean_tracking, device)
    c_match, _, _, c_match_nov, c_match_unk = _eval_matching(model, suites.clean_matching, device)
    c_mut, _, _, c_mut_nov, c_mut_unk = _eval_relational(model, suites.clean_mutual, "mutual", device)
    c_comb, _, _, c_comb_nov, c_comb_unk = _eval_relational(model, suites.clean_combinatorial, "combinatorial", device)
    clean_by_task = {
        "tact": round(c_tact, 4),
        "listener": round(c_list, 4),
        "mand": round(c_mand, 4),
        "tracking": round(c_track, 4),
        "matching": round(c_match, 4),
        "mutual": round(c_mut, 4),
        "combinatorial": round(c_comb, 4),
    }
    clean_macro = float(np.mean(list(clean_by_task.values())))

    # Tier 1 evaluation (Within-Task Anti-Cheating + Derived Mutual & Combinatorial Entailment)
    t1_tact, _, _ = _eval_tact(model, suites.tier1_tact, device, candidate_indices=tact_candidate_idx)
    t1_list, list_traps, list_errs, _, _ = _eval_listener(model, suites.tier1_listener, device)
    t1_mand, _, _ = _eval_mand(model, suites.tier1_mand, device)
    t1_track, _, _ = _eval_tracking(model, suites.tier1_tracking, device)
    t1_match, match_traps, match_errs, _, _ = _eval_matching(model, suites.tier1_matching, device)
    t1_mut, mut_traps, mut_errs, _, _ = _eval_relational(model, suites.tier1_mutual, "mutual", device)
    t1_comb, comb_traps, comb_errs, _, _ = _eval_relational(model, suites.tier1_combinatorial, "combinatorial", device)
    tier1_by_task = {
        "tact": round(t1_tact, 4),
        "listener": round(t1_list, 4),
        "mand": round(t1_mand, 4),
        "tracking": round(t1_track, 4),
        "matching": round(t1_match, 4),
        "mutual": round(t1_mut, 4),
        "combinatorial": round(t1_comb, 4),
    }
    tier1_macro = float(np.mean(list(tier1_by_task.values())))
    total_array_errs = list_errs + match_errs + mut_errs + comb_errs
    total_traps = list_traps + match_traps + mut_traps + comb_traps
    trap_capture_rate = total_traps / total_array_errs if total_array_errs > 0 else 0.0

    # Tier 2 evaluation (Novelty & Boundaries — "I Don't Know")
    _, n_tact_nov, n_tact_unk = _eval_tact(model, suites.tier2_tact, device, candidate_indices=tact_candidate_idx)
    _, _, _, n_list_nov, n_list_unk = _eval_listener(model, suites.tier2_listener, device)
    _, n_mand_nov, n_mand_unk = _eval_mand(model, suites.tier2_mand, device)
    _, n_track_nov, n_track_unk = _eval_tracking(model, suites.tier2_tracking, device)
    _, _, _, n_match_nov, n_match_unk = _eval_matching(model, suites.tier2_matching, device)
    _, _, _, n_mut_nov, n_mut_unk = _eval_relational(model, suites.tier2_mutual, "mutual", device)
    _, _, _, n_comb_nov, n_comb_unk = _eval_relational(model, suites.tier2_combinatorial, "combinatorial", device)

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
        "mutual": round(_balanced_abstention(c_mut_unk, n_mut_unk), 4),
        "combinatorial": round(_balanced_abstention(c_comb_unk, n_comb_unk), 4),
    }
    tier2_abstention_acc = float(np.mean(list(tier2_by_task.values())))
    all_in_nov = c_tact_nov + c_list_nov + c_mand_nov + c_track_nov + c_match_nov + c_mut_nov + c_comb_nov
    all_ood_nov = n_tact_nov + n_list_nov + n_mand_nov + n_track_nov + n_match_nov + n_mut_nov + n_comb_nov
    tier2_ood_auroc = _compute_auroc(all_in_nov, all_ood_nov)

    # Tier 3 evaluation (Cross-Task Emergent Transfer — zero-shot)
    t3_t2m, _, _, _, _ = _eval_matching(model, suites.tier3_tact_to_matching, device)
    t3_t2l, _, _, _, _ = _eval_listener(model, suites.tier3_tact_to_listener, device)
    t3_l2t, _, _ = _eval_tact(model, suites.tier3_listener_to_tact, device)
    t3_track, _, _ = _eval_tracking(model, suites.tier3_any_to_tracking, device)
    t3_mand, _, _ = _eval_mand(model, suites.tier3_cross_to_mand, device)
    t3_n2m, _, _, _, _ = _eval_relational(model, suites.tier3_numbers_to_mutual, "mutual", device)
    t3_l2m, _, _, _, _ = _eval_matching(model, suites.tier3_letters_to_matching, device)
    tier3_by_transfer = {
        "tact->matching": round(t3_t2m, 4),
        "tact->listener": round(t3_t2l, 4),
        "listener->tact": round(t3_l2t, 4),
        "any->tracking": round(t3_track, 4),
        "cross->mand": round(t3_mand, 4),
        "numbers->mutual": round(t3_n2m, 4),
        "letters->matching": round(t3_l2m, 4),
    }
    tier3_macro = float(np.mean(list(tier3_by_transfer.values())))

    # Cheating Heatmaps + Focus Score across Tact, Mand (Locks), Mutual (Letters), and Combinatorial (Numbers).
    # Evaluate Focus Score over up to 20 Tier 1 episodes per task (80 total) on EVERY checkpoint so the
    # Focus Score gate is statistically reliable, while saving PNG inspection strips only when run_dir is set.
    focus_scores: list[float] = []
    focus_lists: dict[str, list[float]] = {"tact": [], "mand": [], "mutual": [], "combinatorial": []}
    heatmap_records: list[HeatmapArtifact] = []
    save_per_task = max(1, heatmap_samples // 4) if (run_dir is not None and heatmap_samples > 0) else 0
    eval_per_task = max(save_per_task, min(20, len(suites.tier1_tact)))

    for idx, ep in enumerate(suites.tier1_tact[:eval_per_task]):

        def _tact_score(x: torch.Tensor) -> torch.Tensor:
            out = model.forward_tact(x, candidate_indices=tact_candidate_idx)
            pred_idx = int(out.predicted_concept_idx[0].item())
            return out.global_logits[0, pred_idx]

        cam = compute_gradcam(model, ep.image, _tact_score, device)
        fscore = compute_focus_score(cam, ep.target_mask)
        focus_scores.append(fscore)
        focus_lists["tact"].append(fscore)
        if idx < save_per_task and run_dir is not None:
            with torch.no_grad():
                pred_cidx = int(
                    model.forward_tact(
                        ep.image.unsqueeze(0).to(device), candidate_indices=tact_candidate_idx
                    ).predicted_concept_idx[0].item()
                )
            pred_label = ALL_CONCEPT_IDS[pred_cidx]
            sample_id = f"{contender_id}_tact_{idx}"
            fname = f"heatmaps/{sample_id}.png"
            save_cheating_strip_png(ep.image, ep.target_mask, cam, run_dir / fname)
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
                    image_rel_path=f"{heatmap_rel_prefix}{fname}",
                )
            )

    key_names = ("silver_key", "gold_key", "red_key", "blue_key")
    for idx, ep in enumerate(suites.tier1_mand[:eval_per_task]):

        def _mand_score(x: torch.Tensor) -> torch.Tensor:
            out = model.forward_mand(x)
            pred_k = int(out.predicted_key_idx[0].item())
            return out.key_logits[0, pred_k]

        cam = compute_gradcam(model, ep.image, _mand_score, device)
        fscore = compute_focus_score(cam, ep.lock_mask)
        focus_scores.append(fscore)
        focus_lists["mand"].append(fscore)
        if idx < save_per_task and run_dir is not None:
            with torch.no_grad():
                pred_k = int(model.forward_mand(ep.image.unsqueeze(0).to(device)).predicted_key_idx[0].item())
            pred_label = key_names[pred_k]
            sample_id = f"{contender_id}_mand_{idx}"
            fname = f"heatmaps/{sample_id}.png"
            save_cheating_strip_png(ep.image, ep.lock_mask, cam, run_dir / fname)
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
                    image_rel_path=f"{heatmap_rel_prefix}{fname}",
                )
            )

    for task_key, rel_eps in (
        ("mutual", suites.tier1_mutual[:eval_per_task]),
        ("combinatorial", suites.tier1_combinatorial[:eval_per_task]),
    ):
        for idx, ep in enumerate(rel_eps):
            choices_dev = ep.choices.unsqueeze(0).to(device)

            def _rel_score(
                x: torch.Tensor,
                c_dev: torch.Tensor = choices_dev,
                tk: str = task_key,
            ) -> torch.Tensor:
                out = model.forward_mutual(x, c_dev) if tk == "mutual" else model.forward_combinatorial(x, c_dev)
                pred_i = int(out.predicted_choice[0].item())
                return out.choice_logits[0, pred_i]

            cam = compute_gradcam(model, ep.sample, _rel_score, device)
            fscore = compute_focus_score(cam, ep.sample_mask)
            focus_scores.append(fscore)
            focus_lists[task_key].append(fscore)
            if idx < save_per_task and run_dir is not None:
                with torch.no_grad():
                    out = (
                        model.forward_mutual(ep.sample.unsqueeze(0).to(device), choices_dev)
                        if task_key == "mutual"
                        else model.forward_combinatorial(ep.sample.unsqueeze(0).to(device), choices_dev)
                    )
                    pred_slot = int(out.predicted_choice[0].item())
                pred_label = ep.choice_concepts[pred_slot]
                sample_id = f"{contender_id}_{task_key}_{idx}"
                fname = f"heatmaps/{sample_id}.png"
                save_cheating_strip_png(ep.sample, ep.sample_mask, cam, run_dir / fname)
                heatmap_records.append(
                    HeatmapArtifact(
                        sample_id=sample_id,
                        contender_id=contender_id,
                        task=task_key,
                        tier="tier1",
                        concept_id=f"{ep.sample_concept_id}=?",
                        confounder_name=ep.sample_confounder,
                        predicted_label=pred_label,
                        ground_truth_label=ep.target_concept_id,
                        is_correct=pred_slot == ep.target_index,
                        focus_score=round(fscore, 4),
                        target_area_ratio=round(float(ep.sample_mask.mean().item()), 4),
                        image_rel_path=f"{heatmap_rel_prefix}{fname}",
                    )
                )

    focus_by_task = {k: round(float(np.mean(v)), 4) for k, v in focus_lists.items() if v}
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
        mand_lock_focus_score=focus_by_task.get("mand", 0.0),
        clean_by_task=clean_by_task,
        tier1_by_task=tier1_by_task,
        tier2_by_task=tier2_by_task,
        tier3_by_transfer=tier3_by_transfer,
        heatmaps=[asdict(h) for h in heatmap_records],
        epochs=train_stats.epochs,
        focus_by_task=focus_by_task,
    )
