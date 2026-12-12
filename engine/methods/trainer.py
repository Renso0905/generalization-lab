"""Modular training recipes: standard_ce, aug_wd, and supcon_focus.

All recipes train STRICTLY on the disjoint TaskTrainBundle (zero Tier 1/2/3 leakage).
Supports continuous epoch-checkpoint snapshotting so a full (k x epochs) matrix runs in one pass per k.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from engine.concepts import ALL_CONCEPT_IDS, COLOR_TO_INDEX, CONCEPTS_BY_ID
from engine.methods.mask_free import (
    build_background_bank,
    discover_group_foreground,
    discover_tracking_foreground,
    discover_via_bank_matching,
    recompose_choices_mask_free,
    recompose_mask_free,
)
from engine.models.base import LabModel
from engine.suites import TaskTrainBundle

METHOD_NAMES: tuple[str, ...] = ("standard_ce", "aug_wd", "supcon_focus", "mask_free_episodic")


@dataclass(frozen=True)
class TrainStats:
    """Training compute and optimization telemetry."""

    method_name: str
    epochs: int
    total_steps: int
    wall_time_sec: float
    final_loss: float


def _augment_images(
    images: torch.Tensor,
    masks: torch.Tensor | None = None,
    replace_bg_prob: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Lightweight differentiable tensor augmentations returning aligned (images, masks)."""
    out = images.clone()
    out_masks = masks.clone() if masks is not None else None
    b, c, h, w = out.shape

    bright = torch.empty((b, 1, 1, 1), device=out.device).uniform_(0.80, 1.20)
    contrast = torch.empty((b, 1, 1, 1), device=out.device).uniform_(0.80, 1.20)
    mean = out.mean(dim=(2, 3), keepdim=True)
    out = (out - mean) * contrast + mean * bright

    shift_y = int(torch.randint(-4, 5, (1,)).item())
    shift_x = int(torch.randint(-4, 5, (1,)).item())
    if shift_y != 0 or shift_x != 0:
        out = torch.roll(out, shifts=(shift_y, shift_x), dims=(2, 3))
        if out_masks is not None:
            out_masks = torch.roll(out_masks, shifts=(shift_y, shift_x), dims=(1, 2))

    if out_masks is not None and replace_bg_prob > 0.0:
        do_replace = torch.rand((b, 1, 1, 1), device=out.device) < replace_bg_prob
        rand_color = torch.rand((b, 3, 1, 1), device=out.device)
        noise = torch.randn((b, 3, h, w), device=out.device) * 0.08
        synth_bg = (rand_color + noise).clamp(0.0, 1.0)
        fg = out_masks.unsqueeze(1).clamp(0.0, 1.0)
        mixed = out * fg + synth_bg * (1.0 - fg)
        out = torch.where(do_replace, mixed, out)

    return out.clamp(0.0, 1.0), out_masks


def _supervised_contrastive_loss(embeddings: torch.Tensor, labels: torch.Tensor, temp: float = 0.15) -> torch.Tensor:
    """Compact supervised contrastive loss over L2-normalized embeddings."""
    if embeddings.size(0) < 2:
        return embeddings.sum() * 0.0
    emb = F.normalize(embeddings, dim=-1)
    sim = torch.matmul(emb, emb.T) / temp
    eye = torch.eye(emb.size(0), device=emb.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)

    same_label = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    has_pos = same_label.any(dim=-1)
    if not bool(has_pos.any()):
        return embeddings.sum() * 0.0

    log_prob = sim - torch.logsumexp(sim, dim=-1, keepdim=True)
    mean_log_pos = (log_prob * same_label.float()).sum(dim=-1) / same_label.float().sum(dim=-1).clamp(min=1.0)
    return -mean_log_pos[has_pos].mean()


def _foreground_attention_loss(model: LabModel, images: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Encourage spatial foreground attention (or feature energy) to concentrate inside target/lock/glyph mask."""
    attn = model.spatial_focus_map(images)
    if attn is not None:
        down_mask = F.interpolate(masks.unsqueeze(1), size=attn.shape[-2:], mode="area")
        fg_mass = (attn * (down_mask > 0.05).float()).sum(dim=(1, 2, 3))
        return (1.0 - fg_mass).mean()
    feat = model.encode_spatial(images)
    energy = feat.pow(2).mean(dim=1, keepdim=True)
    energy = energy / (energy.sum(dim=(2, 3), keepdim=True) + 1e-6)
    down_mask = F.interpolate(masks.unsqueeze(1), size=energy.shape[-2:], mode="area")
    fg_mass = (energy * (down_mask > 0.05).float()).sum(dim=(1, 2, 3))
    return (1.0 - fg_mass).mean()


def _resolve_color_index(explicit_idx: int, concept_index: int) -> int:
    if explicit_idx >= 0:
        return explicit_idx
    return COLOR_TO_INDEX[CONCEPTS_BY_ID[ALL_CONCEPT_IDS[concept_index]].color]


def _augment_choices(
    choices: torch.Tensor,
    masks: torch.Tensor,
    replace_bg_prob: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, n, c, h, w = choices.shape
    aug_imgs, aug_masks = _augment_images(
        choices.reshape(b * n, c, h, w),
        masks.reshape(b * n, h, w),
        replace_bg_prob=replace_bg_prob,
    )
    assert aug_masks is not None
    return aug_imgs.reshape(b, n, c, h, w), aug_masks.reshape(b, n, h, w)


def train_model(
    model: LabModel,
    train_bundle: TaskTrainBundle,
    method_name: str = "standard_ce",
    epochs: int = 35,
    learning_rate: float = 1e-3,
    device: torch.device | None = None,
    seed: int = 42,
    checkpoint_epochs: tuple[int, ...] | None = None,
    on_checkpoint: Callable[[int, TrainStats], None] | None = None,
) -> TrainStats:
    """Train a LabModel using one of the plug-in learning recipes across all 7 tasks.

    When checkpoint_epochs and on_checkpoint are provided, calibrates novelty and invokes
    on_checkpoint(epoch, stats) at each requested epoch without restarting training.
    """
    if method_name not in METHOD_NAMES:
        raise ValueError(f"Unknown method '{method_name}'. Available: {METHOD_NAMES}")

    if method_name == "mask_free_episodic":
        return _train_mask_free_episodic(
            model=model,
            train_bundle=train_bundle,
            epochs=epochs,
            learning_rate=learning_rate,
            device=device,
            seed=seed,
            checkpoint_epochs=checkpoint_epochs,
            on_checkpoint=on_checkpoint,
        )

    torch.manual_seed(seed)
    dev = device if device is not None else torch.device("cpu")
    model.to(dev)
    model.train()

    weight_decay = 5e-2 if method_name == "aug_wd" else (1e-2 if method_name == "supcon_focus" else 1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Pre-stack task tensors and visually accurate per-exemplar color labels on device
    tact_imgs = torch.stack([e.image for e in train_bundle.tact]).to(dev)
    tact_masks = torch.stack([e.target_mask for e in train_bundle.tact]).to(dev)
    tact_cidx = torch.tensor([e.concept_index for e in train_bundle.tact], device=dev, dtype=torch.long)
    tact_col = torch.tensor(
        [_resolve_color_index(e.color_index, e.concept_index) for e in train_bundle.tact],
        device=dev,
        dtype=torch.long,
    )

    list_choices = torch.stack([e.choices for e in train_bundle.listener]).to(dev)
    list_masks = torch.stack([e.choice_masks for e in train_bundle.listener]).to(dev)
    list_qidx = torch.tensor([e.query_concept_index for e in train_bundle.listener], device=dev, dtype=torch.long)
    list_target = torch.tensor([e.target_index for e in train_bundle.listener], device=dev, dtype=torch.long)
    list_col = torch.tensor(
        [_resolve_color_index(e.target_color_index, e.query_concept_index) for e in train_bundle.listener],
        device=dev,
        dtype=torch.long,
    )

    mand_imgs = torch.stack([e.image for e in train_bundle.mand]).to(dev)
    mand_masks = torch.stack([e.lock_mask for e in train_bundle.mand]).to(dev)
    mand_kidx = torch.tensor([e.key_index for e in train_bundle.mand], device=dev, dtype=torch.long)
    mand_cidx = torch.tensor([e.concept_index for e in train_bundle.mand], device=dev, dtype=torch.long)
    mand_col = torch.tensor(
        [_resolve_color_index(e.color_index, e.concept_index) for e in train_bundle.mand],
        device=dev,
        dtype=torch.long,
    )

    track_frames = torch.stack([e.frames for e in train_bundle.tracking]).to(dev)
    track_centers = torch.stack([e.target_center for e in train_bundle.tracking]).to(dev)
    track_cidx = torch.tensor([e.concept_index for e in train_bundle.tracking], device=dev, dtype=torch.long)
    track_col = torch.tensor(
        [_resolve_color_index(e.color_index, e.concept_index) for e in train_bundle.tracking],
        device=dev,
        dtype=torch.long,
    )

    match_samples = torch.stack([e.sample for e in train_bundle.matching]).to(dev)
    match_smasks = torch.stack([e.sample_mask for e in train_bundle.matching]).to(dev)
    match_choices = torch.stack([e.choices for e in train_bundle.matching]).to(dev)
    match_cmasks = torch.stack([e.choice_masks for e in train_bundle.matching]).to(dev)
    match_target = torch.tensor([e.target_index for e in train_bundle.matching], device=dev, dtype=torch.long)
    match_cidx = torch.tensor([e.sample_concept_index for e in train_bundle.matching], device=dev, dtype=torch.long)
    match_col = torch.tensor(
        [_resolve_color_index(e.sample_color_index, e.sample_concept_index) for e in train_bundle.matching],
        device=dev,
        dtype=torch.long,
    )

    mut_samples = torch.stack([e.sample for e in train_bundle.mutual]).to(dev)
    mut_smasks = torch.stack([e.sample_mask for e in train_bundle.mutual]).to(dev)
    mut_choices = torch.stack([e.choices for e in train_bundle.mutual]).to(dev)
    mut_cmasks = torch.stack([e.choice_masks for e in train_bundle.mutual]).to(dev)
    mut_target = torch.tensor([e.target_index for e in train_bundle.mutual], device=dev, dtype=torch.long)
    mut_scidx = torch.tensor([e.sample_concept_index for e in train_bundle.mutual], device=dev, dtype=torch.long)
    mut_tcidx = torch.tensor([e.target_concept_index for e in train_bundle.mutual], device=dev, dtype=torch.long)
    mut_scol = torch.tensor(
        [_resolve_color_index(e.sample_color_index, e.sample_concept_index) for e in train_bundle.mutual],
        device=dev,
        dtype=torch.long,
    )
    mut_tcol = torch.tensor(
        [_resolve_color_index(e.target_color_index, e.target_concept_index) for e in train_bundle.mutual],
        device=dev,
        dtype=torch.long,
    )

    comb_samples = torch.stack([e.sample for e in train_bundle.combinatorial]).to(dev)
    comb_smasks = torch.stack([e.sample_mask for e in train_bundle.combinatorial]).to(dev)
    comb_choices = torch.stack([e.choices for e in train_bundle.combinatorial]).to(dev)
    comb_cmasks = torch.stack([e.choice_masks for e in train_bundle.combinatorial]).to(dev)
    comb_target = torch.tensor([e.target_index for e in train_bundle.combinatorial], device=dev, dtype=torch.long)
    comb_scidx = torch.tensor(
        [e.sample_concept_index for e in train_bundle.combinatorial], device=dev, dtype=torch.long
    )
    comb_tcidx = torch.tensor(
        [e.target_concept_index for e in train_bundle.combinatorial], device=dev, dtype=torch.long
    )
    comb_scol = torch.tensor(
        [_resolve_color_index(e.sample_color_index, e.sample_concept_index) for e in train_bundle.combinatorial],
        device=dev,
        dtype=torch.long,
    )
    comb_tcol = torch.tensor(
        [_resolve_color_index(e.target_color_index, e.target_concept_index) for e in train_bundle.combinatorial],
        device=dev,
        dtype=torch.long,
    )

    use_aug = method_name in {"aug_wd", "supcon_focus"}
    bg_mix_prob = 0.75 if method_name == "supcon_focus" else (0.45 if method_name == "aug_wd" else 0.0)

    total_epochs = max(epochs, max(checkpoint_epochs)) if checkpoint_epochs else epochs
    ckpt_set = set(checkpoint_epochs) if checkpoint_epochs else set()

    t0 = time.perf_counter()
    paused_eval_sec = 0.0
    total_steps = 0
    last_loss = 0.0

    for epoch_idx in range(1, total_epochs + 1):
        model.train()
        optimizer.zero_grad()

        # 1. Tact
        t_in, t_m = (
            _augment_images(tact_imgs, tact_masks, replace_bg_prob=bg_mix_prob)
            if use_aug
            else (tact_imgs, tact_masks)
        )
        assert t_m is not None
        tact_out = model.forward_tact(t_in)
        loss_tact = F.cross_entropy(tact_out.global_logits, tact_cidx)

        # 2. Listener
        l_in, l_m = _augment_choices(list_choices, list_masks, bg_mix_prob) if use_aug else (list_choices, list_masks)
        list_out = model.forward_listener(l_in, list_qidx)
        loss_listener = F.cross_entropy(list_out.choice_logits, list_target)

        # 3. Mand
        m_in, m_m = (
            _augment_images(mand_imgs, mand_masks, replace_bg_prob=bg_mix_prob)
            if use_aug
            else (mand_imgs, mand_masks)
        )
        assert m_m is not None
        mand_out = model.forward_mand(m_in)
        loss_mand = F.cross_entropy(mand_out.key_logits, mand_kidx)

        # 4. Tracking
        track_out = model.forward_tracking(track_frames)
        loss_tracking = F.smooth_l1_loss(track_out.pred_center, track_centers) * 5.0

        # 5. Matching
        ms_in, ms_m = (
            _augment_images(match_samples, match_smasks, replace_bg_prob=bg_mix_prob)
            if use_aug
            else (match_samples, match_smasks)
        )
        assert ms_m is not None
        mc_in, _ = (
            _augment_choices(match_choices, match_cmasks, bg_mix_prob) if use_aug else (match_choices, match_cmasks)
        )
        match_out = model.forward_matching(ms_in, mc_in)
        loss_matching = F.cross_entropy(match_out.choice_logits, match_target)

        # 6. Mutual Entailment (Visual Letter Cards)
        mus_in, mus_m = (
            _augment_images(mut_samples, mut_smasks, replace_bg_prob=bg_mix_prob)
            if use_aug
            else (mut_samples, mut_smasks)
        )
        assert mus_m is not None
        muc_in, muc_m = _augment_choices(mut_choices, mut_cmasks, bg_mix_prob) if use_aug else (mut_choices, mut_cmasks)
        mut_out = model.forward_mutual(mus_in, muc_in)
        loss_mutual = F.cross_entropy(mut_out.choice_logits, mut_target)

        # 7. Combinatorial Entailment (Visual Number Cards)
        cs_in, cs_m = (
            _augment_images(comb_samples, comb_smasks, replace_bg_prob=bg_mix_prob)
            if use_aug
            else (comb_samples, comb_smasks)
        )
        assert cs_m is not None
        cc_in, cc_m = (
            _augment_choices(comb_choices, comb_cmasks, bg_mix_prob) if use_aug else (comb_choices, comb_cmasks)
        )
        comb_out = model.forward_combinatorial(cs_in, cc_in)
        loss_comb = F.cross_entropy(comb_out.choice_logits, comb_target)

        loss = loss_tact + loss_listener + loss_mand + loss_tracking + loss_matching + loss_mutual + loss_comb

        # Model-agnostic auxiliary structural loss hook (zero for models without auxiliary heads)
        listener_target_imgs = l_in[torch.arange(l_in.size(0), device=dev), list_target]
        listener_target_masks = l_m[torch.arange(l_m.size(0), device=dev), list_target]
        mut_target_imgs = muc_in[torch.arange(muc_in.size(0), device=dev), mut_target]
        mut_target_masks = muc_m[torch.arange(muc_m.size(0), device=dev), mut_target]
        comb_target_imgs = cc_in[torch.arange(cc_in.size(0), device=dev), comb_target]
        comb_target_masks = cc_m[torch.arange(cc_m.size(0), device=dev), comb_target]

        aux_batch: dict[str, torch.Tensor] = {
            "all_concept_imgs": torch.cat(
                [
                    t_in,
                    listener_target_imgs,
                    m_in,
                    ms_in,
                    track_frames[:, -1],
                    mus_in,
                    mut_target_imgs,
                    cs_in,
                    comb_target_imgs,
                ],
                dim=0,
            ),
            "all_concept_labels": torch.cat(
                [
                    tact_cidx,
                    list_qidx,
                    mand_cidx,
                    match_cidx,
                    track_cidx,
                    mut_scidx,
                    mut_tcidx,
                    comb_scidx,
                    comb_tcidx,
                ],
                dim=0,
            ),
            "all_color_labels": torch.cat(
                [tact_col, list_col, mand_col, match_col, track_col, mut_scol, mut_tcol, comb_scol, comb_tcol],
                dim=0,
            ),
            "rel_samples": torch.cat([mus_in, cs_in], dim=0),
            "rel_choices": torch.cat([muc_in, cc_in], dim=0),
            "rel_targets": torch.cat([mut_target, comb_target], dim=0),
            "focus_imgs": torch.cat(
                [t_in, listener_target_imgs, m_in, ms_in, mus_in, mut_target_imgs, cs_in, comb_target_imgs],
                dim=0,
            ),
            "focus_masks": torch.cat(
                [t_m, listener_target_masks, m_m, ms_m, mus_m, mut_target_masks, cs_m, comb_target_masks],
                dim=0,
            ),
        }
        loss = loss + model.compute_auxiliary_loss(aux_batch)

        if method_name == "supcon_focus":
            raw_list_target = list_choices[torch.arange(list_choices.size(0), device=dev), list_target]
            raw_list_tmasks = list_masks[torch.arange(list_masks.size(0), device=dev), list_target]
            raw_mut_target = mut_choices[torch.arange(mut_choices.size(0), device=dev), mut_target]
            raw_mut_tmasks = mut_cmasks[torch.arange(mut_cmasks.size(0), device=dev), mut_target]
            raw_comb_target = comb_choices[torch.arange(comb_choices.size(0), device=dev), comb_target]
            raw_comb_tmasks = comb_cmasks[torch.arange(comb_cmasks.size(0), device=dev), comb_target]

            sc_imgs = torch.cat(
                [
                    tact_imgs,
                    raw_list_target,
                    mand_imgs,
                    match_samples,
                    mut_samples,
                    raw_mut_target,
                    comb_samples,
                    raw_comb_target,
                ],
                dim=0,
            )
            sc_masks = torch.cat(
                [
                    tact_masks,
                    raw_list_tmasks,
                    mand_masks,
                    match_smasks,
                    mut_smasks,
                    raw_mut_tmasks,
                    comb_smasks,
                    raw_comb_tmasks,
                ],
                dim=0,
            )
            labels_sc = torch.cat(
                [tact_cidx, list_qidx, mand_cidx, match_cidx, mut_scidx, mut_tcidx, comb_scidx, comb_tcidx],
                dim=0,
            )
            view1, _ = _augment_images(sc_imgs, sc_masks, replace_bg_prob=0.85)
            view2, _ = _augment_images(sc_imgs, sc_masks, replace_bg_prob=0.85)
            emb_sc = torch.cat([model.encode_embedding(view1), model.encode_embedding(view2)], dim=0)
            lbl_sc = torch.cat([labels_sc, labels_sc], dim=0)
            loss_sc = _supervised_contrastive_loss(emb_sc, lbl_sc)
            loss_fg = _foreground_attention_loss(model, sc_imgs, sc_masks)
            loss = loss + 0.5 * loss_sc + 0.7 * loss_fg

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        total_steps += 1
        last_loss = float(loss.detach().item())

        if on_checkpoint is not None and epoch_idx in ckpt_set:
            eval_t0 = time.perf_counter()
            train_elapsed = eval_t0 - t0 - paused_eval_sec
            model.calibrate_novelty(train_bundle, dev)
            ckpt_stats = TrainStats(
                method_name=method_name,
                epochs=epoch_idx,
                total_steps=total_steps,
                wall_time_sec=round(train_elapsed, 4),
                final_loss=round(last_loss, 4),
            )
            on_checkpoint(epoch_idx, ckpt_stats)
            paused_eval_sec += time.perf_counter() - eval_t0

    if not ckpt_set or total_epochs not in ckpt_set:
        model.calibrate_novelty(train_bundle, dev)

    wall = time.perf_counter() - t0 - paused_eval_sec
    return TrainStats(
        method_name=method_name,
        epochs=total_epochs,
        total_steps=total_steps,
        wall_time_sec=round(wall, 4),
        final_loss=round(last_loss, 4),
    )


def _train_mask_free_episodic(
    model: LabModel,
    train_bundle: TaskTrainBundle,
    epochs: int = 70,
    learning_rate: float = 1e-3,
    device: torch.device | None = None,
    seed: int = 42,
    checkpoint_epochs: tuple[int, ...] | None = None,
    on_checkpoint: Callable[[int, TrainStats], None] | None = None,
) -> TrainStats:
    """Strictly mask-free training recipe: NEVER reads any target_mask/lock_mask/choice_masks.

    Discovers foreground maps & background canvases purely from raw RGB motion and cross-shot
    median consensus, then trains perceptual identity + LOPO episodic multi-hop attention.
    """
    torch.manual_seed(seed)
    dev = device if device is not None else torch.device("cpu")
    model.to(dev)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameter_groups(base_lr=learning_rate * 2.5, weight_decay=1e-2),
    )

    # Stack ONLY raw RGB images and task labels (zero ground-truth masks accessed!)
    tact_imgs = torch.stack([e.image for e in train_bundle.tact]).to(dev)
    tact_cidx = torch.tensor([e.concept_index for e in train_bundle.tact], device=dev, dtype=torch.long)
    tact_col = torch.tensor(
        [_resolve_color_index(e.color_index, e.concept_index) for e in train_bundle.tact],
        device=dev,
        dtype=torch.long,
    )

    list_choices = torch.stack([e.choices for e in train_bundle.listener]).to(dev)
    list_qidx = torch.tensor([e.query_concept_index for e in train_bundle.listener], device=dev, dtype=torch.long)
    list_target = torch.tensor([e.target_index for e in train_bundle.listener], device=dev, dtype=torch.long)
    list_col = torch.tensor(
        [_resolve_color_index(e.target_color_index, e.query_concept_index) for e in train_bundle.listener],
        device=dev,
        dtype=torch.long,
    )

    mand_imgs = torch.stack([e.image for e in train_bundle.mand]).to(dev)
    mand_kidx = torch.tensor([e.key_index for e in train_bundle.mand], device=dev, dtype=torch.long)
    mand_cidx = torch.tensor([e.concept_index for e in train_bundle.mand], device=dev, dtype=torch.long)
    mand_col = torch.tensor(
        [_resolve_color_index(e.color_index, e.concept_index) for e in train_bundle.mand],
        device=dev,
        dtype=torch.long,
    )

    track_frames = torch.stack([e.frames for e in train_bundle.tracking]).to(dev)
    track_centers = torch.stack([e.target_center for e in train_bundle.tracking]).to(dev)
    track_cidx = torch.tensor([e.concept_index for e in train_bundle.tracking], device=dev, dtype=torch.long)
    track_col = torch.tensor(
        [_resolve_color_index(e.color_index, e.concept_index) for e in train_bundle.tracking],
        device=dev,
        dtype=torch.long,
    )

    match_samples = torch.stack([e.sample for e in train_bundle.matching]).to(dev)
    match_choices = torch.stack([e.choices for e in train_bundle.matching]).to(dev)
    match_target = torch.tensor([e.target_index for e in train_bundle.matching], device=dev, dtype=torch.long)
    match_cidx = torch.tensor([e.sample_concept_index for e in train_bundle.matching], device=dev, dtype=torch.long)
    match_col = torch.tensor(
        [_resolve_color_index(e.sample_color_index, e.sample_concept_index) for e in train_bundle.matching],
        device=dev,
        dtype=torch.long,
    )

    mut_samples = torch.stack([e.sample for e in train_bundle.mutual]).to(dev)
    mut_choices = torch.stack([e.choices for e in train_bundle.mutual]).to(dev)
    mut_target = torch.tensor([e.target_index for e in train_bundle.mutual], device=dev, dtype=torch.long)
    mut_scidx = torch.tensor([e.sample_concept_index for e in train_bundle.mutual], device=dev, dtype=torch.long)
    mut_tcidx = torch.tensor([e.target_concept_index for e in train_bundle.mutual], device=dev, dtype=torch.long)
    mut_scol = torch.tensor(
        [_resolve_color_index(e.sample_color_index, e.sample_concept_index) for e in train_bundle.mutual],
        device=dev,
        dtype=torch.long,
    )
    mut_tcol = torch.tensor(
        [_resolve_color_index(e.target_color_index, e.target_concept_index) for e in train_bundle.mutual],
        device=dev,
        dtype=torch.long,
    )

    comb_samples = torch.stack([e.sample for e in train_bundle.combinatorial]).to(dev)
    comb_choices = torch.stack([e.choices for e in train_bundle.combinatorial]).to(dev)
    comb_target = torch.tensor([e.target_index for e in train_bundle.combinatorial], device=dev, dtype=torch.long)
    comb_scidx = torch.tensor(
        [e.sample_concept_index for e in train_bundle.combinatorial], device=dev, dtype=torch.long
    )
    comb_tcidx = torch.tensor(
        [e.target_concept_index for e in train_bundle.combinatorial], device=dev, dtype=torch.long
    )
    comb_scol = torch.tensor(
        [_resolve_color_index(e.sample_color_index, e.sample_concept_index) for e in train_bundle.combinatorial],
        device=dev,
        dtype=torch.long,
    )
    comb_tcol = torch.tensor(
        [_resolve_color_index(e.target_color_index, e.target_concept_index) for e in train_bundle.combinatorial],
        device=dev,
        dtype=torch.long,
    )

    t0 = time.perf_counter()

    # Step 1: Strictly mask-free self-discovery of foreground maps & real background canvases
    with torch.no_grad():
        tr_fg, tr_valid, tr_bgs = discover_tracking_foreground(track_frames)
        tact_fg, tact_valid, tact_bgs = discover_group_foreground(tact_imgs, tact_cidx)
        mand_fg, mand_valid, mand_bgs = discover_group_foreground(mand_imgs, mand_cidx)
        match_sfg, match_svalid, match_bgs = discover_group_foreground(match_samples, match_cidx)

        raw_list_targets = list_choices[torch.arange(list_choices.size(0), device=dev), list_target]
        _, _, list_bgs = discover_group_foreground(raw_list_targets, list_qidx)

        raw_mut_targets = mut_choices[torch.arange(mut_choices.size(0), device=dev), mut_target]
        mut_all_imgs = torch.cat([mut_samples, raw_mut_targets], dim=0)
        mut_all_cids = torch.cat([mut_scidx, mut_tcidx], dim=0)
        mut_all_fg, mut_all_valid, mut_bgs = discover_group_foreground(mut_all_imgs, mut_all_cids)
        mut_sfg, mut_svalid = mut_all_fg[: mut_samples.size(0)], mut_all_valid[: mut_samples.size(0)]

        raw_comb_targets = comb_choices[torch.arange(comb_choices.size(0), device=dev), comb_target]
        comb_all_imgs = torch.cat([comb_samples, raw_comb_targets], dim=0)
        comb_all_cids = torch.cat([comb_scidx, comb_tcidx], dim=0)
        comb_all_fg, comb_all_valid, comb_bgs = discover_group_foreground(comb_all_imgs, comb_all_cids)
        comb_sfg, comb_svalid = comb_all_fg[: comb_samples.size(0)], comb_all_valid[: comb_samples.size(0)]

        # Build clean (object-free) scene bank FIRST from Tracking + Tact + Listener + Matching
        clean_scene_discovery = build_background_bank(
            list(tr_bgs) + tact_bgs + list_bgs + match_bgs, device=dev
        )
        scene_discovery = build_background_bank(
            list(tr_bgs) + tact_bgs + list_bgs + match_bgs + mut_bgs + comb_bgs, device=dev
        )
        door_discovery = build_background_bank(mand_bgs, device=dev)
        all_discovery = build_background_bank(
            list(tr_bgs) + tact_bgs + mand_bgs + list_bgs + match_bgs + mut_bgs + comb_bgs, device=dev
        )

        # Fill any missing foreground maps (e.g. choice distractors or k=2 shots) via border bank-matching
        def _merge_bank(
            imgs: torch.Tensor,
            fg: torch.Tensor,
            valid: torch.Tensor,
            bank_disc=scene_discovery,
            prefer_bank: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            b_fg, b_valid = discover_via_bank_matching(imgs, bank_disc)
            if prefer_bank:
                merged_fg = torch.where(b_valid.view(-1, 1, 1), b_fg, fg)
            else:
                merged_fg = torch.where(valid.view(-1, 1, 1), fg, b_fg)
            return merged_fg, valid | b_valid

        tact_fg, tact_valid = _merge_bank(tact_imgs, tact_fg, tact_valid, scene_discovery)
        mand_fg, mand_valid = _merge_bank(mand_imgs, mand_fg, mand_valid, door_discovery)
        match_sfg, match_svalid = _merge_bank(match_samples, match_sfg, match_svalid, scene_discovery)
        # Prefer clean (object-free) scene bank on centered glyph cards before falling back to group median!
        mut_sfg, mut_svalid = _merge_bank(mut_samples, mut_sfg, mut_svalid, clean_scene_discovery, prefer_bank=True)
        comb_sfg, comb_svalid = _merge_bank(
            comb_samples, comb_sfg, comb_svalid, clean_scene_discovery, prefer_bank=True
        )

        def _bank_choices(choices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            b, n, c, h, w = choices.shape
            c_fg, c_val = discover_via_bank_matching(choices.reshape(b * n, c, h, w), clean_scene_discovery)
            if not bool(c_val.all()):
                c_fg2, c_val2 = discover_via_bank_matching(choices.reshape(b * n, c, h, w), scene_discovery)
                c_fg = torch.where(c_val.view(-1, 1, 1), c_fg, c_fg2)
                c_val = c_val | c_val2
            return c_fg.reshape(b, n, h, w), c_val.reshape(b, n)

        list_cfg, list_cvalid = _bank_choices(list_choices)
        match_cfg, match_cvalid = _bank_choices(match_choices)
        mut_cfg, mut_cvalid = _bank_choices(mut_choices)
        comb_cfg, comb_cvalid = _bank_choices(comb_choices)

        scene_bg_bank = scene_discovery.bg_bank
        door_bg_bank = door_discovery.bg_bank if door_discovery.bg_bank.size(0) > 0 else all_discovery.bg_bank

    total_epochs = max(epochs, max(checkpoint_epochs)) if checkpoint_epochs else epochs
    ckpt_set = set(checkpoint_epochs) if checkpoint_epochs else set()
    n_batches = min(8, max(2, train_bundle.k_shots))
    # Cosine anneal main backbone group; keep episodic routing scalar group active during post-warmup phase
    n_groups = len(optimizer.param_groups)
    total_opt_steps = max(total_epochs * n_batches, 1)

    def _lr_lambda_main(step: int) -> float:
        import math

        progress = min(1.0, step / total_opt_steps)
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * progress))

    def _lr_lambda_routing(step: int) -> float:
        import math

        warmup_steps = int(total_opt_steps * 0.45)
        if step <= warmup_steps:
            return 1.0
        post_prog = min(1.0, (step - warmup_steps) / max(total_opt_steps - warmup_steps, 1))
        return 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * post_prog))

    lambdas = [_lr_lambda_main] + [_lr_lambda_routing for _ in range(n_groups - 1)]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)

    # Pre-stack full episodic memory source pairs (raw RGB, updated once per epoch via mask-free recomposition)
    ep_all_samples = torch.cat([mut_samples, comb_samples], dim=0)
    ep_all_sfg = torch.cat([mut_sfg, comb_sfg], dim=0)
    ep_all_sval = torch.cat([mut_svalid, comb_svalid], dim=0)
    ep_all_choices = torch.cat([mut_choices, comb_choices], dim=0)
    ep_all_cfg = torch.cat([mut_cfg, comb_cfg], dim=0)
    ep_all_cval = torch.cat([mut_cvalid, comb_cvalid], dim=0)
    ep_all_targets = torch.cat([mut_target, comb_target], dim=0)
    ep_all_scids = torch.cat([mut_scidx, comb_scidx], dim=0)
    ep_all_tcids = torch.cat([mut_tcidx, comb_tcidx], dim=0)
    ep_all_scols = torch.cat([mut_scol, comb_scol], dim=0)
    ep_all_tcols = torch.cat([mut_tcol, comb_tcol], dim=0)

    def _split_chunks(n_items: int, chunks: int) -> list[torch.Tensor]:
        perm = torch.randperm(n_items, device=dev)
        return [c for c in torch.tensor_split(perm, chunks) if c.numel() > 0]

    paused_eval_sec = 0.0
    total_steps = 0
    last_loss = 0.0

    # Flat-minima EMA weight averaging over perceptual backbone (activates in final 50% so convergence isn't lagged)
    ema_start_epoch = max(1, int(total_epochs * 0.50))
    ema_decay = 0.96
    ema_state: dict[str, torch.Tensor] = {}
    ema_active = False

    def _update_ema() -> None:
        nonlocal ema_active
        with torch.no_grad():
            for name, p in model.named_parameters():
                if not p.requires_grad or name.startswith("episodic_head."):
                    continue
                if name not in ema_state:
                    ema_state[name] = p.detach().clone()
                else:
                    ema_state[name].mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
            ema_active = True

    def _swap_ema_weights(apply_ema: bool, backup: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        saved: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name not in ema_state:
                    continue
                if apply_ema:
                    saved[name] = p.detach().clone()
                    p.copy_(ema_state[name])
                elif backup is not None and name in backup:
                    p.copy_(backup[name])
        return saved

    for epoch_idx in range(1, total_epochs + 1):
        model.train()

        # Disjoint mini-batch partitions so every training example is seen ONCE per epoch
        tact_chunks = _split_chunks(tact_imgs.size(0), n_batches)
        list_chunks = _split_chunks(list_choices.size(0), n_batches)
        mand_chunks = _split_chunks(mand_imgs.size(0), n_batches)
        track_chunks = _split_chunks(track_frames.size(0), n_batches)
        match_chunks = _split_chunks(match_samples.size(0), n_batches)
        ep_chunks = _split_chunks(ep_all_samples.size(0), n_batches)

        # Build one strictly background-swapped unified memory bank for this epoch (zero confounder leakage!)
        with torch.no_grad():
            ep_mem_s, _, _ = recompose_mask_free(
                ep_all_samples, ep_all_sfg, ep_all_sval, scene_bg_bank, swap_prob=1.0, allow_hflip=False, max_shift=0
            )
            ep_t_raw = ep_all_choices[torch.arange(ep_all_choices.size(0), device=dev), ep_all_targets]
            ep_t_fg_raw = ep_all_cfg[torch.arange(ep_all_cfg.size(0), device=dev), ep_all_targets]
            ep_t_val_raw = ep_all_cval[torch.arange(ep_all_cval.size(0), device=dev), ep_all_targets]
            ep_mem_t, _, _ = recompose_mask_free(
                ep_t_raw, ep_t_fg_raw, ep_t_val_raw, scene_bg_bank, swap_prob=1.0, allow_hflip=False, max_shift=0
            )
            mem_tact_imgs, _, _ = recompose_mask_free(
                tact_imgs, tact_fg, tact_valid, scene_bg_bank, swap_prob=1.0, allow_hflip=False, max_shift=0
            )
            list_t_all_raw = list_choices[torch.arange(list_choices.size(0), device=dev), list_target]
            list_t_all_fg = list_cfg[torch.arange(list_cfg.size(0), device=dev), list_target]
            list_t_all_val = list_cvalid[torch.arange(list_cvalid.size(0), device=dev), list_target]
            mem_list_imgs, _, _ = recompose_mask_free(
                list_t_all_raw,
                list_t_all_fg,
                list_t_all_val,
                scene_bg_bank,
                swap_prob=1.0,
                allow_hflip=False,
                max_shift=0,
            )
            mem_mand_imgs, _, _ = recompose_mask_free(
                mand_imgs, mand_fg, mand_valid, door_bg_bank, swap_prob=1.0, allow_hflip=False, max_shift=0
            )

        for b_idx in range(n_batches):
            optimizer.zero_grad()

            ti = tact_chunks[b_idx % len(tact_chunks)]
            li = list_chunks[b_idx % len(list_chunks)]
            mi = mand_chunks[b_idx % len(mand_chunks)]
            tri = track_chunks[b_idx % len(track_chunks)]
            mai = match_chunks[b_idx % len(match_chunks)]
            epi = ep_chunks[b_idx % len(ep_chunks)]

            # 1. Tact (natural objects: balanced FACT + Pro-RandConv + cutout + Tier-1 geometry)
            t_in, t_fg, t_val = recompose_mask_free(
                tact_imgs[ti],
                tact_fg[ti],
                tact_valid[ti],
                scene_bg_bank,
                swap_prob=1.0,
                allow_hflip=True,
                max_shift=6,
                fact_prob=0.30,
                randconv_prob=0.15,
                cutout_prob=0.12,
                max_rot_rad=0.32,
                scale_jitter=0.12,
            )
            tact_out = model.forward_tact(t_in)
            loss_tact = F.cross_entropy(tact_out.global_logits, tact_cidx[ti])

            # 2. Listener (natural objects: balanced FACT + Pro-RandConv + cutout + Tier-1 geometry)
            l_in, l_fg, l_val = recompose_choices_mask_free(
                list_choices[li],
                list_cfg[li],
                list_cvalid[li],
                scene_bg_bank,
                swap_prob=1.0,
                allow_hflip=True,
                max_shift=6,
                fact_prob=0.30,
                randconv_prob=0.15,
                cutout_prob=0.12,
                max_rot_rad=0.32,
                scale_jitter=0.12,
            )
            list_out = model.forward_listener(l_in, list_qidx[li])
            loss_listener = F.cross_entropy(list_out.choice_logits, list_target[li])

            # 3. Mand (color-defined: NEVER jitter foreground color! Flip horizontally so left-side locks are seen!)
            m_in, m_fg, m_val = recompose_mask_free(
                mand_imgs[mi],
                mand_fg[mi],
                mand_valid[mi],
                door_bg_bank,
                swap_prob=1.0,
                allow_hflip=True,
                max_shift=10,
                max_rot_rad=0.22,
                scale_jitter=0.14,
            )
            mand_out = model.forward_mand(m_in)
            loss_mand = F.cross_entropy(mand_out.key_logits, mand_kidx[mi])

            # 4. Tracking
            track_out = model.forward_tracking(track_frames[tri])
            loss_tracking = F.smooth_l1_loss(track_out.pred_center, track_centers[tri]) * 5.0

            # 5. Matching (vehicles: balanced FACT + Pro-RandConv + cutout + Tier-1 geometry)
            ms_in, ms_fg, ms_val = recompose_mask_free(
                match_samples[mai],
                match_sfg[mai],
                match_svalid[mai],
                scene_bg_bank,
                swap_prob=1.0,
                allow_hflip=True,
                max_shift=6,
                fact_prob=0.30,
                randconv_prob=0.15,
                cutout_prob=0.12,
                max_rot_rad=0.32,
                scale_jitter=0.12,
            )
            mc_in, _, _ = recompose_choices_mask_free(
                match_choices[mai],
                match_cfg[mai],
                match_cvalid[mai],
                scene_bg_bank,
                swap_prob=1.0,
                allow_hflip=True,
                max_shift=6,
                fact_prob=0.30,
                randconv_prob=0.15,
                cutout_prob=0.12,
                max_rot_rad=0.32,
                scale_jitter=0.12,
            )
            match_out = model.forward_matching(ms_in, mc_in)
            loss_matching = F.cross_entropy(match_out.choice_logits, match_target[mai])

            # 6 & 7. Mutual + Combinatorial glyphs (font stroke/shear aug for unseen Comic/Times fonts; true RGB!)
            glyph_cj = 0.0
            eps_in, eps_fg, eps_val = recompose_mask_free(
                ep_all_samples[epi],
                ep_all_sfg[epi],
                ep_all_sval[epi],
                scene_bg_bank,
                swap_prob=0.95,
                allow_hflip=False,
                max_shift=6,
                fg_color_jitter_prob=glyph_cj,
                font_aug_prob=0.45,
                max_rot_rad=0.22,
                scale_jitter=0.12,
            )
            epc_in, epc_fg, epc_val = recompose_choices_mask_free(
                ep_all_choices[epi],
                ep_all_cfg[epi],
                ep_all_cval[epi],
                scene_bg_bank,
                swap_prob=0.95,
                allow_hflip=False,
                max_shift=6,
                fg_color_jitter_prob=glyph_cj,
                font_aug_prob=0.45,
                max_rot_rad=0.22,
                scale_jitter=0.12,
            )
            ep_tb = ep_all_targets[epi]

            # Gather target images + self-discovered fg maps for shared identity & episodic LOPO loss
            l_tb = list_target[li]
            list_t_imgs = l_in[torch.arange(l_in.size(0), device=dev), l_tb]
            list_t_fg = l_fg[torch.arange(l_fg.size(0), device=dev), l_tb]
            list_t_val = l_val[torch.arange(l_val.size(0), device=dev), l_tb]

            ep_t_imgs = epc_in[torch.arange(epc_in.size(0), device=dev), ep_tb]
            ep_t_fg = epc_fg[torch.arange(epc_fg.size(0), device=dev), ep_tb]
            ep_t_val = epc_val[torch.arange(epc_val.size(0), device=dev), ep_tb]

            all_imgs = torch.cat(
                [t_in, list_t_imgs, m_in, ms_in, eps_in, ep_t_imgs],
                dim=0,
            )
            all_labels = torch.cat(
                [
                    tact_cidx[ti],
                    list_qidx[li],
                    mand_cidx[mi],
                    match_cidx[mai],
                    ep_all_scids[epi],
                    ep_all_tcids[epi],
                ],
                dim=0,
            )
            all_colors = torch.cat(
                [
                    tact_col[ti],
                    list_col[li],
                    mand_col[mi],
                    match_col[mai],
                    ep_all_scols[epi],
                    ep_all_tcols[epi],
                ],
                dim=0,
            )
            all_self_fg = torch.cat(
                [t_fg, list_t_fg, m_fg, ms_fg, eps_fg, ep_t_fg, tr_fg[tri]],
                dim=0,
            )
            all_self_valid = torch.cat(
                [t_val, list_t_val, m_val, ms_val, eps_val, ep_t_val, tr_valid[tri]],
                dim=0,
            )

            # True-RGB rows for decoupled chromatic head: Mand locks + canonical glyphs (plus Tracking in aux_batch)
            n_t = t_in.size(0)
            n_l = list_t_imgs.size(0)
            n_m = m_in.size(0)
            n_ma = ms_in.size(0)
            color_valid_mask = torch.zeros(all_imgs.size(0), device=dev, dtype=torch.bool)
            color_valid_mask[n_t + n_l : n_t + n_l + n_m] = True
            color_valid_mask[n_t + n_l + n_m + n_ma :] = True

            # MixStyle mask: enable ONLY on natural objects (Tact/Listener/Matching); NEVER on Mand locks or glyphs!
            mix_valid_mask = torch.zeros(all_imgs.size(0), device=dev, dtype=torch.bool)
            mix_valid_mask[: n_t + n_l] = True
            mix_valid_mask[n_t + n_l + n_m : n_t + n_l + n_m + n_ma] = True

            aux_batch: dict[str, torch.Tensor] = {
                "all_concept_imgs": all_imgs,
                "all_concept_labels": all_labels,
                "all_color_labels": all_colors,
                "color_valid_mask": color_valid_mask,
                "mix_valid_mask": mix_valid_mask,
                "track_frames": track_frames[tri],
                "track_cids": track_cidx[tri],
                "track_colors": track_col[tri],
                "self_fg_maps": all_self_fg,
                "self_fg_valid": all_self_valid,
                "ep_samples": eps_in,
                "ep_choices": epc_in,
                "ep_targets": ep_tb,
                "ep_sample_cids": ep_all_scids[epi],
                "ep_target_cids": ep_all_tcids[epi],
                "ep_mem_samples": ep_mem_s,
                "ep_mem_targets": ep_mem_t,
                "ep_mem_left_cids": ep_all_scids,
                "ep_mem_right_cids": ep_all_tcids,
                "ep_query_slot_idx": epi,
                "mem_tact_imgs": mem_tact_imgs,
                "mem_tact_cids": tact_cidx,
                "mem_list_imgs": mem_list_imgs,
                "mem_list_cids": list_qidx,
                "mem_mand_imgs": mem_mand_imgs,
                "mem_mand_cids": mand_cidx,
                "n_tact_batch": torch.tensor(n_t, device=dev),
                "n_list_batch": torch.tensor(n_l, device=dev),
                "n_mand_batch": torch.tensor(n_m, device=dev),
                "epoch_idx": torch.tensor(epoch_idx, device=dev),
                "total_epochs": torch.tensor(total_epochs, device=dev),
            }

            loss = (
                loss_tact
                + loss_listener
                + loss_mand
                + loss_tracking
                + loss_matching
                + model.compute_auxiliary_loss(aux_batch)
            )

            # Mask-free two-view supervised contrastive invariance:
            # Arbitrary-color glyphs (Mutual/Combinatorial) get 30% foreground color jitter;
            # Natural objects (Tact/Listener/Matching) and Mand locks keep true RGB (0.0)!
            sc_raw_list = list_choices[li][torch.arange(li.size(0), device=dev), l_tb]
            sc_raw_list_fg = list_cfg[li][torch.arange(li.size(0), device=dev), l_tb]
            sc_raw_list_val = list_cvalid[li][torch.arange(li.size(0), device=dev), l_tb]

            sc_raw_ept = ep_all_choices[epi][torch.arange(epi.size(0), device=dev), ep_tb]
            sc_raw_ept_fg = ep_all_cfg[epi][torch.arange(epi.size(0), device=dev), ep_tb]
            sc_raw_ept_val = ep_all_cval[epi][torch.arange(epi.size(0), device=dev), ep_tb]

            sc_rgb_imgs = torch.cat([tact_imgs[ti], sc_raw_list, match_samples[mai]], dim=0)
            sc_rgb_fg = torch.cat([tact_fg[ti], sc_raw_list_fg, match_sfg[mai]], dim=0)
            sc_rgb_val = torch.cat([tact_valid[ti], sc_raw_list_val, match_svalid[mai]], dim=0)

            sc_glyph_imgs = torch.cat([ep_all_samples[epi], sc_raw_ept], dim=0)
            sc_glyph_fg = torch.cat([ep_all_sfg[epi], sc_raw_ept_fg], dim=0)
            sc_glyph_val = torch.cat([ep_all_sval[epi], sc_raw_ept_val], dim=0)

            sc_lbl_b = torch.cat(
                [tact_cidx[ti], list_qidx[li], match_cidx[mai], ep_all_scids[epi], ep_all_tcids[epi], mand_cidx[mi]],
                dim=0,
            )
            v1_n, _, _ = recompose_mask_free(
                sc_rgb_imgs,
                sc_rgb_fg,
                sc_rgb_val,
                scene_bg_bank,
                swap_prob=1.0,
                allow_hflip=True,
                max_shift=6,
                fact_prob=0.30,
                randconv_prob=0.15,
                max_rot_rad=0.30,
                scale_jitter=0.12,
            )
            v2_n, _, _ = recompose_mask_free(
                sc_rgb_imgs,
                sc_rgb_fg,
                sc_rgb_val,
                scene_bg_bank,
                swap_prob=1.0,
                allow_hflip=True,
                max_shift=6,
                fact_prob=0.30,
                randconv_prob=0.15,
                max_rot_rad=0.30,
                scale_jitter=0.12,
            )
            v1_g, _, _ = recompose_mask_free(
                sc_glyph_imgs,
                sc_glyph_fg,
                sc_glyph_val,
                scene_bg_bank,
                swap_prob=1.0,
                allow_hflip=False,
                fg_color_jitter_prob=glyph_cj,
                font_aug_prob=0.45,
                max_rot_rad=0.20,
                scale_jitter=0.10,
            )
            v2_g, _, _ = recompose_mask_free(
                sc_glyph_imgs,
                sc_glyph_fg,
                sc_glyph_val,
                scene_bg_bank,
                swap_prob=1.0,
                allow_hflip=False,
                fg_color_jitter_prob=glyph_cj,
                font_aug_prob=0.45,
                max_rot_rad=0.20,
                scale_jitter=0.10,
            )
            v1_m, _, _ = recompose_mask_free(
                mand_imgs[mi], mand_fg[mi], mand_valid[mi], door_bg_bank, swap_prob=1.0, allow_hflip=True, max_shift=10
            )
            v2_m, _, _ = recompose_mask_free(
                mand_imgs[mi], mand_fg[mi], mand_valid[mi], door_bg_bank, swap_prob=1.0, allow_hflip=True, max_shift=10
            )
            v1 = torch.cat([v1_n, v1_g, v1_m], dim=0)
            v2 = torch.cat([v2_n, v2_g, v2_m], dim=0)
            emb_sc = torch.cat([model.encode_embedding(v1), model.encode_embedding(v2)], dim=0)
            loss_sc = _supervised_contrastive_loss(emb_sc, torch.cat([sc_lbl_b, sc_lbl_b], dim=0), temp=0.14)
            loss = loss + 0.7 * loss_sc

            loss.backward()
            # Clip each param group independently so compact episodic routing scalars never starve CNN gradients
            for grp_idx, grp in enumerate(optimizer.param_groups):
                torch.nn.utils.clip_grad_norm_(grp["params"], max_norm=2.0 if grp_idx == 0 else 5.0)
            optimizer.step()
            scheduler.step()
            if epoch_idx >= ema_start_epoch:
                _update_ema()

            total_steps += 1
            last_loss = float(loss.detach().item())

        if on_checkpoint is not None and epoch_idx in ckpt_set:
            eval_t0 = time.perf_counter()
            train_elapsed = eval_t0 - t0 - paused_eval_sec
            backup = _swap_ema_weights(apply_ema=True) if ema_active else None
            model.calibrate_novelty(train_bundle, dev)
            ckpt_stats = TrainStats(
                method_name="mask_free_episodic",
                epochs=epoch_idx,
                total_steps=total_steps,
                wall_time_sec=round(train_elapsed, 4),
                final_loss=round(last_loss, 4),
            )
            on_checkpoint(epoch_idx, ckpt_stats)
            if ema_active and epoch_idx < total_epochs:
                _swap_ema_weights(apply_ema=False, backup=backup)
            paused_eval_sec += time.perf_counter() - eval_t0

    if not ckpt_set or total_epochs not in ckpt_set:
        if ema_active:
            _swap_ema_weights(apply_ema=True)
        model.calibrate_novelty(train_bundle, dev)

    wall = time.perf_counter() - t0 - paused_eval_sec
    return TrainStats(
        method_name="mask_free_episodic",
        epochs=total_epochs,
        total_steps=total_steps,
        wall_time_sec=round(wall, 4),
        final_loss=round(last_loss, 4),
    )
