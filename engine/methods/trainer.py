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
from engine.models.base import LabModel
from engine.models.unified_proto import UnifiedProtoNet
from engine.suites import TaskTrainBundle

METHOD_NAMES: tuple[str, ...] = ("standard_ce", "aug_wd", "supcon_focus")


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
) -> torch.Tensor:
    """Lightweight differentiable tensor augmentations (color/brightness/shift/background randomization)."""
    out = images.clone()
    b, c, h, w = out.shape

    bright = torch.empty((b, 1, 1, 1), device=out.device).uniform_(0.80, 1.20)
    contrast = torch.empty((b, 1, 1, 1), device=out.device).uniform_(0.80, 1.20)
    mean = out.mean(dim=(2, 3), keepdim=True)
    out = (out - mean) * contrast + mean * bright

    shift_y = int(torch.randint(-4, 5, (1,)).item())
    shift_x = int(torch.randint(-4, 5, (1,)).item())
    if shift_y != 0 or shift_x != 0:
        out = torch.roll(out, shifts=(shift_y, shift_x), dims=(2, 3))
        if masks is not None:
            masks = torch.roll(masks, shifts=(shift_y, shift_x), dims=(1, 2))

    if masks is not None and replace_bg_prob > 0.0:
        do_replace = torch.rand((b, 1, 1, 1), device=out.device) < replace_bg_prob
        rand_color = torch.rand((b, 3, 1, 1), device=out.device)
        noise = torch.randn((b, 3, h, w), device=out.device) * 0.08
        synth_bg = (rand_color + noise).clamp(0.0, 1.0)
        fg = masks.unsqueeze(1).clamp(0.0, 1.0)
        mixed = out * fg + synth_bg * (1.0 - fg)
        out = torch.where(do_replace, mixed, out)

    return out.clamp(0.0, 1.0)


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
    if isinstance(model, UnifiedProtoNet):
        attn = model.spatial_attention_map(images)
        down_mask = F.interpolate(masks.unsqueeze(1), size=attn.shape[-2:], mode="area")
        fg_mass = (attn * (down_mask > 0.05).float()).sum(dim=(1, 2, 3))
        return (1.0 - fg_mass).mean()
    feat = model.encode_spatial(images)
    energy = feat.pow(2).mean(dim=1, keepdim=True)
    energy = energy / (energy.sum(dim=(2, 3), keepdim=True) + 1e-6)
    down_mask = F.interpolate(masks.unsqueeze(1), size=energy.shape[-2:], mode="area")
    fg_mass = (energy * (down_mask > 0.05).float()).sum(dim=(1, 2, 3))
    return (1.0 - fg_mass).mean()


def _color_targets_from_concept_indices(concept_indices: torch.Tensor) -> torch.Tensor:
    colors = [COLOR_TO_INDEX[CONCEPTS_BY_ID[ALL_CONCEPT_IDS[int(idx)]].color] for idx in concept_indices.tolist()]
    return torch.tensor(colors, device=concept_indices.device, dtype=torch.long)


def _augment_choices(
    choices: torch.Tensor,
    masks: torch.Tensor,
    replace_bg_prob: float,
) -> torch.Tensor:
    b, n, c, h, w = choices.shape
    return _augment_images(
        choices.reshape(b * n, c, h, w),
        masks.reshape(b * n, h, w),
        replace_bg_prob=replace_bg_prob,
    ).reshape(b, n, c, h, w)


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

    torch.manual_seed(seed)
    dev = device if device is not None else torch.device("cpu")
    model.to(dev)
    model.train()

    weight_decay = 5e-2 if method_name == "aug_wd" else (1e-2 if method_name == "supcon_focus" else 1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Pre-stack task tensors on device
    tact_imgs = torch.stack([e.image for e in train_bundle.tact]).to(dev)
    tact_masks = torch.stack([e.target_mask for e in train_bundle.tact]).to(dev)
    tact_cidx = torch.tensor([e.concept_index for e in train_bundle.tact], device=dev, dtype=torch.long)

    list_choices = torch.stack([e.choices for e in train_bundle.listener]).to(dev)
    list_masks = torch.stack([e.choice_masks for e in train_bundle.listener]).to(dev)
    list_qidx = torch.tensor([e.query_concept_index for e in train_bundle.listener], device=dev, dtype=torch.long)
    list_target = torch.tensor([e.target_index for e in train_bundle.listener], device=dev, dtype=torch.long)

    mand_imgs = torch.stack([e.image for e in train_bundle.mand]).to(dev)
    mand_masks = torch.stack([e.lock_mask for e in train_bundle.mand]).to(dev)
    mand_kidx = torch.tensor([e.key_index for e in train_bundle.mand], device=dev, dtype=torch.long)
    mand_cidx = torch.tensor([e.concept_index for e in train_bundle.mand], device=dev, dtype=torch.long)

    track_frames = torch.stack([e.frames for e in train_bundle.tracking]).to(dev)
    track_centers = torch.stack([e.target_center for e in train_bundle.tracking]).to(dev)
    track_cidx = torch.tensor([e.concept_index for e in train_bundle.tracking], device=dev, dtype=torch.long)

    match_samples = torch.stack([e.sample for e in train_bundle.matching]).to(dev)
    match_smasks = torch.stack([e.sample_mask for e in train_bundle.matching]).to(dev)
    match_choices = torch.stack([e.choices for e in train_bundle.matching]).to(dev)
    match_cmasks = torch.stack([e.choice_masks for e in train_bundle.matching]).to(dev)
    match_target = torch.tensor([e.target_index for e in train_bundle.matching], device=dev, dtype=torch.long)
    match_cidx = torch.tensor([e.sample_concept_index for e in train_bundle.matching], device=dev, dtype=torch.long)

    mut_samples = torch.stack([e.sample for e in train_bundle.mutual]).to(dev)
    mut_smasks = torch.stack([e.sample_mask for e in train_bundle.mutual]).to(dev)
    mut_choices = torch.stack([e.choices for e in train_bundle.mutual]).to(dev)
    mut_cmasks = torch.stack([e.choice_masks for e in train_bundle.mutual]).to(dev)
    mut_target = torch.tensor([e.target_index for e in train_bundle.mutual], device=dev, dtype=torch.long)
    mut_scidx = torch.tensor([e.sample_concept_index for e in train_bundle.mutual], device=dev, dtype=torch.long)
    mut_tcidx = torch.tensor([e.target_concept_index for e in train_bundle.mutual], device=dev, dtype=torch.long)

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
        t_in = _augment_images(tact_imgs, tact_masks, replace_bg_prob=bg_mix_prob) if use_aug else tact_imgs
        tact_out = model.forward_tact(t_in)
        loss_tact = F.cross_entropy(tact_out.global_logits, tact_cidx)

        # 2. Listener
        l_in = _augment_choices(list_choices, list_masks, bg_mix_prob) if use_aug else list_choices
        list_out = model.forward_listener(l_in, list_qidx)
        loss_listener = F.cross_entropy(list_out.choice_logits, list_target)

        # 3. Mand
        m_in = _augment_images(mand_imgs, mand_masks, replace_bg_prob=bg_mix_prob) if use_aug else mand_imgs
        mand_out = model.forward_mand(m_in)
        loss_mand = F.cross_entropy(mand_out.key_logits, mand_kidx)

        # 4. Tracking
        track_out = model.forward_tracking(track_frames)
        loss_tracking = F.smooth_l1_loss(track_out.pred_center, track_centers) * 5.0

        # 5. Matching
        ms_in = _augment_images(match_samples, match_smasks, replace_bg_prob=bg_mix_prob) if use_aug else match_samples
        mc_in = _augment_choices(match_choices, match_cmasks, bg_mix_prob) if use_aug else match_choices
        match_out = model.forward_matching(ms_in, mc_in)
        loss_matching = F.cross_entropy(match_out.choice_logits, match_target)

        # 6. Mutual Entailment (Visual Letter Cards)
        mus_in = _augment_images(mut_samples, mut_smasks, replace_bg_prob=bg_mix_prob) if use_aug else mut_samples
        muc_in = _augment_choices(mut_choices, mut_cmasks, bg_mix_prob) if use_aug else mut_choices
        mut_out = model.forward_mutual(mus_in, muc_in)
        loss_mutual = F.cross_entropy(mut_out.choice_logits, mut_target)

        # 7. Combinatorial Entailment (Visual Number Cards)
        cs_in = _augment_images(comb_samples, comb_smasks, replace_bg_prob=bg_mix_prob) if use_aug else comb_samples
        cc_in = _augment_choices(comb_choices, comb_cmasks, bg_mix_prob) if use_aug else comb_choices
        comb_out = model.forward_combinatorial(cs_in, cc_in)
        loss_comb = F.cross_entropy(comb_out.choice_logits, comb_target)

        loss = loss_tact + loss_listener + loss_mand + loss_tracking + loss_matching + loss_mutual + loss_comb

        # Shared concept/attribute/equivalence supervision for UnifiedProtoNet
        if isinstance(model, UnifiedProtoNet):
            listener_target_imgs = l_in[torch.arange(l_in.size(0), device=dev), list_target]
            listener_target_masks = list_masks[torch.arange(list_masks.size(0), device=dev), list_target]
            mut_target_imgs = muc_in[torch.arange(muc_in.size(0), device=dev), mut_target]
            comb_target_imgs = cc_in[torch.arange(cc_in.size(0), device=dev), comb_target]

            all_concept_imgs = torch.cat(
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
            )
            all_concept_labels = torch.cat(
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
            )
            emb_all = model.encode_embedding(all_concept_imgs)
            protos = F.normalize(model.concept_prototypes, dim=-1)
            scale = model.logit_scale.clamp(1.0, 25.0)
            loss_proto = F.cross_entropy(torch.matmul(emb_all, protos.T) * scale, all_concept_labels)

            color_targets = _color_targets_from_concept_indices(all_concept_labels)
            loss_color = F.cross_entropy(model.color_head(emb_all), color_targets)

            # Pull equivalent relational pairs (A=B, B=C) tightly together in symmetric equivalence space
            eq_s = model.encode_equivalence(torch.cat([mus_in, cs_in], dim=0))
            eq_t = model.encode_equivalence(torch.cat([mut_target_imgs, comb_target_imgs], dim=0))
            loss_equiv_align = (1.0 - (eq_s * eq_t).sum(dim=-1)).mean()

            focus_imgs = torch.cat([t_in, listener_target_imgs, m_in, ms_in, mus_in, cs_in], dim=0)
            focus_masks = torch.cat(
                [tact_masks, listener_target_masks, mand_masks, match_smasks, mut_smasks, comb_smasks], dim=0
            )
            loss_focus_proto = _foreground_attention_loss(model, focus_imgs, focus_masks)

            loss = loss + 0.8 * loss_proto + 0.6 * loss_color + 0.7 * loss_equiv_align + 0.6 * loss_focus_proto

        if method_name == "supcon_focus":
            sc_imgs = torch.cat([tact_imgs, mand_imgs, match_samples, mut_samples, comb_samples], dim=0)
            sc_masks = torch.cat([tact_masks, mand_masks, match_smasks, mut_smasks, comb_smasks], dim=0)
            labels_sc = torch.cat([tact_cidx, mand_cidx, match_cidx, mut_scidx, comb_scidx], dim=0)
            view1 = _augment_images(sc_imgs, sc_masks, replace_bg_prob=0.85)
            view2 = _augment_images(sc_imgs, sc_masks, replace_bg_prob=0.85)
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
