"""Unified brain-inspired prototype ('bubble') architecture.

Key inductive biases designed to pass Tier 1 (anti-shortcut), Tier 2 (novelty), and Tier 3 (cross-task transfer):
1. Shared vision encoder + learned spatial foreground-attention pooling (focuses on target/lock,
   ignores background/door).
2. Mental-map prototype 'bubbles' (center + radius per concept) in a shared L2-normalized embedding space:
   - Tact, Listener, Mand, and Matching all read/write the SAME concept space -> enables zero-shot
     Tact <-> Listener and Tact -> Matching transfer.
3. Explicit distance-based Tier 2 novelty gate: inputs outside all prototype bubble radii flag 'unknown'.
4. Shared color-attribute head attached to the foreground-attended embedding: enables zero-shot
   Tact/Matching/Tracking -> Mand transfer when a learned color/shape appears on a door lock.
5. Motion-salient spatial correlation tracker: tracks frame-to-frame feature change across the spatial map,
   enabling zero-shot Any Object -> Tracking transfer.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from engine.concepts import ALL_CONCEPT_IDS, COLOR_TO_INDEX, COLOR_VOCAB, CONCEPT_TO_INDEX
from engine.models.base import (
    LabModel,
    ListenerOutput,
    MandOutput,
    MatchingOutput,
    TactOutput,
    TrackingOutput,
)
from engine.suites import MAND_KEY_ORDER, TaskTrainBundle


class UnifiedProtoNet(LabModel):
    """Shared foreground-attended encoder + mental-map prototype bubbles + modular relational heads."""

    model_name = "unified_proto"

    def __init__(self, embed_dim: int = 64) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_concepts = len(ALL_CONCEPT_IDS)
        self.num_colors = len(COLOR_VOCAB)

        # Shared lightweight spatial encoder
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 20, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 20),
            nn.SiLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(20, 40, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 40),
            nn.SiLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(40, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, embed_dim),
            nn.SiLU(inplace=False),
        )

        # Learned foreground spatial attention gate (helps isolate target/lock vs background/door)
        self.fg_attn = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim // 2, 1, kernel_size=1),
        )

        # Embedding projection into shared L2-normalized mental map
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )

        # Shared symmetric equivalence projection (maps equivalent stimuli A=B, B=C into the same cluster)
        self.equiv_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )

        # Shared concept prototype bank ('bubbles') updated via both gradient and episodic calibration
        self.concept_prototypes = nn.Parameter(F.normalize(torch.randn(self.num_concepts, embed_dim), dim=-1))
        self.logit_scale = nn.Parameter(torch.tensor(8.0))

        # Shared color-attribute head (supports Tact/Matching/Tracking -> Mand zero-shot key binding)
        self.color_head = nn.Linear(embed_dim, self.num_colors)
        self.mand_color_indices = [
            COLOR_TO_INDEX["silver"],
            COLOR_TO_INDEX["gold"],
            COLOR_TO_INDEX["red"],
            COLOR_TO_INDEX["blue"],
        ]
        self.mand_concept_indices = [CONCEPT_TO_INDEX[cid] for cid in MAND_KEY_ORDER]

        # Motion-salient spatial tracker head operating on temporal feature differences
        self.motion_head = nn.Sequential(
            nn.Conv2d(embed_dim * 2, 24, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 1, kernel_size=1),
        )

        # Non-parametric bubble statistics calibrated after training
        self.register_buffer("proto_active", torch.zeros(self.num_concepts, dtype=torch.bool))
        self.register_buffer("bubble_centers", torch.zeros(self.num_concepts, embed_dim))
        self.register_buffer("bubble_radii", torch.full((self.num_concepts,), 0.45))
        self.register_buffer("global_novelty_threshold", torch.tensor(0.38))

    def gradcam_target_layer(self) -> nn.Module:
        return self.conv3

    def encode_spatial(self, images: torch.Tensor) -> torch.Tensor:
        x = self.conv1(images)
        x = self.conv2(x)
        return self.conv3(x)

    def spatial_attention_map(self, images: torch.Tensor) -> torch.Tensor:
        """Return normalized spatial foreground attention weights (B, 1, h, w)."""
        feat = self.encode_spatial(images)
        logits = self.fg_attn(feat)
        b, _, h, w = logits.shape
        weights = F.softmax(logits.reshape(b, -1), dim=-1).reshape(b, 1, h, w)
        return weights

    def spatial_focus_map(self, images: torch.Tensor) -> torch.Tensor:
        return self.spatial_attention_map(images)

    def compute_auxiliary_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Prototype alignment, true-color supervision, contrastive equivalence, and foreground focus."""
        all_imgs = batch["all_concept_imgs"]
        all_labels = batch["all_concept_labels"]
        all_colors = batch["all_color_labels"]

        emb_all = self.encode_embedding(all_imgs)
        protos = F.normalize(self.concept_prototypes, dim=-1)
        scale = self.logit_scale.clamp(1.0, 25.0)
        loss_proto = F.cross_entropy(torch.matmul(emb_all, protos.T) * scale, all_labels)
        loss_color = F.cross_entropy(self.color_head(emb_all), all_colors)

        # Contrastive symmetric equivalence loss: pull (sample, target) together and push non-matching
        # choices apart in equivalence space to prevent embedding collapse.
        rel_samples = batch["rel_samples"]
        rel_choices = batch["rel_choices"]  # (B, 3, C, H, W)
        rel_targets = batch["rel_targets"]  # (B,)
        b_rel, n_rel, c_rel, h_rel, w_rel = rel_choices.shape
        eq_s = self.encode_equivalence(rel_samples)  # (B, D)
        eq_c = self.encode_equivalence(rel_choices.reshape(b_rel * n_rel, c_rel, h_rel, w_rel)).reshape(
            b_rel, n_rel, -1
        )
        eq_t = eq_c[torch.arange(b_rel, device=rel_choices.device), rel_targets]
        sim_choices = torch.einsum("bd,bnd->bn", eq_s, eq_c) / 0.15
        loss_equiv_contrast = F.cross_entropy(sim_choices, rel_targets)
        # Mild symmetric pull between positive pairs (bounded by contrastive repulsion above)
        loss_equiv_pull = (1.0 - (eq_s * eq_t).sum(dim=-1)).mean()
        loss_equiv = 0.7 * loss_equiv_contrast + 0.25 * loss_equiv_pull

        # Foreground attention concentration on exact shifted target/lock masks
        focus_imgs = batch["focus_imgs"]
        focus_masks = batch["focus_masks"]
        attn = self.spatial_attention_map(focus_imgs)
        down_mask = F.interpolate(focus_masks.unsqueeze(1), size=attn.shape[-2:], mode="area")
        fg_mass = (attn * (down_mask > 0.05).float()).sum(dim=(1, 2, 3))
        loss_focus = (1.0 - fg_mass).mean()

        return 0.8 * loss_proto + 0.6 * loss_color + 0.6 * loss_equiv + 0.8 * loss_focus

    def encode_embedding(self, images: torch.Tensor) -> torch.Tensor:
        feat = self.encode_spatial(images)
        attn_logits = self.fg_attn(feat)
        b, c, h, w = feat.shape
        attn = F.softmax(attn_logits.reshape(b, 1, h * w), dim=-1)
        pooled = torch.bmm(attn, feat.reshape(b, c, h * w).transpose(1, 2)).squeeze(1)
        return F.normalize(self.proj(pooled), dim=-1)

    def _effective_prototypes(self) -> torch.Tensor:
        """Blend calibrated bubble centers (for concepts seen in any task) with learned prototypes."""
        learned = F.normalize(self.concept_prototypes, dim=-1)
        if not bool(self.proto_active.any()):
            return learned
        active = self.proto_active.unsqueeze(-1)
        calibrated = F.normalize(self.bubble_centers + 1e-8, dim=-1)
        return torch.where(active, calibrated, learned)

    def _bubble_novelty(
        self,
        emb: torch.Tensor,
        subset_indices: list[int] | None = None,
    ) -> torch.Tensor:
        """Compute minimum cosine distance to active prototype bubbles (higher = more novel)."""
        protos = self._effective_prototypes()
        if subset_indices is not None:
            idx_t = torch.tensor(subset_indices, device=emb.device, dtype=torch.long)
            active_protos = protos[idx_t]
            active_radii = self.bubble_radii[idx_t]
        elif bool(self.proto_active.any()):
            active_protos = protos[self.proto_active]
            active_radii = self.bubble_radii[self.proto_active]
        else:
            active_protos = protos
            active_radii = self.bubble_radii
        dists = 1.0 - torch.matmul(emb, active_protos.T)  # (B, K)
        # Excess distance beyond each bubble's calibrated radius
        min_dist, nearest_idx = dists.min(dim=-1)
        nearest_radius = active_radii[nearest_idx]
        return min_dist - nearest_radius + self.global_novelty_threshold

    def forward_tact(
        self,
        images: torch.Tensor,
        candidate_indices: torch.Tensor | None = None,
    ) -> TactOutput:
        emb = self.encode_embedding(images)
        protos = self._effective_prototypes()
        scale = self.logit_scale.clamp(1.0, 25.0)
        global_logits = torch.matmul(emb, protos.T) * scale
        if candidate_indices is not None:
            mask = torch.zeros(self.num_concepts, device=images.device, dtype=torch.bool)
            mask[candidate_indices] = True
            pred = global_logits.masked_fill(~mask.unsqueeze(0), -1e4).argmax(dim=-1)
            novelty = self._bubble_novelty(emb, subset_indices=candidate_indices.tolist())
        elif bool(self.proto_active.any()):
            masked = global_logits.masked_fill(~self.proto_active.unsqueeze(0), -1e4)
            pred = masked.argmax(dim=-1)
            novelty = self._bubble_novelty(emb)
        else:
            pred = global_logits.argmax(dim=-1)
            novelty = self._bubble_novelty(emb)
        return TactOutput(
            global_logits=global_logits,
            predicted_concept_idx=pred,
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def forward_listener(self, choices: torch.Tensor, query_concept_idx: torch.Tensor) -> ListenerOutput:
        b, n, c, h, w = choices.shape
        c_emb = self.encode_embedding(choices.reshape(b * n, c, h, w)).reshape(b, n, -1)
        protos = self._effective_prototypes()
        q_proto = protos[query_concept_idx]  # (B, D)
        scale = self.logit_scale.clamp(1.0, 25.0)
        choice_logits = torch.einsum("bnd,bd->bn", c_emb, q_proto) * scale

        # Visual novelty only (no symbol-table shortcut): distance from queried prototype to closest choice
        best_sim = torch.einsum("bnd,bd->bn", c_emb, q_proto).max(dim=-1).values
        min_dist = 1.0 - best_sim
        q_radius = self.bubble_radii[query_concept_idx]
        novelty = min_dist - q_radius + self.global_novelty_threshold
        return ListenerOutput(
            choice_logits=choice_logits,
            predicted_choice=choice_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def forward_mand(self, images: torch.Tensor) -> MandOutput:
        emb = self.encode_embedding(images)
        protos = self._effective_prototypes()
        scale = self.logit_scale.clamp(1.0, 25.0)

        # Combine lock-prototype similarity with shared color-attribute logits (enables Tier 3 cross->mand)
        mand_idx = torch.tensor(self.mand_concept_indices, device=images.device, dtype=torch.long)
        proto_logits = torch.matmul(emb, protos[mand_idx].T) * scale

        color_logits_all = self.color_head(emb)
        color_idx = torch.tensor(self.mand_color_indices, device=images.device, dtype=torch.long)
        mand_color_logits = color_logits_all[:, color_idx]
        key_logits = 0.5 * proto_logits + 0.5 * mand_color_logits

        # Excess novelty relative to the 4 known lock bubbles + non-mand color probability excess
        bubble_nov = self._bubble_novelty(emb, subset_indices=self.mand_concept_indices)
        color_probs = F.softmax(color_logits_all, dim=-1)
        non_mand_prob = 1.0 - color_probs[:, color_idx].sum(dim=-1)
        color_excess = (non_mand_prob - 0.35).clamp(min=0.0)
        novelty = bubble_nov + 0.35 * color_excess
        return MandOutput(
            key_logits=key_logits,
            predicted_key_idx=key_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def _track_center_and_embedding(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c, h, w = frames.shape
        feats = self.encode_spatial(frames.reshape(b * t, c, h, w))
        _, ch, fh, fw = feats.shape
        feats = feats.reshape(b, t, ch, fh, fw)

        # Motion cue: absolute change between final frame and previous frame + final frame appearance
        last_feat = feats[:, -1]
        motion_diff = torch.abs(feats[:, -1] - feats[:, -2])
        if t >= 3:
            motion_diff = 0.65 * motion_diff + 0.35 * torch.abs(feats[:, -1] - feats[:, 0])
        heatmap_logits = self.motion_head(torch.cat([last_feat, motion_diff], dim=1)).reshape(b, fh * fw)
        probs = F.softmax(heatmap_logits, dim=-1).reshape(b, fh, fw)

        # Soft-argmax normalized coordinates (cx, cy) in [0, 1]
        ys = torch.linspace(0.5 / fh, 1.0 - 0.5 / fh, fh, device=frames.device)
        xs = torch.linspace(0.5 / fw, 1.0 - 0.5 / fw, fw, device=frames.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        cx = (probs * grid_x.unsqueeze(0)).sum(dim=(1, 2))
        cy = (probs * grid_y.unsqueeze(0)).sum(dim=(1, 2))
        pred_center = torch.stack([cx, cy], dim=-1)

        # Extract embedding weighted by the tracked final-frame spatial map
        pooled = torch.einsum("bhw,bchw->bc", probs, last_feat)
        tracked_emb = F.normalize(self.proj(pooled), dim=-1)
        return pred_center, tracked_emb

    def forward_tracking(self, frames: torch.Tensor) -> TrackingOutput:
        pred_center, tracked_emb = self._track_center_and_embedding(frames)
        novelty = self._bubble_novelty(tracked_emb)
        return TrackingOutput(
            pred_center=pred_center,
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def encode_equivalence(self, images: torch.Tensor) -> torch.Tensor:
        """Map images into a symmetric L2-normalized equivalence space where A=B, B=C collapse together."""
        base = self.encode_embedding(images)
        return F.normalize(self.equiv_proj(base), dim=-1)

    def forward_matching(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        b, n, c, h, w = choices.shape
        s_emb = self.encode_embedding(sample)  # (B, D)
        c_emb = self.encode_embedding(choices.reshape(b * n, c, h, w)).reshape(b, n, -1)
        scale = self.logit_scale.clamp(1.0, 25.0)
        sims = torch.einsum("bd,bnd->bn", s_emb, c_emb)
        choice_logits = sims * scale
        # Tier 2 novelty: check whether the sample itself falls outside known concept bubbles
        novelty = self._bubble_novelty(s_emb)
        return MatchingOutput(
            choice_logits=choice_logits,
            predicted_choice=choice_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def _forward_equivalence_array(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        b, n, c, h, w = choices.shape
        s_base = self.encode_embedding(sample)
        s_eq = F.normalize(self.equiv_proj(s_base), dim=-1)
        c_base = self.encode_embedding(choices.reshape(b * n, c, h, w))
        c_eq = F.normalize(self.equiv_proj(c_base), dim=-1).reshape(b, n, -1)
        scale = self.logit_scale.clamp(1.0, 25.0)
        choice_logits = torch.einsum("bd,bnd->bn", s_eq, c_eq) * scale
        novelty = self._bubble_novelty(s_base)
        return MatchingOutput(
            choice_logits=choice_logits,
            predicted_choice=choice_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def forward_mutual(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        return self._forward_equivalence_array(sample, choices)

    def forward_combinatorial(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        return self._forward_equivalence_array(sample, choices)

    @torch.no_grad()
    def calibrate_novelty(self, train_bundle: TaskTrainBundle, device: torch.device) -> None:
        """Build mental-map prototype 'bubbles' (center + radius) from all 5 disjoint training tasks."""
        self.eval()
        by_concept: dict[int, list[torch.Tensor]] = {}

        def _collect(images: torch.Tensor, concept_indices: list[int]) -> None:
            embs = self.encode_embedding(images.to(device))
            for emb, cid in zip(embs, concept_indices):
                by_concept.setdefault(cid, []).append(emb)

        if train_bundle.tact:
            _collect(
                torch.stack([e.image for e in train_bundle.tact]),
                [e.concept_index for e in train_bundle.tact],
            )
        if train_bundle.listener:
            # Collect target choice images -> binds animals learned in Listener into shared mental map!
            imgs = torch.stack([e.choices[e.target_index] for e in train_bundle.listener])
            _collect(imgs, [e.query_concept_index for e in train_bundle.listener])
        if train_bundle.mand:
            _collect(
                torch.stack([e.image for e in train_bundle.mand]),
                [e.concept_index for e in train_bundle.mand],
            )
        if train_bundle.matching:
            _collect(
                torch.stack([e.sample for e in train_bundle.matching]),
                [e.sample_concept_index for e in train_bundle.matching],
            )
        if train_bundle.tracking:
            # Calibrate tracking bubbles using the EXACT motion-head pooled embedding used in forward_tracking!
            frames_t = torch.stack([e.frames for e in train_bundle.tracking]).to(device)
            _, tracked_embs = self._track_center_and_embedding(frames_t)
            for emb, cid in zip(tracked_embs, [e.concept_index for e in train_bundle.tracking]):
                by_concept.setdefault(cid, []).append(emb)
        if train_bundle.mutual:
            s_imgs = torch.stack([e.sample for e in train_bundle.mutual])
            t_imgs = torch.stack([e.choices[e.target_index] for e in train_bundle.mutual])
            _collect(s_imgs, [e.sample_concept_index for e in train_bundle.mutual])
            _collect(t_imgs, [e.target_concept_index for e in train_bundle.mutual])
        if train_bundle.combinatorial:
            s_imgs = torch.stack([e.sample for e in train_bundle.combinatorial])
            t_imgs = torch.stack([e.choices[e.target_index] for e in train_bundle.combinatorial])
            _collect(s_imgs, [e.sample_concept_index for e in train_bundle.combinatorial])
            _collect(t_imgs, [e.target_concept_index for e in train_bundle.combinatorial])

        self.proto_active.zero_()
        self.bubble_centers.zero_()
        self.bubble_radii.fill_(0.22)

        in_dist_values: list[float] = []
        for cid, vecs in by_concept.items():
            stacked = torch.stack(vecs, dim=0)
            center = F.normalize(stacked.mean(dim=0), dim=-1)
            dists = 1.0 - torch.matmul(stacked, center)
            # Quantile-based bubble radius prevents single outlier shots from inflating radii to 0.55
            if len(vecs) > 2:
                radius = float(torch.quantile(dists, 0.85).item()) + 0.04
            elif len(vecs) == 2:
                radius = float(dists.mean().item()) + 0.08
            else:
                radius = 0.18
            radius = max(0.08, min(0.28, radius))
            self.proto_active[cid] = True
            self.bubble_centers[cid] = center
            self.bubble_radii[cid] = radius
            in_dist_values.extend(dists.cpu().tolist())

        if in_dist_values:
            q90 = float(torch.quantile(torch.tensor(in_dist_values), 0.90).item())
            self.global_novelty_threshold.fill_(max(0.16, min(0.32, q90 + 0.06)))
