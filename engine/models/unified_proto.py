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
            nn.SiLU(inplace=True),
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
        return self.conv3[0]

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

    def _bubble_novelty(self, emb: torch.Tensor) -> torch.Tensor:
        """Compute minimum cosine distance to any active prototype bubble (higher = more novel)."""
        protos = self._effective_prototypes()
        if bool(self.proto_active.any()):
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

    def forward_tact(self, images: torch.Tensor) -> TactOutput:
        emb = self.encode_embedding(images)
        protos = self._effective_prototypes()
        scale = self.logit_scale.clamp(1.0, 25.0)
        global_logits = torch.matmul(emb, protos.T) * scale
        if bool(self.proto_active.any()):
            masked = global_logits.masked_fill(~self.proto_active.unsqueeze(0), -1e4)
            pred = masked.argmax(dim=-1)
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

        # Novelty: either query concept has no active bubble OR best choice is far from query bubble
        best_sim = torch.einsum("bnd,bd->bn", c_emb, q_proto).max(dim=-1).values
        dist_novelty = 1.0 - best_sim
        if bool(self.proto_active.any()):
            unseen_query = ~self.proto_active[query_concept_idx]
            dist_novelty = torch.where(unseen_query, torch.ones_like(dist_novelty), dist_novelty)
        return ListenerOutput(
            choice_logits=choice_logits,
            predicted_choice=choice_logits.argmax(dim=-1),
            novelty_score=dist_novelty,
            is_unknown=dist_novelty > self.global_novelty_threshold,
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

        # Novelty combines bubble distance with color-head non-mand probability
        bubble_nov = self._bubble_novelty(emb)
        color_probs = F.softmax(color_logits_all, dim=-1)
        non_mand_prob = 1.0 - color_probs[:, color_idx].sum(dim=-1)
        novelty = 0.65 * bubble_nov + 0.35 * non_mand_prob
        return MandOutput(
            key_logits=key_logits,
            predicted_key_idx=key_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def forward_tracking(self, frames: torch.Tensor) -> TrackingOutput:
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

        # Extract embedding weighted by the tracked final-frame spatial map for Tier 2 novelty check
        pooled = torch.einsum("bhw,bchw->bc", probs, last_feat)
        tracked_emb = F.normalize(self.proj(pooled), dim=-1)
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
            # Collect final-frame embeddings of tracked shapes
            imgs = torch.stack([e.frames[-1] for e in train_bundle.tracking])
            _collect(imgs, [e.concept_index for e in train_bundle.tracking])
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
        self.bubble_radii.fill_(0.38)

        in_dist_values: list[float] = []
        for cid, vecs in by_concept.items():
            stacked = torch.stack(vecs, dim=0)
            center = F.normalize(stacked.mean(dim=0), dim=-1)
            dists = 1.0 - torch.matmul(stacked, center)
            # Bubble radius covers observed intra-concept spread plus tight safety margin
            radius = float(dists.max().item()) + 0.12 if len(vecs) > 1 else 0.24
            radius = max(0.18, min(0.55, radius))
            self.proto_active[cid] = True
            self.bubble_centers[cid] = center
            self.bubble_radii[cid] = radius
            in_dist_values.extend(dists.cpu().tolist())

        if in_dist_values:
            q95 = float(torch.quantile(torch.tensor(in_dist_values), 0.95).item())
            self.global_novelty_threshold.fill_(max(0.22, min(0.45, q95 + 0.14)))
