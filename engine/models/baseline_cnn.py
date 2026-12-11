"""Baseline tiny CNN from scratch with separate task heads.

Intentionally mirrors standard supervised baselines:
- Global average pooling over full scene (easily latches onto background/door shortcuts).
- Separate per-task heads (zero shared concept map -> ~0% Tier 3 cross-task transfer).
- Softmax max-probability confidence (classic overconfident failure on Tier 2 novelty).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from engine.concepts import ALL_CONCEPT_IDS, CONCEPT_TO_INDEX, train_concept_ids_for_task
from engine.models.base import (
    LabModel,
    ListenerOutput,
    MandOutput,
    MatchingOutput,
    TactOutput,
    TrackingOutput,
)
from engine.suites import TaskTrainBundle


class BaselineCNN(LabModel):
    """Tiny laptop-friendly CNN with separate task heads."""

    model_name = "baseline_cnn"

    def __init__(self, embed_dim: int = 64) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_concepts = len(ALL_CONCEPT_IDS)
        self.tact_global_indices = [CONCEPT_TO_INDEX[c] for c in train_concept_ids_for_task("tact")]
        self.listener_global_indices = [CONCEPT_TO_INDEX[c] for c in train_concept_ids_for_task("listener")]

        # Lightweight 3-block vision encoder
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=False),
        )

        # Separate task heads (no shared prototype space)
        self.tact_head = nn.Linear(embed_dim, len(self.tact_global_indices))
        self.listener_query_emb = nn.Embedding(self.num_concepts, embed_dim)
        self.listener_head = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 1),
        )
        self.mand_head = nn.Linear(embed_dim, 4)

        # Tracking head concatenates temporal frame embeddings
        self.tracking_head = nn.Sequential(
            nn.Linear(embed_dim * 4, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 2),
        )
        # Matching head compares concatenated pair features
        self.matching_head = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 1),
        )
        # Separate directional relational heads (naturally susceptible to Reversal Curse & transitivity failure)
        self.mutual_head = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 1),
        )
        self.combinatorial_head = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 1),
        )

        self.register_buffer("novelty_threshold", torch.tensor(0.45))

    def gradcam_target_layer(self) -> nn.Module:
        return self.conv3

    def encode_spatial(self, images: torch.Tensor) -> torch.Tensor:
        x = self.conv1(images)
        x = self.conv2(x)
        return self.conv3(x)

    def encode_embedding(self, images: torch.Tensor) -> torch.Tensor:
        feat = self.encode_spatial(images)
        return feat.mean(dim=(2, 3))

    def forward_tact(
        self,
        images: torch.Tensor,
        candidate_indices: torch.Tensor | None = None,
    ) -> TactOutput:
        emb = self.encode_embedding(images)
        local_logits = self.tact_head(emb)  # (B, 4)
        probs = F.softmax(local_logits, dim=-1)
        novelty = 1.0 - probs.max(dim=-1).values

        global_logits = torch.full(
            (images.size(0), self.num_concepts),
            fill_value=-1e4,
            device=images.device,
            dtype=local_logits.dtype,
        )
        idx_tensor = torch.tensor(self.tact_global_indices, device=images.device, dtype=torch.long)
        global_logits[:, idx_tensor] = local_logits
        if candidate_indices is not None:
            mask = torch.zeros(self.num_concepts, device=images.device, dtype=torch.bool)
            mask[candidate_indices] = True
            pred_global = global_logits.masked_fill(~mask.unsqueeze(0), -1e4).argmax(dim=-1)
        else:
            pred_global = global_logits.argmax(dim=-1)
        return TactOutput(
            global_logits=global_logits,
            predicted_concept_idx=pred_global,
            novelty_score=novelty,
            is_unknown=novelty > self.novelty_threshold,
        )

    def forward_listener(self, choices: torch.Tensor, query_concept_idx: torch.Tensor) -> ListenerOutput:
        b, n, c, h, w = choices.shape
        flat_emb = self.encode_embedding(choices.reshape(b * n, c, h, w)).reshape(b, n, -1)
        q_emb = self.listener_query_emb(query_concept_idx).unsqueeze(1).expand(-1, n, -1)
        scores = self.listener_head(torch.cat([flat_emb, q_emb], dim=-1)).squeeze(-1)  # (B, 3)
        probs = F.softmax(scores, dim=-1)
        novelty = 1.0 - probs.max(dim=-1).values
        return ListenerOutput(
            choice_logits=scores,
            predicted_choice=scores.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.novelty_threshold,
        )

    def forward_mand(self, images: torch.Tensor) -> MandOutput:
        emb = self.encode_embedding(images)
        logits = self.mand_head(emb)
        probs = F.softmax(logits, dim=-1)
        novelty = 1.0 - probs.max(dim=-1).values
        return MandOutput(
            key_logits=logits,
            predicted_key_idx=logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.novelty_threshold,
        )

    def forward_tracking(self, frames: torch.Tensor) -> TrackingOutput:
        b, t, c, h, w = frames.shape
        flat_emb = self.encode_embedding(frames.reshape(b * t, c, h, w)).reshape(b, t * self.embed_dim)
        coords = torch.sigmoid(self.tracking_head(flat_emb))
        # Baseline lacks explicit OOD awareness for tracking; use constant low novelty
        novelty = torch.full((b,), 0.15, device=frames.device)
        return TrackingOutput(
            pred_center=coords,
            novelty_score=novelty,
            is_unknown=novelty > self.novelty_threshold,
        )

    def forward_matching(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        return self._forward_pair_head(self.matching_head, sample, choices)

    def forward_mutual(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        return self._forward_pair_head(self.mutual_head, sample, choices)

    def forward_combinatorial(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        return self._forward_pair_head(self.combinatorial_head, sample, choices)

    def _forward_pair_head(
        self,
        head: nn.Module,
        sample: torch.Tensor,
        choices: torch.Tensor,
    ) -> MatchingOutput:
        b, n, c, h, w = choices.shape
        s_emb = self.encode_embedding(sample).unsqueeze(1).expand(-1, n, -1)
        c_emb = self.encode_embedding(choices.reshape(b * n, c, h, w)).reshape(b, n, -1)
        scores = head(torch.cat([s_emb, c_emb], dim=-1)).squeeze(-1)
        probs = F.softmax(scores, dim=-1)
        novelty = 1.0 - probs.max(dim=-1).values
        return MatchingOutput(
            choice_logits=scores,
            predicted_choice=scores.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.novelty_threshold,
        )

    @torch.no_grad()
    def calibrate_novelty(self, train_bundle: TaskTrainBundle, device: torch.device) -> None:
        self.eval()
        scores: list[torch.Tensor] = []
        if train_bundle.tact:
            imgs = torch.stack([e.image for e in train_bundle.tact]).to(device)
            scores.append(self.forward_tact(imgs).novelty_score)
        if train_bundle.mand:
            imgs = torch.stack([e.image for e in train_bundle.mand]).to(device)
            scores.append(self.forward_mand(imgs).novelty_score)
        if scores:
            all_scores = torch.cat(scores, dim=0)
            thr = torch.quantile(all_scores, 0.95).clamp(0.15, 0.70)
            self.novelty_threshold.copy_(thr)
