"""Unified LabModel interface supporting all 5 tasks, novelty detection, and Grad-CAM."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn

from engine.suites import TaskTrainBundle


@dataclass
class TactOutput:
    global_logits: torch.Tensor  # (B, num_all_concepts)
    predicted_concept_idx: torch.Tensor  # (B,) int64
    novelty_score: torch.Tensor  # (B,) higher = more likely novel/unknown
    is_unknown: torch.Tensor  # (B,) bool


@dataclass
class ListenerOutput:
    choice_logits: torch.Tensor  # (B, 3)
    predicted_choice: torch.Tensor  # (B,) int64
    novelty_score: torch.Tensor  # (B,)
    is_unknown: torch.Tensor  # (B,) bool


@dataclass
class MandOutput:
    key_logits: torch.Tensor  # (B, 4)
    predicted_key_idx: torch.Tensor  # (B,) int64
    novelty_score: torch.Tensor  # (B,)
    is_unknown: torch.Tensor  # (B,) bool


@dataclass
class TrackingOutput:
    pred_center: torch.Tensor  # (B, 2) normalized (cx, cy)
    novelty_score: torch.Tensor  # (B,)
    is_unknown: torch.Tensor  # (B,) bool


@dataclass
class MatchingOutput:
    choice_logits: torch.Tensor  # (B, 3)
    predicted_choice: torch.Tensor  # (B,) int64
    novelty_score: torch.Tensor  # (B,)
    is_unknown: torch.Tensor  # (B,) bool


class LabModel(nn.Module, ABC):
    """Base contract for every plug-in model (including future Phase 2 hypernetworks)."""

    model_name: str = "base"

    @abstractmethod
    def encode_spatial(self, images: torch.Tensor) -> torch.Tensor:
        """Return spatial feature map (B, C, h, w) used for attribution and representations."""

    @abstractmethod
    def encode_embedding(self, images: torch.Tensor) -> torch.Tensor:
        """Return L2-ready vector embedding (B, D) for an image batch."""

    @abstractmethod
    def gradcam_target_layer(self) -> nn.Module:
        """Return the convolutional layer hooked for Grad-CAM cheating heatmaps."""

    @abstractmethod
    def forward_tact(
        self,
        images: torch.Tensor,
        candidate_indices: torch.Tensor | None = None,
    ) -> TactOutput:
        """Task 1: Tact labeling (optional candidate_indices restricts argmax to a task subset)."""

    @abstractmethod
    def forward_listener(self, choices: torch.Tensor, query_concept_idx: torch.Tensor) -> ListenerOutput:
        """Task 2: Listener array of 3."""

    @abstractmethod
    def forward_mand(self, images: torch.Tensor) -> MandOutput:
        """Task 3: Mand key request from door+lock image."""

    @abstractmethod
    def forward_tracking(self, frames: torch.Tensor) -> TrackingOutput:
        """Task 4: VP-MTS tracking across (B, T, 3, H, W) frames."""

    @abstractmethod
    def forward_matching(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        """Task 5: VP-MTS matching sample against 3 choices."""

    @abstractmethod
    def forward_mutual(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        """Task 6: Mutual Entailment (visual letter cards, 3-choice)."""

    @abstractmethod
    def forward_combinatorial(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        """Task 7: Combinatorial Entailment (visual number cards, 3-choice)."""

    def spatial_focus_map(self, images: torch.Tensor) -> torch.Tensor | None:
        """Optional normalized spatial foreground map (B, 1, h, w) used by focus regularizers."""
        _ = images
        return None

    def compute_auxiliary_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Optional architecture-specific structural loss (prototype/attribute/equivalence/focus).

        Phase 2 generated models can override this hook without modifying trainer.py.
        """
        first_tensor = next(iter(batch.values()))
        return first_tensor.new_tensor(0.0, dtype=torch.float32)

    def calibrate_novelty(self, train_bundle: TaskTrainBundle, device: torch.device) -> None:
        """Optional post-training calibration of Tier 2 'I don't know' boundaries on train data."""
        _ = (train_bundle, device)

    def parameter_groups(self, base_lr: float, weight_decay: float) -> list[dict[str, object]]:
        """Optional optimizer parameter groups (lets models tune scalar gate/temperature LRs cleanly)."""
        return [{"params": list(self.parameters()), "lr": base_lr, "weight_decay": weight_decay}]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
