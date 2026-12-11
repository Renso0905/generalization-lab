"""Standardized episode dataclasses for Tasks 1-5 (Perceptual) and 6-7 (Relational RFT)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TactEpisode:
    """Task 1: Name an object from a single image."""

    image: torch.Tensor  # (3, H, W)
    target_mask: torch.Tensor  # (H, W)
    concept_id: str
    concept_index: int  # global concept index in CONCEPT_TO_INDEX
    task_label: int  # 0..3 for known tact classes, -1 for novel/cross-task
    tier: str  # "train" | "clean" | "tier1" | "tier2" | "tier3"
    is_novel: bool
    confounder_name: str
    exemplar_id: str
    transfer_tag: str = ""
    color_index: int = -1


@dataclass(frozen=True)
class ListenerEpisode:
    """Task 2: Given 3 images + target concept name, pick the matching image."""

    choices: torch.Tensor  # (3, 3, H, W)
    choice_masks: torch.Tensor  # (3, H, W)
    query_concept_id: str
    query_concept_index: int
    target_index: int  # 0..2, or -1 if none present (Tier 2)
    trap_index: int | None  # index of shortcut-trap distractor in Tier 1/3
    tier: str
    is_novel: bool
    choice_concepts: tuple[str, str, str]
    choice_confounders: tuple[str, str, str]
    transfer_tag: str = ""
    target_color_index: int = -1


@dataclass(frozen=True)
class MandEpisode:
    """Task 3: See a locked door -> request the matching key."""

    image: torch.Tensor  # (3, H, W)
    lock_mask: torch.Tensor  # (H, W) — strictly the lock pixels, not the door
    concept_id: str
    concept_index: int
    key_index: int  # 0..3 for silver/gold/red/blue key, -1 for novel (purple)
    key_label: str
    tier: str
    is_novel: bool
    door_name: str
    exemplar_id: str
    transfer_tag: str = ""
    color_index: int = -1


@dataclass(frozen=True)
class TrackingEpisode:
    """Task 4: Track a moving object across T=4 2D frames."""

    frames: torch.Tensor  # (T, 3, H, W)
    target_mask: torch.Tensor  # (H, W) on final frame
    target_center: torch.Tensor  # (2,) normalized (cx, cy) in [0, 1] on final frame
    concept_id: str
    concept_index: int
    tier: str
    is_novel: bool
    confounder_name: str
    exemplar_id: str
    transfer_tag: str = ""
    color_index: int = -1


@dataclass(frozen=True)
class MatchingEpisode:
    """Task 5: Given 1 sample image + 3 choices, pick the matching concept."""

    sample: torch.Tensor  # (3, H, W)
    sample_mask: torch.Tensor  # (H, W)
    choices: torch.Tensor  # (3, 3, H, W)
    choice_masks: torch.Tensor  # (3, H, W)
    sample_concept_id: str
    sample_concept_index: int
    target_index: int  # 0..2, or -1 if novel/no-match
    trap_index: int | None  # index of shortcut-trap distractor sharing sample background
    is_non_identical: bool
    tier: str
    is_novel: bool
    choice_concepts: tuple[str, str, str]
    choice_confounders: tuple[str, str, str]
    transfer_tag: str = ""
    sample_color_index: int = -1


@dataclass(frozen=True)
class RelationalEpisode:
    """Tasks 6 & 7: 3-choice Visual Relational Entailment (Mutual on Letters, Combinatorial on Numbers)."""

    sample: torch.Tensor  # (3, H, W)
    sample_mask: torch.Tensor  # (H, W)
    choices: torch.Tensor  # (3, 3, H, W)
    choice_masks: torch.Tensor  # (3, H, W)
    sample_concept_id: str
    sample_concept_index: int
    target_concept_id: str
    target_concept_index: int  # -1 for Tier 2 novel/unpaired items
    target_index: int  # 0..2, or -1 if novel/no-match
    trap_index: int | None  # index of shortcut-trap distractor sharing sample background
    task_name: str  # "mutual" or "combinatorial"
    tier: str
    is_novel: bool
    sample_confounder: str
    choice_concepts: tuple[str, str, str]
    choice_confounders: tuple[str, str, str]
    transfer_tag: str = ""
    sample_color_index: int = -1
    target_color_index: int = -1
