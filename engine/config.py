"""Configuration dataclasses for Generalization Lab experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass(frozen=True)
class LabConfig:
    """Core benchmark and training configuration."""

    image_size: int = 96
    sequence_len: int = 4
    k_shots: tuple[int, ...] = (2, 5, 10)
    epoch_checkpoints: tuple[int, ...] = (15, 35, 70)
    shortcut_strength: float = 1.0
    seed: int = 42
    device: str = "auto"
    assets_dir: str | None = None
    brackets_config: str | None = None
    output_dir: str = "public/runs"
    eval_episodes_per_split: int = 40
    epochs: int = 70
    batch_size: int = 16
    learning_rate: float = 1e-3
    heatmap_samples_per_model: int = 12
    extra: dict[str, float | int | str] = field(default_factory=dict)

    def resolve_device(self) -> torch.device:
        if self.device != "auto":
            return torch.device(self.device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def resolve_output_dir(self) -> Path:
        return Path(self.output_dir)
