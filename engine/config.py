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
    k_shots: tuple[int, ...] = (1, 2, 5, 10)
    shortcut_strength: float = 1.0
    seed: int = 42
    device: str = "auto"
    assets_dir: str | None = None
    brackets_config: str | None = None
    output_dir: str = "public/runs"
    eval_episodes_per_split: int = 24
    epochs: int = 30
    batch_size: int = 16
    learning_rate: float = 1e-3
    heatmap_samples_per_model: int = 8
    extra: dict[str, float | int | str] = field(default_factory=dict)

    def resolve_device(self) -> torch.device:
        if self.device != "auto":
            return torch.device(self.device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def resolve_output_dir(self) -> Path:
        return Path(self.output_dir)
