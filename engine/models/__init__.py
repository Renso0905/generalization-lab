"""Plug-in model registry for Generalization Lab."""

from engine.models.base import (
    LabModel,
    ListenerOutput,
    MandOutput,
    MatchingOutput,
    TactOutput,
    TrackingOutput,
)
from engine.models.baseline_cnn import BaselineCNN
from engine.models.episodic_memory import EpisodicMemoryNet
from engine.models.unified_proto import UnifiedProtoNet

MODEL_REGISTRY: dict[str, type[LabModel]] = {
    "baseline_cnn": BaselineCNN,
    "unified_proto": UnifiedProtoNet,
    "episodic_memory": EpisodicMemoryNet,
}


def build_model(name: str, **kwargs: object) -> LabModel:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](**kwargs)  # type: ignore[arg-type]


__all__ = [
    "LabModel",
    "TactOutput",
    "ListenerOutput",
    "MandOutput",
    "TrackingOutput",
    "MatchingOutput",
    "BaselineCNN",
    "UnifiedProtoNet",
    "EpisodicMemoryNet",
    "MODEL_REGISTRY",
    "build_model",
]
