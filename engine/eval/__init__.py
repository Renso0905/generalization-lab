"""Evaluation, Grad-CAM cheating heatmaps, Focus Score, and benchmark runners."""

from engine.eval.attribution import HeatmapArtifact, compute_focus_score, compute_gradcam
from engine.eval.metrics import ContenderReport, evaluate_contender
from engine.eval.runner import DEFAULT_CONTENDERS, run_benchmark_suite

__all__ = [
    "HeatmapArtifact",
    "compute_focus_score",
    "compute_gradcam",
    "ContenderReport",
    "evaluate_contender",
    "DEFAULT_CONTENDERS",
    "run_benchmark_suite",
]
