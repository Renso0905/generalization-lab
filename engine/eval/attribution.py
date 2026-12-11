"""Grad-CAM cheating heatmaps, exact-mask Focus Score, and 3-panel PNG inspection strips."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from engine.models.base import LabModel


@dataclass(frozen=True)
class HeatmapArtifact:
    """Saved diagnostic record for a single cheating-heatmap inspection card."""

    sample_id: str
    contender_id: str
    task: str
    tier: str
    concept_id: str
    confounder_name: str
    predicted_label: str
    ground_truth_label: str
    is_correct: bool
    focus_score: float
    target_area_ratio: float
    image_rel_path: str


def compute_focus_score(heatmap: torch.Tensor, target_mask: torch.Tensor) -> float:
    """Fraction of positive attribution mass landing inside the exact target/lock binary mask."""
    hmap = heatmap.detach().float().clamp(min=0.0)
    mask = (target_mask.detach().float() > 0.5).float()
    total = float(hmap.sum().item())
    if total <= 1e-8:
        return 0.0
    inside = float((hmap * mask).sum().item())
    return max(0.0, min(1.0, inside / total))


def compute_gradcam(
    model: LabModel,
    image: torch.Tensor,
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Compute upsampled HiResCAM / Grad-CAM heatmap (H, W) in [0, 1], with InputxGrad fallback.

    Attaches the backward gradient hook directly to the FIRST target-layer activation tensor
    produced for the batch-size-1 target image `x`. This prevents multi-call corruption when
    shared backbones also encode context/choice images in the same forward pass, and uses
    elementwise spatial gradient weighting (HiResCAM) so spatial-attention models and GAP CNNs
    are attributed fairly on equal footing.
    """
    model.eval()
    target_layer = model.gradcam_target_layer()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_mod: torch.nn.Module, _inp: object, out: torch.Tensor) -> None:
        if not activations and isinstance(out, torch.Tensor) and out.requires_grad and out.shape[0] == 1:
            activations.append(out)
            out.register_hook(lambda g: gradients.append(g.detach()))

    h_fwd = target_layer.register_forward_hook(_fwd_hook)

    try:
        x = image.unsqueeze(0).to(device).detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        scalar_score = score_fn(x)
        scalar_score.backward()

        h, w = image.shape[-2], image.shape[-1]
        if activations and gradients:
            act = activations[0].detach()  # (1, C, fh, fw)
            grad = gradients[0].detach()  # (1, C, fh, fw)
            if act.shape == grad.shape:
                # HiResCAM: identical to Grad-CAM for GAP CNNs, spatially faithful for attention pooling
                cam = F.relu((grad * act).sum(dim=1, keepdim=True))
                cam_up = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
                max_val = float(cam_up.max().item())
                if max_val > 1e-8:
                    return (cam_up / max_val).cpu()

        # Fallback: absolute input x gradient saliency
        if x.grad is not None:
            sal = (x.grad.detach() * x.detach()).abs().sum(dim=1)[0]
            max_val = float(sal.max().item())
            if max_val > 1e-8:
                return (sal / max_val).cpu()
        return torch.zeros((h, w), dtype=torch.float32)
    finally:
        h_fwd.remove()
        model.zero_grad(set_to_none=True)


def _jet_like_colormap(heat: np.ndarray) -> np.ndarray:
    """Map [0, 1] heatmap array (H, W) -> RGB uint8 (H, W, 3) using a warm amber/crimson lab palette."""
    v = np.clip(heat, 0.0, 1.0)
    # Dark slate -> teal -> amber -> crimson (clean, legible, non-neon)
    r = np.clip(np.where(v < 0.5, v * 0.6, 0.3 + (v - 0.5) * 1.4), 0.0, 1.0)
    g = np.clip(np.where(v < 0.5, 0.12 + v * 1.25, 0.75 - (v - 0.5) * 1.25), 0.0, 1.0)
    b = np.clip(np.where(v < 0.4, 0.25 + v * 0.8, 0.57 - (v - 0.4) * 0.9), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def save_cheating_strip_png(
    image: torch.Tensor,
    target_mask: torch.Tensor,
    heatmap: torch.Tensor,
    output_path: Path,
    scale: int = 2,
) -> None:
    """Save a 3-panel inspection PNG: [Original | Exact Target/Lock Mask | Grad-CAM Heatmap Overlay]."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img_np = (image.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    mask_np = (target_mask.detach().cpu().numpy() > 0.5).astype(np.float32)
    heat_np = heatmap.detach().cpu().clamp(0.0, 1.0).numpy()

    # Panel 1: Original stimulus
    p1 = img_np

    # Panel 2: Exact ground-truth target/lock mask highlighted in crisp emerald over dimmed scene
    p2 = (img_np.astype(np.float32) * (0.35 + 0.65 * mask_np[:, :, None])).astype(np.uint8)
    # Highlight mask contour slightly
    tint = np.array([34, 197, 94], dtype=np.float32)
    p2 = np.clip(
        p2.astype(np.float32) * (1.0 - 0.22 * mask_np[:, :, None]) + tint * (0.22 * mask_np[:, :, None]), 0, 255
    ).astype(np.uint8)

    # Panel 3: Grad-CAM overlay
    cmap = _jet_like_colormap(heat_np)
    alpha = (0.18 + 0.62 * heat_np)[:, :, None]
    p3 = np.clip(img_np.astype(np.float32) * (1.0 - alpha) + cmap.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    # Concatenate with crisp 2px dividers
    h = img_np.shape[0]
    divider = np.full((h, 2, 3), 24, dtype=np.uint8)
    strip = np.concatenate([p1, divider, p2, divider, p3], axis=1)
    pil_strip = Image.fromarray(strip)
    if scale > 1:
        pil_strip = pil_strip.resize((pil_strip.width * scale, pil_strip.height * scale), Image.Resampling.NEAREST)
    pil_strip.save(output_path)
