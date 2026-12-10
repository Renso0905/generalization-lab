"""Scene compositor producing RGB tensors alongside exact pixel-level target/lock masks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageEnhance

from engine.assets import AssetLibrary, CutoutAsset


@dataclass(frozen=True)
class ComposedScene:
    """Single rendered scene with exact target and confounder binary masks."""

    image: torch.Tensor  # float32 (3, H, W) in [0, 1]
    target_mask: torch.Tensor  # float32 (H, W) in {0, 1}
    confounder_mask: torch.Tensor  # float32 (H, W) in {0, 1}
    center: tuple[float, float]  # normalized (cx, cy) in [0, 1]
    concept_id: str
    exemplar_id: str
    confounder_name: str


@dataclass(frozen=True)
class ComposedSequence:
    """Short multi-frame tracking sequence with final target mask and normalized center."""

    frames: torch.Tensor  # float32 (T, 3, H, W) in [0, 1]
    target_mask: torch.Tensor  # float32 (H, W) on final frame
    confounder_mask: torch.Tensor  # float32 (H, W) on final frame
    trajectory: tuple[tuple[float, float], ...]  # normalized (cx, cy) per frame
    concept_id: str
    exemplar_id: str
    confounder_name: str


def _pil_rgb_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _apply_lighting(img: Image.Image, brightness: float, contrast: float) -> Image.Image:
    if abs(brightness - 1.0) > 1e-3:
        img = ImageEnhance.Brightness(img).enhance(brightness)
    if abs(contrast - 1.0) > 1e-3:
        img = ImageEnhance.Contrast(img).enhance(contrast)
    return img


def _paste_cutout(
    canvas_rgb: Image.Image,
    cutout: CutoutAsset,
    cx_px: float,
    cy_px: float,
    target_px: int,
    rotation_deg: float = 0.0,
) -> tuple[Image.Image, np.ndarray]:
    """Paste an RGBA cutout onto canvas_rgb and return updated image + exact pasted binary mask."""
    h, w = canvas_rgb.height, canvas_rgb.width
    sprite = cutout.rgba.resize((target_px, target_px), Image.Resampling.BILINEAR)
    if abs(rotation_deg) > 1e-3:
        sprite = sprite.rotate(rotation_deg, resample=Image.Resampling.BILINEAR, expand=True)

    sw, sh = sprite.size
    left = int(round(cx_px - sw / 2.0))
    top = int(round(cy_px - sh / 2.0))

    out = canvas_rgb.convert("RGBA")
    out.alpha_composite(sprite, dest=(left, top))

    # Build exact pasted binary mask on canvas coordinates
    alpha_layer = Image.new("L", (w, h), 0)
    sprite_alpha = sprite.getchannel("A")
    alpha_layer.paste(sprite_alpha, (left, top))
    mask = (np.asarray(alpha_layer, dtype=np.uint8) >= 128).astype(np.float32)
    return out.convert("RGB"), mask


def compose_object_scene(
    library: AssetLibrary,
    cutout: CutoutAsset,
    background_name: str,
    rng: np.random.Generator,
    image_size: int = 96,
    scale_range: tuple[float, float] = (0.46, 0.56),
    center_jitter: float = 0.08,
    rotation_range: tuple[float, float] = (-8.0, 8.0),
    brightness_range: tuple[float, float] = (0.95, 1.05),
    contrast_range: tuple[float, float] = (0.95, 1.05),
) -> ComposedScene:
    """Compose a single object/animal/vehicle onto a background with exact target mask."""
    bg = library.get_background(background_name).resize((image_size, image_size), Image.Resampling.BILINEAR)
    scale = float(rng.uniform(*scale_range))
    target_px = max(16, int(round(image_size * scale)))
    cx_norm = float(np.clip(0.5 + rng.uniform(-center_jitter, center_jitter), 0.22, 0.78))
    cy_norm = float(np.clip(0.5 + rng.uniform(-center_jitter, center_jitter), 0.22, 0.78))
    rot = float(rng.uniform(*rotation_range))

    composed, mask = _paste_cutout(
        bg,
        cutout,
        cx_px=cx_norm * image_size,
        cy_px=cy_norm * image_size,
        target_px=target_px,
        rotation_deg=rot,
    )
    composed = _apply_lighting(
        composed,
        brightness=float(rng.uniform(*brightness_range)),
        contrast=float(rng.uniform(*contrast_range)),
    )
    mask_t = torch.from_numpy(mask)
    return ComposedScene(
        image=_pil_rgb_to_tensor(composed),
        target_mask=mask_t,
        confounder_mask=1.0 - mask_t,
        center=(cx_norm, cy_norm),
        concept_id=cutout.concept_id,
        exemplar_id=cutout.exemplar_id,
        confounder_name=background_name,
    )


def compose_door_lock_scene(
    library: AssetLibrary,
    lock_cutout: CutoutAsset,
    door_name: str,
    rng: np.random.Generator,
    image_size: int = 96,
    scale_range: tuple[float, float] = (0.24, 0.30),
    jitter_xy: float = 0.06,
    rotation_range: tuple[float, float] = (-5.0, 5.0),
    brightness_range: tuple[float, float] = (0.95, 1.05),
    contrast_range: tuple[float, float] = (0.95, 1.05),
    allow_door_side_flip: bool = False,
) -> ComposedScene:
    """Compose a lock onto a door; target_mask isolates ONLY the lock (not the door)."""
    door = library.get_door(door_name).resize((image_size, image_size), Image.Resampling.BILINEAR)
    scale = float(rng.uniform(*scale_range))
    lock_px = max(14, int(round(image_size * scale)))

    # Locks sit near the door latch by default; Tier 1 can also shift position/side
    base_cx = 0.66 if (not allow_door_side_flip or rng.random() < 0.6) else 0.34
    cx_norm = float(np.clip(base_cx + rng.uniform(-jitter_xy, jitter_xy), 0.24, 0.76))
    cy_norm = float(np.clip(0.52 + rng.uniform(-jitter_xy, jitter_xy), 0.26, 0.74))
    rot = float(rng.uniform(*rotation_range))

    composed, lock_mask = _paste_cutout(
        door,
        lock_cutout,
        cx_px=cx_norm * image_size,
        cy_px=cy_norm * image_size,
        target_px=lock_px,
        rotation_deg=rot,
    )
    composed = _apply_lighting(
        composed,
        brightness=float(rng.uniform(*brightness_range)),
        contrast=float(rng.uniform(*contrast_range)),
    )
    mask_t = torch.from_numpy(lock_mask)
    return ComposedScene(
        image=_pil_rgb_to_tensor(composed),
        target_mask=mask_t,
        confounder_mask=1.0 - mask_t,
        center=(cx_norm, cy_norm),
        concept_id=lock_cutout.concept_id,
        exemplar_id=lock_cutout.exemplar_id,
        confounder_name=door_name,
    )


def compose_tracking_sequence(
    library: AssetLibrary,
    target_cutout: CutoutAsset,
    distractor_cutout: CutoutAsset | None,
    background_name: str,
    rng: np.random.Generator,
    image_size: int = 96,
    sequence_len: int = 4,
    scale_range: tuple[float, float] = (0.24, 0.30),
    brightness_range: tuple[float, float] = (0.96, 1.04),
) -> ComposedSequence:
    """Compose a T-frame 2D tracking sequence with one moving target and optional static distractor."""
    bg = library.get_background(background_name).resize((image_size, image_size), Image.Resampling.BILINEAR)
    target_px = max(14, int(round(image_size * float(rng.uniform(*scale_range)))))
    dist_px = max(14, int(round(image_size * float(rng.uniform(*scale_range)))))

    # Smooth trajectory staying well inside frame boundaries
    start_x = float(rng.uniform(0.18, 0.82))
    start_y = float(rng.uniform(0.18, 0.82))
    end_x = float(rng.uniform(0.18, 0.82))
    end_y = float(rng.uniform(0.18, 0.82))
    # Guarantee noticeable motion
    if abs(end_x - start_x) + abs(end_y - start_y) < 0.25:
        end_x = 1.0 - start_x
        end_y = 1.0 - start_y

    dist_x = float(rng.uniform(0.20, 0.80))
    dist_y = float(rng.uniform(0.20, 0.80))
    if abs(dist_x - end_x) < 0.16 and abs(dist_y - end_y) < 0.16:
        dist_x = 1.0 - dist_x

    brightness = float(rng.uniform(*brightness_range))
    frames: list[torch.Tensor] = []
    trajectory: list[tuple[float, float]] = []
    final_mask = np.zeros((image_size, image_size), dtype=np.float32)

    for t in range(sequence_len):
        alpha = t / max(1, sequence_len - 1)
        cx = start_x + alpha * (end_x - start_x)
        cy = start_y + alpha * (end_y - start_y)
        trajectory.append((cx, cy))

        frame = bg.copy()
        if distractor_cutout is not None:
            frame, _ = _paste_cutout(
                frame,
                distractor_cutout,
                cx_px=dist_x * image_size,
                cy_px=dist_y * image_size,
                target_px=dist_px,
                rotation_deg=0.0,
            )
        frame, mask = _paste_cutout(
            frame,
            target_cutout,
            cx_px=cx * image_size,
            cy_px=cy * image_size,
            target_px=target_px,
            rotation_deg=0.0,
        )
        frame = _apply_lighting(frame, brightness=brightness, contrast=1.0)
        frames.append(_pil_rgb_to_tensor(frame))
        if t == sequence_len - 1:
            final_mask = mask

    mask_t = torch.from_numpy(final_mask)
    return ComposedSequence(
        frames=torch.stack(frames, dim=0),
        target_mask=mask_t,
        confounder_mask=1.0 - mask_t,
        trajectory=tuple(trajectory),
        concept_id=target_cutout.concept_id,
        exemplar_id=target_cutout.exemplar_id,
        confounder_name=background_name,
    )
