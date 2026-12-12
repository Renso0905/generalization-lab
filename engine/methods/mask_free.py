"""Strictly mask-free unsupervised foreground & background discovery on raw training RGB.

NEVER accesses target_mask, lock_mask, sample_mask, or choice_masks.
Discovers figure-ground structure purely from:
  1. Temporal motion residuals across raw Tracking frames (Task 4), and
  2. Cross-shot median consensus across raw training images sharing a static backdrop,
     plus border-similarity matching against the self-discovered background bank.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class MaskFreeDiscovery:
    """Self-discovered foreground maps and background canvases strictly from raw training RGB."""

    bg_bank: torch.Tensor  # (B_bg, 3, H, W)
    bg_bank_norm: torch.Tensor  # (B_bg, 3, H, W) z-normalized per image
    bg_bank_border: torch.Tensor  # (B_bg, 3 * border_pixels)


def _z_normalize_per_image(images: torch.Tensor) -> torch.Tensor:
    """Normalize per-image, per-channel mean/std to remove lighting/contrast jitter."""
    mean = images.mean(dim=(2, 3), keepdim=True)
    std = images.std(dim=(2, 3), keepdim=True).clamp(min=0.05)
    return (images - mean) / std


def _border_mask(h: int, w: int, width: int, device: torch.device) -> torch.Tensor:
    mask = torch.zeros((h, w), device=device, dtype=torch.bool)
    mask[:width, :] = True
    mask[-width:, :] = True
    mask[:, :width] = True
    mask[:, -width:] = True
    return mask


def fill_enclosed_holes(p_fg: torch.Tensor, thresh: float = 0.25) -> torch.Tensor:
    """100% mask-free geodesic border flood-fill closing interior holes of centered objects/cards.

    Any pixel NOT reachable from the 4 outer image borders through low-residual background pixels
    is enclosed inside the foreground object and filled cleanly.
    """
    if p_fg.numel() == 0:
        return p_fg
    bg_passable = (p_fg < thresh).float().unsqueeze(1)  # (B, 1, H, W)
    reach = torch.zeros_like(bg_passable)
    reach[:, :, 0, :] = bg_passable[:, :, 0, :]
    reach[:, :, -1, :] = bg_passable[:, :, -1, :]
    reach[:, :, :, 0] = bg_passable[:, :, :, 0]
    reach[:, :, :, -1] = bg_passable[:, :, :, -1]
    steps = max(p_fg.shape[-2], p_fg.shape[-1]) // 2
    for _ in range(steps):
        reach = F.max_pool2d(reach, kernel_size=3, stride=1, padding=1) * bg_passable
    enclosed = 1.0 - reach.squeeze(1)
    return torch.maximum(p_fg, enclosed)


def _residual_to_soft_fg(
    diff: torch.Tensor,
    border_bool: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert raw L2 residual (N, 1, H, W) into soft foreground maps (N, H, W) and validity flags (N,)."""
    smooth = F.avg_pool2d(diff, kernel_size=5, stride=1, padding=2).squeeze(1)  # (N, H, W)
    n = smooth.size(0)
    b_vals = smooth[:, border_bool]  # (N, P_border)
    b_mean = b_vals.mean(dim=1, keepdim=True)
    b_std = b_vals.std(dim=1, keepdim=True).clamp(min=0.02)

    flat = smooth.reshape(n, -1)
    peak = torch.quantile(flat, 0.99, dim=1, keepdim=True)
    lo = (b_mean + 2.0 * b_std + 0.12).unsqueeze(-1)
    hi = torch.maximum(peak, b_mean + 2.0 * b_std + 0.38).unsqueeze(-1)

    p_fg = ((smooth - lo) / (hi - lo + 1e-4)).clamp(0.0, 1.0)
    # Fill interior holes of centered glyph cards via border-seeded flood-fill (zero background halo!)
    p_fg = fill_enclosed_holes(p_fg, thresh=0.25)

    fg_area = (p_fg > 0.35).float().mean(dim=(1, 2))
    border_leak = p_fg[:, border_bool].mean(dim=1)
    valid = (
        (peak.squeeze(1) > (b_mean.squeeze(1) + 0.25))
        & (fg_area >= 0.006)
        & (fg_area <= 0.55)
        & (border_leak < 0.20)
    )
    return p_fg, valid


def discover_tracking_foreground(
    frames: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Discover moving foreground object and static background canvas from raw (B, T, 3, H, W) frames."""
    b, _t, c, h, w = frames.shape
    z_frames = _z_normalize_per_image(frames.reshape(-1, c, h, w)).reshape(frames.shape)
    z_med = z_frames.median(dim=1).values  # (B, 3, H, W)
    raw_med = frames.median(dim=1).values  # (B, 3, H, W)

    diff = (z_frames[:, -1] - z_med).pow(2).sum(dim=1, keepdim=True).sqrt()
    border_bool = _border_mask(h, w, width=4, device=frames.device)
    p_fg, valid = _residual_to_soft_fg(diff, border_bool)
    return p_fg, valid, raw_med


def discover_group_foreground(
    images: torch.Tensor,
    group_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Discover foreground maps and static background canvases from groups of >=3 raw RGB training images."""
    n, _c, h, w = images.shape
    device = images.device
    p_fg_all = torch.zeros((n, h, w), device=device, dtype=images.dtype)
    valid_all = torch.zeros((n,), device=device, dtype=torch.bool)
    canvases: list[torch.Tensor] = []

    if n == 0:
        return p_fg_all, valid_all, canvases

    z_all = _z_normalize_per_image(images)
    border_bool = _border_mask(h, w, width=4, device=device)

    for gid in torch.unique(group_ids).tolist():
        idx = (group_ids == gid).nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() < 3:
            continue
        grp_raw = images[idx]
        grp_z = z_all[idx]
        z_med = grp_z.median(dim=0, keepdim=True).values
        raw_med = grp_raw.median(dim=0).values

        diff = (grp_z - z_med).pow(2).sum(dim=1, keepdim=True).sqrt()
        p_fg, valid = _residual_to_soft_fg(diff, border_bool)
        p_fg_all[idx] = p_fg
        valid_all[idx] = valid

        if int(valid.sum().item()) >= max(2, idx.numel() // 2):
            canvases.append(raw_med)

    return p_fg_all, valid_all, canvases


def build_background_bank(canvases: list[torch.Tensor], device: torch.device) -> MaskFreeDiscovery:
    """Deduplicate discovered raw background canvases by border similarity."""
    if not canvases:
        empty = torch.empty((0, 3, 96, 96), device=device)
        return MaskFreeDiscovery(
            bg_bank=empty,
            bg_bank_norm=empty,
            bg_bank_border=torch.empty((0, 1), device=device),
        )

    stacked = torch.stack(canvases, dim=0).to(device)
    z_bank = _z_normalize_per_image(stacked)
    _, _, h, w = stacked.shape
    border_bool = _border_mask(h, w, width=4, device=device)
    borders = z_bank[:, :, border_bool].reshape(stacked.size(0), -1)

    keep: list[int] = []
    for i in range(stacked.size(0)):
        if not keep:
            keep.append(i)
            continue
        dists = (borders[keep] - borders[i].unsqueeze(0)).pow(2).mean(dim=1).sqrt()
        if float(dists.min().item()) > 0.18:
            keep.append(i)

    idx_t = torch.tensor(keep, device=device, dtype=torch.long)
    return MaskFreeDiscovery(
        bg_bank=stacked[idx_t],
        bg_bank_norm=z_bank[idx_t],
        bg_bank_border=borders[idx_t],
    )


def discover_via_bank_matching(
    images: torch.Tensor,
    discovery: MaskFreeDiscovery,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer mask-free foreground maps for any raw training image by matching its border to bg_bank."""
    n, _c, h, w = images.shape
    device = images.device
    if n == 0 or discovery.bg_bank.size(0) == 0:
        return (
            torch.zeros((n, h, w), device=device, dtype=images.dtype),
            torch.zeros((n,), device=device, dtype=torch.bool),
        )

    z_imgs = _z_normalize_per_image(images)
    border_bool = _border_mask(h, w, width=4, device=device)
    img_borders = z_imgs[:, :, border_bool].reshape(n, -1)  # (N, P)

    # Pairwise border MSE against discovered background canvases
    # Compute in chunks if needed; N <= 500, B_bg <= 30 so direct cdist is tiny and exact
    dists = torch.cdist(img_borders, discovery.bg_bank_border, p=2.0) / (img_borders.size(1) ** 0.5)
    best_dist, best_bg = dists.min(dim=1)  # (N,)

    matched_z = discovery.bg_bank_norm[best_bg]  # (N, 3, H, W)
    diff = (z_imgs - matched_z).pow(2).sum(dim=1, keepdim=True).sqrt()
    p_fg, valid = _residual_to_soft_fg(diff, border_bool)
    valid = valid & (best_dist < 0.90)
    return p_fg, valid


def recompose_mask_free(
    images: torch.Tensor,
    p_fg: torch.Tensor,
    has_fg: torch.Tensor,
    bg_bank: torch.Tensor,
    swap_prob: float = 0.80,
    allow_hflip: bool = False,
    max_shift: int = 8,
    fg_color_jitter_prob: float = 0.0,
    font_aug_prob: float = 0.0,
    fact_prob: float = 0.0,
    randconv_prob: float = 0.0,
    cutout_prob: float = 0.0,
    max_rot_rad: float = 0.14,
    scale_jitter: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Augment raw training images using ONLY self-discovered foreground maps and background bank.

    Supports:
      - FACT (Fourier Amplitude Mixing, Xu et al. CVPR 2021): mixes 2D FFT amplitude across batch
        while keeping 100% of 2D phase (shape/contours) intact to bridge clipart <-> 3D <-> photos.
      - Pro-RandConv (Xu et al. ICLR 2021): blends a random 3x3 texture-perturbing convolution
        on foreground objects to suppress rendering-style overfitting.
      - Morphological stroke-width + affine shear augmentation for unseen glyph fonts.
      - Procedural multi-scale wave/mosaic backgrounds + sharp halo-free alpha compositing.

    Returns aligned (aug_images, aug_p_fg, aug_has_fg).
    """
    b, c, h, w = images.shape
    device = images.device
    out = images.clone()
    out_fg = p_fg.clone()
    out_valid = has_fg.clone()

    # Optional differentiable morphological stroke-width jitter on foreground glyphs (thin vs bold fonts)
    if font_aug_prob > 0.0:
        do_stroke = torch.rand((b,), device=device) < font_aug_prob
        if bool(do_stroke.any()):
            do_thin = (torch.rand((b,), device=device) < 0.50) & do_stroke
            do_bold = do_stroke & (~do_thin)
            if bool(do_thin.any()):
                dil = F.max_pool2d(out, kernel_size=3, stride=1, padding=1)
                blended_thin = 0.65 * out + 0.35 * dil
                out = torch.where(do_thin.view(b, 1, 1, 1), blended_thin, out)
            if bool(do_bold.any()):
                ero = -F.max_pool2d(-out, kernel_size=3, stride=1, padding=1)
                blended_bold = 0.65 * out + 0.35 * ero
                out = torch.where(do_bold.view(b, 1, 1, 1), blended_bold, out)

    # Optional FACT (Fourier Amplitude Mixing) on natural objects BEFORE background compositing
    if fact_prob > 0.0 and b >= 2:
        do_fact = torch.rand((b,), device=device) < fact_prob
        if bool(do_fact.any()):
            fft = torch.fft.rfft2(out.float(), dim=(-2, -1))
            amp = fft.abs()
            phase = torch.angle(fft)
            perm = torch.randperm(b, device=device)
            lam = torch.empty((b, 1, 1, 1), device=device).uniform_(0.50, 0.92)
            amp_mix = lam * amp + (1.0 - lam) * amp[perm]
            fact_img = torch.fft.irfft2(torch.polar(amp_mix, phase), s=(h, w), dim=(-2, -1)).clamp(0.0, 1.0)
            out = torch.where(do_fact.view(b, 1, 1, 1), fact_img.to(out.dtype), out)

    # Optional Pro-RandConv (shape-preserving texture randomization) BEFORE background compositing
    if randconv_prob > 0.0:
        do_rc = torch.rand((b,), device=device) < randconv_prob
        if bool(do_rc.any()):
            kernel = torch.randn((3, 3, 3, 3), device=device, dtype=out.dtype) * (1.0 / 3.0)
            rc = F.conv2d(out, kernel, padding=1)
            rc_mean = rc.mean(dim=(2, 3), keepdim=True)
            rc_std = rc.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
            in_mean = out.mean(dim=(2, 3), keepdim=True)
            in_std = out.std(dim=(2, 3), keepdim=True).clamp(min=0.05)
            rc_norm = ((rc - rc_mean) / rc_std * in_std + in_mean).clamp(0.0, 1.0)
            rc_blend = (0.60 * out + 0.40 * rc_norm).clamp(0.0, 1.0)
            out = torch.where(do_rc.view(b, 1, 1, 1), rc_blend, out)

    # Optional selective foreground hue/grayscale jitter (forces shape-over-color invariance!)
    if fg_color_jitter_prob > 0.0:
        do_cj = torch.rand((b,), device=device) < fg_color_jitter_prob
        if bool(do_cj.any()):
            do_gray = (torch.rand((b,), device=device) < 0.45) & do_cj
            do_hue = do_cj & (~do_gray)
            if bool(do_gray.any()):
                luma = (0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]).expand(-1, 3, -1, -1)
                # Preserve contrast while stripping hue completely
                out = torch.where(do_gray.view(b, 1, 1, 1), luma, out)
            if bool(do_hue.any()):
                # Random RGB channel permutation + mild per-channel gain per batch
                perm_idx = torch.randperm(3, device=device)
                if perm_idx.tolist() == [0, 1, 2]:
                    perm_idx = torch.tensor([1, 2, 0], device=device)
                permuted = out[:, perm_idx]
                gain = torch.empty((b, 3, 1, 1), device=device).uniform_(0.78, 1.22)
                jittered = (permuted * gain).clamp(0.0, 1.0)
                out = torch.where(do_hue.view(b, 1, 1, 1), jittered, out)

    if swap_prob > 0.0 and bool(out_valid.any()):
        do_swap = (torch.rand((b,), device=device) < swap_prob) & out_valid
        if bool(do_swap.any()):
            use_real_bg = (torch.rand((b,), device=device) < 0.75) & (bg_bank.size(0) > 0)
            synth_color = torch.rand((b, 3, 1, 1), device=device)
            # Rich procedural multi-frequency texture (forces Dorsal true figure-ground, not bg memorization!)
            yy = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1)
            xx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w)
            gx = torch.empty((b, 3, 1, 1), device=device).uniform_(-0.24, 0.24)
            gy = torch.empty((b, 3, 1, 1), device=device).uniform_(-0.24, 0.24)
            fx = torch.empty((b, 1, 1, 1), device=device).uniform_(2.0, 14.0)
            fy = torch.empty((b, 1, 1, 1), device=device).uniform_(2.0, 14.0)
            ph = torch.empty((b, 1, 1, 1), device=device).uniform_(0.0, 6.28)
            wave_amp = torch.empty((b, 3, 1, 1), device=device).uniform_(-0.18, 0.18)
            wave = torch.sin(fx * xx + fy * yy + ph) * torch.cos(0.5 * fy * xx - 0.5 * fx * yy)
            noise = torch.randn((b, 3, h, w), device=device) * 0.07
            canvas = (synth_color + gx * xx + gy * yy + wave_amp * wave + noise).clamp(0.0, 1.0)

            if bg_bank.size(0) > 0 and bool(use_real_bg.any()):
                bg_idx = torch.randint(0, bg_bank.size(0), (b,), device=device)
                real_bg = bg_bank[bg_idx].clone()
                # 35% of real swaps mix a second random bg tile as a spatial half/quarter mosaic
                if bg_bank.size(0) >= 2 and bool(torch.rand(1).item() < 0.35):
                    bg_idx2 = torch.randint(0, bg_bank.size(0), (b,), device=device)
                    real_bg2 = bg_bank[bg_idx2]
                    split_y = h // 2
                    real_bg[:, :, split_y:, :] = real_bg2[:, :, split_y:, :]
                # Rich geometric + chromatic jitter turns self-discovered canvases into diverse unseen textures
                if bool(torch.rand(1).item() < 0.5):
                    real_bg = torch.flip(real_bg, dims=[3])
                if bool(torch.rand(1).item() < 0.5):
                    real_bg = torch.flip(real_bg, dims=[2])
                if bool(torch.rand(1).item() < 0.45):
                    perm = torch.randperm(3, device=device)
                    real_bg = real_bg[:, perm]
                bg_scale = torch.empty((b, 3, 1, 1), device=device).uniform_(0.65, 1.35)
                bg_shift = torch.empty((b, 3, 1, 1), device=device).uniform_(-0.15, 0.15)
                real_bg = (real_bg * bg_scale + bg_shift).clamp(0.0, 1.0)
                canvas = torch.where(use_real_bg.view(b, 1, 1, 1), real_bg, canvas)

            # Clean halo-free alpha strips background fringes without eroding thin strokes/tines
            alpha = ((out_fg.unsqueeze(1) - 0.08) / 0.92).clamp(0.0, 1.0).pow(1.25)
            blended = out * alpha + canvas * (1.0 - alpha)
            out = torch.where(do_swap.view(b, 1, 1, 1), blended, out)

    # Mild photometric jitter
    bright = torch.empty((b, 1, 1, 1), device=device).uniform_(0.84, 1.16)
    contrast = torch.empty((b, 1, 1, 1), device=device).uniform_(0.84, 1.16)
    mean = out.mean(dim=(2, 3), keepdim=True)
    out = ((out - mean) * contrast + mean * bright).clamp(0.0, 1.0)

    # Geometric jitter: rotation, scale, translation, plus optional shear/aspect for font/shape generalization
    if max_shift > 0 or font_aug_prob > 0.0:
        angle = torch.empty((b,), device=device).uniform_(-max_rot_rad, max_rot_rad)
        scale_x = torch.empty((b,), device=device).uniform_(1.0 - scale_jitter, 1.0 + scale_jitter)
        if font_aug_prob > 0.0 or fact_prob > 0.0:
            scale_y = torch.empty((b,), device=device).uniform_(1.0 - scale_jitter, 1.0 + scale_jitter)
            shear = torch.empty((b,), device=device).uniform_(-0.14, 0.14)
        else:
            scale_y = scale_x
            shear = torch.zeros((b,), device=device)
        tx = torch.empty((b,), device=device).uniform_(-1.4 * max_shift / w, 1.4 * max_shift / w)
        ty = torch.empty((b,), device=device).uniform_(-1.4 * max_shift / h, 1.4 * max_shift / h)
        cos_a = torch.cos(angle)
        sin_a = torch.sin(angle)
        theta = torch.zeros((b, 2, 3), device=device, dtype=out.dtype)
        theta[:, 0, 0] = cos_a / scale_x
        theta[:, 0, 1] = (-sin_a + shear * cos_a) / scale_x
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sin_a / scale_y
        theta[:, 1, 1] = (cos_a + shear * sin_a) / scale_y
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, out.size(), align_corners=False)
        out = F.grid_sample(out, grid, mode="bilinear", padding_mode="border", align_corners=False)
        out_fg = F.grid_sample(
            out_fg.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).squeeze(1)

    if allow_hflip:
        do_flip = torch.rand((b,), device=device) < 0.5
        if bool(do_flip.any()):
            out = torch.where(do_flip.view(b, 1, 1, 1), torch.flip(out, dims=[3]), out)
            out_fg = torch.where(do_flip.view(b, 1, 1), torch.flip(out_fg, dims=[2]), out_fg)

    # Optional small local cutout/occlusion (encourages multi-part reliance on natural objects)
    if cutout_prob > 0.0:
        do_cut = torch.rand((b,), device=device) < cutout_prob
        if bool(do_cut.any()):
            patch = max(8, h // 7)
            cy_c = torch.randint(patch, h - patch, (b,), device=device)
            cx_c = torch.randint(patch, w - patch, (b,), device=device)
            yy_g = torch.arange(h, device=device).view(1, h, 1)
            xx_g = torch.arange(w, device=device).view(1, 1, w)
            box = (
                (yy_g >= (cy_c.view(b, 1, 1) - patch // 2))
                & (yy_g < (cy_c.view(b, 1, 1) + patch // 2))
                & (xx_g >= (cx_c.view(b, 1, 1) - patch // 2))
                & (xx_g < (cx_c.view(b, 1, 1) + patch // 2))
            )
            box = box & do_cut.view(b, 1, 1)
            fill = torch.rand((b, 3, 1, 1), device=device)
            out = torch.where(box.unsqueeze(1), fill, out)

    return out, out_fg, out_valid


def recompose_choices_mask_free(
    choices: torch.Tensor,
    p_fg: torch.Tensor,
    has_fg: torch.Tensor,
    bg_bank: torch.Tensor,
    swap_prob: float = 0.80,
    allow_hflip: bool = False,
    max_shift: int = 4,
    fg_color_jitter_prob: float = 0.0,
    font_aug_prob: float = 0.0,
    fact_prob: float = 0.0,
    randconv_prob: float = 0.0,
    cutout_prob: float = 0.0,
    max_rot_rad: float = 0.14,
    scale_jitter: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, n, c, h, w = choices.shape
    aug_c, aug_fg, aug_v = recompose_mask_free(
        choices.reshape(b * n, c, h, w),
        p_fg.reshape(b * n, h, w),
        has_fg.reshape(b * n),
        bg_bank=bg_bank,
        swap_prob=swap_prob,
        allow_hflip=allow_hflip,
        max_shift=max_shift,
        fg_color_jitter_prob=fg_color_jitter_prob,
        font_aug_prob=font_aug_prob,
        fact_prob=fact_prob,
        randconv_prob=randconv_prob,
        cutout_prob=cutout_prob,
        max_rot_rad=max_rot_rad,
        scale_jitter=scale_jitter,
    )
    return aug_c.reshape(b, n, c, h, w), aug_fg.reshape(b, n, h, w), aug_v.reshape(b, n)
