"""EpisodicMemoryNet: Mask-free perceptual identity + learned multi-hop episodic attention.

Key scientific properties:
  1. Zero hardcoded symmetry (W + W^T), zero hardcoded transitivity (S^2), and zero
     forced-symmetric relational dot products.
  2. EpisodicRelationalHead starts biased FORWARD-ONLY (bias_fwd > bias_rev),
     1-HOP-ONLY (w_hop2 ~= 0), and ZERO Inhibition-of-Return (revisit_weight = 0.0).
     Symmetry (Mutual Entailment) and 2-hop chaining (Combinatorial Entailment) must be
     genuinely learned through gradient descent + Leave-One-Pair-Out (LOPO) holdout masking
     on the MET exemplars (A<->B, E<->F, 1<->2<->3).
  3. High-resolution 24x24 residual GroupNorm encoder with learned foreground gating for
     tiny Mand locks and background-invariant perceptual identity.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from engine.concepts import ALL_CONCEPT_IDS, COLOR_TO_INDEX, CONCEPT_TO_INDEX
from engine.methods.mask_free import (
    build_background_bank,
    discover_group_foreground,
    discover_tracking_foreground,
    discover_via_bank_matching,
    recompose_mask_free,
)
from engine.models.base import (
    LabModel,
    ListenerOutput,
    MandOutput,
    MatchingOutput,
    TactOutput,
    TrackingOutput,
)
from engine.suites import MAND_KEY_ORDER, TaskTrainBundle


class _ResBlock(nn.Module):
    """Lightweight GroupNorm residual block (batch-size independent for k-shot and B=1 Grad-CAM)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        g = 8 if out_ch % 8 == 0 else 4
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.act1 = nn.SiLU(inplace=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, out_ch)
        self.skip: nn.Module = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(g, out_ch),
            )
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )
        self.out_act = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.out_act(h + self.skip(x))


@dataclass(frozen=True)
class HopTrace:
    """Inspectable diagnostic trace of learned episodic attention hops."""

    hop1_fwd_attn: torch.Tensor  # (B, M)
    hop1_rev_attn: torch.Tensor  # (B, M)
    hop1_null_attn: torch.Tensor  # (B,)
    hop2_fwd_attn: torch.Tensor  # (B, M)
    hop2_rev_attn: torch.Tensor  # (B, M)
    hop2_null_attn: torch.Tensor  # (B,)
    bias_fwd: tuple[float, float]
    bias_rev: tuple[float, float]
    revisit_weight: float
    hop_weights: tuple[float, float]


class EpisodicRelationalHead(nn.Module):
    """Weight-tied 2-step recurrent episodic attention over consolidated directed (left, right) memory slots.

    Uses ONE shared content-based lookup cell across Step 1 and Step 2 (Universal-Transformer style)
    with zero concept-specific projection matrices. Initialized forward-only (bias_fwd=+0.5,
    bias_rev=-0.5), 1-hop-dominant (90%/10%), and zero Inhibition-of-Return (revisit_weight=0.0),
    so symmetry (Mutual) and 2-hop chaining (Combinatorial) emerge strictly from MET gradients.
    """

    def __init__(self, emb_dim: int = 64, max_slots: int = 512) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.max_slots = max_slots

        # Shared recurrent cell parameters (weight-tied across Step 1 and Step 2!)
        self.hop_temp = nn.Parameter(torch.tensor(18.0))
        # Deliberate anti-symmetry initialization: starts biased FORWARD-ONLY (fwd=+0.5, rev=-0.5)
        self.bias_fwd = nn.Parameter(torch.tensor(0.5))
        self.bias_rev = nn.Parameter(torch.tensor(-0.5))
        # Null threshold in cosine units per step (clamped below true matches)
        self.null_cos = nn.Parameter(torch.tensor([0.25, 0.35]))
        # Deliberate zero Inhibition-of-Return in cosine units (must learn negative value to stop bounce-back)
        self.revisit_weight = nn.Parameter(torch.tensor(0.0))
        # Deliberate 1-hop-dominant mixing ratio: sigmoid(-2.2) = 0.10 => (0.90 Hop1, 0.10 Hop2)
        self.hop_mix_logit = nn.Parameter(torch.tensor(-2.2))
        self.choice_scale = nn.Parameter(torch.tensor(12.0))

        # Persistent episodic memory buffers populated strictly from train_bundle during calibration
        self.register_buffer("mem_left", torch.zeros(max_slots, emb_dim))
        self.register_buffer("mem_right", torch.zeros(max_slots, emb_dim))
        self.register_buffer("mem_left_cid", torch.full((max_slots,), -1, dtype=torch.long))
        self.register_buffer("mem_right_cid", torch.full((max_slots,), -1, dtype=torch.long))
        self.register_buffer("mem_count", torch.tensor(0, dtype=torch.long))

    def hop_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        w2 = torch.sigmoid(self.hop_mix_logit)
        w1 = 1.0 - w2
        return w1, w2

    def set_memory(
        self,
        left_emb: torch.Tensor,
        right_emb: torch.Tensor,
        left_cid: torch.Tensor,
        right_cid: torch.Tensor,
    ) -> None:
        m = min(left_emb.size(0), self.max_slots)
        self.mem_left.zero_()
        self.mem_right.zero_()
        self.mem_left_cid.fill_(-1)
        self.mem_right_cid.fill_(-1)
        if m > 0:
            self.mem_left[:m] = F.normalize(left_emb[:m].detach(), dim=-1)
            self.mem_right[:m] = F.normalize(right_emb[:m].detach(), dim=-1)
            self.mem_left_cid[:m] = left_cid[:m].detach()
            self.mem_right_cid[:m] = right_cid[:m].detach()
        self.mem_count.fill_(m)

    def forward_with_memory(
        self,
        sample_emb: torch.Tensor,
        choices_emb: torch.Tensor,
        mem_left: torch.Tensor,
        mem_right: torch.Tensor,
        mask_fwd: torch.Tensor | None = None,
        mask_rev: torch.Tensor | None = None,
        return_trace: bool = False,
    ) -> tuple[torch.Tensor, HopTrace | None]:
        """Run 2-hop learned asymmetric episodic attention and score choices (B, N, D)."""
        b = sample_emb.size(0)
        m = mem_left.size(0)
        if m == 0:
            scale = self.choice_scale.clamp(2.0, 25.0)
            logits = torch.einsum("bd,bnd->bn", sample_emb, choices_emb) * scale
            return logits, None

        orig_q = F.normalize(sample_emb, dim=-1)
        q = orig_q
        reads: list[torch.Tensor] = []
        fwd_attns: list[torch.Tensor] = []
        rev_attns: list[torch.Tensor] = []
        null_attns: list[torch.Tensor] = []

        temp = self.hop_temp.clamp(6.0, 35.0)
        for h in range(2):
            sim_fwd = torch.matmul(q, mem_left.T)  # (B, M)
            sim_rev = torch.matmul(q, mem_right.T)  # (B, M)

            if h >= 1:
                # Learned working-memory Inhibition of Return in cosine units (init=0.0, unconstrained sign)
                sim_fwd = sim_fwd + self.revisit_weight * torch.matmul(orig_q, mem_right.T)
                sim_rev = sim_rev + self.revisit_weight * torch.matmul(orig_q, mem_left.T)

            s_fwd = temp * sim_fwd + self.bias_fwd
            s_rev = temp * sim_rev + self.bias_rev

            if mask_fwd is not None:
                s_fwd = s_fwd.masked_fill(mask_fwd, -1e4)
            if mask_rev is not None:
                s_rev = s_rev.masked_fill(mask_rev, -1e4)

            # Clamp null threshold well below true matches so NULL can never swallow real retrieval
            null_c = self.null_cos[h].clamp(0.10, 0.30 if h == 0 else 0.45)
            null_col = (temp * null_c).expand(b, 1)
            all_scores = torch.cat([s_fwd, s_rev, null_col], dim=-1)  # (B, 2M + 1)
            attn = F.softmax(all_scores, dim=-1)

            a_fwd = attn[:, :m]
            a_rev = attn[:, m : 2 * m]
            a_null = attn[:, 2 * m]

            retrieved = torch.matmul(a_fwd, mem_right) + torch.matmul(a_rev, mem_left)  # (B, D)
            reads.append(retrieved)
            fwd_attns.append(a_fwd)
            rev_attns.append(a_rev)
            null_attns.append(a_null)

            # Next hop query: normalize smoothly while keeping low norm when null wins
            norm = retrieved.norm(dim=-1, keepdim=True)
            q = retrieved / (norm + 0.10)

        w1, w2 = self.hop_weights()
        scale = self.choice_scale.clamp(2.0, 25.0)
        # Score each choice against Hop 1 and Hop 2 separately, then combine via soft-OR (logsumexp)
        # weighted by learned (log w1, log w2) so Hop 1's intermediate vector (e.g. z_5) can NEVER
        # destructively interfere with Hop 2's derived target (e.g. z_4)!
        logits_h1 = torch.einsum("bd,bnd->bn", reads[0], choices_emb) * scale + torch.log(w1.clamp(min=1e-4))
        logits_h2 = torch.einsum("bd,bnd->bn", reads[1], choices_emb) * scale + torch.log(w2.clamp(min=1e-4))
        choice_logits = torch.logsumexp(torch.stack([logits_h1, logits_h2], dim=0), dim=0)

        trace: HopTrace | None = None
        if return_trace:
            bf = float(self.bias_fwd.item())
            br = float(self.bias_rev.item())
            trace = HopTrace(
                hop1_fwd_attn=fwd_attns[0].detach(),
                hop1_rev_attn=rev_attns[0].detach(),
                hop1_null_attn=null_attns[0].detach(),
                hop2_fwd_attn=fwd_attns[1].detach(),
                hop2_rev_attn=rev_attns[1].detach(),
                hop2_null_attn=null_attns[1].detach(),
                bias_fwd=(bf, bf),
                bias_rev=(br, br),
                revisit_weight=float(self.revisit_weight.item()),
                hop_weights=(float(w1.item()), float(w2.item())),
            )
        return choice_logits, trace


def build_lopo_memory_masks(
    sample_cids: torch.Tensor,
    target_cids: torch.Tensor,
    mem_left_cids: torch.Tensor,
    mem_right_cids: torch.Tensor,
    drop_same_prob: float = 0.25,
    drop_both_prob: float = 0.65,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Leave-One-Pair-Out (LOPO) training masks without hardcoding symmetry or transitivity.

    Stochastic balance on MET episodes:
      - ~10% keep direct pair (trains 1-hop forward alongside one-way pairs).
      - ~25% drop direct (u, v) when reverse exists (trains 1-hop symmetry).
      - ~65% on MET triangles (e.g. 1<->2<->3): drop BOTH (u, v) and (v, u) AND randomly thin
        duplicate reverse bridge edges so the recurrent cell must learn genuine 2-hop chaining
        and Inhibition of Return!
    """
    b = sample_cids.size(0)
    m = mem_left_cids.size(0)
    device = sample_cids.device

    mask_fwd = torch.zeros((b, m), device=device, dtype=torch.bool)
    mask_rev = torch.zeros((b, m), device=device, dtype=torch.bool)

    same_dir = (sample_cids.unsqueeze(1) == mem_left_cids.unsqueeze(0)) & (
        target_cids.unsqueeze(1) == mem_right_cids.unsqueeze(0)
    )
    rev_dir = (sample_cids.unsqueeze(1) == mem_right_cids.unsqueeze(0)) & (
        target_cids.unsqueeze(1) == mem_left_cids.unsqueeze(0)
    )
    either_dir = same_dir | rev_dir

    u_in_slot = (sample_cids.unsqueeze(1) == mem_left_cids.unsqueeze(0)) | (
        sample_cids.unsqueeze(1) == mem_right_cids.unsqueeze(0)
    )
    v_in_slot = (target_cids.unsqueeze(1) == mem_left_cids.unsqueeze(0)) | (
        target_cids.unsqueeze(1) == mem_right_cids.unsqueeze(0)
    )

    rem_after_same = ~same_dir
    can_drop_same = (u_in_slot & rem_after_same).any(dim=1) & (v_in_slot & rem_after_same).any(dim=1)

    rem_after_both = ~either_dir
    can_drop_both = (u_in_slot & rem_after_both).any(dim=1) & (v_in_slot & rem_after_both).any(dim=1)

    u_rand = torch.rand((b,), device=device)
    roll_both = (u_rand < drop_both_prob) & can_drop_both
    # On MET pairs without 2-hop path (A<->B, E<->F), drop direct pair ~90% of the time to balance
    # against one-way forward pairs (C->D, G->H, 4->5, 5->6, 7->8, 8->9)!
    roll_same = (~roll_both) & can_drop_same & (
        ((~can_drop_both) & (u_rand < 0.90)) | (can_drop_both & (u_rand < (drop_both_prob + drop_same_prob)))
    )

    drop_same_mask = same_dir & roll_same.unsqueeze(1)
    drop_both_mask = either_dir & roll_both.unsqueeze(1)

    mask_fwd = mask_fwd | drop_same_mask | drop_both_mask
    mask_rev = mask_rev | drop_same_mask | drop_both_mask
    return mask_fwd, mask_rev


class EpisodicMemoryNet(LabModel):
    """Mask-free residual identity encoder + learned 2-hop episodic relational attention."""

    model_name = "episodic_memory"

    def __init__(self, emb_dim: int = 64, max_mem_slots: int = 512) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.num_concepts = len(ALL_CONCEPT_IDS)
        self.mand_concept_indices = [CONCEPT_TO_INDEX[cid] for cid in MAND_KEY_ORDER]
        self.mand_color_indices = [COLOR_TO_INDEX[c] for c in ("silver", "gold", "red", "blue")]

        # Dorsal ("WHERE") lightweight U-Net-lite foreground segmenter (trained strictly on mask-free self-fg)
        self.dorsal_1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=False),
        )
        self.dorsal_2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=False),
        )
        self.dorsal_3 = nn.Sequential(
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=False),
        )
        self.fg_head = nn.Sequential(
            nn.Conv2d(48 + 32, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=False),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        # Full-frame shared early feature stem (96 -> 48 -> 24): stays in EXACT 96x96 image coordinates
        # so HiResCAM (gradcam_target_layer) is 100% spatially aligned with target/lock masks!
        self.full_stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 24),
            nn.SiLU(inplace=False),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=False),
        )
        self.full_stem_act = self.full_stem[-1]

        # Ventral ("WHAT") foveal identity backbone on 32x32 centered/zoomed object patch:
        # Input = [fovea_rgb (3) + fovea_full_feat (32) + fovea_fg (1)] = 36 channels, 32 -> 16 -> 8
        self.ventral_in = nn.Sequential(
            nn.Conv2d(36, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=False),
        )
        self.stage1 = _ResBlock(48, 64, stride=2)  # 32 -> 16
        self.stage2 = _ResBlock(64, 96, stride=2)  # 16 -> 8
        self.stage3 = _ResBlock(96, 128, stride=1)  # 8 -> 8 (full centered object receptive field!)

        # Centered foveal 2x2 spatial grid + global pooling = 5 * 128 = 640 (preserves 6 vs 9 layout cleanly!)
        self.proj = nn.Sequential(
            nn.Linear(128 * 5, 160),
            nn.GELU(),
            nn.Linear(160, emb_dim),
        )

        # Fixed mutually orthogonal concept prototypes (Neural Collapse / Fixed ETF geometry):
        # Prevents prototypes of same-color concepts (e.g. navy num_6 & letter_a) from drifting together,
        # forcing the Ventral CNN to learn true shape distinctions!
        proto_init = torch.empty(self.num_concepts, emb_dim)
        nn.init.orthogonal_(proto_init)
        self.register_buffer("concept_prototypes", F.normalize(proto_init, dim=-1))
        self.logit_scale = nn.Parameter(torch.tensor(14.0))
        self.color_head = nn.Sequential(
            nn.Linear(128 * 5, 64),
            nn.SiLU(inplace=False),
            nn.Linear(64, len(COLOR_TO_INDEX)),
        )

        # Tracking motion head at 24x24 full-frame resolution (operates on full_stem features)
        self.motion_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=False),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        # Learned 2-hop asymmetric episodic attention head for Mutual & Combinatorial Entailment
        self.episodic_head = EpisodicRelationalHead(emb_dim=emb_dim, max_slots=max_mem_slots)

        # Calibrated Tier 2 prototype bubbles
        self.register_buffer("bubble_centers", torch.zeros(self.num_concepts, emb_dim))
        self.register_buffer("bubble_radii", torch.full((self.num_concepts,), 0.24))
        self.register_buffer("proto_active", torch.zeros(self.num_concepts, dtype=torch.bool))
        self.register_buffer("global_novelty_threshold", torch.tensor(0.24))

    def gradcam_target_layer(self) -> nn.Module:
        """Full-frame 24x24 stem layer: gradients flow strictly into the foveated object/lock pixels."""
        return self.full_stem_act

    def parameter_groups(self, base_lr: float, weight_decay: float) -> list[dict[str, object]]:
        """Give compact episodic routing scalars a dedicated LR with zero weight decay so they can learn freely."""
        routing_params = [
            self.episodic_head.hop_temp,
            self.episodic_head.bias_fwd,
            self.episodic_head.bias_rev,
            self.episodic_head.null_cos,
            self.episodic_head.revisit_weight,
            self.episodic_head.hop_mix_logit,
            self.episodic_head.choice_scale,
        ]
        routing_ids = {id(p) for p in routing_params}
        main_params = [p for p in self.parameters() if id(p) not in routing_ids]
        return [
            {"params": main_params, "lr": base_lr, "weight_decay": weight_decay},
            {"params": routing_params, "lr": 0.06, "weight_decay": 0.0},
        ]

    def _dorsal_fg_logits(self, images: torch.Tensor) -> torch.Tensor:
        """Dorsal ('WHERE') 24x24 foreground logits decoupled from Ventral identity features."""
        f1 = self.dorsal_1(images)  # 48x48
        f2 = self.dorsal_2(f1)  # 24x24
        f3 = self.dorsal_3(f2)  # 12x12
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return self.fg_head(torch.cat([f2, f3_up], dim=1))

    def _foveal_box_from_fg(self, fg_prob_24: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute centered square foveal crop (cx, cy, half_size) in [-1, 1] coords from 24x24 fg_prob."""
        b, _c, fh, fw = fg_prob_24.shape
        sharp = fg_prob_24.pow(2.0) + 1e-5
        w = sharp / sharp.sum(dim=(2, 3), keepdim=True)
        ys = torch.linspace(-1.0 + 1.0 / fh, 1.0 - 1.0 / fh, fh, device=fg_prob_24.device).view(1, 1, fh, 1)
        xs = torch.linspace(-1.0 + 1.0 / fw, 1.0 - 1.0 / fw, fw, device=fg_prob_24.device).view(1, 1, 1, fw)
        cx = (w * xs).sum(dim=(2, 3)).squeeze(1)  # (B,) in [-1, 1]
        cy = (w * ys).sum(dim=(2, 3)).squeeze(1)  # (B,) in [-1, 1]
        var_x = (w * (xs - cx.view(b, 1, 1, 1)).pow(2)).sum(dim=(2, 3)).squeeze(1)
        var_y = (w * (ys - cy.view(b, 1, 1, 1)).pow(2)).sum(dim=(2, 3)).squeeze(1)
        std = torch.maximum(var_x, var_y).add(1e-4).sqrt()
        # Uniform box of half-width s has std = s / sqrt(3) => s = sqrt(3)*std; 2.4*std gives tight margin
        half_s = (2.4 * std).clamp(min=0.22, max=0.95)
        return cx, cy, half_s

    def _foveate_pooled_and_emb(
        self,
        images: torch.Tensor,
        full_feat: torch.Tensor,
        fg_prob_24: torch.Tensor,
        cx: torch.Tensor,
        cy: torch.Tensor,
        half_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiably crop & zoom into (cx, cy, half_s) -> 32x32 foveal patch -> (pooled, emb)."""
        b = images.size(0)
        theta = torch.zeros((b, 2, 3), device=images.device, dtype=images.dtype)
        theta[:, 0, 0] = half_s
        theta[:, 1, 1] = half_s
        theta[:, 0, 2] = cx
        theta[:, 1, 2] = cy
        grid = F.affine_grid(theta, torch.Size((b, 3, 32, 32)), align_corners=False)

        fovea_rgb = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        fovea_feat = F.grid_sample(full_feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        fovea_fg = F.grid_sample(fg_prob_24, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        fg_gate = 0.05 + 0.95 * fovea_fg
        x_vent = torch.cat([fovea_rgb * fg_gate, fovea_feat * fg_gate, fovea_fg], dim=1)
        h = self.stage3(self.stage2(self.stage1(self.ventral_in(x_vent))))  # (B, 128, 8, 8)

        # Centered foveal 2x2 quadrant grid + global average (exact top/bottom & left/right layout!)
        p_global = h.mean(dim=(2, 3))
        p_grid = F.adaptive_avg_pool2d(h, (2, 2)).reshape(b, -1)
        pooled = torch.cat([p_global, p_grid], dim=-1)
        emb = F.normalize(self.proj(pooled), dim=-1)
        return pooled, emb

    def _foveate_and_encode(
        self,
        images: torch.Tensor,
        full_feat: torch.Tensor,
        fg_prob_24: torch.Tensor,
        cx: torch.Tensor,
        cy: torch.Tensor,
        half_s: torch.Tensor,
    ) -> torch.Tensor:
        _, emb = self._foveate_pooled_and_emb(images, full_feat, fg_prob_24, cx, cy, half_s)
        return emb

    def encode_spatial(self, images: torch.Tensor) -> torch.Tensor:
        return self.full_stem(images)

    def foreground_prob_map(self, images: torch.Tensor) -> torch.Tensor:
        """Per-cell foreground probability in (0, 1), shape (B, 1, 24, 24)."""
        return torch.sigmoid(self._dorsal_fg_logits(images))

    def spatial_focus_map(self, images: torch.Tensor) -> torch.Tensor:
        """Normalized spatial foreground attention map (B, 1, 24, 24) summing to 1."""
        fg = self.foreground_prob_map(images).pow(2.0)
        return fg / (fg.sum(dim=(2, 3), keepdim=True) + 1e-6)

    def _encode_dual_full(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fg_logits = self._dorsal_fg_logits(images)  # (B, 1, 24, 24)
        fg_prob = torch.sigmoid(fg_logits).detach()
        full_feat = self.full_stem(images)  # (B, 32, 24, 24)
        cx, cy, half_s = self._foveal_box_from_fg(fg_prob)
        pooled, emb = self._foveate_pooled_and_emb(images, full_feat, fg_prob, cx, cy, half_s)
        return pooled, emb, fg_logits

    def _encode_dual(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, emb, fg_logits = self._encode_dual_full(images)
        return emb, fg_logits

    def encode_embedding(self, images: torch.Tensor) -> torch.Tensor:
        emb, _ = self._encode_dual(images)
        return emb

    @staticmethod
    def _consolidate_directed_memory(
        raw_l: torch.Tensor,
        raw_r: torch.Tensor,
        raw_lcid: torch.Tensor,
        raw_rcid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Average repeated shots of each observed directed pair (u -> v) into 1 crisp slot per pair."""
        pair_groups: dict[tuple[int, int], list[int]] = {}
        for idx, (lc, rc) in enumerate(zip(raw_lcid.tolist(), raw_rcid.tolist())):
            pair_groups.setdefault((int(lc), int(rc)), []).append(idx)
        c_l, c_r, c_lc, c_rc = [], [], [], []
        for (lc, rc), idxs in pair_groups.items():
            idx_t = torch.tensor(idxs, device=raw_l.device, dtype=torch.long)
            c_l.append(F.normalize(raw_l[idx_t].mean(dim=0), dim=-1))
            c_r.append(F.normalize(raw_r[idx_t].mean(dim=0), dim=-1))
            c_lc.append(lc)
            c_rc.append(rc)
        return (
            torch.stack(c_l, dim=0),
            torch.stack(c_r, dim=0),
            torch.tensor(c_lc, device=raw_l.device, dtype=torch.long),
            torch.tensor(c_rc, device=raw_l.device, dtype=torch.long),
        )

    def _effective_prototypes(self) -> torch.Tensor:
        learned = F.normalize(self.concept_prototypes, dim=-1)
        if not bool(self.proto_active.any()):
            return learned
        active = self.proto_active.unsqueeze(-1)
        calibrated = F.normalize(self.bubble_centers + 1e-8, dim=-1)
        return torch.where(active, calibrated, learned)

    def _bubble_novelty(
        self,
        emb: torch.Tensor,
        subset_indices: list[int] | None = None,
    ) -> torch.Tensor:
        protos = self._effective_prototypes()
        if subset_indices is not None:
            idx_t = torch.tensor(subset_indices, device=emb.device, dtype=torch.long)
            active_protos = protos[idx_t]
            active_radii = self.bubble_radii[idx_t]
        elif bool(self.proto_active.any()):
            active_protos = protos[self.proto_active]
            active_radii = self.bubble_radii[self.proto_active]
        else:
            active_protos = protos
            active_radii = self.bubble_radii
        dists = 1.0 - torch.matmul(emb, active_protos.T)
        min_dist, nearest_idx = dists.min(dim=-1)
        nearest_radius = active_radii[nearest_idx]
        return min_dist - nearest_radius + self.global_novelty_threshold

    def compute_auxiliary_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Mask-free structural loss: perceptual identity prototypes + color + self-discovered fg + LOPO episodic."""
        all_imgs = batch["all_concept_imgs"]
        all_labels = batch["all_concept_labels"]
        all_colors = batch["all_color_labels"]

        pooled_all, embs, fg_logits = self._encode_dual_full(all_imgs)
        protos = F.normalize(self.concept_prototypes, dim=-1)
        scale = self.logit_scale.clamp(2.0, 25.0)

        # Class-balanced CosFace margin loss + direct pull onto orthogonal prototypes (breaks glyph sub-cone!)
        cos_logits = torch.matmul(embs, protos.T)
        margin_logits = cos_logits.clone()
        row_idx = torch.arange(embs.size(0), device=embs.device)
        true_cos = cos_logits[row_idx, all_labels]
        margin_logits[row_idx, all_labels] = true_cos - 0.20
        per_sample_ce = F.cross_entropy(margin_logits * scale, all_labels, reduction="none")
        counts = torch.bincount(all_labels, minlength=self.num_concepts).float().clamp(min=1.0)
        sample_w = 1.0 / counts[all_labels]
        sample_w = sample_w / sample_w.mean().clamp(min=1e-6)
        loss_proto = (per_sample_ce * sample_w).mean() + 1.5 * ((1.0 - true_cos) * sample_w).mean()

        loss_color = F.cross_entropy(self.color_head(pooled_all), all_colors)

        # Wang & Isola exponential hard-pair repulsion (breaks same-color sub-cones; protos are fixed orthogonal)
        diff_mask = all_labels.unsqueeze(0) != all_labels.unsqueeze(1)
        e_sim = torch.matmul(embs, embs.T)
        if bool(diff_mask.any()):
            diff_sims = e_sim[diff_mask]
            loss_unif = torch.log(torch.exp(5.0 * diff_sims).mean() + 1e-6) / 5.0
        else:
            loss_unif = embs.sum() * 0.0

        # Crisp BCE + Soft Dice foreground gating ONLY from mask-free self-discovered pseudo-fg (never target_mask!)
        loss_fg = embs.sum() * 0.0
        if "self_fg_maps" in batch and "self_fg_valid" in batch:
            valid = batch["self_fg_valid"]
            if bool(valid.any()):
                target_fg = F.interpolate(
                    batch["self_fg_maps"][valid].unsqueeze(1),
                    size=fg_logits.shape[-2:],
                    mode="area",
                ).clamp(0.0, 1.0)
                target_bin = (target_fg > 0.30).float()
                pred_logits = fg_logits[valid]
                pred_prob = torch.sigmoid(pred_logits)
                bce = F.binary_cross_entropy_with_logits(pred_logits, target_bin)
                inter = (pred_prob * target_bin).sum(dim=(1, 2, 3))
                denom = pred_prob.sum(dim=(1, 2, 3)) + target_bin.sum(dim=(1, 2, 3)) + 1e-4
                dice_loss = (1.0 - (2.0 * inter + 1e-4) / denom).mean()
                loss_fg = bce + dice_loss

        # Episodic multi-hop LOPO relational loss: train in the final third of epochs (after
        # visual embeddings have crystallized to near-orthogonal geometry) with detached inputs.
        loss_episodic = embs.sum() * 0.0
        ep_warmup_done = True
        if "epoch_idx" in batch and "total_epochs" in batch:
            ep_idx = int(batch["epoch_idx"].item())
            tot_ep = int(batch["total_epochs"].item())
            warmup_ep = int(tot_ep * 0.60) if tot_ep >= 10 else 0
            ep_warmup_done = ep_idx > warmup_ep
        if ep_warmup_done and "ep_samples" in batch and "ep_choices" in batch:
            ep_s = batch["ep_samples"]  # (B_q, 3, H, W)
            ep_c = batch["ep_choices"]  # (B_q, 3, 3, H, W)
            ep_t = batch["ep_targets"]  # (B_q,)
            ep_scid = batch["ep_sample_cids"]  # (B_q,)
            ep_tcid = batch["ep_target_cids"]  # (B_q,)

            b_q, n_ch, ch, hh, ww = ep_c.shape
            with torch.no_grad():
                s_emb = self.encode_embedding(ep_s)  # (B_q, D)
                c_emb = self.encode_embedding(ep_c.reshape(b_q * n_ch, ch, hh, ww)).reshape(b_q, n_ch, -1)

                # Consolidate raw observed training pairs (u -> v) into 1 crisp directed memory slot per
                # unique observed directed pair (eliminates 4x slot-count bias & single-shot noise;
                # adds ZERO symmetry and ZERO transitivity!).
                if "ep_mem_samples" in batch and "ep_mem_targets" in batch:
                    raw_l = self.encode_embedding(batch["ep_mem_samples"])
                    raw_r = self.encode_embedding(batch["ep_mem_targets"])
                    raw_lcid = batch["ep_mem_left_cids"]
                    raw_rcid = batch["ep_mem_right_cids"]
                else:
                    t_emb = c_emb[torch.arange(b_q, device=ep_s.device), ep_t]
                    raw_l, raw_r = s_emb, t_emb
                    raw_lcid, raw_rcid = ep_scid, ep_tcid

                mem_l, mem_r, mem_lcid, mem_rcid = self._consolidate_directed_memory(
                    raw_l, raw_r, raw_lcid, raw_rcid
                )

            mask_fwd, mask_rev = build_lopo_memory_masks(
                sample_cids=ep_scid,
                target_cids=ep_tcid,
                mem_left_cids=mem_lcid,
                mem_right_cids=mem_rcid,
                drop_same_prob=0.15,
                drop_both_prob=0.80,
            )

            logits, _ = self.episodic_head.forward_with_memory(
                sample_emb=s_emb,
                choices_emb=c_emb,
                mem_left=mem_l,
                mem_right=mem_r,
                mask_fwd=mask_fwd,
                mask_rev=mask_rev,
            )
            loss_episodic = F.cross_entropy(logits, ep_t)

        return (
            2.0 * loss_proto
            + 0.6 * loss_color
            + 1.0 * loss_fg
            + 2.5 * loss_unif
            + 2.0 * loss_episodic
        )

    def forward_tact(
        self,
        images: torch.Tensor,
        candidate_indices: torch.Tensor | None = None,
    ) -> TactOutput:
        emb = self.encode_embedding(images)
        protos = self._effective_prototypes()
        scale = self.logit_scale.clamp(2.0, 25.0)
        global_logits = torch.matmul(emb, protos.T) * scale
        if candidate_indices is not None:
            mask = torch.zeros(self.num_concepts, device=images.device, dtype=torch.bool)
            mask[candidate_indices] = True
            pred = global_logits.masked_fill(~mask.unsqueeze(0), -1e4).argmax(dim=-1)
            novelty = self._bubble_novelty(emb, subset_indices=candidate_indices.tolist())
        elif bool(self.proto_active.any()):
            masked = global_logits.masked_fill(~self.proto_active.unsqueeze(0), -1e4)
            pred = masked.argmax(dim=-1)
            novelty = self._bubble_novelty(emb)
        else:
            pred = global_logits.argmax(dim=-1)
            novelty = self._bubble_novelty(emb)
        return TactOutput(
            global_logits=global_logits,
            predicted_concept_idx=pred,
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def forward_listener(self, choices: torch.Tensor, query_concept_idx: torch.Tensor) -> ListenerOutput:
        b, n, c, h, w = choices.shape
        c_emb = self.encode_embedding(choices.reshape(b * n, c, h, w)).reshape(b, n, -1)
        protos = self._effective_prototypes()
        q_proto = protos[query_concept_idx]
        scale = self.logit_scale.clamp(2.0, 25.0)
        choice_logits = torch.einsum("bnd,bd->bn", c_emb, q_proto) * scale

        best_sim = torch.einsum("bnd,bd->bn", c_emb, q_proto).max(dim=-1).values
        min_dist = 1.0 - best_sim
        q_radius = self.bubble_radii[query_concept_idx]
        novelty = min_dist - q_radius + self.global_novelty_threshold
        return ListenerOutput(
            choice_logits=choice_logits,
            predicted_choice=choice_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def forward_mand(self, images: torch.Tensor) -> MandOutput:
        pooled, emb, _ = self._encode_dual_full(images)
        protos = self._effective_prototypes()
        scale = self.logit_scale.clamp(2.0, 25.0)

        mand_idx = torch.tensor(self.mand_concept_indices, device=images.device, dtype=torch.long)
        proto_logits = torch.matmul(emb, protos[mand_idx].T) * scale

        color_logits_all = self.color_head(pooled)
        color_idx = torch.tensor(self.mand_color_indices, device=images.device, dtype=torch.long)
        mand_color_logits = color_logits_all[:, color_idx]
        key_logits = 0.55 * proto_logits + 0.45 * mand_color_logits

        bubble_nov = self._bubble_novelty(emb, subset_indices=self.mand_concept_indices)
        color_probs = F.softmax(color_logits_all, dim=-1)
        non_mand_prob = 1.0 - color_probs[:, color_idx].sum(dim=-1)
        color_excess = (non_mand_prob - 0.35).clamp(min=0.0)
        novelty = bubble_nov + 0.35 * color_excess
        return MandOutput(
            key_logits=key_logits,
            predicted_key_idx=key_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def _track_center_and_embedding(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c, h, w = frames.shape
        flat_frames = frames.reshape(b * t, c, h, w)
        feats = self.full_stem(flat_frames)  # (B*T, 32, 24, 24)
        _, ch, fh, fw = feats.shape
        feats = feats.reshape(b, t, ch, fh, fw)

        last_feat = feats[:, -1]
        motion_diff = torch.abs(feats[:, -1] - feats[:, -2])
        if t >= 3:
            motion_diff = 0.65 * motion_diff + 0.35 * torch.abs(feats[:, -1] - feats[:, 0])
        heatmap_logits = self.motion_head(torch.cat([last_feat, motion_diff], dim=1)).reshape(b, fh * fw)
        probs = F.softmax(heatmap_logits, dim=-1).reshape(b, fh, fw)

        ys = torch.linspace(0.5 / fh, 1.0 - 0.5 / fh, fh, device=frames.device)
        xs = torch.linspace(0.5 / fw, 1.0 - 0.5 / fw, fw, device=frames.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        cx = (probs * grid_x.unsqueeze(0)).sum(dim=(1, 2))
        cy = (probs * grid_y.unsqueeze(0)).sum(dim=(1, 2))
        pred_center = torch.stack([cx, cy], dim=-1)

        # Saccade the fovea directly onto the tracked moving target to reuse the exact Ventral encoder!
        last_img = frames[:, -1]
        fg_track = (probs / (probs.amax(dim=(1, 2), keepdim=True) + 1e-6)).unsqueeze(1).detach()
        cx_norm = (2.0 * cx - 1.0).detach()
        cy_norm = (2.0 * cy - 1.0).detach()
        half_s = torch.full((b,), 0.36, device=frames.device, dtype=frames.dtype)
        tracked_emb = self._foveate_and_encode(last_img, last_feat, fg_track, cx_norm, cy_norm, half_s)
        return pred_center, tracked_emb

    def forward_tracking(self, frames: torch.Tensor) -> TrackingOutput:
        pred_center, tracked_emb = self._track_center_and_embedding(frames)
        novelty = self._bubble_novelty(tracked_emb)
        return TrackingOutput(
            pred_center=pred_center,
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def forward_matching(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        b, n, c, h, w = choices.shape
        s_emb = self.encode_embedding(sample)
        c_emb = self.encode_embedding(choices.reshape(b * n, c, h, w)).reshape(b, n, -1)
        scale = self.logit_scale.clamp(2.0, 25.0)
        choice_logits = torch.einsum("bd,bnd->bn", s_emb, c_emb) * scale
        novelty = self._bubble_novelty(s_emb)
        return MatchingOutput(
            choice_logits=choice_logits,
            predicted_choice=choice_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def _forward_episodic_relational(
        self,
        sample: torch.Tensor,
        choices: torch.Tensor,
        return_trace: bool = False,
    ) -> tuple[MatchingOutput, HopTrace | None]:
        b, n, c, h, w = choices.shape
        s_emb = self.encode_embedding(sample)
        c_emb = self.encode_embedding(choices.reshape(b * n, c, h, w)).reshape(b, n, -1)
        m_cnt = int(self.episodic_head.mem_count.item())
        mem_l = self.episodic_head.mem_left[:m_cnt]
        mem_r = self.episodic_head.mem_right[:m_cnt]
        choice_logits, trace = self.episodic_head.forward_with_memory(
            sample_emb=s_emb,
            choices_emb=c_emb,
            mem_left=mem_l,
            mem_right=mem_r,
            return_trace=return_trace,
        )
        novelty = self._bubble_novelty(s_emb)
        out = MatchingOutput(
            choice_logits=choice_logits,
            predicted_choice=choice_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )
        return out, trace

    def forward_mutual(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        out, _ = self._forward_episodic_relational(sample, choices, return_trace=False)
        return out

    def forward_combinatorial(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        out, _ = self._forward_episodic_relational(sample, choices, return_trace=False)
        return out

    @torch.no_grad()
    def inspect_relational_hops(self, sample: torch.Tensor, choices: torch.Tensor) -> tuple[MatchingOutput, HopTrace]:
        """Inspect learned hop-1 & hop-2 attention distributions and routing weights."""
        out, trace = self._forward_episodic_relational(sample, choices, return_trace=True)
        assert trace is not None
        return out, trace

    @torch.no_grad()
    def calibrate_novelty(self, train_bundle: TaskTrainBundle, device: torch.device) -> None:
        """Consolidate episodic memory and calibrated prototype bubbles strictly from raw train RGB (zero masks)."""
        self.eval()
        by_concept: dict[int, list[torch.Tensor]] = {}

        # Discover background bank purely from raw train_bundle RGB to calibrate background-invariant spread
        canvases: list[torch.Tensor] = []
        if train_bundle.tracking:
            t_frames = torch.stack([e.frames for e in train_bundle.tracking]).to(device)
            _, _, tr_bgs = discover_tracking_foreground(t_frames)
            canvases.extend(list(tr_bgs))
        if train_bundle.tact:
            t_imgs = torch.stack([e.image for e in train_bundle.tact]).to(device)
            t_cids = torch.tensor([e.concept_index for e in train_bundle.tact], device=device)
            _, _, c_bgs = discover_group_foreground(t_imgs, t_cids)
            canvases.extend(c_bgs)
        if train_bundle.mand:
            m_imgs = torch.stack([e.image for e in train_bundle.mand]).to(device)
            m_cids = torch.tensor([e.concept_index for e in train_bundle.mand], device=device)
            _, _, m_bgs = discover_group_foreground(m_imgs, m_cids)
            canvases.extend(m_bgs)
        discovery = build_background_bank(canvases, device=device)

        def _collect(images: torch.Tensor, concept_indices: list[int], allow_swap: bool = True) -> None:
            imgs_dev = images.to(device)
            embs = self.encode_embedding(imgs_dev)
            for emb, cid in zip(embs, concept_indices):
                by_concept.setdefault(cid, []).append(emb)
            # Include one deterministic mask-free swapped view so radii reflect unseen-bg spread
            if allow_swap and discovery.bg_bank.size(0) > 0:
                p_fg, has_fg = discover_via_bank_matching(imgs_dev, discovery)
                if bool(has_fg.any()):
                    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                        torch.manual_seed(12345 + len(concept_indices))
                        swapped, _, _ = recompose_mask_free(
                            imgs_dev, p_fg, has_fg, discovery.bg_bank, swap_prob=1.0, allow_hflip=False, max_shift=4
                        )
                    s_embs = self.encode_embedding(swapped)
                    for emb, cid, ok in zip(s_embs, concept_indices, has_fg.tolist()):
                        if ok:
                            by_concept.setdefault(cid, []).append(emb)

        if train_bundle.tact:
            _collect(
                torch.stack([e.image for e in train_bundle.tact]),
                [e.concept_index for e in train_bundle.tact],
            )
        if train_bundle.listener:
            imgs = torch.stack([e.choices[e.target_index] for e in train_bundle.listener])
            _collect(imgs, [e.query_concept_index for e in train_bundle.listener])
        if train_bundle.mand:
            _collect(
                torch.stack([e.image for e in train_bundle.mand]),
                [e.concept_index for e in train_bundle.mand],
            )
        if train_bundle.matching:
            _collect(
                torch.stack([e.sample for e in train_bundle.matching]),
                [e.sample_concept_index for e in train_bundle.matching],
            )
        if train_bundle.tracking:
            frames_t = torch.stack([e.frames for e in train_bundle.tracking]).to(device)
            _, tracked_embs = self._track_center_and_embedding(frames_t)
            for emb, cid in zip(tracked_embs, [e.concept_index for e in train_bundle.tracking]):
                by_concept.setdefault(cid, []).append(emb)

        # Populate episodic memory bank strictly from raw Mutual + Combinatorial training episodes
        mem_l_list: list[torch.Tensor] = []
        mem_r_list: list[torch.Tensor] = []
        mem_lcid_list: list[int] = []
        mem_rcid_list: list[int] = []

        for rel_eps in (train_bundle.mutual, train_bundle.combinatorial):
            if not rel_eps:
                continue
            s_imgs = torch.stack([e.sample for e in rel_eps]).to(device)
            t_imgs = torch.stack([e.choices[e.target_index] for e in rel_eps]).to(device)
            s_cids = [e.sample_concept_index for e in rel_eps]
            t_cids = [e.target_concept_index for e in rel_eps]
            _collect(s_imgs, s_cids)
            _collect(t_imgs, t_cids)

            s_embs = self.encode_embedding(s_imgs)
            t_embs = self.encode_embedding(t_imgs)
            mem_l_list.append(s_embs)
            mem_r_list.append(t_embs)
            mem_lcid_list.extend(s_cids)
            mem_rcid_list.extend(t_cids)

            # Also include deterministic mask-free background-swapped views in memory consolidation
            # so episodic keys match unseen Tier 1 backgrounds as crisply as bubble_centers!
            if discovery.bg_bank.size(0) > 0:
                sp_fg, sp_ok = discover_via_bank_matching(s_imgs, discovery)
                tp_fg, tp_ok = discover_via_bank_matching(t_imgs, discovery)
                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    torch.manual_seed(54321 + len(rel_eps))
                    s_sw, _, _ = recompose_mask_free(
                        s_imgs, sp_fg, sp_ok, discovery.bg_bank, swap_prob=1.0, allow_hflip=False, max_shift=2
                    )
                    t_sw, _, _ = recompose_mask_free(
                        t_imgs, tp_fg, tp_ok, discovery.bg_bank, swap_prob=1.0, allow_hflip=False, max_shift=2
                    )
                mem_l_list.append(self.encode_embedding(s_sw))
                mem_r_list.append(self.encode_embedding(t_sw))
                mem_lcid_list.extend(s_cids)
                mem_rcid_list.extend(t_cids)

        if mem_l_list:
            con_l, con_r, con_lc, con_rc = self._consolidate_directed_memory(
                torch.cat(mem_l_list, dim=0),
                torch.cat(mem_r_list, dim=0),
                torch.tensor(mem_lcid_list, device=device, dtype=torch.long),
                torch.tensor(mem_rcid_list, device=device, dtype=torch.long),
            )
            self.episodic_head.set_memory(
                left_emb=con_l,
                right_emb=con_r,
                left_cid=con_lc,
                right_cid=con_rc,
            )

        self.proto_active.zero_()
        self.bubble_centers.zero_()
        self.bubble_radii.fill_(0.22)

        in_dist_values: list[float] = []
        for cid, vecs in by_concept.items():
            stacked = torch.stack(vecs, dim=0)
            center = F.normalize(stacked.mean(dim=0), dim=-1)
            dists = 1.0 - torch.matmul(stacked, center)
            if len(vecs) > 2:
                radius = float(torch.quantile(dists, 0.90).item()) + 0.05
            elif len(vecs) == 2:
                radius = float(dists.mean().item()) + 0.08
            else:
                radius = 0.20
            radius = max(0.08, min(0.32, radius))
            self.proto_active[cid] = True
            self.bubble_centers[cid] = center
            self.bubble_radii[cid] = radius
            in_dist_values.extend(dists.cpu().tolist())

        if in_dist_values:
            q92 = float(torch.quantile(torch.tensor(in_dist_values), 0.92).item())
            self.global_novelty_threshold.fill_(max(0.16, min(0.34, q92 + 0.06)))
