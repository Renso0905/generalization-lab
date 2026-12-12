"""EpisodicMemoryNet: Mask-free foveal encoder + Unified Contextual Episodic Memory (C_rel).

Key scientific properties:
  1. Strictly mask-free (zero target_mask/lock_mask access) and zero external pretrained weights.
  2. Dorsal ("WHERE") -> Differentiable Foveal Crop-and-Zoom -> Ventral ("WHAT") dual-stream vision
     with fixed mutually orthogonal ETF prototypes and decoupled true-RGB color head.
  3. ONE Unified Contextual Episodic Memory storing (left, right, context) triples across ALL tasks:
       - CTX_NAMING (0): Multi-exemplar Tact (image -> word) & Listener (word -> image) slots
       - CTX_MAND   (1): Multi-exemplar Mand (lock image -> key) slots
       - CTX_EQUIV  (2): 16 consolidated directed Mutual & Combinatorial slots (sample -> target)
  4. Zero hardcoded symmetry (W + W^T), zero hardcoded transitivity (S^2), and zero hardcoded
     context masks: starts anti-symmetric (+0.5 / -0.5), 1-hop-dominant (90%/10%), zero IOR (0.0),
     and context-blind (ctx_compat = 0.0). Symmetry, 2-hop chaining, Inhibition of Return, and
     Contextual Control (C_rel) all emerge through gradient descent.
  5. Unified multi-exemplar episodic novelty (leave-one-out calibrated nearest-exemplar distance)
     handles clipart + Wikipedia photo intra-class diversity cleanly on Tier 2.
"""

from __future__ import annotations

import math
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

CTX_NAMING = 0
CTX_MAND = 1
CTX_EQUIV = 2
NUM_CONTEXTS = 3

# Per-domain Full-Spectrum OOD calibration indices (strictly populated from train_bundle!)
OOD_TACT = 0
OOD_LISTENER = 1
OOD_MAND = 2
OOD_TRACKING = 3
OOD_MATCHING = 4
OOD_MUTUAL = 5
OOD_COMBINATORIAL = 6
OOD_GLOBAL = 7
NUM_OOD_DOMAINS = 8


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


class _MixStyle(nn.Module):
    """Feature-level domain randomization (Zhou et al., ICLR 2021).

    Mixes per-channel instance mean/std across training examples to suppress clipart-vs-photo
    texture/lighting bias while preserving 2D/3D spatial shape. Automatically skipped in eval()
    or on samples where mix_mask is False (e.g. color-defined Mand locks).
    """

    def __init__(self, p: float = 0.45, alpha: float = 0.3, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps

    def forward(
        self,
        x: torch.Tensor,
        mix_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.size(0)
        device = x.device
        was_mixed = torch.zeros((b,), device=device, dtype=torch.bool)
        if not self.training or b < 2:
            return x, was_mixed

        if mix_mask is not None:
            eligible_idx = torch.nonzero(mix_mask, as_tuple=False).squeeze(-1)
            if eligible_idx.numel() < 2:
                return x, was_mixed
        else:
            eligible_idx = torch.arange(b, device=device)

        n_el = eligible_idx.numel()
        do_mix = torch.rand((n_el,), device=device) < self.p
        if not bool(do_mix.any()):
            return x, was_mixed

        x_el = x[eligible_idx]
        mu = x_el.mean(dim=(2, 3), keepdim=True)
        var = x_el.var(dim=(2, 3), unbiased=False, keepdim=True)
        sig = (var + self.eps).sqrt()
        mu_d, sig_d = mu.detach(), sig.detach()
        x_norm = (x_el - mu_d) / sig_d

        alpha_t = torch.tensor(self.alpha, device=device, dtype=x.dtype)
        lam = torch.distributions.Beta(alpha_t, alpha_t).sample((n_el, 1, 1, 1))
        perm = torch.randperm(n_el, device=device)
        mu_mix = lam * mu_d + (1.0 - lam) * mu_d[perm]
        sig_mix = lam * sig_d + (1.0 - lam) * sig_d[perm]
        mixed_el = x_norm * sig_mix + mu_mix
        updated_el = torch.where(do_mix.view(n_el, 1, 1, 1), mixed_el, x_el)

        out = x.clone()
        out[eligible_idx] = updated_el
        was_mixed[eligible_idx] = do_mix
        return out, was_mixed


def _build_v1_gabor_kernels() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build fixed analytical V1 quadrature Gabor bank (8 orientations x 2 scales) + Sobel contour kernels.

    Zero external weights or learned parameters: purely mathematical oriented edge/contour front-end
    providing rendering-style invariance (clipart <-> 3D <-> photo) from epoch 0.
    """
    ksize = 7
    half = ksize // 2
    ys, xs = torch.meshgrid(
        torch.arange(-half, half + 1, dtype=torch.float32),
        torch.arange(-half, half + 1, dtype=torch.float32),
        indexing="ij",
    )
    evens: list[torch.Tensor] = []
    odds: list[torch.Tensor] = []
    for sigma, lambd in ((1.2, 3.5), (2.2, 6.0)):
        for k in range(8):
            theta = k * (math.pi / 8.0)
            x_t = xs * math.cos(theta) + ys * math.sin(theta)
            y_t = -xs * math.sin(theta) + ys * math.cos(theta)
            gauss = torch.exp(-(x_t.pow(2) + (0.6 * y_t).pow(2)) / (2.0 * sigma * sigma))
            ke = gauss * torch.cos(2.0 * math.pi * x_t / lambd)
            ko = gauss * torch.sin(2.0 * math.pi * x_t / lambd)
            ke = ke - ke.mean()
            ko = ko - ko.mean()
            ke = ke / (ke.norm() + 1e-6)
            ko = ko / (ko.norm() + 1e-6)
            evens.append(ke)
            odds.append(ko)
    gabor_even = torch.stack(evens, dim=0).unsqueeze(1)  # (16, 1, 7, 7)
    gabor_odd = torch.stack(odds, dim=0).unsqueeze(1)  # (16, 1, 7, 7)
    sobel_x = torch.tensor([[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]).unsqueeze(0) / 8.0
    sobel_y = torch.tensor([[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]).unsqueeze(0) / 8.0
    return gabor_even, gabor_odd, sobel_x, sobel_y


def _vicreg_regularization(z: torch.Tensor) -> torch.Tensor:
    """VICReg variance + covariance regularizer (Bardes et al., ICLR 2022) to prevent feature collapse."""
    if z.size(0) < 4:
        return z.sum() * 0.0
    z_c = z - z.mean(dim=0, keepdim=True)
    std = (z_c.var(dim=0, unbiased=False) + 1e-4).sqrt()
    var_loss = F.relu(1.0 - std).mean()
    cov = (z_c.T @ z_c) / float(max(z.size(0) - 1, 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / float(z.size(1))
    return var_loss + 0.04 * cov_loss


def _optimal_balanced_threshold(
    in_scores: list[float],
    ood_scores: list[float],
    default: float = 0.28,
    plateau_frac: float = 0.25,
) -> float:
    """Find the 1-D novelty cutoff maximizing balanced accuracy between in-dist and OOD scores."""
    if not in_scores or not ood_scores:
        return default
    in_t = torch.tensor(in_scores, dtype=torch.float32)
    ood_t = torch.tensor(ood_scores, dtype=torch.float32)
    lo = float(min(in_t.min().item(), ood_t.min().item()))
    hi = float(max(in_t.max().item(), ood_t.max().item()))
    if hi - lo < 1e-5:
        return default
    grid = torch.linspace(lo, hi, steps=65)
    tpr = (in_t.unsqueeze(0) <= grid.unsqueeze(1)).float().mean(dim=1)
    tnr = (ood_t.unsqueeze(0) > grid.unsqueeze(1)).float().mean(dim=1)
    bal = 0.5 * (tpr + tnr)
    best = float(bal.max().item())
    best_mask = bal >= (best - 1e-4)
    best_grid = grid[best_mask]
    lo_b = float(best_grid.min().item())
    hi_b = float(best_grid.max().item())
    # Conformal minimum-volume tie-breaking on any flat optimal plateau (when distributions overlap,
    # hi_b == lo_b so this is identical to midpoint; when ETF repulsion widens the plateau, it anchors
    # conservatively near the ID edge instead of floating halfway toward repelled training classes).
    return lo_b + plateau_frac * (hi_b - lo_b)


@dataclass(frozen=True)
class HopTrace:
    """Inspectable diagnostic trace of learned unified contextual episodic attention hops."""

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
    ctx_compat_hop1: tuple[tuple[float, ...], ...] = ()
    ctx_compat_hop2: tuple[tuple[float, ...], ...] = ()
    slot_revisit_weight: float = 0.0


class EpisodicRelationalHead(nn.Module):
    """Weight-tied 2-step recurrent episodic attention over unified contextual (left, right, ctx) slots.

    Initialized forward-only (bias_fwd=+0.5, bias_rev=-0.5), 1-hop-dominant (90%/10%),
    zero Inhibition-of-Return (revisit_weight=0.0), and context-blind (ctx_compat=0.0).
    """

    def __init__(self, emb_dim: int = 64, max_slots: int = 512, ctx_dim: int = 4) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.max_slots = max_slots

        # Shared 2-step recurrent cell parameters per relational context (weight-tied across Step 1 & Step 2!)
        self.hop_temp = nn.Parameter(torch.full((NUM_CONTEXTS,), 18.0))
        # Deliberate anti-symmetry initialization for ALL contexts: starts FORWARD-ONLY (fwd=+0.5, rev=-0.5)
        self.bias_fwd = nn.Parameter(torch.full((NUM_CONTEXTS,), 0.5))
        self.bias_rev = nn.Parameter(torch.full((NUM_CONTEXTS,), -0.5))
        # Null threshold in cosine units per step & context (clamped below true Tier 1 matches)
        self.null_cos = nn.Parameter(torch.tensor([[0.25] * NUM_CONTEXTS, [0.35] * NUM_CONTEXTS]))
        # Deliberate zero Inhibition-of-Return per context in cosine units (must learn negative value)
        self.revisit_weight = nn.Parameter(torch.zeros(NUM_CONTEXTS))
        # Deliberate zero episodic slot-level refractory IOR per context (init=0.0, unconstrained sign)
        self.slot_revisit_weight = nn.Parameter(torch.zeros(NUM_CONTEXTS))
        # Deliberate 1-hop-dominant mixing ratio per context: sigmoid(-2.2) = 0.10 => (0.90 Hop1, 0.10 Hop2)
        self.hop_mix_logit = nn.Parameter(torch.full((NUM_CONTEXTS,), -2.2))
        # Single readout scale per context (forces EQUIV to raise hop_w2 cleanly for 2-hop chaining!)
        self.choice_scale = nn.Parameter(torch.full((NUM_CONTEXTS,), 12.0))
        # Prefrontal Metric Contextual Control: C_rel(q, m) = -2 * (sqrt(||e_q - e_m||^2 + eps) - sqrt(eps)) <= 0.
        # Smooth L2 distance (non-squared) avoids vanishing saddle points when two contexts approach each other,
        # while starting context-blind (|C_rel| < 0.01 everywhere) with exact self-compatibility C_rel(q, q) === 0.0!
        self.ctx_embed = nn.Parameter(torch.randn(NUM_CONTEXTS, ctx_dim) * 5e-4)

        # Persistent unified contextual memory buffers populated strictly from train_bundle
        self.register_buffer("mem_left", torch.zeros(max_slots, emb_dim))
        self.register_buffer("mem_right", torch.zeros(max_slots, emb_dim))
        self.register_buffer("mem_ctx", torch.zeros(max_slots, dtype=torch.long))
        self.register_buffer("mem_left_cid", torch.full((max_slots,), -1, dtype=torch.long))
        self.register_buffer("mem_right_cid", torch.full((max_slots,), -1, dtype=torch.long))
        self.register_buffer("mem_count", torch.tensor(0, dtype=torch.long))

    def effective_ctx_compat(self) -> torch.Tensor:
        """Compute symmetric smooth Euclidean contextual control matrix C_rel(q, m) <= 0."""
        diff = self.ctx_embed.unsqueeze(1) - self.ctx_embed.unsqueeze(0)
        dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-6) - 1e-3
        return (-2.0 * dist).clamp(min=-8.0, max=0.0)

    def hop_weights(self, query_ctx: int = CTX_EQUIV) -> tuple[torch.Tensor, torch.Tensor]:
        w2 = torch.sigmoid(self.hop_mix_logit[query_ctx])
        w1 = 1.0 - w2
        return w1, w2

    def set_memory(
        self,
        left_emb: torch.Tensor,
        right_emb: torch.Tensor,
        left_cid: torch.Tensor,
        right_cid: torch.Tensor,
        ctx: torch.Tensor | None = None,
    ) -> None:
        m = min(left_emb.size(0), self.max_slots)
        self.mem_left.zero_()
        self.mem_right.zero_()
        self.mem_ctx.zero_()
        self.mem_left_cid.fill_(-1)
        self.mem_right_cid.fill_(-1)
        if m > 0:
            self.mem_left[:m] = F.normalize(left_emb[:m].detach(), dim=-1)
            self.mem_right[:m] = F.normalize(right_emb[:m].detach(), dim=-1)
            self.mem_left_cid[:m] = left_cid[:m].detach()
            self.mem_right_cid[:m] = right_cid[:m].detach()
            if ctx is not None:
                self.mem_ctx[:m] = ctx[:m].detach()
            else:
                self.mem_ctx[:m].fill_(CTX_EQUIV)
        self.mem_count.fill_(m)

    def retrieve_hops(
        self,
        sample_emb: torch.Tensor,
        mem_left: torch.Tensor,
        mem_right: torch.Tensor,
        mem_ctx: torch.Tensor | None = None,
        query_ctx: int | torch.Tensor = CTX_EQUIV,
        mask_fwd: torch.Tensor | None = None,
        mask_rev: torch.Tensor | None = None,
        return_trace: bool = False,
        enable_ctx_compat: bool = True,
    ) -> tuple[list[torch.Tensor], HopTrace | None]:
        """Run 2-step weight-tied contextual episodic retrieval and return [hop1_vec, hop2_vec]."""
        b = sample_emb.size(0)
        m = mem_left.size(0)
        device = sample_emb.device
        if m == 0:
            zeros = torch.zeros_like(sample_emb)
            return [sample_emb, zeros], None

        if mem_ctx is None:
            mem_ctx = torch.full((m,), CTX_EQUIV, device=device, dtype=torch.long)
        if isinstance(query_ctx, int):
            q_ctx_t = torch.full((b,), query_ctx, device=device, dtype=torch.long)
        else:
            q_ctx_t = query_ctx.to(device=device, dtype=torch.long)

        orig_q = F.normalize(sample_emb, dim=-1)
        q = orig_q
        reads: list[torch.Tensor] = []
        fwd_attns: list[torch.Tensor] = []
        rev_attns: list[torch.Tensor] = []
        null_attns: list[torch.Tensor] = []

        temp = self.hop_temp[q_ctx_t].clamp(12.0, 35.0).unsqueeze(1)  # (B, 1)
        bf = self.bias_fwd[q_ctx_t].clamp(-2.0, 2.0).unsqueeze(1)  # (B, 1)
        br = self.bias_rev[q_ctx_t].clamp(-2.0, 2.0).unsqueeze(1)  # (B, 1)
        rev_w = self.revisit_weight[q_ctx_t].unsqueeze(1)  # (B, 1)
        slot_rev_w = self.slot_revisit_weight[q_ctx_t].unsqueeze(1)  # (B, 1)

        # Unsupervised per-context slot-count normalization (-log N_c) so contexts with fewer
        # slots (16 consolidated EQUIV pairs) have equal prior mass to multi-exemplar contexts (80 NAMING).
        ctx_counts = torch.bincount(mem_ctx, minlength=NUM_CONTEXTS).float().clamp(min=1.0)
        mean_cnt = ctx_counts[ctx_counts > 0].mean()
        slot_prior = -torch.log(ctx_counts / mean_cnt)[mem_ctx].unsqueeze(0)  # (1, M)

        # Prefrontal Metric Contextual Control C_rel(q, m) = -||e_q - e_m||^2 <= 0
        if enable_ctx_compat:
            c_rel = self.effective_ctx_compat()
            ctx_bias = c_rel[q_ctx_t.unsqueeze(1), mem_ctx.unsqueeze(0)] + slot_prior
        else:
            c_rel = torch.zeros((NUM_CONTEXTS, NUM_CONTEXTS), device=device, dtype=sample_emb.dtype)
            ctx_bias = slot_prior.expand(b, m)

        for h in range(2):
            sim_fwd = torch.matmul(q, mem_left.T)  # (B, M)
            sim_rev = torch.matmul(q, mem_right.T)  # (B, M)

            if h >= 1:
                # Learned working-memory + slot-refractory Inhibition of Return (both init=0.0, unconstrained sign)
                prev_slot = (fwd_attns[-1] + rev_attns[-1]).detach()
                sim_fwd = sim_fwd + rev_w * torch.matmul(orig_q, mem_right.T) + slot_rev_w * prev_slot
                sim_rev = sim_rev + rev_w * torch.matmul(orig_q, mem_left.T) + slot_rev_w * prev_slot

            s_fwd = temp * sim_fwd + bf + ctx_bias
            s_rev = temp * sim_rev + br + ctx_bias

            if mask_fwd is not None:
                s_fwd = s_fwd.masked_fill(mask_fwd, -1e4)
            if mask_rev is not None:
                s_rev = s_rev.masked_fill(mask_rev, -1e4)

            # Clamp null threshold well below real Tier 1 matches so NULL never swallows unseen exemplars
            null_c = self.null_cos[h, q_ctx_t].clamp(0.10, 0.30 if h == 0 else 0.45).unsqueeze(1)
            null_col = temp * null_c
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

            norm = retrieved.norm(dim=-1, keepdim=True)
            q = retrieved / (norm + 0.03)

        trace: HopTrace | None = None
        if return_trace:
            ctx_id = query_ctx if isinstance(query_ctx, int) else int(q_ctx_t[0].item())
            w1, w2 = self.hop_weights(ctx_id)
            bf_val = float(self.bias_fwd[ctx_id].item())
            br_val = float(self.bias_rev[ctx_id].item())
            c_eff = tuple(tuple(round(float(v), 3) for v in row) for row in c_rel.detach().cpu().tolist())
            trace = HopTrace(
                hop1_fwd_attn=fwd_attns[0].detach(),
                hop1_rev_attn=rev_attns[0].detach(),
                hop1_null_attn=null_attns[0].detach(),
                hop2_fwd_attn=fwd_attns[1].detach(),
                hop2_rev_attn=rev_attns[1].detach(),
                hop2_null_attn=null_attns[1].detach(),
                bias_fwd=(bf_val, bf_val),
                bias_rev=(br_val, br_val),
                revisit_weight=float(self.revisit_weight[ctx_id].item()),
                hop_weights=(float(w1.item()), float(w2.item())),
                ctx_compat_hop1=c_eff,
                ctx_compat_hop2=c_eff,
                slot_revisit_weight=float(self.slot_revisit_weight[ctx_id].item()),
            )
        return reads, trace

    def score_choices_from_hops(
        self,
        reads: list[torch.Tensor],
        choices_emb: torch.Tensor,
        query_ctx: int | torch.Tensor = CTX_EQUIV,
    ) -> torch.Tensor:
        """Score choices (B, N, D) against Hop 1 and Hop 2 separately via Soft-OR (logsumexp)."""
        if isinstance(query_ctx, int):
            w1, w2 = self.hop_weights(query_ctx)
            log_w1 = torch.log(w1.clamp(min=1e-4))
            log_w2 = torch.log(w2.clamp(min=1e-4))
            scale = self.choice_scale[query_ctx].clamp(4.0, 25.0)
        else:
            q_idx = query_ctx.to(reads[0].device)
            w2 = torch.sigmoid(self.hop_mix_logit[q_idx]).unsqueeze(1)
            w1 = 1.0 - w2
            log_w1 = torch.log(w1.clamp(min=1e-4))
            log_w2 = torch.log(w2.clamp(min=1e-4))
            scale = self.choice_scale[q_idx].clamp(4.0, 25.0).unsqueeze(1)
        logits_h1 = torch.einsum("bd,bnd->bn", reads[0], choices_emb) * scale + log_w1
        logits_h2 = torch.einsum("bd,bnd->bn", reads[1], choices_emb) * scale + log_w2
        return torch.logsumexp(torch.stack([logits_h1, logits_h2], dim=0), dim=0)

    def forward_with_memory(
        self,
        sample_emb: torch.Tensor,
        choices_emb: torch.Tensor,
        mem_left: torch.Tensor,
        mem_right: torch.Tensor,
        mem_ctx: torch.Tensor | None = None,
        query_ctx: int | torch.Tensor = CTX_EQUIV,
        mask_fwd: torch.Tensor | None = None,
        mask_rev: torch.Tensor | None = None,
        return_trace: bool = False,
        enable_ctx_compat: bool = True,
    ) -> tuple[torch.Tensor, HopTrace | None]:
        """Run 2-step contextual episodic attention and score choices (B, N, D)."""
        if mem_left.size(0) == 0:
            ctx_id = query_ctx if isinstance(query_ctx, int) else int(query_ctx[0].item())
            scale = self.choice_scale[ctx_id].clamp(4.0, 25.0)
            return torch.einsum("bd,bnd->bn", sample_emb, choices_emb) * scale, None
        reads, trace = self.retrieve_hops(
            sample_emb=sample_emb,
            mem_left=mem_left,
            mem_right=mem_right,
            mem_ctx=mem_ctx,
            query_ctx=query_ctx,
            mask_fwd=mask_fwd,
            mask_rev=mask_rev,
            return_trace=return_trace,
            enable_ctx_compat=enable_ctx_compat,
        )
        choice_logits = self.score_choices_from_hops(reads, choices_emb, query_ctx=query_ctx)
        return choice_logits, trace


def build_lopo_memory_masks(
    sample_cids: torch.Tensor,
    target_cids: torch.Tensor,
    mem_left_cids: torch.Tensor,
    mem_right_cids: torch.Tensor,
    mem_ctx: torch.Tensor | None = None,
    drop_same_prob: float = 0.15,
    drop_both_prob: float = 0.80,
    drop_bidir_prob: float = 0.65,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Leave-One-Pair-Out (LOPO) training masks on CTX_EQUIV slots without hardcoding rules.

    Masks only equivalence slots so naming/mand slots remain untouched for contextual-control learning.
    Also applies unsupervised random single-direction dropout on remaining bidirectional MET edges so
    the recurrent cell must learn symmetric fwd->fwd, fwd->rev, rev->fwd, and rev->rev 2-hop chains.
    """
    b = sample_cids.size(0)
    m = mem_left_cids.size(0)
    device = sample_cids.device

    mask_fwd = torch.zeros((b, m), device=device, dtype=torch.bool)
    mask_rev = torch.zeros((b, m), device=device, dtype=torch.bool)

    is_equiv = (
        (mem_ctx == CTX_EQUIV).unsqueeze(0)
        if mem_ctx is not None
        else torch.ones((1, m), device=device, dtype=torch.bool)
    )

    same_dir = (
        (sample_cids.unsqueeze(1) == mem_left_cids.unsqueeze(0))
        & (target_cids.unsqueeze(1) == mem_right_cids.unsqueeze(0))
        & is_equiv
    )
    rev_dir = (
        (sample_cids.unsqueeze(1) == mem_right_cids.unsqueeze(0))
        & (target_cids.unsqueeze(1) == mem_left_cids.unsqueeze(0))
        & is_equiv
    )
    either_dir = same_dir | rev_dir

    u_in_slot = (
        (sample_cids.unsqueeze(1) == mem_left_cids.unsqueeze(0))
        | (sample_cids.unsqueeze(1) == mem_right_cids.unsqueeze(0))
    ) & is_equiv
    v_in_slot = (
        (target_cids.unsqueeze(1) == mem_left_cids.unsqueeze(0))
        | (target_cids.unsqueeze(1) == mem_right_cids.unsqueeze(0))
    ) & is_equiv

    rem_after_same = (~same_dir) & is_equiv
    can_drop_same = (u_in_slot & rem_after_same).any(dim=1) & (v_in_slot & rem_after_same).any(dim=1)

    rem_after_both = (~either_dir) & is_equiv
    can_drop_both = (u_in_slot & rem_after_both).any(dim=1) & (v_in_slot & rem_after_both).any(dim=1)

    u_rand = torch.rand((b,), device=device)
    roll_both = (u_rand < drop_both_prob) & can_drop_both
    roll_same = (~roll_both) & can_drop_same & (
        ((~can_drop_both) & (u_rand < 0.90)) | (can_drop_both & (u_rand < (drop_both_prob + drop_same_prob)))
    )

    drop_same_mask = same_dir & roll_same.unsqueeze(1)
    drop_both_mask = either_dir & roll_both.unsqueeze(1)

    mask_fwd = mask_fwd | drop_same_mask | drop_both_mask
    mask_rev = mask_rev | drop_same_mask | drop_both_mask

    # Unsupervised bidirectional edge-direction dropout on remaining MET duplicate edges:
    # if both (a->b) and (b->a) remain unmasked for a sample, randomly drop ONE direction so
    # 2-hop chaining cannot cheat by always taking forward->forward on bidirectional MET triangles!
    if drop_bidir_prob > 0.0 and m > 1:
        eq_vec = is_equiv.squeeze(0)
        eq_indices = torch.nonzero(eq_vec, as_tuple=False).squeeze(-1).tolist()
        slot_by_pair: dict[tuple[int, int], int] = {}
        for idx_s in eq_indices:
            lc = int(mem_left_cids[idx_s].item())
            rc = int(mem_right_cids[idx_s].item())
            slot_by_pair[(lc, rc)] = idx_s
        seen_undir: set[tuple[int, int]] = set()
        for (lc, rc), idx_a in slot_by_pair.items():
            if lc == rc or (rc, lc) not in slot_by_pair:
                continue
            key = (min(lc, rc), max(lc, rc))
            if key in seen_undir:
                continue
            seen_undir.add(key)
            idx_b = slot_by_pair[(rc, lc)]
            both_alive = (~mask_fwd[:, idx_a]) & (~mask_fwd[:, idx_b])
            if not bool(both_alive.any()):
                continue
            do_drop = both_alive & (torch.rand((b,), device=device) < drop_bidir_prob)
            drop_a = do_drop & (torch.rand((b,), device=device) < 0.5)
            drop_b = do_drop & (~drop_a)
            mask_fwd[:, idx_a] = mask_fwd[:, idx_a] | drop_a
            mask_rev[:, idx_a] = mask_rev[:, idx_a] | drop_a
            mask_fwd[:, idx_b] = mask_fwd[:, idx_b] | drop_b
            mask_rev[:, idx_b] = mask_rev[:, idx_b] | drop_b

    return mask_fwd, mask_rev


class EpisodicMemoryNet(LabModel):
    """Mask-free foveal dual-stream encoder + Unified Contextual Episodic Memory across all 7 tasks."""

    model_name = "episodic_memory"

    def __init__(self, emb_dim: int = 64, max_mem_slots: int = 512, max_vis_slots: int = 1024) -> None:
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

        # Full-frame shared early feature stem (96 -> 48 -> 24): exact 96x96 coords for HiResCAM
        self.full_stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 24),
            nn.SiLU(inplace=False),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=False),
        )
        self.full_stem_act = self.full_stem[-1]

        # Fixed analytical V1 Gabor quadrature filter bank (16 orientation-energy channels) + Sobel silhouette
        g_even, g_odd, sobel_x, sobel_y = _build_v1_gabor_kernels()
        self.register_buffer("v1_gabor_even", g_even)
        self.register_buffer("v1_gabor_odd", g_odd)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

        # Ventral ("WHAT") foveal identity backbone on 48x48 centered/zoomed object patch + V1 Gabor + MixStyle
        self.fovea_size = 48
        self.part_dim = 48
        self.num_parts = 36  # Dense 6x6 spatial patch descriptors for FRN reconstruction
        self.ventral_in = nn.Sequential(
            nn.Conv2d(53, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=False),
        )
        self.mixstyle_1 = _MixStyle(p=0.25, alpha=0.3)
        self.stage1 = _ResBlock(48, 64, stride=2)  # 48 -> 24
        self.mixstyle_2 = _MixStyle(p=0.0, alpha=0.3)
        self.stage2 = _ResBlock(64, 96, stride=2)  # 24 -> 12
        self.stage3 = _ResBlock(96, 128, stride=2)  # 12 -> 6

        # Dense 6x6 local spatial part descriptors (36 normalized 48-D patches for FRN dual ridge reconstruction)
        self.part_proj = nn.Conv2d(128, self.part_dim, kernel_size=1, bias=False)
        self.part_cls = nn.Linear(self.part_dim, self.num_concepts)

        # Centered foveal 2x2 spatial grid + global pooling = 5 * 128 = 640
        # Split into proj_hid (VICReg regularized!) -> proj_out (64-D unit-norm ETF space)
        self.proj_hid = nn.Sequential(
            nn.Linear(128 * 5, 160),
            nn.GELU(),
        )
        self.proj_out = nn.Linear(160, emb_dim)

        # Fixed mutually orthogonal visual concept ETF + orthogonal symbolic word/key ETF
        # Separating visual percepts from symbolic words ensures arbitrary cross-modal relations
        # in CTX_NAMING/CTX_MAND never reward bouncing back to orig_q on Hop 2!
        if emb_dim >= 2 * self.num_concepts:
            basis = torch.empty(emb_dim, emb_dim)
            nn.init.orthogonal_(basis)
            vis_proto = F.normalize(basis[: self.num_concepts], dim=-1)
            word_proto = F.normalize(basis[self.num_concepts : 2 * self.num_concepts], dim=-1)
        else:
            vis_proto = F.normalize(nn.init.orthogonal_(torch.empty(self.num_concepts, emb_dim)), dim=-1)
            word_proto = F.normalize(nn.init.orthogonal_(torch.empty(self.num_concepts, emb_dim)), dim=-1)
        self.register_buffer("concept_prototypes", vis_proto)
        self.register_buffer("word_prototypes", word_proto)
        # Multi-modal Sub-Center prototypes (M=2 per concept) for natural object intra-class diversity
        sub_init = F.normalize(vis_proto.unsqueeze(1) + 0.15 * torch.randn(self.num_concepts, 2, emb_dim), dim=-1)
        self.sub_prototypes = nn.Parameter(sub_init)
        self.logit_scale = nn.Parameter(torch.tensor(14.0))

        # Decoupled pre-MixStyle Foveal Chromatic Branch (21-D illumination-tolerant foreground RGB/HSV stats)
        # Reads directly from (fovea_rgb, fovea_fg) so MixStyle/shape-invariance NEVER scrambles Mand/color cues!
        self.chroma_dim = 21
        self.color_head = nn.Sequential(
            nn.Linear(self.chroma_dim, 64),
            nn.SiLU(inplace=False),
            nn.Linear(64, 64),
            nn.SiLU(inplace=False),
            nn.Linear(64, len(COLOR_TO_INDEX)),
        )
        # Calibrated Mand chromatic prototypes & radii (for pure chromatic OOD detection of purple_lock)
        self.register_buffer("mand_chroma_centers", torch.zeros(len(self.mand_concept_indices), self.chroma_dim))
        self.register_buffer("mand_chroma_scale", torch.ones(self.chroma_dim))
        self.register_buffer("mand_chroma_active", torch.tensor(False, dtype=torch.bool))

        # Tracking motion head at 24x24 full-frame resolution
        self.motion_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=False),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        # ONE Unified Contextual Episodic Memory across Naming, Mand, and Equivalence!
        self.episodic_head = EpisodicRelationalHead(emb_dim=emb_dim, max_slots=max_mem_slots)

        # Multi-exemplar visual + dense 6x6 FRN part bank + dual Woodbury projection matrices & 640-D subspace
        self.register_buffer("vis_bank", torch.zeros(max_vis_slots, emb_dim))
        self.register_buffer("part_bank", torch.zeros(max_vis_slots, self.num_parts, self.part_dim))
        self.register_buffer("vis_bank_cid", torch.full((max_vis_slots,), -1, dtype=torch.long))
        self.register_buffer("vis_bank_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("frn_proj", torch.zeros(self.num_concepts, self.part_dim, self.part_dim))
        self.register_buffer("frn_active", torch.zeros(self.num_concepts, dtype=torch.bool))

        self.subspace_max_rank = 24
        self.register_buffer("subspace_basis", torch.zeros(128 * 5, self.subspace_max_rank))
        self.register_buffer("subspace_rank", torch.tensor(0, dtype=torch.long))
        self.register_buffer("subspace_active", torch.tensor(False, dtype=torch.bool))

        # Full-Spectrum OOD buffers (ReAct + Per-Domain Centered NECO Subspaces + SEM Style + Intra-Domain LOCO)
        self.domain_max_rank = 16
        self.style_dim = 96  # [mu(h0), std(h0)] from pre-MixStyle ventral_in (48 + 48)
        self.register_buffer("react_cap", torch.full((128 * 5,), 1e4))
        self.register_buffer("react_active", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("domain_subspace_mean", torch.zeros(NUM_OOD_DOMAINS, 128 * 5))
        self.register_buffer("domain_subspace_basis", torch.zeros(NUM_OOD_DOMAINS, 128 * 5, self.domain_max_rank))
        self.register_buffer("domain_subspace_rank", torch.zeros(NUM_OOD_DOMAINS, dtype=torch.long))
        self.register_buffer("domain_concept_mask", torch.zeros(NUM_OOD_DOMAINS, self.num_concepts, dtype=torch.bool))
        self.register_buffer("domain_nov_thr", torch.full((NUM_OOD_DOMAINS,), 0.28))
        self.register_buffer("domain_nov_std", torch.full((NUM_OOD_DOMAINS,), 0.12))
        self.register_buffer("style_mean", torch.zeros(self.style_dim))
        self.register_buffer("style_std", torch.ones(self.style_dim))
        self.register_buffer("style_active", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("track_chroma_centers", torch.zeros(self.num_concepts, self.chroma_dim))
        self.register_buffer("track_chroma_mask", torch.zeros(self.num_concepts, dtype=torch.bool))
        self.register_buffer("track_chroma_scale", torch.ones(self.chroma_dim))
        self.register_buffer("track_chroma_active", torch.tensor(False, dtype=torch.bool))

        # Calibrated per-concept prototype centers & style-shifted/LOCO novelty thresholds
        self.register_buffer("bubble_centers", torch.zeros(self.num_concepts, emb_dim))
        self.register_buffer("bubble_radii", torch.full((self.num_concepts,), 0.28))
        self.register_buffer("proto_active", torch.zeros(self.num_concepts, dtype=torch.bool))
        self.register_buffer("global_novelty_threshold", torch.tensor(0.28))

    def gradcam_target_layer(self) -> nn.Module:
        """Full-frame 24x24 stem layer: gradients flow strictly into the foveated object/lock pixels."""
        return self.full_stem_act

    def parameter_groups(self, base_lr: float, weight_decay: float) -> list[dict[str, object]]:
        """Give compact episodic routing + contextual-control scalars a dedicated LR with zero weight decay."""
        routing_params = [
            self.episodic_head.hop_temp,
            self.episodic_head.bias_fwd,
            self.episodic_head.bias_rev,
            self.episodic_head.null_cos,
            self.episodic_head.revisit_weight,
            self.episodic_head.slot_revisit_weight,
            self.episodic_head.hop_mix_logit,
            self.episodic_head.choice_scale,
            self.episodic_head.ctx_embed,
        ]
        routing_ids = {id(p) for p in routing_params}
        main_params = [p for p in self.parameters() if id(p) not in routing_ids]
        return [
            {"params": main_params, "lr": base_lr, "weight_decay": weight_decay},
            {"params": routing_params, "lr": 0.035, "weight_decay": 0.0},
        ]

    def _dorsal_fg_logits(self, images: torch.Tensor) -> torch.Tensor:
        f1 = self.dorsal_1(images)  # 48x48
        f2 = self.dorsal_2(f1)  # 24x24
        f3 = self.dorsal_3(f2)  # 12x12
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return self.fg_head(torch.cat([f2, f3_up], dim=1))

    def _foveal_box_from_fg(self, fg_prob_24: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _c, fh, fw = fg_prob_24.shape
        sharp = fg_prob_24.pow(2.0) + 1e-5
        w = sharp / sharp.sum(dim=(2, 3), keepdim=True)
        ys = torch.linspace(-1.0 + 1.0 / fh, 1.0 - 1.0 / fh, fh, device=fg_prob_24.device).view(1, 1, fh, 1)
        xs = torch.linspace(-1.0 + 1.0 / fw, 1.0 - 1.0 / fw, fw, device=fg_prob_24.device).view(1, 1, 1, fw)
        cx = (w * xs).sum(dim=(2, 3)).squeeze(1)
        cy = (w * ys).sum(dim=(2, 3)).squeeze(1)
        var_x = (w * (xs - cx.view(b, 1, 1, 1)).pow(2)).sum(dim=(2, 3)).squeeze(1)
        var_y = (w * (ys - cy.view(b, 1, 1, 1)).pow(2)).sum(dim=(2, 3)).squeeze(1)
        std = torch.maximum(var_x, var_y).add(1e-4).sqrt()
        half_s = (2.4 * std).clamp(min=0.22, max=0.95)
        return cx, cy, half_s

    @staticmethod
    def _extract_foveal_chroma(fovea_rgb: torch.Tensor, fovea_fg: torch.Tensor) -> torch.Tensor:
        """Extract 21-D illumination-tolerant foreground chromatic stats BEFORE MixStyle/shape trunk."""
        w = fovea_fg.pow(2.0) + 1e-5
        w = w / w.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)

        fg_mean = (fovea_rgb * w).sum(dim=(2, 3))  # (B, 3)
        fg_var = ((fovea_rgb - fg_mean.unsqueeze(-1).unsqueeze(-1)).pow(2) * w).sum(dim=(2, 3))
        fg_std = (fg_var + 1e-4).sqrt()  # (B, 3)

        cmax = fovea_rgb.max(dim=1, keepdim=True).values
        cmin = fovea_rgb.min(dim=1, keepdim=True).values
        delta = cmax - cmin

        w_sat = w * delta.clamp(min=0.02)
        w_sat = w_sat / w_sat.sum(dim=(2, 3), keepdim=True).clamp(min=1e-6)
        sat_mean = (fovea_rgb * w_sat).sum(dim=(2, 3))  # (B, 3)
        sat_var = ((fovea_rgb - sat_mean.unsqueeze(-1).unsqueeze(-1)).pow(2) * w_sat).sum(dim=(2, 3))
        sat_std = (sat_var + 1e-4).sqrt()  # (B, 3)

        fg_chrom = fg_mean / (fg_mean.sum(dim=-1, keepdim=True) + 1e-4)  # (B, 3)
        sat_chrom = sat_mean / (sat_mean.sum(dim=-1, keepdim=True) + 1e-4)  # (B, 3)

        lum = 0.299 * fovea_rgb[:, 0:1] + 0.587 * fovea_rgb[:, 1:2] + 0.114 * fovea_rgb[:, 2:3]
        mean_lum = (lum * w).sum(dim=(2, 3))  # (B, 1)
        mean_sat = ((delta / (cmax + 1e-4)) * w).sum(dim=(2, 3))  # (B, 1)
        chrom_frac = ((delta > 0.14).float() * w).sum(dim=(2, 3))  # (B, 1)

        return torch.cat(
            [fg_mean, fg_std, sat_mean, sat_std, fg_chrom, sat_chrom, mean_lum, mean_sat, chrom_frac], dim=-1
        )

    def _foveate_features(
        self,
        images: torch.Tensor,
        full_feat: torch.Tensor,
        fg_prob_24: torch.Tensor,
        cx: torch.Tensor,
        cy: torch.Tensor,
        half_s: torch.Tensor,
        allow_mixstyle: bool = False,
        mix_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Crop 48x48 foveal patch and extract (pooled, hid, emb, parts_9xD, part_fg_9, chroma_21, was_mixed)."""
        b = images.size(0)
        theta = torch.zeros((b, 2, 3), device=images.device, dtype=images.dtype)
        theta[:, 0, 0] = half_s
        theta[:, 1, 1] = half_s
        theta[:, 0, 2] = cx
        theta[:, 1, 2] = cy
        grid = F.affine_grid(theta, torch.Size((b, 3, self.fovea_size, self.fovea_size)), align_corners=False)

        fovea_rgb = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        fovea_feat = F.grid_sample(full_feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        fovea_fg = F.grid_sample(fg_prob_24, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

        # Decoupled foreground chromatic descriptor extracted strictly BEFORE MixStyle/Ventral trunk
        chroma = self._extract_foveal_chroma(fovea_rgb, fovea_fg)

        # Fixed analytical V1 Gabor quadrature orientation-energy + Sobel silhouette contour
        lum = 0.299 * fovea_rgb[:, 0:1] + 0.587 * fovea_rgb[:, 1:2] + 0.114 * fovea_rgb[:, 2:3]
        g_e = F.conv2d(lum, self.v1_gabor_even, padding=3)
        g_o = F.conv2d(lum, self.v1_gabor_odd, padding=3)
        v1_energy = (g_e.pow(2) + g_o.pow(2) + 1e-6).sqrt()  # (B, 16, 48, 48)
        fg_gx = F.conv2d(fovea_fg, self.sobel_x, padding=1)
        fg_gy = F.conv2d(fovea_fg, self.sobel_y, padding=1)
        fg_contour = (fg_gx.pow(2) + fg_gy.pow(2) + 1e-6).sqrt()  # (B, 1, 48, 48)

        fg_gate = 0.12 + 0.88 * fovea_fg
        x_vent = torch.cat(
            [fovea_rgb * fg_gate, fovea_feat * fg_gate, v1_energy * fg_gate, fovea_fg, fg_contour],
            dim=1,
        )
        h0 = self.ventral_in(x_vent)  # (B, 48, 48, 48)
        # Low-level style vector [mu(h0), std(h0)] BEFORE MixStyle (for SEM covariate-shift cancellation)
        h0_mu = h0.mean(dim=(2, 3))
        h0_std = (h0.var(dim=(2, 3), unbiased=False) + 1e-4).sqrt()
        style_vec = torch.cat([h0_mu, h0_std], dim=-1).detach()  # (B, 96)
        was_mixed = torch.zeros((b,), device=images.device, dtype=torch.bool)
        if allow_mixstyle and self.training:
            h0, m1 = self.mixstyle_1(h0, mix_mask=mix_mask)
            was_mixed = was_mixed | m1
        h1 = self.stage1(h0)  # (B, 64, 24, 24)
        if allow_mixstyle and self.training and self.mixstyle_2.p > 0.0:
            h1, m2 = self.mixstyle_2(h1, mix_mask=mix_mask)
            was_mixed = was_mixed | m2
        h = self.stage3(self.stage2(h1))  # (B, 128, 6, 6)

        # Dense 6x6 local spatial part descriptors (36 normalized 48-D patches) + fg weights for FRN
        parts = F.normalize(self.part_proj(h).flatten(2).transpose(1, 2), dim=-1)  # (B, 36, part_dim)
        part_fg = F.adaptive_avg_pool2d(fovea_fg, (6, 6)).flatten(1)  # (B, 36)

        p_global = h.mean(dim=(2, 3))
        p_grid = F.adaptive_avg_pool2d(h, (2, 2)).reshape(b, -1)
        pooled = torch.cat([p_global, p_grid], dim=-1)
        hid = self.proj_hid(pooled)
        emb = F.normalize(self.proj_out(hid), dim=-1)
        return pooled, hid, emb, parts, part_fg, chroma, style_vec, was_mixed

    def _foveate_pooled_and_emb(
        self,
        images: torch.Tensor,
        full_feat: torch.Tensor,
        fg_prob_24: torch.Tensor,
        cx: torch.Tensor,
        cy: torch.Tensor,
        half_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, _, emb, _, _, _, _, _ = self._foveate_features(images, full_feat, fg_prob_24, cx, cy, half_s)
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
        _, _, emb, _, _, _, _, _ = self._foveate_features(images, full_feat, fg_prob_24, cx, cy, half_s)
        return emb

    def encode_spatial(self, images: torch.Tensor) -> torch.Tensor:
        return self.full_stem(images)

    def foreground_prob_map(self, images: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self._dorsal_fg_logits(images))

    def spatial_focus_map(self, images: torch.Tensor) -> torch.Tensor:
        fg = self.foreground_prob_map(images).pow(2.0)
        return fg / (fg.sum(dim=(2, 3), keepdim=True) + 1e-6)

    def _encode_all(
        self,
        images: torch.Tensor,
        allow_mixstyle: bool = False,
        mix_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        fg_logits = self._dorsal_fg_logits(images)
        fg_prob = torch.sigmoid(fg_logits).detach()
        full_feat = self.full_stem(images)
        cx, cy, half_s = self._foveal_box_from_fg(fg_prob)
        pooled, hid, emb, parts, part_fg, chroma, style_vec, was_mixed = self._foveate_features(
            images,
            full_feat,
            fg_prob,
            cx,
            cy,
            half_s,
            allow_mixstyle=allow_mixstyle,
            mix_mask=mix_mask,
        )
        return pooled, hid, emb, parts, part_fg, chroma, style_vec, fg_logits, was_mixed

    def _encode_dual_full(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled, _, emb, _, _, _, _, fg_logits, _ = self._encode_all(images, allow_mixstyle=False)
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

    def _subspace_residual(
        self,
        pooled: torch.Tensor | None,
        domain_id: int = OOD_GLOBAL,
        override_subspace: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """ReAct-clipped, mean-centered per-domain NECO/ViM orthogonal subspace residual r_perp."""
        if pooled is None:
            return torch.tensor(0.0, device=self.subspace_basis.device)
        p_act = torch.minimum(pooled, self.react_cap.unsqueeze(0)) if bool(self.react_active.item()) else pooled
        if override_subspace is not None:
            o_mean, o_basis = override_subspace
            centered = p_act - o_mean.unsqueeze(0)
            p_norm = F.normalize(centered, dim=-1)
            proj_sq = torch.matmul(p_norm, o_basis).pow(2).sum(dim=-1).clamp(0.0, 1.0)
            return 1.0 - proj_sq
        dom = domain_id
        r = int(self.domain_subspace_rank[dom].item())
        if r <= 0:
            dom = OOD_GLOBAL
            r = int(self.domain_subspace_rank[dom].item())
        if r > 0:
            centered = p_act - self.domain_subspace_mean[dom].unsqueeze(0)
            basis = self.domain_subspace_basis[dom, :, :r]  # (640, r)
            p_norm = F.normalize(centered, dim=-1)
            proj_sq = torch.matmul(p_norm, basis).pow(2).sum(dim=-1).clamp(0.0, 1.0)
            return 1.0 - proj_sq
        if not bool(self.subspace_active.item()):
            return torch.zeros(pooled.size(0), device=pooled.device, dtype=pooled.dtype)
        r_g = int(self.subspace_rank.item())
        if r_g <= 0:
            return torch.zeros(pooled.size(0), device=pooled.device, dtype=pooled.dtype)
        basis_g = self.subspace_basis[:, :r_g]
        p_norm = F.normalize(p_act, dim=-1)
        proj_sq = torch.matmul(p_norm, basis_g).pow(2).sum(dim=-1).clamp(0.0, 1.0)
        return 1.0 - proj_sq

    def _sem_style_penalty(self, style_vec: torch.Tensor | None) -> torch.Tensor:
        """SEM low-level style cancellation (Yang et al. ECCV 2022) tolerating covariate lighting/style shifts."""
        if style_vec is None or not bool(self.style_active.item()):
            return torch.tensor(0.0, device=self.style_mean.device)
        z = (style_vec - self.style_mean.unsqueeze(0)) / self.style_std.unsqueeze(0).clamp(min=0.05)
        d_style = z.pow(2).mean(dim=-1)
        return 0.06 * torch.tanh(d_style / 10.0)

    def _frn_concept_scores(
        self,
        parts: torch.Tensor,
        part_fg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closed-form Dual Woodbury Feature Map Reconstruction (FRN) over dense 6x6 fg-weighted patches.

        Returns (frn_logits, recon_err) both of shape (B, num_concepts), with frn_logits aligned to [0, scale].
        """
        b = parts.size(0)
        device = parts.device
        dtype = parts.dtype
        logits = torch.zeros((b, self.num_concepts), device=device, dtype=dtype)
        recon_err = torch.ones((b, self.num_concepts), device=device, dtype=dtype)
        if not bool(self.frn_active.any()):
            return logits, recon_err
        w = part_fg.clamp(min=0.05)
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, 36)
        # Q_hat = Q @ P_c for every class c in one batched einsum (0.05 ms on GPU!)
        q_hat = torch.einsum("bpd,cde->bcpe", parts, self.frn_proj)  # (B, C, 36, D_p)
        diff_sq = (parts.unsqueeze(1) - q_hat).pow(2).sum(dim=-1)  # (B, C, 36)
        err = (diff_sq * w.unsqueeze(1)).sum(dim=-1).clamp(0.0, 2.0)  # (B, C)
        scale = self.logit_scale.clamp(2.0, 25.0)
        recon_err = torch.where(self.frn_active.unsqueeze(0), err, torch.ones_like(err))
        pos_score = (1.0 - err).clamp(0.0, 1.0) * scale
        logits = torch.where(self.frn_active.unsqueeze(0), pos_score, torch.zeros_like(err))
        return logits, recon_err

    @staticmethod
    def _rotate_batch(images: torch.Tensor, angle_deg: float) -> torch.Tensor:
        b = images.size(0)
        rad = math.radians(angle_deg)
        c_a = math.cos(rad)
        s_a = math.sin(rad)
        theta = torch.zeros((b, 2, 3), device=images.device, dtype=images.dtype)
        theta[:, 0, 0] = c_a
        theta[:, 0, 1] = -s_a
        theta[:, 1, 0] = s_a
        theta[:, 1, 1] = c_a
        grid = F.affine_grid(theta, images.size(), align_corners=False)
        return F.grid_sample(images, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def _encode_eval_tta(
        self,
        images: torch.Tensor,
        allow_hflip: bool = False,
        angles_deg: tuple[float, ...] = (),
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Pure multi-view TTA in eval() no-grad mode; exact single-pass when training or Grad-CAM enabled."""
        if self.training or torch.is_grad_enabled() or (not allow_hflip and not angles_deg):
            pooled, _, emb, parts, part_fg, chroma, style_vec, _, _ = self._encode_all(
                images, allow_mixstyle=self.training and allow_hflip
            )
            frn_logits, frn_err = self._frn_concept_scores(parts, part_fg)
            return pooled, emb, parts, part_fg, chroma, style_vec, frn_logits, frn_err

        views: list[torch.Tensor] = [images]
        if allow_hflip:
            views.append(torch.flip(images, dims=[3]))
        for ang in angles_deg:
            views.append(self._rotate_batch(images, ang))

        n_v = len(views)
        b = images.size(0)
        stacked = torch.cat(views, dim=0)
        v_pooled, _, v_emb, v_parts, v_pfg, v_chroma, v_style, _, _ = self._encode_all(stacked, allow_mixstyle=False)
        v_frn_logits, v_frn_err = self._frn_concept_scores(v_parts, v_pfg)

        pooled = v_pooled.reshape(n_v, b, -1).mean(dim=0)
        emb = F.normalize(v_emb.reshape(n_v, b, -1).mean(dim=0), dim=-1)
        chroma = v_chroma.reshape(n_v, b, -1).mean(dim=0)
        style_vec = v_style.reshape(n_v, b, -1).mean(dim=0)
        frn_logits = v_frn_logits.reshape(n_v, b, -1).mean(dim=0)
        frn_err = v_frn_err.reshape(n_v, b, -1).mean(dim=0)
        parts_0 = v_parts[:b]
        part_fg_0 = v_pfg[:b]
        return pooled, emb, parts_0, part_fg_0, chroma, style_vec, frn_logits, frn_err

    def _raw_domain_novelty(
        self,
        emb: torch.Tensor,
        pooled: torch.Tensor | None = None,
        frn_err: torch.Tensor | None = None,
        style_vec: torch.Tensor | None = None,
        chroma: torch.Tensor | None = None,
        domain_id: int = OOD_GLOBAL,
        subset_indices: list[int] | None = None,
        exclude_cid: int | None = None,
        override_subspace: tuple[torch.Tensor, torch.Tensor] | None = None,
        exclude_vis_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full-Spectrum raw novelty: k-NN + centroid + ReAct/NECO residual + FRN part error - SEM style."""
        device = emb.device
        protos = self._effective_prototypes()

        # Resolve active concept indices for this task domain
        if subset_indices is not None:
            idx_list = [i for i in subset_indices if i != exclude_cid]
            if not idx_list:
                idx_list = list(subset_indices)
        elif bool(self.domain_concept_mask[domain_id].any()):
            dom_mask = self.domain_concept_mask[domain_id].clone()
            if exclude_cid is not None and int(dom_mask.sum().item()) > 1:
                dom_mask[exclude_cid] = False
            idx_list = torch.nonzero(dom_mask, as_tuple=False).squeeze(-1).tolist()
        elif bool(self.proto_active.any()):
            act_mask = self.proto_active.clone()
            if exclude_cid is not None and int(act_mask.sum().item()) > 1:
                act_mask[exclude_cid] = False
            idx_list = torch.nonzero(act_mask, as_tuple=False).squeeze(-1).tolist()
        else:
            idx_list = list(range(self.num_concepts))

        idx_t = torch.tensor(idx_list, device=device, dtype=torch.long)
        c_dists = 1.0 - torch.matmul(emb, protos[idx_t].T)
        min_c_dist = c_dists.min(dim=-1).values

        res_perp = (
            self._subspace_residual(pooled, domain_id=domain_id, override_subspace=override_subspace)
            if pooled is not None
            else torch.zeros_like(min_c_dist)
        )
        sem_pen = self._sem_style_penalty(style_vec) if style_vec is not None else torch.zeros_like(min_c_dist)

        if frn_err is not None and bool(self.frn_active[idx_t].any()):
            min_frn = frn_err[:, idx_t].min(dim=-1).values.clamp(0.0, 1.5)
            has_frn = True
        else:
            min_frn = torch.zeros_like(min_c_dist)
            has_frn = False

        # Multi-exemplar k-NN cosine distance in visual bank (scoped to domain concepts, with optional self-shot mask)
        v_cnt = int(self.vis_bank_count.item())
        knn_dist = min_c_dist
        if v_cnt > 0:
            v_embs = self.vis_bank[:v_cnt]
            v_cids = self.vis_bank_cid[:v_cnt]
            keep = (v_cids.unsqueeze(1) == idx_t.unsqueeze(0)).any(dim=1)
            if exclude_cid is not None:
                keep = keep & (v_cids != exclude_cid)
            if bool(keep.any()):
                v_dists = 1.0 - torch.matmul(emb, v_embs[keep].T)
                if exclude_vis_mask is not None:
                    ex_sub = exclude_vis_mask[:, keep]
                    # Only mask rows that leave at least 1 reference vector unmasked
                    can_mask = (~ex_sub).any(dim=1, keepdim=True)
                    v_dists = v_dists.masked_fill(ex_sub & can_mask, 2.0)
                k_nn = min(3, v_dists.size(1))
                top_d = v_dists.topk(k_nn, dim=-1, largest=False).values
                valid_d = (top_d < 1.9).float()
                knn_dist = (top_d * valid_d).sum(dim=-1) / valid_d.sum(dim=-1).clamp(min=1.0)

        if has_frn:
            raw_nov = 0.30 * knn_dist + 0.25 * min_c_dist + 0.25 * res_perp + 0.20 * min_frn - sem_pen
        else:
            raw_nov = 0.40 * knn_dist + 0.35 * min_c_dist + 0.25 * res_perp - sem_pen

        # Pure chromatic novelty on color-defined domains (Mand locks + Tracking shapes)
        # Properly excludes held-out cid's color during LOCO calibration so unseen-color shift is truly simulated!
        if chroma is not None and domain_id == OOD_MAND:
            color_logits_all = self.color_head(chroma)
            active_m_slots = [
                k_i
                for k_i, m_cid in enumerate(self.mand_concept_indices)
                if (exclude_cid is None or m_cid != exclude_cid)
            ]
            if not active_m_slots:
                active_m_slots = list(range(len(self.mand_concept_indices)))
            active_c_idx = torch.tensor(
                [self.mand_color_indices[k_i] for k_i in active_m_slots], device=device, dtype=torch.long
            )
            color_probs = F.softmax(color_logits_all, dim=-1)
            non_mand_prob = 1.0 - color_probs[:, active_c_idx].sum(dim=-1)
            raw_nov = raw_nov + 0.35 * (non_mand_prob - 0.20).clamp(min=0.0)
            if bool(self.mand_chroma_active.item()):
                slot_t = torch.tensor(active_m_slots, device=device, dtype=torch.long)
                m_centers = self.mand_chroma_centers[slot_t]
                diff = (chroma.unsqueeze(1) - m_centers.unsqueeze(0)) / self.mand_chroma_scale.view(1, 1, -1)
                min_cd = diff.pow(2).mean(dim=-1).sqrt().min(dim=-1).values
                raw_nov = raw_nov + 0.12 * (min_cd - 2.0).clamp(min=0.0)
        elif chroma is not None and domain_id == OOD_TRACKING and bool(self.track_chroma_active.item()):
            t_mask = self.track_chroma_mask.clone()
            if exclude_cid is not None and int(t_mask.sum().item()) > 1:
                t_mask[exclude_cid] = False
            if bool(t_mask.any()):
                t_centers = self.track_chroma_centers[t_mask]
                diff = (chroma.unsqueeze(1) - t_centers.unsqueeze(0)) / self.track_chroma_scale.view(1, 1, -1)
                min_cd = diff.pow(2).mean(dim=-1).sqrt().min(dim=-1).values
                raw_nov = raw_nov + 0.12 * (min_cd - 2.0).clamp(min=0.0)

        return raw_nov

    def _aligned_domain_novelty(
        self,
        raw_nov: torch.Tensor,
        domain_id: int = OOD_GLOBAL,
    ) -> torch.Tensor:
        """Align per-domain raw novelty onto a common scale centered at self.global_novelty_threshold."""
        thr = self.domain_nov_thr[domain_id]
        std = self.domain_nov_std[domain_id].clamp(min=0.04)
        return (raw_nov - thr) / std * 0.15 + self.global_novelty_threshold

    def _bubble_novelty(
        self,
        emb: torch.Tensor,
        subset_indices: list[int] | None = None,
        pooled: torch.Tensor | None = None,
        frn_err: torch.Tensor | None = None,
        style_vec: torch.Tensor | None = None,
        chroma: torch.Tensor | None = None,
        domain_id: int = OOD_GLOBAL,
    ) -> torch.Tensor:
        """Unified novelty score aligned to self.global_novelty_threshold (unknown iff > threshold)."""
        raw_nov = self._raw_domain_novelty(
            emb=emb,
            pooled=pooled,
            frn_err=frn_err,
            style_vec=style_vec,
            chroma=chroma,
            domain_id=domain_id,
            subset_indices=subset_indices,
        )
        return self._aligned_domain_novelty(raw_nov, domain_id=domain_id)

    def compute_auxiliary_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Mask-free loss: fixed-ETF + MixStyle + local parts + VICReg + pre-MixStyle chroma + self-fg + C_rel."""
        all_imgs = batch["all_concept_imgs"]
        all_labels = batch["all_concept_labels"]
        all_colors = batch["all_color_labels"]
        mix_mask = batch.get("mix_valid_mask")

        _, hid_all, embs, parts_all, part_fg_all, chroma_all, _, fg_logits, _ = self._encode_all(
            all_imgs,
            allow_mixstyle=True,
            mix_mask=mix_mask,
        )

        # Supervise exact motion-tracked foveal crops so Tracking Tier 2 uses a trained embedding distribution!
        if "track_frames" in batch and "track_cids" in batch:
            _, _, tr_hid, tr_emb, tr_parts, tr_part_fg, tr_chroma, _ = self._track_center_and_features(
                batch["track_frames"]
            )
            embs = torch.cat([embs, tr_emb], dim=0)
            hid_all = torch.cat([hid_all, tr_hid], dim=0)
            parts_all = torch.cat([parts_all, tr_parts], dim=0)
            part_fg_all = torch.cat([part_fg_all, tr_part_fg], dim=0)
            chroma_all = torch.cat([chroma_all, tr_chroma], dim=0)
            all_labels = torch.cat([all_labels, batch["track_cids"]], dim=0)
            all_colors = torch.cat([all_colors, batch["track_colors"]], dim=0)
            if "color_valid_mask" in batch:
                tr_cvalid = torch.ones((tr_emb.size(0),), device=embs.device, dtype=torch.bool)
                c_mask = torch.cat([batch["color_valid_mask"], tr_cvalid], dim=0)
            else:
                c_mask = torch.ones((embs.size(0),), device=embs.device, dtype=torch.bool)
        elif "color_valid_mask" in batch:
            c_mask = batch["color_valid_mask"]
        else:
            c_mask = torch.ones((embs.size(0),), device=embs.device, dtype=torch.bool)

        protos = F.normalize(self.concept_prototypes, dim=-1)
        scale = self.logit_scale.clamp(2.0, 25.0)

        # Class-balanced CosFace margin loss + Sub-Center multi-modal objective on natural objects
        cos_logits = torch.matmul(embs, protos.T)
        margin_logits = cos_logits.clone()
        row_idx = torch.arange(embs.size(0), device=embs.device)
        true_cos = cos_logits[row_idx, all_labels]
        margin_logits[row_idx, all_labels] = true_cos - 0.20
        per_sample_ce = F.cross_entropy(margin_logits * scale, all_labels, reduction="none")
        counts = torch.bincount(all_labels, minlength=self.num_concepts).float().clamp(min=1.0)
        sample_w = 1.0 / counts[all_labels]
        sample_w = sample_w / sample_w.mean().clamp(min=1e-6)

        # Relax single-point collapse on natural objects (identified purely by mix_mask) via M=2 Sub-Centers!
        is_nat = torch.zeros((embs.size(0),), device=embs.device, dtype=torch.bool)
        if mix_mask is not None:
            is_nat[: mix_mask.size(0)] = mix_mask
        pull_w = torch.where(is_nat, torch.full_like(true_cos, 0.55), torch.full_like(true_cos, 1.50))
        loss_proto = (per_sample_ce * sample_w).mean() + (pull_w * (1.0 - true_cos) * sample_w).mean()

        sub_p = F.normalize(self.sub_prototypes, dim=-1)  # (C, 2, D)
        sub_cos = torch.einsum("bd,cmd->bcm", embs, sub_p).max(dim=-1).values  # (B, C)
        sub_margin = sub_cos.clone()
        sub_margin[row_idx, all_labels] = sub_cos[row_idx, all_labels] - 0.15
        loss_sub = (
            F.cross_entropy(sub_margin * scale, all_labels, label_smoothing=0.05, reduction="none") * sample_w
        ).mean()
        loss_proto = 0.70 * loss_proto + 0.30 * loss_sub

        # Dense 6x6 foreground-weighted pooled + per-patch local part classification (teaches FRN parts!)
        p_w = part_fg_all.clamp(min=0.05)
        p_w = p_w / p_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        part_pooled = (parts_all * p_w.unsqueeze(-1)).sum(dim=1)  # (B, part_dim)
        loss_part_pool = (F.cross_entropy(self.part_cls(part_pooled), all_labels, reduction="none") * sample_w).mean()
        patch_logits = self.part_cls(parts_all)  # (B, 36, C)
        patch_ce = F.cross_entropy(
            patch_logits.reshape(-1, self.num_concepts),
            all_labels.unsqueeze(1).expand(-1, parts_all.size(1)).reshape(-1),
            label_smoothing=0.10,
            reduction="none",
        ).reshape(parts_all.size(0), parts_all.size(1))
        loss_part_dense = ((patch_ce * p_w).sum(dim=-1) * sample_w).mean()
        loss_part = 0.55 * loss_part_pool + 0.45 * loss_part_dense

        # VICReg variance + covariance regularization on 160-D pre-bottleneck hidden activations
        loss_vicreg = _vicreg_regularization(hid_all)

        # Train decoupled pre-MixStyle Foveal Chromatic Branch on ALL true-RGB rows (immune to MixStyle!)
        if bool(c_mask.any()):
            loss_color = F.cross_entropy(self.color_head(chroma_all[c_mask]), all_colors[c_mask])
        else:
            loss_color = embs.sum() * 0.0

        # Wang & Isola exponential hard-pair repulsion (breaks same-color sub-cones!)
        diff_mask = all_labels.unsqueeze(0) != all_labels.unsqueeze(1)
        e_sim = torch.matmul(embs, embs.T)
        if bool(diff_mask.any()):
            diff_sims = e_sim[diff_mask]
            loss_unif = torch.log(torch.exp(5.0 * diff_sims).mean() + 1e-6) / 5.0
        else:
            loss_unif = embs.sum() * 0.0

        # Crisp BCE + Soft Dice foreground gating strictly from mask-free self-discovered fg
        loss_fg = embs.sum() * 0.0
        if "self_fg_maps" in batch and "self_fg_valid" in batch:
            valid = batch["self_fg_valid"]
            fg_pred_all = fg_logits
            if "track_frames" in batch:
                fg_pred_all = torch.cat([fg_logits, self._dorsal_fg_logits(batch["track_frames"][:, -1])], dim=0)
            if bool(valid.any()):
                target_fg = F.interpolate(
                    batch["self_fg_maps"][valid].unsqueeze(1),
                    size=fg_pred_all.shape[-2:],
                    mode="area",
                ).clamp(0.0, 1.0)
                target_bin = (target_fg > 0.30).float()
                pred_logits = fg_pred_all[valid]
                pred_prob = torch.sigmoid(pred_logits)
                bce = F.binary_cross_entropy_with_logits(pred_logits, target_bin)
                inter = (pred_prob * target_bin).sum(dim=(1, 2, 3))
                denom = pred_prob.sum(dim=(1, 2, 3)) + target_bin.sum(dim=(1, 2, 3)) + 1e-4
                dice_loss = (1.0 - (2.0 * inter + 1e-4) / denom).mean()
                loss_fg = bce + dice_loss

        # Unified Contextual Episodic Memory training (post-warmup, detached perceptual embeddings):
        # Trains symmetry, 2-hop chaining, IOR, AND Contextual Control (C_rel) across ALL 3 contexts!
        loss_episodic = embs.sum() * 0.0
        ep_warmup_done = True
        if "epoch_idx" in batch and "total_epochs" in batch:
            ep_idx = int(batch["epoch_idx"].item())
            tot_ep = int(batch["total_epochs"].item())
            warmup_ep = int(tot_ep * 0.45) if tot_ep >= 10 else 0
            ep_warmup_done = ep_idx > warmup_ep

        if ep_warmup_done and "ep_samples" in batch and "ep_choices" in batch:
            ep_s = batch["ep_samples"]
            ep_c = batch["ep_choices"]
            ep_t = batch["ep_targets"]
            ep_scid = batch["ep_sample_cids"]
            ep_tcid = batch["ep_target_cids"]
            dev = ep_s.device

            b_q, n_ch, ch, hh, ww = ep_c.shape
            with torch.no_grad():
                s_emb = self.encode_embedding(ep_s)
                c_emb = self.encode_embedding(ep_c.reshape(b_q * n_ch, ch, hh, ww)).reshape(b_q, n_ch, -1)

                # 1) Consolidated CTX_EQUIV slots
                if "ep_mem_samples" in batch and "ep_mem_targets" in batch:
                    raw_l = self.encode_embedding(batch["ep_mem_samples"])
                    raw_r = self.encode_embedding(batch["ep_mem_targets"])
                    raw_lcid = batch["ep_mem_left_cids"]
                    raw_rcid = batch["ep_mem_right_cids"]
                else:
                    t_emb = c_emb[torch.arange(b_q, device=dev), ep_t]
                    raw_l, raw_r = s_emb, t_emb
                    raw_lcid, raw_rcid = ep_scid, ep_tcid
                eq_l, eq_r, eq_lc, eq_rc = self._consolidate_directed_memory(raw_l, raw_r, raw_lcid, raw_rcid)
                eq_ctx = torch.full((eq_l.size(0),), CTX_EQUIV, device=dev, dtype=torch.long)

                mem_l_parts = [eq_l]
                mem_r_parts = [eq_r]
                mem_lc_parts = [eq_lc]
                mem_rc_parts = [eq_rc]
                mem_ctx_parts = [eq_ctx]

                # 2) Multi-exemplar CTX_NAMING (Tact + Listener) and CTX_MAND slots in SAME unified memory!
                word_protos = F.normalize(self.word_prototypes, dim=-1)
                tact_q_emb: torch.Tensor | None = None
                list_q_emb: torch.Tensor | None = None
                mand_q_emb: torch.Tensor | None = None
                tact_slot_offset = eq_l.size(0)
                list_slot_offset = tact_slot_offset
                mand_slot_offset = tact_slot_offset

                if "mem_tact_imgs" in batch and "mem_tact_cids" in batch:
                    t_e = self.encode_embedding(batch["mem_tact_imgs"])
                    t_c = batch["mem_tact_cids"]
                    mem_l_parts.append(t_e)
                    mem_r_parts.append(word_protos[t_c])
                    mem_lc_parts.append(t_c)
                    mem_rc_parts.append(t_c)
                    mem_ctx_parts.append(torch.full((t_e.size(0),), CTX_NAMING, device=dev, dtype=torch.long))
                    tact_q_emb = t_e
                    list_slot_offset = tact_slot_offset + t_e.size(0)

                if "mem_list_imgs" in batch and "mem_list_cids" in batch:
                    l_e = self.encode_embedding(batch["mem_list_imgs"])
                    l_c = batch["mem_list_cids"]
                    # Listener stored (word -> image) so querying with image trains Bidirectional Naming symmetry!
                    mem_l_parts.append(word_protos[l_c])
                    mem_r_parts.append(l_e)
                    mem_lc_parts.append(l_c)
                    mem_rc_parts.append(l_c)
                    mem_ctx_parts.append(torch.full((l_e.size(0),), CTX_NAMING, device=dev, dtype=torch.long))
                    list_q_emb = l_e
                    mand_slot_offset = list_slot_offset + l_e.size(0)

                if "mem_mand_imgs" in batch and "mem_mand_cids" in batch:
                    m_e = self.encode_embedding(batch["mem_mand_imgs"])
                    m_c = batch["mem_mand_cids"]
                    mem_l_parts.append(m_e)
                    mem_r_parts.append(word_protos[m_c])
                    mem_lc_parts.append(m_c)
                    mem_rc_parts.append(m_c)
                    mem_ctx_parts.append(torch.full((m_e.size(0),), CTX_MAND, device=dev, dtype=torch.long))
                    mand_q_emb = m_e

                u_mem_l = torch.cat(mem_l_parts, dim=0)
                u_mem_r = torch.cat(mem_r_parts, dim=0)
                u_mem_lc = torch.cat(mem_lc_parts, dim=0)
                u_mem_rc = torch.cat(mem_rc_parts, dim=0)
                u_mem_ctx = torch.cat(mem_ctx_parts, dim=0)

            # A) CTX_EQUIV LOPO loss over the FULL unified memory (teaches C_rel[EQUIV], symmetry, IOR, 2-hop)
            mask_fwd, mask_rev = build_lopo_memory_masks(
                sample_cids=ep_scid,
                target_cids=ep_tcid,
                mem_left_cids=u_mem_lc,
                mem_right_cids=u_mem_rc,
                mem_ctx=u_mem_ctx,
                drop_same_prob=0.20,
                drop_both_prob=0.75,
                drop_bidir_prob=0.50,
            )
            eq_logits, _ = self.episodic_head.forward_with_memory(
                sample_emb=s_emb,
                choices_emb=c_emb,
                mem_left=u_mem_l,
                mem_right=u_mem_r,
                mem_ctx=u_mem_ctx,
                query_ctx=CTX_EQUIV,
                mask_fwd=mask_fwd,
                mask_rev=mask_rev,
            )
            # Balance 2-hop vs 1-hop LOPO queries purely from whether LOPO masked both direct directions
            is_eq_m = (u_mem_ctx == CTX_EQUIV).unsqueeze(0)
            direct_pair = (
                ((ep_scid.unsqueeze(1) == u_mem_lc.unsqueeze(0)) & (ep_tcid.unsqueeze(1) == u_mem_rc.unsqueeze(0)))
                | ((ep_scid.unsqueeze(1) == u_mem_rc.unsqueeze(0)) & (ep_tcid.unsqueeze(1) == u_mem_lc.unsqueeze(0)))
            ) & is_eq_m
            has_direct_alive = (direct_pair & (~mask_fwd)).any(dim=1)
            eq_w = torch.where(
                has_direct_alive,
                torch.ones_like(ep_t, dtype=eq_logits.dtype),
                torch.full_like(ep_t, 2.0, dtype=eq_logits.dtype),
            )
            loss_ep_eq = (F.cross_entropy(eq_logits, ep_t, reduction="none") * eq_w).mean() / eq_w.mean().clamp(
                min=1e-6
            )

            # B) CTX_NAMING loss querying with AUGMENTED mini-batch percepts (matching CTX_EQUIV!)
            # Forces realistic cross-context interference so C_rel[NAMING, *] emerges reliably!
            loss_ep_name = embs.sum() * 0.0
            total_m = u_mem_l.size(0)
            if tact_q_emb is not None and list_q_emb is not None:
                n_t_mem, n_l_mem = tact_q_emb.size(0), list_q_emb.size(0)
                n_t_b = int(batch["n_tact_batch"].item()) if "n_tact_batch" in batch else 0
                n_l_b = int(batch["n_list_batch"].item()) if "n_list_batch" in batch else 0
                if n_t_b > 0 and n_l_b > 0:
                    q_name = embs[: n_t_b + n_l_b].detach()
                    y_name = all_labels[: n_t_b + n_l_b]
                    word_cands = word_protos.unsqueeze(0).expand(q_name.size(0), -1, -1)
                    name_logits, _ = self.episodic_head.forward_with_memory(
                        sample_emb=q_name,
                        choices_emb=word_cands,
                        mem_left=u_mem_l,
                        mem_right=u_mem_r,
                        mem_ctx=u_mem_ctx,
                        query_ctx=CTX_NAMING,
                    )
                    loss_ep_name = F.cross_entropy(name_logits, y_name)
                else:
                    q_name = torch.cat([tact_q_emb, list_q_emb], dim=0)
                    y_name = torch.cat([batch["mem_tact_cids"], batch["mem_list_cids"]], dim=0)
                    name_counts = torch.bincount(y_name, minlength=self.num_concepts)
                    self_m = torch.zeros((n_t_mem + n_l_mem, total_m), device=dev, dtype=torch.bool)
                    for j in range(n_t_mem):
                        if int(name_counts[int(y_name[j].item())].item()) > 1:
                            self_m[j, tact_slot_offset + j] = True
                    for j in range(n_l_mem):
                        if int(name_counts[int(y_name[n_t_mem + j].item())].item()) > 1:
                            self_m[n_t_mem + j, list_slot_offset + j] = True
                    word_cands = word_protos.unsqueeze(0).expand(n_t_mem + n_l_mem, -1, -1)
                    name_logits, _ = self.episodic_head.forward_with_memory(
                        sample_emb=q_name,
                        choices_emb=word_cands,
                        mem_left=u_mem_l,
                        mem_right=u_mem_r,
                        mem_ctx=u_mem_ctx,
                        query_ctx=CTX_NAMING,
                        mask_fwd=self_m,
                        mask_rev=self_m,
                    )
                    loss_ep_name = F.cross_entropy(name_logits, y_name)

            # C) CTX_MAND loss querying with AUGMENTED mini-batch Mand locks (teaches C_rel[MAND, *]!)
            loss_ep_mand = embs.sum() * 0.0
            if mand_q_emb is not None:
                mand_idx = torch.tensor(self.mand_concept_indices, device=dev, dtype=torch.long)
                n_t_b = int(batch["n_tact_batch"].item()) if "n_tact_batch" in batch else 0
                n_l_b = int(batch["n_list_batch"].item()) if "n_list_batch" in batch else 0
                n_m_b = int(batch["n_mand_batch"].item()) if "n_mand_batch" in batch else 0
                if n_m_b > 0:
                    m_start = n_t_b + n_l_b
                    q_mand = embs[m_start : m_start + n_m_b].detach()
                    m_cids_b = all_labels[m_start : m_start + n_m_b]
                    mand_targets = (m_cids_b.unsqueeze(1) == mand_idx.unsqueeze(0)).float().argmax(dim=1)
                    mand_cands = word_protos[mand_idx].unsqueeze(0).expand(n_m_b, -1, -1)
                    mand_logits, _ = self.episodic_head.forward_with_memory(
                        sample_emb=q_mand,
                        choices_emb=mand_cands,
                        mem_left=u_mem_l,
                        mem_right=u_mem_r,
                        mem_ctx=u_mem_ctx,
                        query_ctx=CTX_MAND,
                    )
                    loss_ep_mand = F.cross_entropy(mand_logits, mand_targets)
                else:
                    n_m = mand_q_emb.size(0)
                    m_cids = batch["mem_mand_cids"]
                    mand_targets = (m_cids.unsqueeze(1) == mand_idx.unsqueeze(0)).float().argmax(dim=1)
                    mand_counts = torch.bincount(m_cids, minlength=self.num_concepts)
                    self_mm = torch.zeros((n_m, total_m), device=dev, dtype=torch.bool)
                    for j in range(n_m):
                        if int(mand_counts[int(m_cids[j].item())].item()) > 1:
                            self_mm[j, mand_slot_offset + j] = True
                    mand_cands = word_protos[mand_idx].unsqueeze(0).expand(n_m, -1, -1)
                    mand_logits, _ = self.episodic_head.forward_with_memory(
                        sample_emb=mand_q_emb,
                        choices_emb=mand_cands,
                        mem_left=u_mem_l,
                        mem_right=u_mem_r,
                        mem_ctx=u_mem_ctx,
                        query_ctx=CTX_MAND,
                        mask_fwd=self_mm,
                        mask_rev=self_mm,
                    )
                    loss_ep_mand = F.cross_entropy(mand_logits, mand_targets)

            loss_episodic = 1.6 * loss_ep_eq + 0.8 * loss_ep_name + 0.6 * loss_ep_mand

        return (
            2.0 * loss_proto
            + 0.4 * loss_part
            + 0.15 * loss_vicreg
            + 0.6 * loss_color
            + 1.0 * loss_fg
            + 2.5 * loss_unif
            + 1.5 * loss_episodic
        )

    def forward_tact(
        self,
        images: torch.Tensor,
        candidate_indices: torch.Tensor | None = None,
    ) -> TactOutput:
        pooled, emb, parts, part_fg, chroma, style_vec, frn_logits, frn_err = self._encode_eval_tta(
            images, allow_hflip=True, angles_deg=(-12.0, 12.0)
        )
        protos = F.normalize(self.concept_prototypes, dim=-1)
        m_cnt = int(self.episodic_head.mem_count.item())

        if m_cnt > 0 and not self.training:
            # Unified Contextual Episodic Memory lookup under CTX_NAMING (multi-exemplar + BiN symmetry!)
            word_protos = F.normalize(self.word_prototypes, dim=-1)
            word_cands = word_protos.unsqueeze(0).expand(emb.size(0), -1, -1)
            mem_logits, _ = self.episodic_head.forward_with_memory(
                sample_emb=emb,
                choices_emb=word_cands,
                mem_left=self.episodic_head.mem_left[:m_cnt],
                mem_right=self.episodic_head.mem_right[:m_cnt],
                mem_ctx=self.episodic_head.mem_ctx[:m_cnt],
                query_ctx=CTX_NAMING,
            )
            eff_protos = self._effective_prototypes()
            scale = self.logit_scale.clamp(2.0, 25.0)
            proto_logits = torch.matmul(emb, eff_protos.T) * scale
            if bool(self.frn_active.any()):
                global_logits = 0.50 * mem_logits + 0.25 * proto_logits + 0.25 * frn_logits
            else:
                global_logits = 0.75 * mem_logits + 0.25 * proto_logits
        else:
            scale = self.logit_scale.clamp(2.0, 25.0)
            global_logits = torch.matmul(emb, protos.T) * scale

        if candidate_indices is not None:
            mask = torch.zeros(self.num_concepts, device=images.device, dtype=torch.bool)
            mask[candidate_indices] = True
            pred = global_logits.masked_fill(~mask.unsqueeze(0), -1e4).argmax(dim=-1)
            novelty = self._bubble_novelty(
                emb,
                subset_indices=candidate_indices.tolist(),
                pooled=pooled,
                frn_err=frn_err,
                style_vec=style_vec,
                chroma=chroma,
                domain_id=OOD_TACT,
            )
        elif bool(self.proto_active.any()):
            masked = global_logits.masked_fill(~self.proto_active.unsqueeze(0), -1e4)
            pred = masked.argmax(dim=-1)
            novelty = self._bubble_novelty(
                emb, pooled=pooled, frn_err=frn_err, style_vec=style_vec, chroma=chroma, domain_id=OOD_GLOBAL
            )
        else:
            pred = global_logits.argmax(dim=-1)
            novelty = self._bubble_novelty(
                emb, pooled=pooled, frn_err=frn_err, style_vec=style_vec, chroma=chroma, domain_id=OOD_GLOBAL
            )
        _ = (parts, part_fg)
        return TactOutput(
            global_logits=global_logits,
            predicted_concept_idx=pred,
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def forward_listener(self, choices: torch.Tensor, query_concept_idx: torch.Tensor) -> ListenerOutput:
        b, n, c, h, w = choices.shape
        flat_pooled, flat_emb, _, _, flat_chroma, flat_style, flat_frn_logits, flat_frn_err = self._encode_eval_tta(
            choices.reshape(b * n, c, h, w), allow_hflip=True, angles_deg=(-12.0, 12.0)
        )
        c_pooled = flat_pooled.reshape(b, n, -1)
        c_emb = flat_emb.reshape(b, n, -1)
        c_style = flat_style.reshape(b, n, -1)
        c_frn_err = flat_frn_err.reshape(b, n, self.num_concepts)
        protos = F.normalize(self.concept_prototypes, dim=-1)
        m_cnt = int(self.episodic_head.mem_count.item())

        if m_cnt > 0 and not self.training:
            word_protos = F.normalize(self.word_prototypes, dim=-1)
            # Bidirectional CTX_NAMING lookup:
            # (1) word -> visual memory -> score choices (smooth retrieval + Tact->Listener BiN!)
            w_to_c_scores, _ = self.episodic_head.forward_with_memory(
                sample_emb=word_protos[query_concept_idx],
                choices_emb=c_emb,
                mem_left=self.episodic_head.mem_left[:m_cnt],
                mem_right=self.episodic_head.mem_right[:m_cnt],
                mem_ctx=self.episodic_head.mem_ctx[:m_cnt],
                query_ctx=CTX_NAMING,
            )
            # (2) each choice image -> word memory -> match queried word (multi-exemplar style matching!)
            reads, _ = self.episodic_head.retrieve_hops(
                sample_emb=flat_emb,
                mem_left=self.episodic_head.mem_left[:m_cnt],
                mem_right=self.episodic_head.mem_right[:m_cnt],
                mem_ctx=self.episodic_head.mem_ctx[:m_cnt],
                query_ctx=CTX_NAMING,
            )
            q_words = word_protos[query_concept_idx].unsqueeze(1).expand(b, n, -1).reshape(b * n, 1, -1)
            c_to_w_scores = self.episodic_head.score_choices_from_hops(reads, q_words, query_ctx=CTX_NAMING).reshape(
                b, n
            )
            eff_protos = self._effective_prototypes()
            scale = self.logit_scale.clamp(2.0, 25.0)
            proto_scores = torch.einsum("bnd,bd->bn", c_emb, eff_protos[query_concept_idx]) * scale

            if bool(self.frn_active.any()):
                frn_3d = flat_frn_logits.reshape(b, n, self.num_concepts)
                part_scores = frn_3d[
                    torch.arange(b, device=choices.device).unsqueeze(1),
                    torch.arange(n, device=choices.device).unsqueeze(0),
                    query_concept_idx.unsqueeze(1),
                ]
                choice_logits = 0.40 * w_to_c_scores + 0.20 * c_to_w_scores + 0.15 * proto_scores + 0.25 * part_scores
            else:
                choice_logits = 0.50 * w_to_c_scores + 0.30 * c_to_w_scores + 0.20 * proto_scores

            # Full-Spectrum per-choice novelty for queried concept across the 3 choices (min over choices)
            nov_list: list[torch.Tensor] = []
            for bi in range(b):
                qid = int(query_concept_idx[bi].item())
                raw_n = self._raw_domain_novelty(
                    emb=c_emb[bi],
                    pooled=c_pooled[bi],
                    frn_err=c_frn_err[bi],
                    style_vec=c_style[bi],
                    chroma=flat_chroma.reshape(b, n, -1)[bi],
                    domain_id=OOD_LISTENER,
                    subset_indices=[qid],
                )
                nov_list.append(self._aligned_domain_novelty(raw_n.min(), domain_id=OOD_LISTENER))
            novelty = torch.stack(nov_list, dim=0)
        else:
            q_proto = protos[query_concept_idx]
            scale = self.logit_scale.clamp(2.0, 25.0)
            choice_logits = torch.einsum("bnd,bd->bn", c_emb, q_proto) * scale
            best_sim = torch.einsum("bnd,bd->bn", c_emb, q_proto).max(dim=-1).values
            novelty = (1.0 - best_sim) - self.bubble_radii[query_concept_idx] + self.global_novelty_threshold

        return ListenerOutput(
            choice_logits=choice_logits,
            predicted_choice=choice_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def forward_mand(self, images: torch.Tensor) -> MandOutput:
        # NEVER apply MixStyle on Mand: locks differ purely by color statistics!
        if not self.training and not torch.is_grad_enabled():
            pooled, emb, _, _, chroma, style_vec, _, frn_err = self._encode_eval_tta(
                images, allow_hflip=True, angles_deg=()
            )
        else:
            pooled, _, emb, parts, part_fg, chroma, style_vec, _, _ = self._encode_all(images, allow_mixstyle=False)
            _, frn_err = self._frn_concept_scores(parts, part_fg)
        protos = F.normalize(self.concept_prototypes, dim=-1)
        mand_idx = torch.tensor(self.mand_concept_indices, device=images.device, dtype=torch.long)
        m_cnt = int(self.episodic_head.mem_count.item())

        if m_cnt > 0 and not self.training:
            word_protos = F.normalize(self.word_prototypes, dim=-1)
            mand_cands = word_protos[mand_idx].unsqueeze(0).expand(emb.size(0), -1, -1)
            mem_logits, _ = self.episodic_head.forward_with_memory(
                sample_emb=emb,
                choices_emb=mand_cands,
                mem_left=self.episodic_head.mem_left[:m_cnt],
                mem_right=self.episodic_head.mem_right[:m_cnt],
                mem_ctx=self.episodic_head.mem_ctx[:m_cnt],
                query_ctx=CTX_MAND,
            )
            eff_protos = self._effective_prototypes()
            scale = self.logit_scale.clamp(2.0, 25.0)
            proto_logits = 0.70 * mem_logits + 0.30 * (torch.matmul(emb, eff_protos[mand_idx].T) * scale)
        else:
            scale = self.logit_scale.clamp(2.0, 25.0)
            proto_logits = torch.matmul(emb, protos[mand_idx].T) * scale

        color_logits_all = self.color_head(chroma)
        color_idx = torch.tensor(self.mand_color_indices, device=images.device, dtype=torch.long)
        mand_color_logits = color_logits_all[:, color_idx]
        key_logits = 0.35 * proto_logits + 0.65 * mand_color_logits

        novelty = self._bubble_novelty(
            emb,
            subset_indices=self.mand_concept_indices,
            pooled=pooled,
            frn_err=frn_err,
            style_vec=style_vec,
            chroma=chroma,
            domain_id=OOD_MAND,
        )
        return MandOutput(
            key_logits=key_logits,
            predicted_key_idx=key_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def _track_center_and_features(
        self, frames: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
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

        last_img = frames[:, -1]
        fg_track = (probs / (probs.amax(dim=(1, 2), keepdim=True) + 1e-6)).unsqueeze(1).detach()
        cx_norm = (2.0 * cx - 1.0).detach()
        cy_norm = (2.0 * cy - 1.0).detach()
        half_s = torch.full((b,), 0.36, device=frames.device, dtype=frames.dtype)
        tracked_pooled, tracked_hid, tracked_emb, tracked_parts, tracked_pfg, tracked_chroma, tracked_style, _ = (
            self._foveate_features(last_img, last_feat, fg_track, cx_norm, cy_norm, half_s, allow_mixstyle=False)
        )
        return (
            pred_center,
            tracked_pooled,
            tracked_hid,
            tracked_emb,
            tracked_parts,
            tracked_pfg,
            tracked_chroma,
            tracked_style,
        )

    def _track_center_and_embedding(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_center, tracked_pooled, _, tracked_emb, _, _, _, _ = self._track_center_and_features(frames)
        return pred_center, tracked_pooled, tracked_emb

    def forward_tracking(self, frames: torch.Tensor) -> TrackingOutput:
        (
            pred_center,
            tracked_pooled,
            _,
            tracked_emb,
            tracked_parts,
            tracked_pfg,
            tracked_chroma,
            tracked_style,
        ) = self._track_center_and_features(frames)
        _, tr_frn_err = self._frn_concept_scores(tracked_parts, tracked_pfg)
        novelty = self._bubble_novelty(
            tracked_emb,
            pooled=tracked_pooled,
            frn_err=tr_frn_err,
            style_vec=tracked_style,
            chroma=tracked_chroma,
            domain_id=OOD_TRACKING,
        )
        return TrackingOutput(
            pred_center=pred_center,
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )

    def forward_matching(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        b, n, c, h, w = choices.shape
        if self.training or torch.is_grad_enabled():
            s_pooled, _, s_emb, s_parts, s_pfg, s_chroma, s_style, _, _ = self._encode_all(sample, allow_mixstyle=True)
            _, _, flat_c_emb, flat_c_parts, flat_c_pfg, _, _, _, _ = self._encode_all(
                choices.reshape(b * n, c, h, w), allow_mixstyle=True
            )
            _, s_frn_err = self._frn_concept_scores(s_parts, s_pfg)
        else:
            # 3-view rotation TTA (no hflip so letters->matching remains orientation-exact!)
            s_pooled, s_emb, s_parts, s_pfg, s_chroma, s_style, _, s_frn_err = self._encode_eval_tta(
                sample, allow_hflip=False, angles_deg=(-10.0, 10.0)
            )
            _, flat_c_emb, flat_c_parts, flat_c_pfg, _, _, _, _ = self._encode_eval_tta(
                choices.reshape(b * n, c, h, w), allow_hflip=False, angles_deg=(-10.0, 10.0)
            )
        c_emb = flat_c_emb.reshape(b, n, -1)
        c_parts = flat_c_parts.reshape(b, n, self.num_parts, self.part_dim)
        c_pfg = flat_c_pfg.reshape(b, n, self.num_parts)

        # Local 6x6 fg-weighted part similarity:
        # - During training: greedy bi-directional max teaches crisp local part-to-part specialization.
        # - At inference: DeepEMD 4-step entropic Sinkhorn OT enforces bijective fg-weighted mass conservation
        #   across BOTH images (suppressing background-trap matches without ground-truth masks).
        global_cos = torch.einsum("bd,bnd->bn", s_emb, c_emb)
        part_mat = torch.einsum("bpd,bnqd->bnpq", s_parts, c_parts)  # (B, N, 36, 36)
        sw = s_pfg.clamp(min=0.05)
        sw = sw / sw.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, 36)
        cw = c_pfg.clamp(min=0.05)
        cw = cw / cw.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (B, N, 36)
        if self.training:
            s_to_c = (part_mat.max(dim=-1).values * sw.unsqueeze(1)).sum(dim=-1)
            c_to_s = (part_mat.max(dim=-2).values * cw).sum(dim=-1)
            part_cos = 0.5 * (s_to_c + c_to_s)
        else:
            with torch.no_grad():
                log_k = part_mat.detach() * 8.0
                log_u = torch.log(sw.unsqueeze(1).clamp(min=1e-6))  # (B, 1, 36)
                log_v = torch.log(cw.clamp(min=1e-6))  # (B, N, 36)
                f_dual = torch.zeros_like(log_v)
                g_dual = torch.zeros_like(log_v)
                for _ in range(4):
                    f_dual = log_u - torch.logsumexp(log_k + g_dual.unsqueeze(2), dim=-1)
                    g_dual = log_v - torch.logsumexp(log_k + f_dual.unsqueeze(-1), dim=-2)
                t_plan = torch.exp(log_k + f_dual.unsqueeze(-1) + g_dual.unsqueeze(2))
            part_cos = (t_plan * part_mat).sum(dim=(-1, -2))
        scale = self.logit_scale.clamp(2.0, 25.0)
        choice_logits = (0.60 * global_cos + 0.40 * part_cos) * scale
        novelty = self._bubble_novelty(
            s_emb,
            pooled=s_pooled,
            frn_err=s_frn_err,
            style_vec=s_style,
            chroma=s_chroma,
            domain_id=OOD_MATCHING,
        )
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
        domain_id: int = OOD_MUTUAL,
    ) -> tuple[MatchingOutput, HopTrace | None]:
        b, n, c, h, w = choices.shape
        if self.training or torch.is_grad_enabled():
            s_pooled, _, s_emb, s_parts, s_pfg, s_chroma, s_style, _, _ = self._encode_all(sample, allow_mixstyle=False)
            c_emb = self.encode_embedding(choices.reshape(b * n, c, h, w)).reshape(b, n, -1)
            _, s_frn_err = self._frn_concept_scores(s_parts, s_pfg)
        else:
            s_pooled, s_emb, _, _, s_chroma, s_style, _, s_frn_err = self._encode_eval_tta(
                sample, allow_hflip=False, angles_deg=(-8.0, 8.0)
            )
            _, flat_c_emb, _, _, _, _, _, _ = self._encode_eval_tta(
                choices.reshape(b * n, c, h, w), allow_hflip=False, angles_deg=(-8.0, 8.0)
            )
            c_emb = flat_c_emb.reshape(b, n, -1)
        m_cnt = int(self.episodic_head.mem_count.item())
        choice_logits, trace = self.episodic_head.forward_with_memory(
            sample_emb=s_emb,
            choices_emb=c_emb,
            mem_left=self.episodic_head.mem_left[:m_cnt],
            mem_right=self.episodic_head.mem_right[:m_cnt],
            mem_ctx=self.episodic_head.mem_ctx[:m_cnt],
            query_ctx=CTX_EQUIV,
            return_trace=return_trace,
        )
        novelty = self._bubble_novelty(
            s_emb,
            pooled=s_pooled,
            frn_err=s_frn_err,
            style_vec=s_style,
            chroma=s_chroma,
            domain_id=domain_id,
        )
        out = MatchingOutput(
            choice_logits=choice_logits,
            predicted_choice=choice_logits.argmax(dim=-1),
            novelty_score=novelty,
            is_unknown=novelty > self.global_novelty_threshold,
        )
        return out, trace

    def forward_mutual(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        out, _ = self._forward_episodic_relational(sample, choices, return_trace=False, domain_id=OOD_MUTUAL)
        return out

    def forward_combinatorial(self, sample: torch.Tensor, choices: torch.Tensor) -> MatchingOutput:
        out, _ = self._forward_episodic_relational(sample, choices, return_trace=False, domain_id=OOD_COMBINATORIAL)
        return out

    @torch.no_grad()
    def inspect_relational_hops(self, sample: torch.Tensor, choices: torch.Tensor) -> tuple[MatchingOutput, HopTrace]:
        """Inspect learned hop-1 & hop-2 attention distributions, routing weights, and C_rel matrix."""
        out, trace = self._forward_episodic_relational(
            sample, choices, return_trace=True, domain_id=OOD_COMBINATORIAL
        )
        assert trace is not None
        return out, trace

    @torch.no_grad()
    def calibrate_novelty(self, train_bundle: TaskTrainBundle, device: torch.device) -> None:
        """Populate Unified Memory, 6x6 FRN, ReAct-NECO/SEM, & PEELER Episodic LOCO thresholds."""
        self.eval()
        by_concept: dict[int, list[torch.Tensor]] = {}
        shot_ids_by_concept: dict[int, list[int]] = {}
        parts_by_concept: dict[int, list[torch.Tensor]] = {}
        part_fg_by_concept: dict[int, list[torch.Tensor]] = {}
        pooled_by_domain: dict[int, list[torch.Tensor]] = {d: [] for d in range(NUM_OOD_DOMAINS)}
        pooled_by_dom_cid: dict[int, dict[int, list[torch.Tensor]]] = {d: {} for d in range(NUM_OOD_DOMAINS)}
        all_style_vecs: list[torch.Tensor] = []
        # Per-domain calibration tuples: (cid, shot_id, pooled, emb, parts, part_fg, chroma, style_vec)
        cal_by_domain: dict[int, list[tuple[object, ...]]] = {d: [] for d in range(NUM_OOD_DOMAINS)}
        next_shot_id = 0
        word_protos = F.normalize(self.word_prototypes, dim=-1)

        # Discover COMPLETE background banks purely from raw train_bundle RGB across ALL 7 tasks!
        scene_canvases: list[torch.Tensor] = []
        door_canvases: list[torch.Tensor] = []
        if train_bundle.tracking:
            t_frames = torch.stack([e.frames for e in train_bundle.tracking]).to(device)
            _, _, tr_bgs = discover_tracking_foreground(t_frames)
            scene_canvases.extend(list(tr_bgs))
        if train_bundle.tact:
            t_imgs = torch.stack([e.image for e in train_bundle.tact]).to(device)
            t_cids = torch.tensor([e.concept_index for e in train_bundle.tact], device=device)
            _, _, c_bgs = discover_group_foreground(t_imgs, t_cids)
            scene_canvases.extend(c_bgs)
        if train_bundle.listener:
            l_t_imgs = torch.stack([e.choices[e.target_index] for e in train_bundle.listener]).to(device)
            l_t_cids = torch.tensor([e.query_concept_index for e in train_bundle.listener], device=device)
            _, _, l_bgs = discover_group_foreground(l_t_imgs, l_t_cids)
            scene_canvases.extend(l_bgs)
        if train_bundle.matching:
            ma_s_imgs = torch.stack([e.sample for e in train_bundle.matching]).to(device)
            ma_s_cids = torch.tensor([e.sample_concept_index for e in train_bundle.matching], device=device)
            _, _, ma_bgs = discover_group_foreground(ma_s_imgs, ma_s_cids)
            scene_canvases.extend(ma_bgs)
        if train_bundle.mand:
            m_imgs = torch.stack([e.image for e in train_bundle.mand]).to(device)
            m_cids = torch.tensor([e.concept_index for e in train_bundle.mand], device=device)
            _, _, m_bgs = discover_group_foreground(m_imgs, m_cids)
            door_canvases.extend(m_bgs)

        scene_disc = build_background_bank(scene_canvases, device=device)
        door_disc = build_background_bank(door_canvases if door_canvases else scene_canvases, device=device)
        all_disc = build_background_bank(scene_canvases + door_canvases, device=device)

        self.domain_concept_mask.zero_()

        def _tta_spec_for_domain(domain_id: int) -> tuple[bool, tuple[float, ...]]:
            if domain_id in (OOD_TACT, OOD_LISTENER):
                return True, (-12.0, 12.0)
            if domain_id == OOD_MAND:
                return True, ()
            if domain_id == OOD_MATCHING:
                return False, (-10.0, 10.0)
            if domain_id in (OOD_MUTUAL, OOD_COMBINATORIAL):
                return False, (-8.0, 8.0)
            return False, ()

        def _record_vis_views(
            images: torch.Tensor,
            concept_indices: list[int],
            seed_off: int,
            domain_id: int,
            disc=scene_disc,
            allow_color_shift: bool = True,
        ) -> torch.Tensor:
            """Encode strictly background-swapped views (zero confounder leakage into memory banks!)."""
            nonlocal next_shot_id
            imgs_dev = images.to(device)
            for cid in concept_indices:
                self.domain_concept_mask[domain_id, cid] = True
                self.domain_concept_mask[OOD_GLOBAL, cid] = True

            tta_hflip, tta_angs = _tta_spec_for_domain(domain_id)
            raw_p, _, raw_e, raw_parts, raw_pfg, raw_ch, raw_st, _, _ = self._encode_all(imgs_dev, allow_mixstyle=False)
            active_disc = disc if disc.bg_bank.size(0) > 0 else all_disc

            if active_disc.bg_bank.size(0) == 0:
                cal_p, cal_e, cal_parts, cal_pfg, cal_ch, cal_st, _, _ = self._encode_eval_tta(
                    imgs_dev, allow_hflip=tta_hflip, angles_deg=tta_angs
                )
                for i_s, cid in enumerate(concept_indices):
                    sid = next_shot_id
                    next_shot_id += 1
                    by_concept.setdefault(cid, []).append(raw_e[i_s])
                    shot_ids_by_concept.setdefault(cid, []).append(sid)
                    parts_by_concept.setdefault(cid, []).append(raw_parts[i_s])
                    part_fg_by_concept.setdefault(cid, []).append(raw_pfg[i_s])
                    pooled_by_domain[domain_id].append(raw_p[i_s])
                    pooled_by_dom_cid[domain_id].setdefault(cid, []).append(raw_p[i_s])
                    pooled_by_domain[OOD_GLOBAL].append(raw_p[i_s])
                    all_style_vecs.append(raw_st[i_s])
                    cal_by_domain[domain_id].append(
                        (cid, sid, cal_p[i_s], cal_e[i_s], cal_parts[i_s], cal_pfg[i_s], cal_ch[i_s], cal_st[i_s])
                    )
                return raw_e

            p_fg, has_fg = discover_via_bank_matching(imgs_dev, active_disc)
            if not bool(has_fg.any()) and active_disc is not all_disc and all_disc.bg_bank.size(0) > 0:
                active_disc = all_disc
                p_fg, has_fg = discover_via_bank_matching(imgs_dev, active_disc)

            if not bool(has_fg.any()):
                cal_p, cal_e, cal_parts, cal_pfg, cal_ch, cal_st, _, _ = self._encode_eval_tta(
                    imgs_dev, allow_hflip=tta_hflip, angles_deg=tta_angs
                )
                for i_s, cid in enumerate(concept_indices):
                    sid = next_shot_id
                    next_shot_id += 1
                    by_concept.setdefault(cid, []).append(raw_e[i_s])
                    shot_ids_by_concept.setdefault(cid, []).append(sid)
                    parts_by_concept.setdefault(cid, []).append(raw_parts[i_s])
                    part_fg_by_concept.setdefault(cid, []).append(raw_pfg[i_s])
                    pooled_by_domain[domain_id].append(raw_p[i_s])
                    pooled_by_dom_cid[domain_id].setdefault(cid, []).append(raw_p[i_s])
                    pooled_by_domain[OOD_GLOBAL].append(raw_p[i_s])
                    all_style_vecs.append(raw_st[i_s])
                    cal_by_domain[domain_id].append(
                        (cid, sid, cal_p[i_s], cal_e[i_s], cal_parts[i_s], cal_pfg[i_s], cal_ch[i_s], cal_st[i_s])
                    )
                return raw_e

            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.manual_seed(12345 + seed_off)
                sw1, _, _ = recompose_mask_free(
                    imgs_dev, p_fg, has_fg, active_disc.bg_bank, swap_prob=1.0, allow_hflip=False, max_shift=4
                )
                torch.manual_seed(54321 + seed_off)
                sw2, _, _ = recompose_mask_free(
                    imgs_dev,
                    p_fg,
                    has_fg,
                    active_disc.bg_bank,
                    swap_prob=1.0,
                    allow_hflip=allow_color_shift or (domain_id == OOD_MAND),
                    max_shift=4,
                )
                # Realistic eval-matched background swap + mild pose shift (encoded with exact inference TTA!)
                torch.manual_seed(98765 + seed_off)
                shifted, _, _ = recompose_mask_free(
                    imgs_dev,
                    p_fg,
                    has_fg,
                    active_disc.bg_bank,
                    swap_prob=1.0,
                    allow_hflip=tta_hflip,
                    max_shift=5,
                    max_rot_rad=0.15 if allow_color_shift else 0.08,
                    scale_jitter=0.07 if allow_color_shift else 0.05,
                )

            sw1_p, _, sw1_e, sw1_parts, sw1_pfg, sw1_ch, sw1_st, _, _ = self._encode_all(sw1, allow_mixstyle=False)
            sw2_p, _, sw2_e, sw2_parts, sw2_pfg, sw2_ch, sw2_st, _, _ = self._encode_all(sw2, allow_mixstyle=False)
            sh_p, sh_e, sh_parts, sh_pfg, sh_ch, sh_st, _, _ = self._encode_eval_tta(
                shifted, allow_hflip=tta_hflip, angles_deg=tta_angs
            )

            for i_s, cid in enumerate(concept_indices):
                sid = next_shot_id
                next_shot_id += 1
                if bool(has_fg[i_s].item()):
                    by_concept.setdefault(cid, []).append(sw1_e[i_s])
                    by_concept[cid].append(sw2_e[i_s])
                    shot_ids_by_concept.setdefault(cid, []).append(sid)
                    shot_ids_by_concept[cid].append(sid)
                    parts_by_concept.setdefault(cid, []).append(sw1_parts[i_s])
                    parts_by_concept[cid].append(sw2_parts[i_s])
                    part_fg_by_concept.setdefault(cid, []).append(sw1_pfg[i_s])
                    part_fg_by_concept[cid].append(sw2_pfg[i_s])
                    pooled_by_domain[domain_id].append(sw1_p[i_s])
                    pooled_by_domain[domain_id].append(sw2_p[i_s])
                    pooled_by_dom_cid[domain_id].setdefault(cid, []).append(sw1_p[i_s])
                    pooled_by_dom_cid[domain_id][cid].append(sw2_p[i_s])
                    pooled_by_domain[OOD_GLOBAL].append(sw1_p[i_s])
                    pooled_by_domain[OOD_GLOBAL].append(sw2_p[i_s])
                    all_style_vecs.append(sw1_st[i_s])
                    all_style_vecs.append(sw2_st[i_s])
                else:
                    by_concept.setdefault(cid, []).append(raw_e[i_s])
                    shot_ids_by_concept.setdefault(cid, []).append(sid)
                    parts_by_concept.setdefault(cid, []).append(raw_parts[i_s])
                    part_fg_by_concept.setdefault(cid, []).append(raw_pfg[i_s])
                    pooled_by_domain[domain_id].append(raw_p[i_s])
                    pooled_by_dom_cid[domain_id].setdefault(cid, []).append(raw_p[i_s])
                    pooled_by_domain[OOD_GLOBAL].append(raw_p[i_s])
                    all_style_vecs.append(raw_st[i_s])
                cal_by_domain[domain_id].append(
                    (cid, sid, sh_p[i_s], sh_e[i_s], sh_parts[i_s], sh_pfg[i_s], sh_ch[i_s], sh_st[i_s])
                )

            blended = F.normalize(0.5 * sw1_e + 0.5 * sw2_e, dim=-1)
            return torch.where(has_fg.unsqueeze(-1), blended, raw_e)

        # Unified Contextual Episodic Memory parts (CTX_NAMING + CTX_MAND + CTX_EQUIV)
        u_l_list: list[torch.Tensor] = []
        u_r_list: list[torch.Tensor] = []
        u_lc_list: list[torch.Tensor] = []
        u_rc_list: list[torch.Tensor] = []
        u_ctx_list: list[torch.Tensor] = []

        if train_bundle.tact:
            t_imgs = torch.stack([e.image for e in train_bundle.tact])
            t_cids = [e.concept_index for e in train_bundle.tact]
            t_embs = _record_vis_views(
                t_imgs, t_cids, seed_off=101, domain_id=OOD_TACT, disc=scene_disc, allow_color_shift=True
            )
            t_cid_t = torch.tensor(t_cids, device=device, dtype=torch.long)
            u_l_list.append(t_embs)
            u_r_list.append(word_protos[t_cid_t])
            u_lc_list.append(t_cid_t)
            u_rc_list.append(t_cid_t)
            u_ctx_list.append(torch.full((t_embs.size(0),), CTX_NAMING, device=device, dtype=torch.long))

        if train_bundle.listener:
            l_imgs = torch.stack([e.choices[e.target_index] for e in train_bundle.listener])
            l_cids = [e.query_concept_index for e in train_bundle.listener]
            l_embs = _record_vis_views(
                l_imgs, l_cids, seed_off=202, domain_id=OOD_LISTENER, disc=scene_disc, allow_color_shift=True
            )
            l_cid_t = torch.tensor(l_cids, device=device, dtype=torch.long)
            # Listener stored (word -> image) in CTX_NAMING: symmetry unlocks zero-shot listener->tact!
            u_l_list.append(word_protos[l_cid_t])
            u_r_list.append(l_embs)
            u_lc_list.append(l_cid_t)
            u_rc_list.append(l_cid_t)
            u_ctx_list.append(torch.full((l_embs.size(0),), CTX_NAMING, device=device, dtype=torch.long))

        self.mand_chroma_active.fill_(False)
        if train_bundle.mand:
            m_imgs = torch.stack([e.image for e in train_bundle.mand])
            m_cids = [e.concept_index for e in train_bundle.mand]
            # Never color-jitter Mand locks during style-shift calibration!
            m_embs = _record_vis_views(
                m_imgs, m_cids, seed_off=303, domain_id=OOD_MAND, disc=door_disc, allow_color_shift=False
            )
            m_cid_t = torch.tensor(m_cids, device=device, dtype=torch.long)
            u_l_list.append(m_embs)
            u_r_list.append(word_protos[m_cid_t])
            u_lc_list.append(m_cid_t)
            u_rc_list.append(m_cid_t)
            u_ctx_list.append(torch.full((m_embs.size(0),), CTX_MAND, device=device, dtype=torch.long))

            # Fit per-lock chromatic prototypes purely from train_bundle Mand shots
            _, _, _, _, _, m_chroma, _, _, _ = self._encode_all(m_imgs.to(device), allow_mixstyle=False)
            valid_mand_c = 0
            residuals_mc: list[torch.Tensor] = []
            for k_i, m_cid in enumerate(self.mand_concept_indices):
                k_mask = m_cid_t == m_cid
                if bool(k_mask.any()):
                    c_mean = m_chroma[k_mask].mean(dim=0)
                    self.mand_chroma_centers[k_i] = c_mean
                    residuals_mc.append(m_chroma[k_mask] - c_mean.unsqueeze(0))
                    valid_mand_c += 1
            if valid_mand_c == len(self.mand_concept_indices) and residuals_mc:
                res_cat = torch.cat(residuals_mc, dim=0)
                self.mand_chroma_scale.copy_(res_cat.std(dim=0, unbiased=False).clamp(min=0.04))
                self.mand_chroma_active.fill_(True)

        if train_bundle.matching:
            ma_s_imgs = torch.stack([e.sample for e in train_bundle.matching])
            ma_t_imgs = torch.stack([e.choices[e.target_index] for e in train_bundle.matching])
            ma_cids = [e.sample_concept_index for e in train_bundle.matching]
            _record_vis_views(
                ma_s_imgs, ma_cids, seed_off=404, domain_id=OOD_MATCHING, disc=scene_disc, allow_color_shift=True
            )
            _record_vis_views(
                ma_t_imgs, ma_cids, seed_off=454, domain_id=OOD_MATCHING, disc=scene_disc, allow_color_shift=True
            )

        self.track_chroma_active.fill_(False)
        self.track_chroma_mask.zero_()
        if train_bundle.tracking:
            frames_t = torch.stack([e.frames for e in train_bundle.tracking]).to(device)
            tr_cids = [e.concept_index for e in train_bundle.tracking]
            tr_cid_t = torch.tensor(tr_cids, device=device, dtype=torch.long)
            _, tr_p, _, tr_e, tr_parts, tr_pfg, tr_ch, tr_st = self._track_center_and_features(frames_t)
            tr_shifted = ((frames_t - 0.5) * 0.90 + 0.5).clamp(0.0, 1.0)
            _, tr_sh_p, _, tr_sh_e, tr_sh_parts, tr_sh_pfg, tr_sh_ch, tr_sh_st = self._track_center_and_features(
                tr_shifted
            )
            for i_s, cid in enumerate(tr_cids):
                sid = next_shot_id
                next_shot_id += 1
                self.domain_concept_mask[OOD_TRACKING, cid] = True
                self.domain_concept_mask[OOD_GLOBAL, cid] = True
                by_concept.setdefault(cid, []).append(tr_e[i_s])
                shot_ids_by_concept.setdefault(cid, []).append(sid)
                parts_by_concept.setdefault(cid, []).append(tr_parts[i_s])
                part_fg_by_concept.setdefault(cid, []).append(tr_pfg[i_s])
                pooled_by_domain[OOD_TRACKING].append(tr_p[i_s])
                pooled_by_dom_cid[OOD_TRACKING].setdefault(cid, []).append(tr_p[i_s])
                pooled_by_domain[OOD_GLOBAL].append(tr_p[i_s])
                all_style_vecs.append(tr_st[i_s])
                cal_by_domain[OOD_TRACKING].append(
                    (
                        cid,
                        sid,
                        tr_sh_p[i_s],
                        tr_sh_e[i_s],
                        tr_sh_parts[i_s],
                        tr_sh_pfg[i_s],
                        tr_sh_ch[i_s],
                        tr_sh_st[i_s],
                    )
                )
            # Fit per-shape chromatic prototypes strictly from train_bundle.tracking
            res_tc: list[torch.Tensor] = []
            for cid in sorted(set(tr_cids)):
                k_mask = tr_cid_t == cid
                if bool(k_mask.any()):
                    c_mean = tr_ch[k_mask].mean(dim=0)
                    self.track_chroma_centers[cid] = c_mean
                    self.track_chroma_mask[cid] = True
                    res_tc.append(tr_ch[k_mask] - c_mean.unsqueeze(0))
            if res_tc:
                self.track_chroma_scale.copy_(torch.cat(res_tc, dim=0).std(dim=0, unbiased=False).clamp(min=0.04))
                self.track_chroma_active.fill_(True)

        # Consolidated CTX_EQUIV slots (1 balanced slot per observed directed pair (u -> v))
        eq_l_raw: list[torch.Tensor] = []
        eq_r_raw: list[torch.Tensor] = []
        eq_lc_raw: list[int] = []
        eq_rc_raw: list[int] = []
        for idx_r, (dom_r, rel_eps) in enumerate(
            ((OOD_MUTUAL, train_bundle.mutual), (OOD_COMBINATORIAL, train_bundle.combinatorial))
        ):
            if not rel_eps:
                continue
            s_imgs = torch.stack([e.sample for e in rel_eps])
            t_imgs = torch.stack([e.choices[e.target_index] for e in rel_eps])
            s_cids = [e.sample_concept_index for e in rel_eps]
            t_cids = [e.target_concept_index for e in rel_eps]
            s_embs = _record_vis_views(
                s_imgs, s_cids, seed_off=505 + idx_r * 17, domain_id=dom_r, disc=scene_disc, allow_color_shift=False
            )
            t_embs = _record_vis_views(
                t_imgs, t_cids, seed_off=606 + idx_r * 17, domain_id=dom_r, disc=scene_disc, allow_color_shift=False
            )
            eq_l_raw.append(s_embs)
            eq_r_raw.append(t_embs)
            eq_lc_raw.extend(s_cids)
            eq_rc_raw.extend(t_cids)

        if eq_l_raw:
            con_l, con_r, con_lc, con_rc = self._consolidate_directed_memory(
                torch.cat(eq_l_raw, dim=0),
                torch.cat(eq_r_raw, dim=0),
                torch.tensor(eq_lc_raw, device=device, dtype=torch.long),
                torch.tensor(eq_rc_raw, device=device, dtype=torch.long),
            )
            u_l_list.append(con_l)
            u_r_list.append(con_r)
            u_lc_list.append(con_lc)
            u_rc_list.append(con_rc)
            u_ctx_list.append(torch.full((con_l.size(0),), CTX_EQUIV, device=device, dtype=torch.long))

        if u_l_list:
            self.episodic_head.set_memory(
                left_emb=torch.cat(u_l_list, dim=0),
                right_emb=torch.cat(u_r_list, dim=0),
                left_cid=torch.cat(u_lc_list, dim=0),
                right_cid=torch.cat(u_rc_list, dim=0),
                ctx=torch.cat(u_ctx_list, dim=0),
            )

        # 1) Fit ReAct 92nd-percentile cap + SEM low-level style moments + Per-Domain Centered NECO Subspaces
        self.react_active.fill_(False)
        self.style_active.fill_(False)
        self.subspace_basis.zero_()
        self.subspace_rank.zero_()
        self.subspace_active.fill_(False)
        self.domain_subspace_mean.zero_()
        self.domain_subspace_basis.zero_()
        self.domain_subspace_rank.zero_()

        all_pooled_vecs = pooled_by_domain[OOD_GLOBAL]
        if len(all_pooled_vecs) >= 4:
            p_all_raw = torch.stack(all_pooled_vecs, dim=0).float()
            cap = torch.quantile(p_all_raw, 0.92, dim=0).clamp(min=0.25)
            self.react_cap.copy_(cap.to(self.react_cap.dtype))
            self.react_active.fill_(True)

            # Global uncentered/centered basis for fallback & contract telemetry
            p_all_act = torch.minimum(p_all_raw, cap.unsqueeze(0))
            p_g_mean = p_all_act.mean(dim=0)
            p_g_cent = F.normalize(p_all_act - p_g_mean.unsqueeze(0), dim=-1)
            _, _, vh_g = torch.linalg.svd(p_g_cent, full_matrices=False)
            rank_g = min(self.subspace_max_rank, int(vh_g.size(0)))
            if rank_g > 0:
                self.subspace_basis[:, :rank_g] = vh_g[:rank_g].T.to(self.subspace_basis.dtype)
                self.subspace_rank.fill_(rank_g)
                self.subspace_active.fill_(True)

            # Tight Neural-Collapse per-domain centered NECO subspaces: rank = n_domain_classes + 1 (clamped <= 12)
            for dom_id in range(NUM_OOD_DOMAINS):
                d_vecs = pooled_by_domain[dom_id]
                if len(d_vecs) < 4:
                    continue
                n_dom_c = int(self.domain_concept_mask[dom_id].sum().item())
                target_rank = self.domain_max_rank if dom_id == OOD_GLOBAL else max(3, min(n_dom_c + 1, 10))
                d_mat = torch.minimum(torch.stack(d_vecs, dim=0).float(), cap.unsqueeze(0))
                d_mean = d_mat.mean(dim=0)
                d_cent = F.normalize(d_mat - d_mean.unsqueeze(0), dim=-1)
                _, _, vh_d = torch.linalg.svd(d_cent, full_matrices=False)
                r_d = min(target_rank, int(vh_d.size(0)), self.domain_max_rank)
                if r_d > 0:
                    self.domain_subspace_mean[dom_id] = d_mean.to(self.domain_subspace_mean.dtype)
                    self.domain_subspace_basis[dom_id, :, :r_d] = vh_d[:r_d].T.to(self.domain_subspace_basis.dtype)
                    self.domain_subspace_rank[dom_id] = r_d

        if len(all_style_vecs) >= 4:
            st_mat = torch.stack(all_style_vecs, dim=0).float()
            self.style_mean.copy_(st_mat.mean(dim=0).to(self.style_mean.dtype))
            self.style_std.copy_(st_mat.std(dim=0, unbiased=False).clamp(min=0.05).to(self.style_std.dtype))
            self.style_active.fill_(True)

        # 2) Populate multi-exemplar visual bank, 6x6 FRN dual ridge projections, and concept centroids
        self.proto_active.zero_()
        self.bubble_centers.zero_()
        self.bubble_radii.fill_(0.28)
        self.vis_bank.zero_()
        self.part_bank.zero_()
        self.vis_bank_cid.fill_(-1)
        self.frn_proj.zero_()
        self.frn_active.zero_()

        vis_vecs_all: list[torch.Tensor] = []
        part_vecs_all: list[torch.Tensor] = []
        vis_cids_all: list[int] = []
        vis_sids_all: list[int] = []
        zero_part = torch.zeros((self.num_parts, self.part_dim), device=device)
        eye_p = torch.eye(self.part_dim, device=device, dtype=torch.float32)

        for cid, vecs in by_concept.items():
            capped = vecs[:40]
            stacked = torch.stack(capped, dim=0)
            center = F.normalize(stacked.mean(dim=0), dim=-1)
            self.proto_active[cid] = True
            self.bubble_centers[cid] = center
            p_list = parts_by_concept.get(cid, [])
            pfg_list = part_fg_by_concept.get(cid, [])
            sid_list = shot_ids_by_concept.get(cid, [])
            for idx_v, v in enumerate(capped):
                vis_vecs_all.append(v)
                part_vecs_all.append(p_list[idx_v] if idx_v < len(p_list) else zero_part)
                vis_cids_all.append(cid)
                vis_sids_all.append(sid_list[idx_v] if idx_v < len(sid_list) else -1)
            if p_list:
                n_use = min(40, len(p_list))
                pts = torch.stack(p_list[:n_use], dim=0).float()  # (K, 36, D_p)
                if len(pfg_list) >= n_use:
                    fgs = torch.stack(pfg_list[:n_use], dim=0).float().clamp(min=0.05)  # (K, 36)
                    s_mat = (pts * fgs.sqrt().unsqueeze(-1)).reshape(-1, self.part_dim)
                else:
                    s_mat = pts.reshape(-1, self.part_dim)
                gram = s_mat.T @ s_mat  # (D_p, D_p)
                lam = max(0.15 * float(torch.trace(gram).item()) / float(self.part_dim), 1e-3)
                proj = torch.linalg.solve(gram + lam * eye_p, gram)
                self.frn_proj[cid] = proj.to(self.frn_proj.dtype)
                self.frn_active[cid] = True

        v_cnt = min(len(vis_vecs_all), self.vis_bank.size(0))
        if v_cnt > 0:
            self.vis_bank[:v_cnt] = F.normalize(torch.stack(vis_vecs_all[:v_cnt], dim=0), dim=-1)
            self.part_bank[:v_cnt] = torch.stack(part_vecs_all[:v_cnt], dim=0)
            self.vis_bank_cid[:v_cnt] = torch.tensor(vis_cids_all[:v_cnt], device=device, dtype=torch.long)
        self.vis_bank_count.fill_(v_cnt)
        vis_sid_t = (
            torch.tensor(vis_sids_all[:v_cnt], device=device, dtype=torch.long)
            if v_cnt > 0
            else torch.empty((0,), device=device, dtype=torch.long)
        )

        # 3) PEELER-Style Episodic LOCO Calibration:
        #    (a) True Leave-One-Concept-Out PCA subspace refit (zero held-out concept leakage into res_perp!)
        #    (b) Leave-Self-Shot-Out ID scoring (prevents self-match memorization bias!)
        #    (c) Complete 3-choice min-of-3 episodic calibration for OOD_LISTENER (matches inference rule 1-for-1!)
        self.global_novelty_threshold.fill_(0.35)
        self.domain_nov_thr.fill_(0.35)
        self.domain_nov_std.fill_(0.12)

        def _fit_loco_subspace(dom_id: int, excl_cid: int) -> tuple[torch.Tensor, torch.Tensor] | None:
            other_vecs: list[torch.Tensor] = []
            for c_k, v_list in pooled_by_dom_cid[dom_id].items():
                if c_k != excl_cid:
                    other_vecs.extend(v_list)
            if len(other_vecs) < 4:
                return None
            d_mat = torch.stack(other_vecs, dim=0).float()
            if bool(self.react_active.item()):
                d_mat = torch.minimum(d_mat, self.react_cap.float().unsqueeze(0))
            d_mean = d_mat.mean(dim=0)
            d_cent = F.normalize(d_mat - d_mean.unsqueeze(0), dim=-1)
            _, _, vh_l = torch.linalg.svd(d_cent, full_matrices=False)
            n_rem = max(1, len(pooled_by_dom_cid[dom_id]) - 1)
            r_l = min(max(2, min(n_rem + 1, 10)), int(vh_l.size(0)), self.domain_max_rank)
            if r_l <= 0:
                return None
            return (
                d_mean.to(self.domain_subspace_mean.dtype),
                vh_l[:r_l].T.to(self.domain_subspace_basis.dtype),
            )

        def _build_id_exclude_mask(q_embs: torch.Tensor, q_sids: torch.Tensor, cid: int) -> torch.Tensor | None:
            """Leave-self-and-near-duplicate-cutout-out mask (purely from train_bundle embeddings).

            When a concept has multiple distinct source cutouts (e.g. natural objects / locks),
            masking same-shot AND near-duplicate shots (cos > 0.88) prevents duplicate cutouts in
            vis_bank from artificially deflating ID novelty. If fewer than 3 distinct reference
            exemplars remain (e.g. single-font glyphs/shapes), falls back cleanly to self-shot-only.
            """
            if v_cnt <= 0:
                return None
            self_m = q_sids.unsqueeze(1) == vis_sid_t.unsqueeze(0)
            same_c = (self.vis_bank_cid[:v_cnt] == cid).unsqueeze(0)
            sim = torch.matmul(q_embs, self.vis_bank[:v_cnt].T)
            dup_m = self_m | (same_c & (sim > 0.94))
            rem_same_c = (same_c & (~dup_m)).sum(dim=1, keepdim=True)
            return torch.where(rem_same_c >= 2, dup_m, self_m)

        all_in_global: list[float] = []
        all_ood_global: list[float] = []

        for dom_id in range(NUM_OOD_DOMAINS - 1):
            entries = cal_by_domain[dom_id]
            if not entries:
                continue
            by_cid_dom: dict[int, list[tuple[object, ...]]] = {}
            for row in entries:
                cid_r = int(row[0])
                by_cid_dom.setdefault(cid_r, []).append(row[1:])
            dom_cids = sorted(by_cid_dom.keys())
            dom_in: list[float] = []
            dom_ood: list[float] = []

            if dom_id == OOD_LISTENER and len(dom_cids) >= 3:
                # PEELER 3-choice episodic calibration matching forward_listener's min-of-3 decision rule!
                # Precompute per-concept score tables against each query concept qid
                in_scores_by_q: dict[int, list[float]] = {}
                ood_scores_by_q: dict[int, list[float]] = {}
                for qid in dom_cids:
                    q_rows = by_cid_dom[qid]
                    q_sids = torch.tensor([int(r[0]) for r in q_rows], device=device, dtype=torch.long)
                    q_p = torch.stack([r[1] for r in q_rows], dim=0)
                    q_e = torch.stack([r[2] for r in q_rows], dim=0)
                    q_pts = torch.stack([r[3] for r in q_rows], dim=0)
                    q_pfg = torch.stack([r[4] for r in q_rows], dim=0)
                    q_ch = torch.stack([r[5] for r in q_rows], dim=0)
                    q_st = torch.stack([r[6] for r in q_rows], dim=0)
                    _, q_frn_err = self._frn_concept_scores(q_pts, q_pfg)
                    ex_mask = _build_id_exclude_mask(q_e, q_sids, qid)
                    q_in = self._raw_domain_novelty(
                        emb=q_e,
                        pooled=q_p,
                        frn_err=q_frn_err,
                        style_vec=q_st,
                        chroma=q_ch,
                        domain_id=dom_id,
                        subset_indices=[qid],
                        exclude_vis_mask=ex_mask,
                    )
                    in_scores_by_q[qid] = q_in.cpu().tolist()

                    # Score every OTHER concept's shots against query qid using true LOCO subspace!
                    non_q_vals: list[float] = []
                    for other_cid in dom_cids:
                        if other_cid == qid:
                            continue
                        o_rows = by_cid_dom[other_cid]
                        o_p = torch.stack([r[1] for r in o_rows], dim=0)
                        o_e = torch.stack([r[2] for r in o_rows], dim=0)
                        o_pts = torch.stack([r[3] for r in o_rows], dim=0)
                        o_pfg = torch.stack([r[4] for r in o_rows], dim=0)
                        o_ch = torch.stack([r[5] for r in o_rows], dim=0)
                        o_st = torch.stack([r[6] for r in o_rows], dim=0)
                        _, o_frn_err = self._frn_concept_scores(o_pts, o_pfg)
                        loco_sub = _fit_loco_subspace(dom_id, other_cid)
                        o_nov = self._raw_domain_novelty(
                            emb=o_e,
                            pooled=o_p,
                            frn_err=o_frn_err,
                            style_vec=o_st,
                            chroma=o_ch,
                            domain_id=dom_id,
                            subset_indices=[qid],
                            override_subspace=loco_sub,
                        )
                        non_q_vals.extend(o_nov.cpu().tolist())
                    ood_scores_by_q[qid] = non_q_vals

                # Construct deterministic 3-choice ID and OOD episodes -> min(c1, c2, c3)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(77777)
                    for qid in dom_cids:
                        q_in_list = in_scores_by_q[qid]
                        q_ood_list = ood_scores_by_q[qid]
                        if not q_in_list or len(q_ood_list) < 3:
                            continue
                        n_ep_cal = max(24, len(q_in_list) * 3)
                        for ep_i in range(n_ep_cal):
                            t_val = q_in_list[ep_i % len(q_in_list)]
                            d_idx = torch.randint(0, len(q_ood_list), (3,)).tolist()
                            # ID 3-choice episode: 1 target + 2 distractors
                            dom_in.append(min(t_val, q_ood_list[d_idx[0]], q_ood_list[d_idx[1]]))
                            # OOD 3-choice episode: 3 non-target choices (exact min-of-3 order statistic!)
                            dom_ood.append(min(q_ood_list[d_idx[0]], q_ood_list[d_idx[1]], q_ood_list[d_idx[2]]))
            else:
                for cid, rows in by_cid_dom.items():
                    sh_sids = torch.tensor([int(r[0]) for r in rows], device=device, dtype=torch.long)
                    sh_p = torch.stack([r[1] for r in rows], dim=0)
                    sh_e = torch.stack([r[2] for r in rows], dim=0)
                    sh_pts = torch.stack([r[3] for r in rows], dim=0)
                    sh_pfg = torch.stack([r[4] for r in rows], dim=0)
                    sh_ch = torch.stack([r[5] for r in rows], dim=0)
                    sh_st = torch.stack([r[6] for r in rows], dim=0)
                    _, sh_frn_err = self._frn_concept_scores(sh_pts, sh_pfg)

                    # ID: Leave-Self-and-Near-Duplicate-Exemplar-Out scoring strictly against its own concept
                    ex_mask = _build_id_exclude_mask(sh_e, sh_sids, cid)
                    in_nov = self._raw_domain_novelty(
                        emb=sh_e,
                        pooled=sh_p,
                        frn_err=sh_frn_err,
                        style_vec=sh_st,
                        chroma=sh_ch,
                        domain_id=dom_id,
                        subset_indices=[cid],
                        exclude_vis_mask=ex_mask,
                    )
                    # True LOCO OOD: held-out concept excluded from bank, centroids, FRN, chroma, AND subspace!
                    ood_subset = dom_cids if len(dom_cids) > 1 else None
                    loco_sub = _fit_loco_subspace(dom_id, cid)
                    ood_nov = self._raw_domain_novelty(
                        emb=sh_e,
                        pooled=sh_p,
                        frn_err=sh_frn_err,
                        style_vec=sh_st,
                        chroma=sh_ch,
                        domain_id=dom_id,
                        subset_indices=ood_subset,
                        exclude_cid=cid,
                        override_subspace=loco_sub,
                    )
                    dom_in.extend(in_nov.cpu().tolist())
                    dom_ood.extend(ood_nov.cpu().tolist())

            if dom_in and dom_ood:
                # 3-choice min-of-3 Listener order statistic already tightens dom_in; use midpoint (0.50) there.
                p_frac = 0.50 if dom_id == OOD_LISTENER else 0.25
                thr_d = _optimal_balanced_threshold(dom_in, dom_ood, default=0.35, plateau_frac=p_frac)
                in_t = torch.tensor(dom_in, dtype=torch.float32)
                ood_t = torch.tensor(dom_ood, dtype=torch.float32)
                sep_scale = max(
                    0.04,
                    0.5 * float((ood_t.mean() - in_t.mean()).abs().item())
                    + 0.5 * float(in_t.std(unbiased=False).item()),
                )
                self.domain_nov_thr[dom_id] = max(0.08, min(0.95, thr_d))
                self.domain_nov_std[dom_id] = sep_scale
                all_in_global.extend(dom_in)
                all_ood_global.extend(dom_ood)
                for cid in dom_cids:
                    self.bubble_radii[cid] = max(0.12, min(0.85, thr_d))

        if all_in_global and all_ood_global:
            g_thr = _optimal_balanced_threshold(all_in_global, all_ood_global, default=0.35)
            in_g = torch.tensor(all_in_global, dtype=torch.float32)
            ood_g = torch.tensor(all_ood_global, dtype=torch.float32)
            g_std = max(0.04, 0.5 * float((ood_g.mean() - in_g.mean()).abs().item()))
            self.domain_nov_thr[OOD_GLOBAL] = max(0.10, min(0.80, g_thr))
            self.domain_nov_std[OOD_GLOBAL] = g_std
