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
        # Deliberate 1-hop-dominant mixing ratio per context: sigmoid(-2.2) = 0.10 => (0.90 Hop1, 0.10 Hop2)
        self.hop_mix_logit = nn.Parameter(torch.full((NUM_CONTEXTS,), -2.2))
        # Single readout scale per context (forces EQUIV to raise hop_w2 cleanly for 2-hop chaining!)
        self.choice_scale = nn.Parameter(torch.full((NUM_CONTEXTS,), 12.0))
        # Prefrontal Metric Contextual Control: C_rel(q, m) = -||e_q - e_m||^2 <= 0.
        # Initialized near 0 (context-blind: |C_rel| < 0.01 everywhere); interfering contexts drift apart
        # while self-compatibility C_rel(q, q) === 0.0 mathematically prevents cross-context NULL-hiding!
        self.ctx_embed = nn.Parameter(torch.randn(NUM_CONTEXTS, ctx_dim) * 1e-2)

        # Persistent unified contextual memory buffers populated strictly from train_bundle
        self.register_buffer("mem_left", torch.zeros(max_slots, emb_dim))
        self.register_buffer("mem_right", torch.zeros(max_slots, emb_dim))
        self.register_buffer("mem_ctx", torch.zeros(max_slots, dtype=torch.long))
        self.register_buffer("mem_left_cid", torch.full((max_slots,), -1, dtype=torch.long))
        self.register_buffer("mem_right_cid", torch.full((max_slots,), -1, dtype=torch.long))
        self.register_buffer("mem_count", torch.tensor(0, dtype=torch.long))

    def effective_ctx_compat(self) -> torch.Tensor:
        """Compute symmetric metric contextual control matrix C_rel(q, m) = -||e_q - e_m||^2 <= 0."""
        diff = self.ctx_embed.unsqueeze(1) - self.ctx_embed.unsqueeze(0)
        return (-diff.pow(2).sum(dim=-1)).clamp(min=-8.0)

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
                # Learned working-memory Inhibition of Return in cosine units (init=0.0, unconstrained sign)
                sim_fwd = sim_fwd + rev_w * torch.matmul(orig_q, mem_right.T)
                sim_rev = sim_rev + rev_w * torch.matmul(orig_q, mem_left.T)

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
            q = retrieved / (norm + 0.10)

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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Leave-One-Pair-Out (LOPO) training masks on CTX_EQUIV slots without hardcoding rules.

    Masks only equivalence slots so naming/mand slots remain untouched for contextual-control learning.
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

        # Ventral ("WHAT") foveal identity backbone on 32x32 centered/zoomed object patch
        self.ventral_in = nn.Sequential(
            nn.Conv2d(36, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=False),
        )
        self.stage1 = _ResBlock(48, 64, stride=2)  # 32 -> 16
        self.stage2 = _ResBlock(64, 96, stride=2)  # 16 -> 8
        self.stage3 = _ResBlock(96, 128, stride=1)  # 8 -> 8

        # Centered foveal 2x2 spatial grid + global pooling = 5 * 128 = 640
        self.proj = nn.Sequential(
            nn.Linear(128 * 5, 160),
            nn.GELU(),
            nn.Linear(160, emb_dim),
        )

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
        self.logit_scale = nn.Parameter(torch.tensor(14.0))

        # Decoupled color head on pre-proj pooled features (sees un-jittered true RGB colors!)
        self.color_head = nn.Sequential(
            nn.Linear(128 * 5, 64),
            nn.SiLU(inplace=False),
            nn.Linear(64, len(COLOR_TO_INDEX)),
        )

        # Tracking motion head at 24x24 full-frame resolution
        self.motion_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=False),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        # ONE Unified Contextual Episodic Memory across Naming, Mand, and Equivalence!
        self.episodic_head = EpisodicRelationalHead(emb_dim=emb_dim, max_slots=max_mem_slots)

        # Multi-exemplar visual memory bank for Tier 2 novelty (handles clipart + real photo clusters!)
        self.register_buffer("vis_bank", torch.zeros(max_vis_slots, emb_dim))
        self.register_buffer("vis_bank_cid", torch.full((max_vis_slots,), -1, dtype=torch.long))
        self.register_buffer("vis_bank_count", torch.tensor(0, dtype=torch.long))

        # Calibrated per-concept prototype centers & multi-exemplar radii
        self.register_buffer("bubble_centers", torch.zeros(self.num_concepts, emb_dim))
        self.register_buffer("bubble_radii", torch.full((self.num_concepts,), 0.24))
        self.register_buffer("proto_active", torch.zeros(self.num_concepts, dtype=torch.bool))
        self.register_buffer("global_novelty_threshold", torch.tensor(0.24))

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
            self.episodic_head.hop_mix_logit,
            self.episodic_head.choice_scale,
            self.episodic_head.ctx_embed,
        ]
        routing_ids = {id(p) for p in routing_params}
        main_params = [p for p in self.parameters() if id(p) not in routing_ids]
        return [
            {"params": main_params, "lr": base_lr, "weight_decay": weight_decay},
            {"params": routing_params, "lr": 0.06, "weight_decay": 0.0},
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

    def _foveate_pooled_and_emb(
        self,
        images: torch.Tensor,
        full_feat: torch.Tensor,
        fg_prob_24: torch.Tensor,
        cx: torch.Tensor,
        cy: torch.Tensor,
        half_s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        return torch.sigmoid(self._dorsal_fg_logits(images))

    def spatial_focus_map(self, images: torch.Tensor) -> torch.Tensor:
        fg = self.foreground_prob_map(images).pow(2.0)
        return fg / (fg.sum(dim=(2, 3), keepdim=True) + 1e-6)

    def _encode_dual_full(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fg_logits = self._dorsal_fg_logits(images)
        fg_prob = torch.sigmoid(fg_logits).detach()
        full_feat = self.full_stem(images)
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
        """Hybrid multi-exemplar k-NN + centroid novelty (sharp AUROC + well-calibrated Tier 2 threshold)."""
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
        c_dists = 1.0 - torch.matmul(emb, active_protos.T)
        min_c_dist, nearest_c_idx = c_dists.min(dim=-1)
        nearest_c_radius = active_radii[nearest_c_idx]

        v_cnt = int(self.vis_bank_count.item())
        if v_cnt > 0:
            v_embs = self.vis_bank[:v_cnt]
            v_cids = self.vis_bank_cid[:v_cnt]
            if subset_indices is not None:
                sub_t = torch.tensor(subset_indices, device=emb.device, dtype=torch.long)
                keep = (v_cids.unsqueeze(1) == sub_t.unsqueeze(0)).any(dim=1)
                if bool(keep.any()):
                    v_embs = v_embs[keep]
                    v_cids = v_cids[keep]
            v_dists = 1.0 - torch.matmul(emb, v_embs.T)
            k_nn = min(3, v_dists.size(1))
            top_d, top_i = v_dists.topk(k_nn, dim=-1, largest=False)
            knn_dist = top_d.mean(dim=-1)
            nearest_v_radius = self.bubble_radii[v_cids[top_i[:, 0]]]
            hybrid_dist = 0.5 * knn_dist + 0.5 * min_c_dist
            hybrid_radius = 0.5 * nearest_v_radius + 0.5 * nearest_c_radius
            return hybrid_dist - hybrid_radius + self.global_novelty_threshold

        return min_c_dist - nearest_c_radius + self.global_novelty_threshold

    def compute_auxiliary_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Mask-free structural loss: fixed-ETF shape identity + true-RGB color + self-fg + unified memory."""
        all_imgs = batch["all_concept_imgs"]
        all_labels = batch["all_concept_labels"]
        all_colors = batch["all_color_labels"]

        pooled_all, embs, fg_logits = self._encode_dual_full(all_imgs)
        protos = F.normalize(self.concept_prototypes, dim=-1)
        scale = self.logit_scale.clamp(2.0, 25.0)

        # Class-balanced CosFace margin loss + direct pull onto fixed orthogonal ETF prototypes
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

        # Train decoupled color head ONLY on un-jittered true-RGB rows of pooled_all (zero extra forward pass!)
        if "color_valid_mask" in batch:
            c_mask = batch["color_valid_mask"]
            if bool(c_mask.any()):
                loss_color = F.cross_entropy(self.color_head(pooled_all[c_mask]), all_colors[c_mask])
            else:
                loss_color = embs.sum() * 0.0
        else:
            loss_color = F.cross_entropy(self.color_head(pooled_all), all_colors)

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

        # Unified Contextual Episodic Memory training (post-warmup, detached perceptual embeddings):
        # Trains symmetry, 2-hop chaining, IOR, AND Contextual Control (C_rel) across ALL 3 contexts!
        loss_episodic = embs.sum() * 0.0
        ep_warmup_done = True
        if "epoch_idx" in batch and "total_epochs" in batch:
            ep_idx = int(batch["epoch_idx"].item())
            tot_ep = int(batch["total_epochs"].item())
            warmup_ep = int(tot_ep * 0.60) if tot_ep >= 10 else 0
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
                drop_same_prob=0.25,
                drop_both_prob=0.65,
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
            loss_ep_eq = F.cross_entropy(eq_logits, ep_t)

            # B) CTX_NAMING leave-self-out loss over FULL unified memory (teaches C_rel[NAMING] + BiN!)
            loss_ep_name = embs.sum() * 0.0
            total_m = u_mem_l.size(0)
            if tact_q_emb is not None and list_q_emb is not None:
                n_t, n_l = tact_q_emb.size(0), list_q_emb.size(0)
                q_name = torch.cat([tact_q_emb, list_q_emb], dim=0)
                y_name = torch.cat([batch["mem_tact_cids"], batch["mem_list_cids"]], dim=0)
                # Leave-self-slot-out mask so each shot retrieves its label via OTHER shots of same concept!
                # Guard for k_shots == 1: only mask a slot if that concept has >= 2 shots in memory.
                name_counts = torch.bincount(y_name, minlength=self.num_concepts)
                self_m = torch.zeros((n_t + n_l, total_m), device=dev, dtype=torch.bool)
                for j in range(n_t):
                    if int(name_counts[int(y_name[j].item())].item()) > 1:
                        self_m[j, tact_slot_offset + j] = True
                for j in range(n_l):
                    if int(name_counts[int(y_name[n_t + j].item())].item()) > 1:
                        self_m[n_t + j, list_slot_offset + j] = True
                word_cands = word_protos.unsqueeze(0).expand(n_t + n_l, -1, -1)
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

            # C) CTX_MAND leave-self-out loss over FULL unified memory (teaches C_rel[MAND]!)
            loss_ep_mand = embs.sum() * 0.0
            if mand_q_emb is not None:
                n_m = mand_q_emb.size(0)
                m_cids = batch["mem_mand_cids"]
                mand_idx = torch.tensor(self.mand_concept_indices, device=dev, dtype=torch.long)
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

            loss_episodic = 1.6 * loss_ep_eq + 0.6 * loss_ep_name + 0.5 * loss_ep_mand

        return 2.0 * loss_proto + 0.6 * loss_color + 1.0 * loss_fg + 2.5 * loss_unif + 1.5 * loss_episodic

    def forward_tact(
        self,
        images: torch.Tensor,
        candidate_indices: torch.Tensor | None = None,
    ) -> TactOutput:
        emb = self.encode_embedding(images)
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
            # Blend unified episodic readout with prototype cosine for smooth fallback on non-naming tasks
            eff_protos = self._effective_prototypes()
            scale = self.logit_scale.clamp(2.0, 25.0)
            proto_logits = torch.matmul(emb, eff_protos.T) * scale
            global_logits = 0.75 * mem_logits + 0.25 * proto_logits
        else:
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
            flat_c = c_emb.reshape(b * n, -1)
            reads, _ = self.episodic_head.retrieve_hops(
                sample_emb=flat_c,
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
            choice_logits = 0.50 * w_to_c_scores + 0.30 * c_to_w_scores + 0.20 * proto_scores

            # Hybrid multi-exemplar + centroid visual novelty for queried concept across the 3 choices
            v_cnt = int(self.vis_bank_count.item())
            if v_cnt > 0:
                v_embs = self.vis_bank[:v_cnt]
                v_cids = self.vis_bank_cid[:v_cnt]
                nov_list: list[torch.Tensor] = []
                for bi in range(b):
                    qid = int(query_concept_idx[bi].item())
                    c_dist = 1.0 - torch.einsum("nd,d->n", c_emb[bi], eff_protos[qid])
                    keep = v_cids == qid
                    if bool(keep.any()):
                        q_vis = v_embs[keep]
                        dists = 1.0 - torch.matmul(c_emb[bi], q_vis.T)
                        k_nn = min(3, dists.size(1))
                        knn_d = dists.topk(k_nn, dim=-1, largest=False).values.mean(dim=-1)
                        best_choice_dist = (0.5 * knn_d + 0.5 * c_dist).min()
                        nov_list.append(best_choice_dist - self.bubble_radii[qid] + self.global_novelty_threshold)
                    else:
                        nov_list.append(c_dist.min() - self.bubble_radii[qid] + self.global_novelty_threshold)
                novelty = torch.stack(nov_list, dim=0)
            else:
                best_sim = torch.einsum("bnd,bd->bn", c_emb, eff_protos[query_concept_idx]).max(dim=-1).values
                novelty = (1.0 - best_sim) - self.bubble_radii[query_concept_idx] + self.global_novelty_threshold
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
        pooled, emb, _ = self._encode_dual_full(images)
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
        choice_logits, trace = self.episodic_head.forward_with_memory(
            sample_emb=s_emb,
            choices_emb=c_emb,
            mem_left=self.episodic_head.mem_left[:m_cnt],
            mem_right=self.episodic_head.mem_right[:m_cnt],
            mem_ctx=self.episodic_head.mem_ctx[:m_cnt],
            query_ctx=CTX_EQUIV,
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
        """Inspect learned hop-1 & hop-2 attention distributions, routing weights, and C_rel matrix."""
        out, trace = self._forward_episodic_relational(sample, choices, return_trace=True)
        assert trace is not None
        return out, trace

    @torch.no_grad()
    def calibrate_novelty(self, train_bundle: TaskTrainBundle, device: torch.device) -> None:
        """Consolidate Unified Contextual Episodic Memory & multi-exemplar Tier 2 boundaries (zero masks)."""
        self.eval()
        by_concept: dict[int, list[torch.Tensor]] = {}
        word_protos = F.normalize(self.word_prototypes, dim=-1)

        # Discover background bank purely from raw train_bundle RGB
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

        def _record_vis_views(images: torch.Tensor, concept_indices: list[int], seed_off: int) -> torch.Tensor:
            """Encode raw + deterministic mask-free swapped views separately for spread calibration & memory."""
            imgs_dev = images.to(device)
            raw_e = self.encode_embedding(imgs_dev)
            for emb, cid in zip(raw_e, concept_indices):
                by_concept.setdefault(cid, []).append(emb)
            if discovery.bg_bank.size(0) == 0:
                return raw_e
            p_fg, has_fg = discover_via_bank_matching(imgs_dev, discovery)
            if not bool(has_fg.any()):
                return raw_e
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.manual_seed(12345 + seed_off)
                swapped, _, _ = recompose_mask_free(
                    imgs_dev, p_fg, has_fg, discovery.bg_bank, swap_prob=1.0, allow_hflip=False, max_shift=4
                )
            sw_e = self.encode_embedding(swapped)
            for emb, cid, ok in zip(sw_e, concept_indices, has_fg.tolist()):
                if ok:
                    by_concept.setdefault(cid, []).append(emb)
            blended = F.normalize(0.5 * raw_e + 0.5 * sw_e, dim=-1)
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
            t_embs = _record_vis_views(t_imgs, t_cids, seed_off=101)
            t_cid_t = torch.tensor(t_cids, device=device, dtype=torch.long)
            u_l_list.append(t_embs)
            u_r_list.append(word_protos[t_cid_t])
            u_lc_list.append(t_cid_t)
            u_rc_list.append(t_cid_t)
            u_ctx_list.append(torch.full((t_embs.size(0),), CTX_NAMING, device=device, dtype=torch.long))

        if train_bundle.listener:
            l_imgs = torch.stack([e.choices[e.target_index] for e in train_bundle.listener])
            l_cids = [e.query_concept_index for e in train_bundle.listener]
            l_embs = _record_vis_views(l_imgs, l_cids, seed_off=202)
            l_cid_t = torch.tensor(l_cids, device=device, dtype=torch.long)
            # Listener stored (word -> image) in CTX_NAMING: symmetry unlocks zero-shot listener->tact!
            u_l_list.append(word_protos[l_cid_t])
            u_r_list.append(l_embs)
            u_lc_list.append(l_cid_t)
            u_rc_list.append(l_cid_t)
            u_ctx_list.append(torch.full((l_embs.size(0),), CTX_NAMING, device=device, dtype=torch.long))

        if train_bundle.mand:
            m_imgs = torch.stack([e.image for e in train_bundle.mand])
            m_cids = [e.concept_index for e in train_bundle.mand]
            m_embs = _record_vis_views(m_imgs, m_cids, seed_off=303)
            m_cid_t = torch.tensor(m_cids, device=device, dtype=torch.long)
            u_l_list.append(m_embs)
            u_r_list.append(word_protos[m_cid_t])
            u_lc_list.append(m_cid_t)
            u_rc_list.append(m_cid_t)
            u_ctx_list.append(torch.full((m_embs.size(0),), CTX_MAND, device=device, dtype=torch.long))

        if train_bundle.matching:
            ma_imgs = torch.stack([e.sample for e in train_bundle.matching])
            ma_cids = [e.sample_concept_index for e in train_bundle.matching]
            _record_vis_views(ma_imgs, ma_cids, seed_off=404)

        if train_bundle.tracking:
            frames_t = torch.stack([e.frames for e in train_bundle.tracking]).to(device)
            _, tracked_embs = self._track_center_and_embedding(frames_t)
            for emb, cid in zip(tracked_embs, [e.concept_index for e in train_bundle.tracking]):
                by_concept.setdefault(cid, []).append(emb)

        # Consolidated CTX_EQUIV slots (1 balanced slot per observed directed pair (u -> v))
        eq_l_raw: list[torch.Tensor] = []
        eq_r_raw: list[torch.Tensor] = []
        eq_lc_raw: list[int] = []
        eq_rc_raw: list[int] = []
        for idx_r, rel_eps in enumerate((train_bundle.mutual, train_bundle.combinatorial)):
            if not rel_eps:
                continue
            s_imgs = torch.stack([e.sample for e in rel_eps])
            t_imgs = torch.stack([e.choices[e.target_index] for e in rel_eps])
            s_cids = [e.sample_concept_index for e in rel_eps]
            t_cids = [e.target_concept_index for e in rel_eps]
            s_embs = _record_vis_views(s_imgs, s_cids, seed_off=505 + idx_r * 17)
            t_embs = _record_vis_views(t_imgs, t_cids, seed_off=606 + idx_r * 17)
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

        # Populate multi-exemplar visual bank & calibrate leave-one-out k-NN radii per concept!
        self.proto_active.zero_()
        self.bubble_centers.zero_()
        self.bubble_radii.fill_(0.22)
        self.vis_bank.zero_()
        self.vis_bank_cid.fill_(-1)

        vis_vecs_all: list[torch.Tensor] = []
        vis_cids_all: list[int] = []
        in_dist_values: list[float] = []

        for cid, vecs in by_concept.items():
            # Keep up to 20 raw + background-swapped exemplars per concept (26 * 20 = 520 <= max_vis_slots)
            capped = vecs[:20]
            stacked = torch.stack(capped, dim=0)
            center = F.normalize(stacked.mean(dim=0), dim=-1)
            self.proto_active[cid] = True
            self.bubble_centers[cid] = center

            for v in capped:
                vis_vecs_all.append(v)
                vis_cids_all.append(cid)

            # Hybrid LOO k-NN + centroid distance calibration (matches Tier 1 unseen-bg spread!)
            c_dists = 1.0 - torch.matmul(stacked, center)
            if stacked.size(0) >= 4:
                p_dists = 1.0 - torch.matmul(stacked, stacked.T)
                eye = torch.eye(stacked.size(0), device=device, dtype=torch.bool)
                p_dists = p_dists.masked_fill(eye, 2.0)
                k_nn = min(3, stacked.size(0) - 1)
                loo_d = p_dists.topk(k_nn, dim=-1, largest=False).values.mean(dim=-1)
                hyb_d = 0.5 * loo_d + 0.5 * c_dists
                radius = float(torch.quantile(hyb_d, 0.92).item()) + 0.09
                in_dist_values.extend(hyb_d.cpu().tolist())
            elif stacked.size(0) >= 2:
                radius = float(torch.quantile(c_dists, 0.92).item()) + 0.09
                in_dist_values.extend(c_dists.cpu().tolist())
            else:
                radius = 0.24
            self.bubble_radii[cid] = max(0.16, min(0.36, radius))

        v_cnt = min(len(vis_vecs_all), self.vis_bank.size(0))
        if v_cnt > 0:
            self.vis_bank[:v_cnt] = F.normalize(torch.stack(vis_vecs_all[:v_cnt], dim=0), dim=-1)
            self.vis_bank_cid[:v_cnt] = torch.tensor(vis_cids_all[:v_cnt], device=device, dtype=torch.long)
        self.vis_bank_count.fill_(v_cnt)

        if in_dist_values:
            q92 = float(torch.quantile(torch.tensor(in_dist_values), 0.92).item())
            self.global_novelty_threshold.fill_(max(0.18, min(0.36, q92 + 0.08)))
