# Generalization Lab — Requirements

## Core Objective

Build a lightweight, laptop-runnable PyTorch testing lab to compare model architectures and learning methods on **generalization**, **cross-task transfer**, **data efficiency**, and **compute efficiency**, while visually exposing shortcut cheating (**stimulus overselectivity**).

## Phase Split

- **Phase 1 — The Lab (Level 1, frozen):** Calibrated generalization benchmark, 7 disjoint VB-MAPP + PEAK-E tasks, 3 generalization tiers, exact-mask Focus Score + HiResCAM cheating heatmaps, plug-in baselines/methods/unified prototype architecture, and interactive comparison dashboard.
- **Phase 2 — The Researcher (active next):** Automated model builder / hypernetwork that synthesizes or discovers constraint-conditioned `LabModel` candidates and competes inside the frozen Level 1 Lab.
- **Held-Out Curriculum Expansion (Levels 2–3):** Future VB-MAPP L2–3 + PEAK-G / PEAK-T relational benchmarks documented in [docs/ROADMAP.md](ROADMAP.md) and intentionally kept unimplemented until Phase 2 beats Level 1.

## 1. The 5 Core Tasks (Strictly Disjoint Training Stimuli)

Every task trains exclusively on its own dedicated concept set (zero concept overlap during training) so cross-task transfer in Tier 3 is uncontaminated:

| # | Task | Input -> Output | Dedicated Training Stimuli | Spurious Training Shortcut (Confounder) |
| --- | --- | --- | --- | --- |
| 1 | **Tact (Labeling)** | 1 image -> concept label (or `UNKNOWN`) | Everyday objects (`fork`, `cup`, `book`, `shoe`) | Dedicated background texture per object |
| 2 | **Listener (Array of 3)** | 3 images + target concept name -> index `{0, 1, 2}` (or `UNKNOWN`) | Animals (`cat`, `dog`, `bird`, `fish`) | Dedicated background texture per animal |
| 3 | **Mand (Door & Keys)** | 1 door+lock image -> requested key label (or `UNKNOWN`) | Lock styles/colors (`silver`, `gold`, `red`, `blue`) | Dedicated door color/style per lock (e.g., silver lock on brown door) |
| 4 | **VP-MTS Tracking** | Sequence of 4 frames -> target `(x, y)` center on final frame | Basic shapes (`circle`, `square`, `triangle`, `star`) | Moving target over arena background with static distractors |
| 5 | **VP-MTS Matching (Array of 3)** | 1 sample image + 3 choice images -> matching index `{0, 1, 2}` (or `UNKNOWN`) | Vehicles (`car`, `truck`, `plane`, `boat`) | Sample and target share background in training; progresses identical -> non-identical exemplars |
| 6 | **Mutual Entailment (Letters, Array of 3)** | 1 letter card + 3 choice letter cards -> relational match (Option A MET: `A<->B`, `E<->F` both ways; `C->D`, `G->H` one-way) | Visual letter cards (`A-H`, novel `Z`) | Related pair shares background during training; Tier 1 tests derived reverse (`D=?->C`, `H=?->G`) with trap distractors |
| 7 | **Combinatorial Entailment (Numbers, Array of 3)** | 1 number card + 3 choice number cards -> derived equivalence match (Option A MET: `1<->2<->3` triangle; `4->5->6`, `7->8->9` adjacent only) | Visual number cards (`1-9`, novel `0`) | Related chain shares background during training; Tier 1 tests derived `C=A` (`6=?->4`, `9=?->7`) with trap distractors |

## 2. The 3 Tiers of Generalization

- **Tier 1 — Within-Task Anti-Cheating (Shortcut Traps):**
  - Swapped backgrounds and swapped door colors (e.g., `silver` lock moved from brown door to white door).
  - Unseen positions, scales, rotations, lighting shifts, and held-out exemplars per concept.
  - In 3-choice arrays (Listener & Matching): 1 target (on swapped background) + 1 normal distractor + 1 **trap distractor** wearing the target's old training background.
- **Tier 2 — Novelty & Boundaries ("I Don't Know"):**
  - Untrained held-out concepts per domain (e.g., `umbrella`/`clock`, `elephant`/`turtle`, `purple` lock, `hexagon`, `train`/`bicycle`).
  - Measures whether the model abstains / flags `"unknown"` rather than forcing a high-confidence old class.
- **Tier 3 — Cross-Task Emergent Transfer (Zero-Shot):**
  - **Tact -> Matching:** Match `fork`/`cup`/`book`/`shoe` in a 3-choice VP-MTS Matching array.
  - **Tact <-> Listener:** Find `fork` in a 3-choice Listener array; name `cat`/`dog` in Tact.
  - **Any Object -> Tracking:** Track a moving `fork` or `cat` never seen during Tracking training.
  - **Tact/Matching -> Mand:** Apply a shape/color attribute learned outside Mand onto a door lock and mand the matching key.

## 3. Evaluation & Diagnostics (No Clinical Scoring)

Every model/method is evaluated side-by-side on:

1. **Clean vs. Tier 1 / Tier 2 / Tier 3 Accuracy**, explicit **Generalization Gap** (`Clean - Tier 1`), and **Trap Capture Rate** (`% of Tier 1 array errors choosing the shortcut trap`).
2. **Cheating Heatmaps + Focus Score:** Grad-CAM (and gradient saliency fallback) heatmaps plus an automatic **Focus Score** measuring the percentage of positive attribution landing inside the exact ground-truth object/lock mask vs. the background/door.
3. **Information Efficiency:** Performance across few-shot training budgets `k in {1, 2, 5, 10}` examples per concept.
4. **Processing Efficiency:** Trainable parameter count, training steps, wall-clock training time, and median inference latency (ms/sample).
5. **Dual-Cap Training Weight-Class Brackets (`brackets.json`):** Three config-driven divisions capped by both training examples (`k`) and training passes (`epochs`)—`Lightweight (k<=2, <=15 epochs)`, `Middleweight (k<=5, <=35 epochs)`, and `Heavyweight (k<=10, <=70 epochs)`—all sharing the same 5 graduation gates (`min_tier1`, `min_tier2`, `min_tier3`, `min_focus`, `max_gap`). All 9 `(k x epochs)` combinations are evaluated via single-pass continuous epoch checkpointing to diagnose data-limited vs. practice-limited vs. overfitting regimes.

## 4. Curated Real/Clipart Asset Support

- Supports user-supplied local image folders (`--assets-dir <path>`) with RGBA cutouts (alpha channel as exact mask), companion binary mask files, or automatic foreground mask extraction.
- Includes a deterministic multi-exemplar demo cutout generator so unit tests, CI, and out-of-the-box local sweeps run offline without external downloads.

## 5. Modular Plug-in Contenders (V1)

- `baseline_cnn` + `standard_ce`: Tiny CNN from scratch with separate task heads (exposes shortcut cheating and ~0% Tier 3 transfer).
- Learning methods on the same tiny CNN backbone:
  - `aug_wd`: Heavy spatial/color/background augmentation + strong weight decay.
  - `supcon_focus`: Supervised contrastive representation loss + foreground-consistency regularization.
- `unified_proto`: Shared vision encoder + foreground-attention pooling + mental-map prototype "bubbles" with distance-based Tier 2 novelty gates + shared concept/attribute embeddings + modular task heads designed to pass Tier 2 and Tier 3.
