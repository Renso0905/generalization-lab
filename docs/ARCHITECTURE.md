# Generalization Lab — Architecture

## High-Level Shape

`generalization-lab` is a hybrid mini-factory governed by `Renso0905/ai-factory`:

```text
engine/   (Python 3.11 + PyTorch)  --writes JSON + PNGs-->  public/runs/  <--reads--  src/ (Vite + React + TS)
```

Domain logic is strictly separated from UI rendering:
- `engine/` has zero web/UI dependencies and can run headlessly via CLI or `pytest`.
- `src/lib/` contains pure TypeScript analytics and schema parsing (enforced free of React imports by `factory.config.json`).
- `src/components/` renders the interactive comparison dashboard and Grad-CAM cheating inspector.

## Engine Layers (`engine/`)

1. **Concept Registry (`engine/concepts.py`):**
   - Single source of truth for the 5 disjoint training domains, Tier 2 held-out novel concepts, shared concept/attribute vocabulary (identity, color, shape), and verified zero-overlap invariants.
2. **Curated Asset & Mask Loader (`engine/assets.py`):**
   - Loads RGBA cutouts or image + mask pairs from a local directory (`--assets-dir`), splitting exemplars into `train` vs. `unseen` exemplars per concept.
   - Provides a deterministic multi-exemplar cutout generator (`demo` mode) so tests and smoke runs are 100% reproducible without network access.
3. **Scene Compositor (`engine/compositor.py`):**
   - Composites target cutouts and distractors onto textured backgrounds or doors at standardized `96x96` RGB resolution while producing exact `96x96` binary masks for:
     - `target_mask`: object pixels (or **lock-only** pixels for Mand).
     - `confounder_mask`: background pixels (or **door-only** pixels for Mand).
   - Supports configurable shortcut correlation strength during training (`shortcut_prob`, default `1.0` to expose overselectivity cleanly) and explicit shortcut swaps + trap distractors in Tier 1.
4. **Tasks & Evaluation Suites (`engine/tasks/`, `engine/suites.py`):**
   - Uniform episode dataclasses across Tact, Listener, Mand, VP-MTS Tracking (`T=4` frames), and VP-MTS Matching.
   - Generates Clean, Tier 1 (Shortcut Traps), Tier 2 (Novelty / OOD), and Tier 3 (4 zero-shot cross-task transfer pairings) splits strictly isolated from training.
5. **Models & Training Methods (`engine/models/`, `engine/methods/`):**
   - `LabModel` protocol: exposes `predict_tact`, `predict_listener`, `predict_mand`, `predict_tracking`, `predict_matching`, `novelty_score`, and `gradcam_target_layer()`.
   - `BaselineCNN`: tiny 3-block conv net with separate task-specific classification heads (zero shared concept map).
   - `UnifiedProtoNet`: shared lightweight encoder with learned foreground attention pooling, prototype "bubbles" `(center, radius)` in a shared L2-normalized embedding space bound to a shared concept/attribute memory, distance-based OOD gate for Tier 2, and modular relational heads (cosine matching, cross-frame spatial correlation for tracking, shared word/concept lookup for Tact <-> Listener, and attribute-conditioned lock-to-key binding for Mand).
   - Plug-in training recipes (`standard_ce`, `aug_wd`, `supcon_focus`) operate through a single trainer interface so methods can be compared apples-to-apples on identical backbones.
6. **Attribution, Focus Score & Profiling (`engine/eval/`):**
   - Computes Grad-CAM (with Input x Gradient fallback) and exact **Focus Score**:
     `sum(attribution * target_mask) / (sum(attribution) + eps)`.
   - Generates side-by-side PNG inspection strips (original stimulus, ground-truth target/lock mask overlay, model heatmap overlay) and writes a structured `run_summary.json` + `runs/index.json` manifest consumed by the web dashboard.
7. **Training Brackets & Pass/Fail Gates (`engine/brackets.py`, `brackets.json`):**
   - Loads user-editable training-shot brackets from `brackets.json` (or `--brackets-config`), enforces eligibility caps (`max_k_shots`, plus optional `max_params` and `max_epochs`), scores all 5 pass/fail gates with exact margins, ranks eligible contenders per bracket, and persists bracket standings inside `run_summary.json`.

## Interactive Dashboard (`src/`)

- Reads `public/runs/index.json` and individual `run_summary.json` bundles (including an embedded fallback sample report so the UI builds, tests, and renders cleanly before the first local run).
- Four core workspaces:
  1. **Scoreboard & Tier Gaps:** Side-by-side comparison of Clean, Tier 1, Tier 2, Tier 3 accuracies, Generalization Gap, Trap Capture Rate, and mean Focus Score.
  2. **Training Brackets:** Division-by-division weight-class standings showing each bracket's `k`-shot cap, required thresholds, winner/unclaimed verdict, and per-gate PASS/FAIL margins.
  3. **Cheating Heatmap Inspector:** Filterable gallery of original stimuli, exact target/lock masks, and Grad-CAM heatmaps sorted by lowest Focus Score ("Worst Shortcut Cheats") or trap failures.
  4. **Efficiency Lab:** Information Efficiency curves (`k = 1, 2, 5, 10` shots) and Processing Efficiency comparison (parameters, training time, inference latency).

## Extension Hook for Phase 2 ("The Researcher")

Any future hypernetwork or automated model generator only needs to materialize a `LabModel`-compatible module and register its builder in `engine/models/__init__.py`. The evaluator, Focus Score pipeline, Tier 1–3 suites, and dashboard require zero changes.
