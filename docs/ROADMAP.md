# Generalization Lab — Curriculum & Phase 2 Roadmap

## Guiding Principle: Freeze Level 1, Hold Out Levels 2–3

To test whether **Phase 2 ("The Researcher")** builds genuinely generalizable learning systems rather than overfitting to one fixed task suite, the benchmark progresses in **three discrete VB-MAPP + PEAK curriculum levels**:

- **Level 1 is frozen now** as the active proving ground for Phase 2 (`assets/curated`, `brackets.json` v3, `lab-v4` baseline).
- **Levels 2 and 3 remain held out (unimplemented)** until Phase 2 beats Level 1. Once the Researcher claims Level 1 brackets, introducing Level 2 and Level 3 becomes a true out-of-distribution test of the *Researcher itself*.

Across every level, the Lab preserves the same scientific invariants:
1. **Strictly disjoint training stimuli** per task (`assert_disjoint_training_stimuli()`).
2. **Deliberate training confounders** exposed in Tier 1 (shortcut swaps + trap distractors) and measured via HiResCAM Focus Score.
3. **Explicit novelty boundaries** in Tier 2 (`"unknown"` / abstention on untrained concepts or missing targets).
4. **Zero-shot emergent transfer** in Tier 3 (cross-task or cross-frame transfer never trained directly).
5. **Model-agnostic evaluation**: the benchmark never inspects or branches on internal model classes.

---

## Level 1 — Foundation Operants + PEAK-E Coordination (Active & Frozen)

**Status:** Implemented and calibrated (`lab-v4`, `brackets.json` v3).  
**Behavioral Basis:** VB-MAPP Levels 1–2 core perceptual operants + PEAK-Equivalence (coordination / stimulus equivalence via Option A Multiple Exemplar Training).

### Tasks (7 Disjoint Domains)
1. **Tact (Labeling)** — everyday objects (`fork`, `cup`, `book`, `shoe`); confounder: dedicated background per object.
2. **Listener (3-Choice Array)** — animals (`cat`, `dog`, `bird`, `fish`); confounder: dedicated background per animal.
3. **Mand (Door & Lock -> Key)** — lock colors/styles (`silver`, `gold`, `red`, `blue`); confounder: dedicated door color/style per lock.
4. **VP-MTS Tracking (4-Frame Sequence)** — shapes (`circle`, `square`, `triangle`, `star`); moving target with static distractors.
5. **VP-MTS Matching (3-Choice Array)** — vehicles (`car`, `truck`, `plane`, `boat`); confounder: shared sample/target background.
6. **Mutual Entailment (PEAK-E Symmetry)** — letters (`A–H`, novel `Z`); trains bidirectional exemplars (`A<->B`, `E<->F`) and unidirectional pairs (`C->D`, `G->H`), tests derived reverse (`D->C`, `H->G`).
7. **Combinatorial Entailment (PEAK-E Transitivity + Equivalence)** — numbers (`1–9`, novel `0`); trains complete triangle (`1<->2<->3`) and chains (`4->5->6`, `7->8->9`), tests derived `C->A` (`6->4`, `9->7`).

### Evaluation Tiers & Dual-Cap Brackets (`brackets.json` v3)
- **Tier 1 (Shortcut Traps):** Swapped backgrounds/doors, unseen exemplars, and shortcut trap distractors.
- **Tier 2 (Novelty / Boundaries):** Held-out untrained concepts (and absent targets in Listener/Matching) requiring `"unknown"` abstention.
- **Tier 3 (Zero-Shot Cross-Task Transfer):** `tact->matching`, `tact<->listener`, `any->tracking`, `tact/matching->mand`, plus `numbers->mutual`.
- **Graduation Gates (all 3 brackets):** Every task `>= 80%` on Tier 1 and Tier 2, Tier 3 macro `>= 65%`, mean Focus Score `>= 20%`, Generalization Gap `<= 30%`.
- **Weight Classes:**
  - **Lightweight:** `k <= 2` shots, `<= 15` epochs
  - **Middleweight:** `k <= 5` shots, `<= 35` epochs
  - **Heavyweight:** `k <= 10` shots, `<= 70` epochs

### Baseline Bottlenecks to Solve on Level 1 (`lab-v4` on `assets/curated`)
Best Phase 1 baseline (`unified_proto` + `supcon_focus` at Heavyweight `k=10, e=70`, **0/3 brackets claimed**):
- **Shortcut resistance (Tier 1 macro `38.4%`, Trap Capture `62.3%`):** Foreground perception still collapses onto correlated backgrounds/doors (`tact 18.8%`, `listener 18.8%`, `mand 22.5%`, `matching 25.0%`).
- **Tiny-target localization (`mand` Focus `7.5%`):** Model attends to the door rather than the small lock region.
- **Derived equivalence under swaps:** `tier1_mutual 38.8%`, `tier1_combinatorial 48.8%`, `numbers->mutual 25.0%`.
- **Per-task Tier 2 abstention (`54.4%–76.9%` across tasks):** Needs calibrated `>= 80%` novelty boundaries on every task simultaneously without shortcuts.
- **Zero-shot transfer (`tier3` macro `39.6%`):** `any->tracking` is strong (`97.5%`), but cross-domain semantic/relational transfer lags.

---

## Level 2 — Compositional Semantics, Non-Arbitrary Relations & Function Transfer (Held Out)

**Status:** Planned / Held out until Phase 2 claims Level 1.  
**Behavioral Basis:** VB-MAPP Levels 2–3 + PEAK-Generalization (PEAK-G) & early PEAK-Transformation (PEAK-T).

### Target Operants & Relational Frames
1. **LRFFC (Listener Responding by Feature, Function, and Class — VB-MAPP L2–3):**
   - Select the target from a 3-choice visual array given a **feature** (*"has wings"*), **function** (*"used for eating"*), or **class** (*"furniture / vehicle"*) rather than its exact label.
   - *Tests:* Compositional attribute/semantic grounding rather than memorized 1-to-1 class labels.
2. **Non-Arbitrary Comparison (PEAK-G / Early PEAK-T):**
   - Visual relational judgments (`bigger` / `smaller`, `more` / `fewer`, `taller` / `shorter`) applied across unseen objects, backgrounds, and absolute scales.
   - *Tests:* Relational invariance over physical stimulus dimensions (e.g., a medium object is "bigger" next to a small one and "smaller" next to a large one).
3. **Explicit Same / Different Framing (PEAK-E / PEAK-T):**
   - Judge whether two stimuli are `same` or `different` along a cued dimension (identity, color, or shape), including swapped confounders and `"unknown"` out-of-distribution probes.
   - *Tests:* Abstract relational comparison decoupled from forced-choice elimination.
4. **Transformation of Stimulus Function (PEAK-T Core Bridge):**
   - Combine an arbitrary equivalence relation with an operant function: train `A <-> B` in Equivalence and `A -> Key_1` in Mand (or an avoidance/selection rule), then test zero-shot `B -> Key_1` without ever training `B` in Mand.
   - *Tests:* Whether derived relational links actually propagate behavioral/action functions across tasks rather than staying trapped inside a matching head.

---

## Level 3 — Arbitrary Relational Frames & Perspective-Taking (Held Out)

**Status:** Planned / Held out until Phase 2 generalizes to Level 2.  
**Behavioral Basis:** VB-MAPP Level 3 advanced verbal/social operants + PEAK-Transformation (PEAK-T) arbitrary relational frames (Relational Frame Theory).

### Target Relational Frames
1. **Arbitrary Comparison (`More-Than` / `Less-Than`):**
   - Train ordered pairs (`A > B`, `B > C`) over arbitrary visual tokens with **no** physical size/count cue (and even conflicting physical size as a Tier 1 shortcut trap).
   - *Zero-shot test:* Derived inverse (`B < A`), transitive comparison (`A > C`, `C < A`), and selecting the highest/lowest-value token in an array.
2. **Arbitrary Opposition & Reversed Function Transformation:**
   - Train `A opposite B` and `B opposite C` on arbitrary tokens.
   - *Zero-shot test:* Derived combinatorial coordination (`A same C`) and **reversed Mand/action function** (if `A -> Key_Left`, derive `B -> Key_Right` and `C -> Key_Left`).
3. **Hierarchical Framing (Class Inclusion / Part-Of):**
   - Train multi-level containment relations (`X contains Y`, `Y contains Z`) and test downward property inheritance and upward category membership without direct co-occurrence.
4. **Deictic Framing / Perspective-Taking (`I/You`, `Here/There`, `Now/Then`):**
   - Agent- and location-relative visual reasoning (e.g., two viewpoints in a scene; *"What is at `Here` for `You` if `I` and `You` switch places?"*), tested zero-shot on reversed perspectives and novel objects.

---

## Immediate Next Milestone: Phase 2 ("The Researcher") on Level 1

1. Keep Level 1 (`assets/curated`, `brackets.json` v3) completely fixed.
2. Build **Phase 2 ("The Researcher")** as a plug-in candidate generator/optimizer that interacts with the Lab exclusively through the `LabModel` contract and structured Lab diagnostics (per-task Tier 1/2/3 scores, Trap Capture Rate, Focus Score, and parameter/epoch budgets).
3. Target bracket progression on Level 1:
   - First claim **Heavyweight** (`k <= 10, epochs <= 70`),
   - Then compress to **Middleweight** (`k <= 5, epochs <= 35`),
   - Then push to **Lightweight** (`k <= 2, epochs <= 15`).
4. Only after Level 1 is decisively beaten, unfreeze and build **Level 2** as a held-out evaluation of the Researcher.
