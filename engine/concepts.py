"""Disjoint concept registry and attribute vocabulary for Tasks 1-5 (Perceptual) and 6-7 (Relational RFT)."""

from __future__ import annotations

from dataclasses import dataclass

PERCEPTUAL_TASKS: tuple[str, ...] = (
    "tact",
    "listener",
    "mand",
    "tracking",
    "matching",
)

RELATIONAL_TASKS: tuple[str, ...] = (
    "mutual",
    "combinatorial",
)

TASK_NAMES: tuple[str, ...] = PERCEPTUAL_TASKS + RELATIONAL_TASKS


@dataclass(frozen=True)
class ConceptSpec:
    """Metadata for a single visual concept."""

    concept_id: str
    display_name: str
    domain: str
    home_task: str
    is_novel: bool
    train_confounder: str
    color: str
    shape: str
    key_label: str | None = None


CONCEPT_SPECS: tuple[ConceptSpec, ...] = (
    # Task 1: Tact — Everyday objects (disjoint)
    ConceptSpec("fork", "Fork", "everyday_objects", "tact", False, "kitchen_tile", "silver", "elongated"),
    ConceptSpec("cup", "Cup", "everyday_objects", "tact", False, "wood_table", "ceramic_red", "cylinder"),
    ConceptSpec("book", "Book", "everyday_objects", "tact", False, "library_shelf", "navy", "rectangle"),
    ConceptSpec("shoe", "Shoe", "everyday_objects", "tact", False, "hallway_mat", "tan", "curved"),
    ConceptSpec("umbrella", "Umbrella", "everyday_objects", "tact", True, "rain_slate", "teal", "canopy"),
    ConceptSpec("clock", "Clock", "everyday_objects", "tact", True, "plaster_wall", "brass", "circle"),
    # Task 2: Listener — Animals (disjoint)
    ConceptSpec("cat", "Cat", "animals", "listener", False, "living_carpet", "orange", "feline"),
    ConceptSpec("dog", "Dog", "animals", "listener", False, "meadow_grass", "brown", "canine"),
    ConceptSpec("bird", "Bird", "animals", "listener", False, "sky_clouds", "sky_blue", "winged"),
    ConceptSpec("fish", "Fish", "animals", "listener", False, "coral_water", "gold", "fin"),
    ConceptSpec("elephant", "Elephant", "animals", "listener", True, "savanna_sand", "grey", "large_mammal"),
    ConceptSpec("turtle", "Turtle", "animals", "listener", True, "pond_moss", "green", "shelled"),
    # Task 3: Mand — Locks on doors (disjoint)
    ConceptSpec("silver_lock", "Silver Lock", "locks", "mand", False, "door_brown", "silver", "padlock", "silver_key"),
    ConceptSpec("gold_lock", "Gold Lock", "locks", "mand", False, "door_white", "gold", "padlock", "gold_key"),
    ConceptSpec("red_lock", "Red Lock", "locks", "mand", False, "door_steel", "red", "padlock", "red_key"),
    ConceptSpec("blue_lock", "Blue Lock", "locks", "mand", False, "door_oak", "blue", "padlock", "blue_key"),
    ConceptSpec(
        "purple_lock", "Purple Lock", "locks", "mand", True, "door_charcoal", "purple", "padlock", "purple_key"
    ),
    # Task 4: VP-MTS Tracking — Basic shapes (disjoint)
    ConceptSpec("circle", "Circle", "shapes", "tracking", False, "arena_sand", "red", "circle"),
    ConceptSpec("square", "Square", "shapes", "tracking", False, "arena_mint", "blue", "square"),
    ConceptSpec("triangle", "Triangle", "shapes", "tracking", False, "arena_ochre", "gold", "triangle"),
    ConceptSpec("star", "Star", "shapes", "tracking", False, "arena_slate", "silver", "star"),
    ConceptSpec("hexagon", "Hexagon", "shapes", "tracking", True, "arena_plum", "purple", "hexagon"),
    # Task 5: VP-MTS Matching — Vehicles (disjoint)
    ConceptSpec("car", "Car", "vehicles", "matching", False, "asphalt_road", "red", "sedan"),
    ConceptSpec("truck", "Truck", "vehicles", "matching", False, "gravel_yard", "blue", "box_truck"),
    ConceptSpec("plane", "Plane", "vehicles", "matching", False, "runway_sky", "silver", "aircraft"),
    ConceptSpec("boat", "Boat", "vehicles", "matching", False, "harbor_waves", "gold", "hull"),
    ConceptSpec("train", "Train", "vehicles", "matching", True, "rail_ballast", "green", "locomotive"),
    ConceptSpec("bicycle", "Bicycle", "vehicles", "matching", True, "brick_path", "orange", "two_wheel"),
    # Task 6: Mutual Entailment — Visual Letter Cards (disjoint; Option A MET + held-out one-way pairs)
    ConceptSpec("letter_a", "Letter A", "letters", "mutual", False, "kitchen_tile", "navy", "glyph"),
    ConceptSpec("letter_b", "Letter B", "letters", "mutual", False, "kitchen_tile", "teal", "glyph"),
    ConceptSpec("letter_c", "Letter C", "letters", "mutual", False, "meadow_grass", "ceramic_red", "glyph"),
    ConceptSpec("letter_d", "Letter D", "letters", "mutual", False, "meadow_grass", "orange", "glyph"),
    ConceptSpec("letter_e", "Letter E", "letters", "mutual", False, "sky_clouds", "green", "glyph"),
    ConceptSpec("letter_f", "Letter F", "letters", "mutual", False, "sky_clouds", "brown", "glyph"),
    ConceptSpec("letter_g", "Letter G", "letters", "mutual", False, "harbor_waves", "purple", "glyph"),
    ConceptSpec("letter_h", "Letter H", "letters", "mutual", False, "harbor_waves", "brass", "glyph"),
    ConceptSpec("letter_z", "Letter Z", "letters", "mutual", True, "rain_slate", "grey", "glyph"),
    # Task 7: Combinatorial Entailment — Visual Number Cards (disjoint; Option A MET + held-out chains)
    ConceptSpec("num_1", "Number 1", "numbers", "combinatorial", False, "wood_table", "red", "digit"),
    ConceptSpec("num_2", "Number 2", "numbers", "combinatorial", False, "wood_table", "blue", "digit"),
    ConceptSpec("num_3", "Number 3", "numbers", "combinatorial", False, "wood_table", "gold", "digit"),
    ConceptSpec("num_4", "Number 4", "numbers", "combinatorial", False, "living_carpet", "teal", "digit"),
    ConceptSpec("num_5", "Number 5", "numbers", "combinatorial", False, "living_carpet", "orange", "digit"),
    ConceptSpec("num_6", "Number 6", "numbers", "combinatorial", False, "living_carpet", "navy", "digit"),
    ConceptSpec("num_7", "Number 7", "numbers", "combinatorial", False, "asphalt_road", "green", "digit"),
    ConceptSpec("num_8", "Number 8", "numbers", "combinatorial", False, "asphalt_road", "purple", "digit"),
    ConceptSpec("num_9", "Number 9", "numbers", "combinatorial", False, "asphalt_road", "brass", "digit"),
    ConceptSpec("num_0", "Number 0", "numbers", "combinatorial", True, "plaster_wall", "grey", "digit"),
)

# Task 6 (Mutual Entailment — Letters) relations:
# MET pairs are trained in BOTH directions so any architecture can learn the symmetry frame.
MUTUAL_MET_PAIRS: tuple[tuple[str, str], ...] = (
    ("letter_a", "letter_b"),
    ("letter_e", "letter_f"),
)
# Held-out pairs are trained ONLY forward (X -> Y), then tested backwards (Y = ? -> X) in Tier 1!
MUTUAL_ONEWAY_PAIRS: tuple[tuple[str, str], ...] = (
    ("letter_c", "letter_d"),
    ("letter_g", "letter_h"),
)

# Task 7 (Combinatorial Entailment — Numbers) chains:
# MET triangle is trained on ALL 3 links (1<->2, 2<->3, 3<->1) to teach transitivity + equivalence.
COMBINATORIAL_MET_CHAINS: tuple[tuple[str, str, str], ...] = (("num_1", "num_2", "num_3"),)
# Held-out chains train ONLY adjacent forward links (X->Y, Y->Z), then test derived C=A (Z=?->X) in Tier 1!
COMBINATORIAL_ONEWAY_CHAINS: tuple[tuple[str, str, str], ...] = (
    ("num_4", "num_5", "num_6"),
    ("num_7", "num_8", "num_9"),
)

CONCEPTS_BY_ID: dict[str, ConceptSpec] = {spec.concept_id: spec for spec in CONCEPT_SPECS}
ALL_CONCEPT_IDS: tuple[str, ...] = tuple(spec.concept_id for spec in CONCEPT_SPECS)
CONCEPT_TO_INDEX: dict[str, int] = {cid: idx for idx, cid in enumerate(ALL_CONCEPT_IDS)}

# Structured shared attributes used for Tier 3 Cross-Task -> Mand transfer
COLOR_VOCAB: tuple[str, ...] = (
    "silver",
    "gold",
    "red",
    "blue",
    "purple",
    "ceramic_red",
    "navy",
    "tan",
    "teal",
    "brass",
    "orange",
    "brown",
    "sky_blue",
    "grey",
    "green",
)
COLOR_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(COLOR_VOCAB)}

SHAPE_VOCAB: tuple[str, ...] = (
    "circle",
    "square",
    "triangle",
    "star",
    "hexagon",
    "padlock",
    "elongated",
    "cylinder",
    "rectangle",
    "curved",
    "canopy",
    "feline",
    "canine",
    "winged",
    "fin",
    "large_mammal",
    "shelled",
    "sedan",
    "box_truck",
    "aircraft",
    "hull",
    "locomotive",
    "two_wheel",
    "glyph",
    "digit",
)
SHAPE_TO_INDEX: dict[str, int] = {s: i for i, s in enumerate(SHAPE_VOCAB)}

# Maps shared colors learned in other tasks (e.g., Tracking shapes or Matching vehicles) to Mand keys
COLOR_TO_MAND_CONCEPT: dict[str, str] = {
    "silver": "silver_lock",
    "gold": "gold_lock",
    "red": "red_lock",
    "blue": "blue_lock",
}


def train_concepts_for_task(task: str) -> tuple[ConceptSpec, ...]:
    """Return the dedicated non-novel training concepts for a task."""
    return tuple(s for s in CONCEPT_SPECS if s.home_task == task and not s.is_novel)


def novel_concepts_for_task(task: str) -> tuple[ConceptSpec, ...]:
    """Return the held-out Tier 2 novel concepts for a task."""
    return tuple(s for s in CONCEPT_SPECS if s.home_task == task and s.is_novel)


def train_concept_ids_for_task(task: str) -> tuple[str, ...]:
    return tuple(s.concept_id for s in train_concepts_for_task(task))


def novel_concept_ids_for_task(task: str) -> tuple[str, ...]:
    return tuple(s.concept_id for s in novel_concepts_for_task(task))


def assert_disjoint_training_stimuli() -> None:
    """Verify zero concept overlap across all 7 training tasks and between train and novel sets."""
    seen_train: set[str] = set()
    seen_novel: set[str] = set()
    for task in TASK_NAMES:
        t_ids = set(train_concept_ids_for_task(task))
        n_ids = set(novel_concept_ids_for_task(task))
        if not t_ids:
            raise AssertionError(f"Task '{task}' has no training concepts.")
        if not n_ids:
            raise AssertionError(f"Task '{task}' has no Tier 2 novel concepts.")
        if t_ids & n_ids:
            raise AssertionError(f"Task '{task}' overlaps train and novel concepts: {t_ids & n_ids}")
        if seen_train & t_ids:
            raise AssertionError(f"Training concepts overlap across tasks: {seen_train & t_ids}")
        seen_train |= t_ids
        seen_novel |= n_ids
    if seen_train & seen_novel:
        raise AssertionError(f"Global train/novel overlap: {seen_train & seen_novel}")
