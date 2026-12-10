"""Disjoint concept registry and attribute vocabulary for the 5 VB-MAPP tasks."""

from __future__ import annotations

from dataclasses import dataclass

TASK_NAMES: tuple[str, ...] = (
    "tact",
    "listener",
    "mand",
    "tracking",
    "matching",
)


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
)

CONCEPTS_BY_ID: dict[str, ConceptSpec] = {spec.concept_id: spec for spec in CONCEPT_SPECS}
ALL_CONCEPT_IDS: tuple[str, ...] = tuple(spec.concept_id for spec in CONCEPT_SPECS)
CONCEPT_TO_INDEX: dict[str, int] = {cid: idx for idx, cid in enumerate(ALL_CONCEPT_IDS)}

# Structured shared attributes used for Tier 3 Tact/Matching/Tracking -> Mand transfer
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
    """Verify zero concept overlap across the 5 training tasks and between train and novel sets."""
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
