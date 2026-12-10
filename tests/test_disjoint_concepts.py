"""Verify strict disjointness of training stimuli across all 5 VB-MAPP tasks."""

from engine.concepts import (
    CONCEPTS_BY_ID,
    TASK_NAMES,
    assert_disjoint_training_stimuli,
    novel_concept_ids_for_task,
    train_concept_ids_for_task,
)


def test_disjoint_training_stimuli_invariant() -> None:
    assert_disjoint_training_stimuli()
    all_train = [set(train_concept_ids_for_task(t)) for t in TASK_NAMES]
    for i in range(len(all_train)):
        for j in range(i + 1, len(all_train)):
            assert all_train[i].isdisjoint(all_train[j]), (
                f"Tasks {TASK_NAMES[i]} and {TASK_NAMES[j]} overlap on {all_train[i] & all_train[j]}"
            )


def test_every_task_has_novel_tier2_concepts() -> None:
    for task in TASK_NAMES:
        novel = novel_concept_ids_for_task(task)
        train = train_concept_ids_for_task(task)
        assert len(train) == 4
        assert len(novel) >= 1
        for cid in novel:
            assert CONCEPTS_BY_ID[cid].is_novel is True
