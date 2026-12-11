"""Verify all 5 tasks and Clean / Tier 1 / Tier 2 / Tier 3 suite contracts."""

from engine.assets import build_demo_library
from engine.concepts import novel_concept_ids_for_task, train_concept_ids_for_task
from engine.suites import build_evaluation_suites, build_training_bundle


def test_training_bundle_respects_k_shots_and_disjoint_concepts() -> None:
    lib = build_demo_library()
    bundle = build_training_bundle(lib, k_shots=2, image_size=96, sequence_len=4, seed=42)

    assert len(bundle.tact) == 8
    assert len(bundle.listener) == 8
    assert len(bundle.mand) == 8
    assert len(bundle.tracking) == 8
    assert len(bundle.matching) == 8

    assert set(e.concept_id for e in bundle.tact) == set(train_concept_ids_for_task("tact"))
    assert set(e.query_concept_id for e in bundle.listener) == set(train_concept_ids_for_task("listener"))
    assert set(e.concept_id for e in bundle.mand) == set(train_concept_ids_for_task("mand"))
    assert set(e.concept_id for e in bundle.tracking) == set(train_concept_ids_for_task("tracking"))
    assert set(e.sample_concept_id for e in bundle.matching) == set(train_concept_ids_for_task("matching"))


def test_tier3_cross_task_transfer_uses_cross_domain_stimuli() -> None:
    lib = build_demo_library()
    suites = build_evaluation_suites(lib, episodes_per_split=8, image_size=96, sequence_len=4, seed=99)

    tact_set = set(train_concept_ids_for_task("tact"))
    listener_set = set(train_concept_ids_for_task("listener"))
    mand_set = set(train_concept_ids_for_task("mand"))
    track_set = set(train_concept_ids_for_task("tracking"))

    # Tact -> Matching uses everyday objects in Matching
    assert {e.sample_concept_id for e in suites.tier3_tact_to_matching}.issubset(tact_set)
    # Tact -> Listener uses everyday objects in Listener
    assert {e.query_concept_id for e in suites.tier3_tact_to_listener}.issubset(tact_set)
    # Listener -> Tact uses animals in Tact
    assert {e.concept_id for e in suites.tier3_listener_to_tact}.issubset(listener_set)
    # Any -> Tracking never uses basic shapes trained in Tracking
    assert {e.concept_id for e in suites.tier3_any_to_tracking}.isdisjoint(track_set)
    # Cross -> Mand never uses padlocks trained in Mand, yet maps to valid key indices 0..3
    assert {e.concept_id for e in suites.tier3_cross_to_mand}.isdisjoint(mand_set)
    assert all(0 <= e.key_index < 4 for e in suites.tier3_cross_to_mand)

    # Tasks 6 & 7: Mutual Entailment (Letters) and Combinatorial Entailment (Numbers)
    # Tier 1 Mutual tests ONLY reversed held-out pairs (D->C, H->G) with exact sample_bg trap distractors
    mutual_t1_pairs = {(e.sample_concept_id, e.target_concept_id) for e in suites.tier1_mutual}
    assert mutual_t1_pairs == {("letter_d", "letter_c"), ("letter_h", "letter_g")}
    for e in suites.tier1_mutual:
        assert e.trap_index is not None and e.trap_index != e.target_index
        assert e.choice_confounders[e.trap_index] == e.sample_confounder
        assert e.choice_confounders[e.target_index] != e.sample_confounder

    # Tier 1 Combinatorial tests ONLY derived C=A jumps (6->4, 9->7) with exact sample_bg trap distractors
    comb_t1_pairs = {(e.sample_concept_id, e.target_concept_id) for e in suites.tier1_combinatorial}
    assert comb_t1_pairs == {("num_6", "num_4"), ("num_9", "num_7")}
    for e in suites.tier1_combinatorial:
        assert e.trap_index is not None and e.trap_index != e.target_index
        assert e.choice_confounders[e.trap_index] == e.sample_confounder
        assert e.choice_confounders[e.target_index] != e.sample_confounder

    # Tier 2 novelty for Tasks 6 & 7 uses unpaired Z and 0
    assert {e.sample_concept_id for e in suites.tier2_mutual} == {"letter_z"}
    assert {e.sample_concept_id for e in suites.tier2_combinatorial} == {"num_0"}

    # Tier 3 relational cross-task: reverse 1-hop on numbers + matching on letters
    assert {e.sample_concept_id for e in suites.tier3_numbers_to_mutual}.issubset(
        set(train_concept_ids_for_task("combinatorial"))
    )
    assert {e.sample_concept_id for e in suites.tier3_letters_to_matching}.issubset(
        set(train_concept_ids_for_task("mutual"))
    )

    # Tier 2 Listener & Matching must be visually truthful and free of symbol-lookup shortcuts:
    # - Tier 2 Listener queries a KNOWN concept while omitting it from choices (mixing novel + distractors)
    listener_novel = set(novel_concept_ids_for_task("listener"))
    for ep in suites.tier2_listener:
        assert ep.query_concept_id in listener_set
        assert ep.query_concept_id not in ep.choice_concepts
        assert any(c in listener_novel for c in ep.choice_concepts)
        assert ep.target_index == -1

    # - Tier 2 Matching presents a novel sample with 3 known distractors (sample is NOT in choices)
    matching_novel = set(novel_concept_ids_for_task("matching"))
    matching_train = set(train_concept_ids_for_task("matching"))
    for ep in suites.tier2_matching:
        assert ep.sample_concept_id in matching_novel
        assert ep.sample_concept_id not in ep.choice_concepts
        assert set(ep.choice_concepts).issubset(matching_train)
        assert ep.target_index == -1
