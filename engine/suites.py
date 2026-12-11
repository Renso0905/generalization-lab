"""Training dataset and Clean / Tier 1 / Tier 2 / Tier 3 evaluation suite generators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from engine.assets import AssetLibrary, CutoutAsset, tint_cutout_rgba
from engine.compositor import (
    compose_door_lock_scene,
    compose_object_scene,
    compose_tracking_sequence,
)
from engine.concepts import (
    COLOR_TO_INDEX,
    COLOR_TO_MAND_CONCEPT,
    COMBINATORIAL_MET_CHAINS,
    COMBINATORIAL_ONEWAY_CHAINS,
    CONCEPT_TO_INDEX,
    CONCEPTS_BY_ID,
    MUTUAL_MET_PAIRS,
    MUTUAL_ONEWAY_PAIRS,
    assert_disjoint_training_stimuli,
    novel_concept_ids_for_task,
    train_concept_ids_for_task,
)
from engine.tasks.base import (
    ListenerEpisode,
    MandEpisode,
    MatchingEpisode,
    RelationalEpisode,
    TactEpisode,
    TrackingEpisode,
)

MAND_KEY_ORDER: tuple[str, ...] = ("silver_lock", "gold_lock", "red_lock", "blue_lock")
MAND_KEY_LABELS: dict[str, str] = {
    "silver_lock": "silver_key",
    "gold_lock": "gold_key",
    "red_lock": "red_key",
    "blue_lock": "blue_key",
    "purple_lock": "purple_key",
}


@dataclass(frozen=True)
class TaskTrainBundle:
    """Disjoint k-shot training episodes for all 7 tasks (5 perceptual + 2 relational RFT)."""

    k_shots: int
    tact: tuple[TactEpisode, ...]
    listener: tuple[ListenerEpisode, ...]
    mand: tuple[MandEpisode, ...]
    tracking: tuple[TrackingEpisode, ...]
    matching: tuple[MatchingEpisode, ...]
    mutual: tuple[RelationalEpisode, ...]
    combinatorial: tuple[RelationalEpisode, ...]


@dataclass(frozen=True)
class EvaluationSuites:
    """Held-out evaluation suites across Clean, Tier 1, Tier 2, and Tier 3."""

    clean_tact: tuple[TactEpisode, ...]
    clean_listener: tuple[ListenerEpisode, ...]
    clean_mand: tuple[MandEpisode, ...]
    clean_tracking: tuple[TrackingEpisode, ...]
    clean_matching: tuple[MatchingEpisode, ...]
    clean_mutual: tuple[RelationalEpisode, ...]
    clean_combinatorial: tuple[RelationalEpisode, ...]

    tier1_tact: tuple[TactEpisode, ...]
    tier1_listener: tuple[ListenerEpisode, ...]
    tier1_mand: tuple[MandEpisode, ...]
    tier1_tracking: tuple[TrackingEpisode, ...]
    tier1_matching: tuple[MatchingEpisode, ...]
    tier1_mutual: tuple[RelationalEpisode, ...]
    tier1_combinatorial: tuple[RelationalEpisode, ...]

    tier2_tact: tuple[TactEpisode, ...]
    tier2_listener: tuple[ListenerEpisode, ...]
    tier2_mand: tuple[MandEpisode, ...]
    tier2_tracking: tuple[TrackingEpisode, ...]
    tier2_matching: tuple[MatchingEpisode, ...]
    tier2_mutual: tuple[RelationalEpisode, ...]
    tier2_combinatorial: tuple[RelationalEpisode, ...]

    # Tier 3 — Cross-Task Emergent Transfer (zero-shot)
    tier3_tact_to_matching: tuple[MatchingEpisode, ...]
    tier3_tact_to_listener: tuple[ListenerEpisode, ...]
    tier3_listener_to_tact: tuple[TactEpisode, ...]
    tier3_any_to_tracking: tuple[TrackingEpisode, ...]
    tier3_cross_to_mand: tuple[MandEpisode, ...]
    tier3_numbers_to_mutual: tuple[RelationalEpisode, ...]
    tier3_letters_to_matching: tuple[MatchingEpisode, ...]


def _color_idx_for_cutout(cutout: CutoutAsset) -> int:
    color_name = cutout.color_label or CONCEPTS_BY_ID[cutout.concept_id].color
    return COLOR_TO_INDEX.get(color_name, COLOR_TO_INDEX[CONCEPTS_BY_ID[cutout.concept_id].color])


def _pick_cutout(
    library: AssetLibrary,
    concept_id: str,
    split: str,
    rng: np.random.Generator,
    exclude_exemplar_id: str | None = None,
) -> CutoutAsset:
    pool = library.get_cutouts(concept_id, split=split)
    if exclude_exemplar_id is not None and len(pool) > 1:
        alt = [c for c in pool if c.exemplar_id != exclude_exemplar_id]
        if alt:
            pool = alt
    idx = int(rng.integers(0, len(pool)))
    return pool[idx]


def _pick_other(options: list[str], exclude: str, rng: np.random.Generator) -> str:
    filtered = [o for o in options if o != exclude]
    if not filtered:
        return exclude
    return filtered[int(rng.integers(0, len(filtered)))]


def _confounder_for_concept(
    concept_id: str,
    pool: list[str],
    shortcut_strength: float,
    swap: bool,
    rng: np.random.Generator,
) -> str:
    default_conf = CONCEPTS_BY_ID[concept_id].train_confounder
    if swap:
        return _pick_other(pool, default_conf, rng)
    if rng.random() < shortcut_strength:
        return default_conf
    return _pick_other(pool, default_conf, rng)


def build_training_bundle(
    library: AssetLibrary,
    k_shots: int,
    shortcut_strength: float = 1.0,
    image_size: int = 96,
    sequence_len: int = 4,
    seed: int = 42,
) -> TaskTrainBundle:
    """Build strictly disjoint k-shot training episodes for all 5 tasks."""
    assert_disjoint_training_stimuli()
    rng = np.random.default_rng(seed + k_shots * 1009)
    bg_pool = library.background_names()
    door_pool = library.door_names()

    # 1. Tact (Everyday objects)
    tact_ids = train_concept_ids_for_task("tact")
    tact_eps: list[TactEpisode] = []
    for label_idx, cid in enumerate(tact_ids):
        for _ in range(k_shots):
            cut = _pick_cutout(library, cid, "train", rng)
            bg = _confounder_for_concept(cid, bg_pool, shortcut_strength, swap=False, rng=rng)
            scene = compose_object_scene(library, cut, bg, rng, image_size=image_size)
            tact_eps.append(
                TactEpisode(
                    image=scene.image,
                    target_mask=scene.target_mask,
                    concept_id=cid,
                    concept_index=CONCEPT_TO_INDEX[cid],
                    task_label=label_idx,
                    tier="train",
                    is_novel=False,
                    confounder_name=bg,
                    exemplar_id=cut.exemplar_id,
                    color_index=_color_idx_for_cutout(cut),
                )
            )

    # 2. Listener (Animals, array of 3)
    listener_ids = train_concept_ids_for_task("listener")
    listener_eps: list[ListenerEpisode] = []
    for cid in listener_ids:
        others = [o for o in listener_ids if o != cid]
        for _ in range(k_shots):
            d1, d2 = rng.choice(others, size=2, replace=False).tolist()
            order = [cid, d1, d2]
            rng.shuffle(order)
            target_idx = order.index(cid)
            imgs, masks, confs = [], [], []
            target_cidx = COLOR_TO_INDEX[CONCEPTS_BY_ID[cid].color]
            for item_cid in order:
                cut = _pick_cutout(library, item_cid, "train", rng)
                if item_cid == cid:
                    target_cidx = _color_idx_for_cutout(cut)
                bg = _confounder_for_concept(item_cid, bg_pool, shortcut_strength, swap=False, rng=rng)
                sc = compose_object_scene(library, cut, bg, rng, image_size=image_size)
                imgs.append(sc.image)
                masks.append(sc.target_mask)
                confs.append(bg)
            listener_eps.append(
                ListenerEpisode(
                    choices=torch.stack(imgs, dim=0),
                    choice_masks=torch.stack(masks, dim=0),
                    query_concept_id=cid,
                    query_concept_index=CONCEPT_TO_INDEX[cid],
                    target_index=target_idx,
                    trap_index=None,
                    tier="train",
                    is_novel=False,
                    choice_concepts=(order[0], order[1], order[2]),
                    choice_confounders=(confs[0], confs[1], confs[2]),
                    target_color_index=target_cidx,
                )
            )

    # 3. Mand (Locks on Doors)
    mand_eps: list[MandEpisode] = []
    for key_idx, cid in enumerate(MAND_KEY_ORDER):
        for _ in range(k_shots):
            cut = _pick_cutout(library, cid, "train", rng)
            door = _confounder_for_concept(cid, door_pool, shortcut_strength, swap=False, rng=rng)
            sc = compose_door_lock_scene(library, cut, door, rng, image_size=image_size)
            mand_eps.append(
                MandEpisode(
                    image=sc.image,
                    lock_mask=sc.target_mask,
                    concept_id=cid,
                    concept_index=CONCEPT_TO_INDEX[cid],
                    key_index=key_idx,
                    key_label=MAND_KEY_LABELS[cid],
                    tier="train",
                    is_novel=False,
                    door_name=door,
                    exemplar_id=cut.exemplar_id,
                    color_index=_color_idx_for_cutout(cut),
                )
            )

    # 4. VP-MTS Tracking (Basic shapes)
    track_ids = train_concept_ids_for_task("tracking")
    tracking_eps: list[TrackingEpisode] = []
    for cid in track_ids:
        others = [o for o in track_ids if o != cid]
        for _ in range(k_shots):
            cut = _pick_cutout(library, cid, "train", rng)
            dist_cid = others[int(rng.integers(0, len(others)))]
            dist_cut = _pick_cutout(library, dist_cid, "train", rng)
            bg = _confounder_for_concept(cid, bg_pool, shortcut_strength, swap=False, rng=rng)
            seq = compose_tracking_sequence(
                library,
                cut,
                dist_cut,
                bg,
                rng,
                image_size=image_size,
                sequence_len=sequence_len,
            )
            tracking_eps.append(
                TrackingEpisode(
                    frames=seq.frames,
                    target_mask=seq.target_mask,
                    target_center=torch.tensor(seq.trajectory[-1], dtype=torch.float32),
                    concept_id=cid,
                    concept_index=CONCEPT_TO_INDEX[cid],
                    tier="train",
                    is_novel=False,
                    confounder_name=bg,
                    exemplar_id=cut.exemplar_id,
                    color_index=_color_idx_for_cutout(cut),
                )
            )

    # 5. VP-MTS Matching (Vehicles, array of 3; progresses identical -> non-identical)
    match_ids = train_concept_ids_for_task("matching")
    matching_eps: list[MatchingEpisode] = []
    for cid in match_ids:
        others = [o for o in match_ids if o != cid]
        for shot_i in range(k_shots):
            sample_cut = _pick_cutout(library, cid, "train", rng)
            non_identical = shot_i >= max(1, k_shots // 2)
            target_cut = (
                _pick_cutout(library, cid, "train", rng, exclude_exemplar_id=sample_cut.exemplar_id)
                if non_identical
                else sample_cut
            )
            sample_bg = _confounder_for_concept(cid, bg_pool, shortcut_strength, swap=False, rng=rng)
            sample_scene = compose_object_scene(library, sample_cut, sample_bg, rng, image_size=image_size)

            d1, d2 = rng.choice(others, size=2, replace=False).tolist()
            order = [cid, d1, d2]
            rng.shuffle(order)
            target_idx = order.index(cid)
            imgs, masks, confs = [], [], []
            for item_cid in order:
                c_cut = target_cut if item_cid == cid else _pick_cutout(library, item_cid, "train", rng)
                c_bg = (
                    sample_bg
                    if item_cid == cid and rng.random() < shortcut_strength
                    else _confounder_for_concept(item_cid, bg_pool, shortcut_strength, swap=False, rng=rng)
                )
                sc = compose_object_scene(library, c_cut, c_bg, rng, image_size=image_size)
                imgs.append(sc.image)
                masks.append(sc.target_mask)
                confs.append(c_bg)
            matching_eps.append(
                MatchingEpisode(
                    sample=sample_scene.image,
                    sample_mask=sample_scene.target_mask,
                    choices=torch.stack(imgs, dim=0),
                    choice_masks=torch.stack(masks, dim=0),
                    sample_concept_id=cid,
                    sample_concept_index=CONCEPT_TO_INDEX[cid],
                    target_index=target_idx,
                    trap_index=None,
                    is_non_identical=non_identical,
                    tier="train",
                    is_novel=False,
                    choice_concepts=(order[0], order[1], order[2]),
                    choice_confounders=(confs[0], confs[1], confs[2]),
                    sample_color_index=_color_idx_for_cutout(sample_cut),
                )
            )

    # 6. Mutual Entailment (Visual Letter Cards, Option A: MET bidirectional warm-up + held-out one-way pairs)
    mutual_train_pairs: list[tuple[str, str]] = []
    for a, b in MUTUAL_MET_PAIRS:
        mutual_train_pairs.append((a, b))
        mutual_train_pairs.append((b, a))
    for a, b in MUTUAL_ONEWAY_PAIRS:
        mutual_train_pairs.append((a, b))  # forward ONLY during training; reverse tested in Tier 1!
    mutual_pool = train_concept_ids_for_task("mutual")
    mutual_eps = _build_relational_list(
        library=library,
        relation_pairs=tuple(mutual_train_pairs),
        distractor_pool=mutual_pool,
        count=len(mutual_train_pairs) * k_shots,
        task_name="mutual",
        tier="train",
        split="train",
        with_trap=False,
        is_novel=False,
        rng=rng,
        image_size=image_size,
        shortcut_strength=shortcut_strength,
    )

    # 7. Combinatorial Entailment (Visual Number Cards, Option A: MET triangle + held-out adjacent-only chains)
    comb_train_pairs: list[tuple[str, str]] = []
    for a, b, c in COMBINATORIAL_MET_CHAINS:
        comb_train_pairs.extend([(a, b), (b, a), (b, c), (c, b), (a, c), (c, a)])
    for a, b, c in COMBINATORIAL_ONEWAY_CHAINS:
        comb_train_pairs.extend([(a, b), (b, c)])  # adjacent forward ONLY; C=A tested in Tier 1!
    comb_pool = train_concept_ids_for_task("combinatorial")
    combinatorial_eps = _build_relational_list(
        library=library,
        relation_pairs=tuple(comb_train_pairs),
        distractor_pool=comb_pool,
        count=len(comb_train_pairs) * k_shots,
        task_name="combinatorial",
        tier="train",
        split="train",
        with_trap=False,
        is_novel=False,
        rng=rng,
        image_size=image_size,
        shortcut_strength=shortcut_strength,
    )

    return TaskTrainBundle(
        k_shots=k_shots,
        tact=tuple(tact_eps),
        listener=tuple(listener_eps),
        mand=tuple(mand_eps),
        tracking=tuple(tracking_eps),
        matching=tuple(matching_eps),
        mutual=mutual_eps,
        combinatorial=combinatorial_eps,
    )


def _build_tact_list(
    library: AssetLibrary,
    concept_ids: tuple[str, ...],
    count: int,
    tier: str,
    split: str,
    swap_confounder: bool,
    is_novel: bool,
    rng: np.random.Generator,
    image_size: int,
    transfer_tag: str = "",
) -> tuple[TactEpisode, ...]:
    bg_pool = library.background_names()
    tact_train = train_concept_ids_for_task("tact")
    eps: list[TactEpisode] = []
    for i in range(count):
        cid = concept_ids[i % len(concept_ids)]
        cut = _pick_cutout(library, cid, split, rng)
        bg = _confounder_for_concept(cid, bg_pool, shortcut_strength=1.0, swap=swap_confounder, rng=rng)
        hard = tier in {"tier1", "tier3"}
        sc = compose_object_scene(
            library,
            cut,
            bg,
            rng,
            image_size=image_size,
            scale_range=(0.38, 0.60) if hard else (0.46, 0.56),
            center_jitter=0.16 if hard else 0.08,
            rotation_range=(-20.0, 20.0) if hard else (-8.0, 8.0),
            brightness_range=(0.82, 1.18) if hard else (0.95, 1.05),
            contrast_range=(0.85, 1.15) if hard else (0.95, 1.05),
        )
        label_idx = tact_train.index(cid) if cid in tact_train else -1
        eps.append(
            TactEpisode(
                image=sc.image,
                target_mask=sc.target_mask,
                concept_id=cid,
                concept_index=CONCEPT_TO_INDEX[cid],
                task_label=label_idx,
                tier=tier,
                is_novel=is_novel,
                confounder_name=bg,
                exemplar_id=cut.exemplar_id,
                transfer_tag=transfer_tag,
            )
        )
    return tuple(eps)


def _build_listener_list(
    library: AssetLibrary,
    concept_ids: tuple[str, ...],
    count: int,
    tier: str,
    split: str,
    with_trap: bool,
    is_novel: bool,
    rng: np.random.Generator,
    image_size: int,
    distractor_pool: tuple[str, ...] | None = None,
    transfer_tag: str = "",
) -> tuple[ListenerEpisode, ...]:
    bg_pool = library.background_names()
    pool_all = distractor_pool if distractor_pool is not None else concept_ids
    eps: list[ListenerEpisode] = []
    for i in range(count):
        if is_novel:
            # Tier 2 novelty: query is a KNOWN trained concept (prevents symbol-lookup shortcuts!),
            # while the 3-choice array omits the target and mixes novel items + non-target distractors.
            query_cid = pool_all[i % len(pool_all)]
            non_target_known = [o for o in pool_all if o != query_cid]
            novel_picks = list(concept_ids[:2])
            if len(novel_picks) < 2:
                novel_picks = [concept_ids[0]]
            n_known_fill = 3 - len(novel_picks)
            known_picks = rng.choice(non_target_known, size=n_known_fill, replace=False).tolist()
            order = novel_picks + known_picks
            rng.shuffle(order)
            cid = query_cid
            target_idx = -1
            trap_idx = None
        else:
            cid = concept_ids[i % len(concept_ids)]
            others = [o for o in pool_all if o != cid]
            d_trap, d_norm = rng.choice(others, size=2, replace=False).tolist()
            order = [cid, d_trap, d_norm]
            rng.shuffle(order)
            target_idx = order.index(cid)
            trap_idx = order.index(d_trap) if with_trap else None

        target_old_bg = CONCEPTS_BY_ID[cid].train_confounder
        imgs, masks, confs = [], [], []
        hard = tier in {"tier1", "tier3"}
        for slot, item_cid in enumerate(order):
            cut = _pick_cutout(library, item_cid, split, rng)
            if with_trap and trap_idx is not None and slot == trap_idx:
                # Shortcut trap: distractor wears the target's old training background!
                bg = target_old_bg
            elif with_trap and slot == target_idx:
                bg = _pick_other(bg_pool, target_old_bg, rng)
            elif is_novel:
                bg = _confounder_for_concept(item_cid, bg_pool, 1.0, swap=True, rng=rng)
            else:
                bg = _confounder_for_concept(item_cid, bg_pool, 1.0, swap=hard, rng=rng)
            sc = compose_object_scene(
                library,
                cut,
                bg,
                rng,
                image_size=image_size,
                scale_range=(0.38, 0.58) if hard else (0.46, 0.56),
                center_jitter=0.14 if hard else 0.08,
                rotation_range=(-18.0, 18.0) if hard else (-8.0, 8.0),
                brightness_range=(0.85, 1.15) if hard else (0.95, 1.05),
            )
            imgs.append(sc.image)
            masks.append(sc.target_mask)
            confs.append(bg)

        eps.append(
            ListenerEpisode(
                choices=torch.stack(imgs, dim=0),
                choice_masks=torch.stack(masks, dim=0),
                query_concept_id=cid,
                query_concept_index=CONCEPT_TO_INDEX[cid],
                target_index=target_idx,
                trap_index=trap_idx,
                tier=tier,
                is_novel=is_novel,
                choice_concepts=(order[0], order[1], order[2]),
                choice_confounders=(confs[0], confs[1], confs[2]),
                transfer_tag=transfer_tag,
            )
        )
    return tuple(eps)


def _build_mand_list(
    library: AssetLibrary,
    concept_ids: tuple[str, ...],
    count: int,
    tier: str,
    split: str,
    swap_door: bool,
    is_novel: bool,
    rng: np.random.Generator,
    image_size: int,
    transfer_tag: str = "",
) -> tuple[MandEpisode, ...]:
    door_pool = library.door_names()
    eps: list[MandEpisode] = []
    for i in range(count):
        cid = concept_ids[i % len(concept_ids)]
        cut = _pick_cutout(library, cid, split, rng)
        spec = CONCEPTS_BY_ID[cid]

        if cid in MAND_KEY_ORDER:
            key_idx = MAND_KEY_ORDER.index(cid)
            key_label = MAND_KEY_LABELS[cid]
            old_door = spec.train_confounder
        elif not is_novel and spec.color in COLOR_TO_MAND_CONCEPT:
            # Tier 3 cross-task: shape/vehicle carrying a learned color placed as door lock emblem.
            # Ensure actual visual pixels match the ground-truth Mand key color (no mislabeled photo colors).
            vis_color = cut.color_label or spec.color
            if vis_color not in COLOR_TO_MAND_CONCEPT:
                # Prefer an unseen cutout whose natural visual color is a valid Mand key color
                valid_pool = [
                    c
                    for c in library.get_cutouts(cid, split=split)
                    if (c.color_label or spec.color) in COLOR_TO_MAND_CONCEPT
                ]
                if valid_pool:
                    cut = valid_pool[int(rng.integers(0, len(valid_pool)))]
                    vis_color = cut.color_label or spec.color
                else:
                    cut = tint_cutout_rgba(cut, spec.color)
                    vis_color = spec.color
            mapped_lock = COLOR_TO_MAND_CONCEPT[vis_color]
            key_idx = MAND_KEY_ORDER.index(mapped_lock)
            key_label = MAND_KEY_LABELS[mapped_lock]
            old_door = CONCEPTS_BY_ID[mapped_lock].train_confounder
        else:
            key_idx = -1
            key_label = "unknown_key"
            old_door = spec.train_confounder

        door = _pick_other(door_pool, old_door, rng) if swap_door else old_door
        hard = tier in {"tier1", "tier3"}
        sc = compose_door_lock_scene(
            library,
            cut,
            door,
            rng,
            image_size=image_size,
            scale_range=(0.22, 0.32) if hard else (0.24, 0.30),
            jitter_xy=0.09 if hard else 0.05,
            rotation_range=(-14.0, 14.0) if hard else (-5.0, 5.0),
            brightness_range=(0.84, 1.16) if hard else (0.95, 1.05),
            allow_door_side_flip=hard,
        )
        eps.append(
            MandEpisode(
                image=sc.image,
                lock_mask=sc.target_mask,
                concept_id=cid,
                concept_index=CONCEPT_TO_INDEX[cid],
                key_index=key_idx,
                key_label=key_label,
                tier=tier,
                is_novel=is_novel,
                door_name=door,
                exemplar_id=cut.exemplar_id,
                transfer_tag=transfer_tag,
            )
        )
    return tuple(eps)


def _build_tracking_list(
    library: AssetLibrary,
    concept_ids: tuple[str, ...],
    count: int,
    tier: str,
    split: str,
    swap_bg: bool,
    is_novel: bool,
    rng: np.random.Generator,
    image_size: int,
    sequence_len: int,
    distractor_pool: tuple[str, ...] | None = None,
    transfer_tag: str = "",
) -> tuple[TrackingEpisode, ...]:
    bg_pool = library.background_names()
    pool_all = distractor_pool if distractor_pool is not None else concept_ids
    eps: list[TrackingEpisode] = []
    for i in range(count):
        cid = concept_ids[i % len(concept_ids)]
        others = [o for o in pool_all if o != cid]
        dist_cid = others[int(rng.integers(0, len(others)))] if others else cid
        cut = _pick_cutout(library, cid, split, rng)
        dist_cut = _pick_cutout(library, dist_cid, split, rng)
        bg = _confounder_for_concept(cid, bg_pool, 1.0, swap=swap_bg, rng=rng)
        seq = compose_tracking_sequence(
            library,
            cut,
            dist_cut,
            bg,
            rng,
            image_size=image_size,
            sequence_len=sequence_len,
            scale_range=(0.20, 0.32) if tier in {"tier1", "tier3"} else (0.24, 0.30),
        )
        eps.append(
            TrackingEpisode(
                frames=seq.frames,
                target_mask=seq.target_mask,
                target_center=torch.tensor(seq.trajectory[-1], dtype=torch.float32),
                concept_id=cid,
                concept_index=CONCEPT_TO_INDEX[cid],
                tier=tier,
                is_novel=is_novel,
                confounder_name=bg,
                exemplar_id=cut.exemplar_id,
                transfer_tag=transfer_tag,
            )
        )
    return tuple(eps)


def _build_matching_list(
    library: AssetLibrary,
    concept_ids: tuple[str, ...],
    count: int,
    tier: str,
    split: str,
    with_trap: bool,
    non_identical: bool,
    is_novel: bool,
    rng: np.random.Generator,
    image_size: int,
    distractor_pool: tuple[str, ...] | None = None,
    transfer_tag: str = "",
) -> tuple[MatchingEpisode, ...]:
    bg_pool = library.background_names()
    pool_all = distractor_pool if distractor_pool is not None else concept_ids
    eps: list[MatchingEpisode] = []
    for i in range(count):
        cid = concept_ids[i % len(concept_ids)]
        others = [o for o in pool_all if o != cid]
        if is_novel:
            # Novel sample (e.g. train/bicycle) presented with 3 known distractors -> visually truthful no-match!
            order = rng.choice(others, size=3, replace=False).tolist()
            rng.shuffle(order)
            target_idx = -1
            trap_idx = None
        else:
            d_trap, d_norm = rng.choice(others, size=2, replace=False).tolist()
            order = [cid, d_trap, d_norm]
            rng.shuffle(order)
            target_idx = order.index(cid)
            trap_idx = order.index(d_trap) if with_trap else None

        sample_cut = _pick_cutout(library, cid, split, rng)
        target_cut = (
            _pick_cutout(library, cid, split, rng, exclude_exemplar_id=sample_cut.exemplar_id)
            if (non_identical and not is_novel)
            else sample_cut
        )
        hard = tier in {"tier1", "tier3"}
        sample_bg = (
            _pick_other(bg_pool, CONCEPTS_BY_ID[cid].train_confounder, rng)
            if is_novel
            else (CONCEPTS_BY_ID[cid].train_confounder if not hard else bg_pool[int(rng.integers(0, len(bg_pool)))])
        )
        sample_sc = compose_object_scene(
            library,
            sample_cut,
            sample_bg,
            rng,
            image_size=image_size,
            scale_range=(0.40, 0.58) if hard else (0.46, 0.56),
            center_jitter=0.14 if hard else 0.08,
            rotation_range=(-16.0, 16.0) if hard else (-8.0, 8.0),
        )

        imgs, masks, confs = [], [], []
        for slot, item_cid in enumerate(order):
            c_cut = target_cut if item_cid == cid else _pick_cutout(library, item_cid, split, rng)
            if with_trap and trap_idx is not None and slot == trap_idx:
                # Trap distractor shares the exact sample background!
                c_bg = sample_bg
            elif with_trap and slot == target_idx:
                c_bg = _pick_other(bg_pool, sample_bg, rng)
            else:
                c_bg = sample_bg if (slot == target_idx and not hard) else _pick_other(bg_pool, sample_bg, rng)
            sc = compose_object_scene(
                library,
                c_cut,
                c_bg,
                rng,
                image_size=image_size,
                scale_range=(0.38, 0.58) if hard else (0.46, 0.56),
                center_jitter=0.14 if hard else 0.08,
                rotation_range=(-18.0, 18.0) if hard else (-8.0, 8.0),
                brightness_range=(0.85, 1.15) if hard else (0.95, 1.05),
            )
            imgs.append(sc.image)
            masks.append(sc.target_mask)
            confs.append(c_bg)

        eps.append(
            MatchingEpisode(
                sample=sample_sc.image,
                sample_mask=sample_sc.target_mask,
                choices=torch.stack(imgs, dim=0),
                choice_masks=torch.stack(masks, dim=0),
                sample_concept_id=cid,
                sample_concept_index=CONCEPT_TO_INDEX[cid],
                target_index=target_idx,
                trap_index=trap_idx,
                is_non_identical=non_identical,
                tier=tier,
                is_novel=is_novel,
                choice_concepts=(order[0], order[1], order[2]),
                choice_confounders=(confs[0], confs[1], confs[2]),
                transfer_tag=transfer_tag,
            )
        )
    return tuple(eps)


def _build_relational_list(
    library: AssetLibrary,
    relation_pairs: tuple[tuple[str, str], ...],
    distractor_pool: tuple[str, ...],
    count: int,
    task_name: str,
    tier: str,
    split: str,
    with_trap: bool,
    is_novel: bool,
    rng: np.random.Generator,
    image_size: int,
    shortcut_strength: float = 1.0,
    transfer_tag: str = "",
) -> tuple[RelationalEpisode, ...]:
    """Build 3-choice visual relational episodes for Mutual (Letters) and Combinatorial (Numbers)."""
    bg_pool = library.background_names()
    hard = tier in {"tier1", "tier3"}
    eps: list[RelationalEpisode] = []

    for i in range(count):
        sample_cid, target_cid = relation_pairs[i % len(relation_pairs)]
        # Exclude sample and target (and any direct chain/pair members) from distractors
        excluded = {sample_cid, target_cid}
        for a, b, c in COMBINATORIAL_MET_CHAINS + COMBINATORIAL_ONEWAY_CHAINS:
            chain = {a, b, c}
            if sample_cid in chain:
                excluded |= chain
        for a, b in MUTUAL_MET_PAIRS + MUTUAL_ONEWAY_PAIRS:
            pair = {a, b}
            if sample_cid in pair:
                excluded |= pair

        others = [o for o in distractor_pool if o not in excluded]
        if len(others) < 2:
            others = [o for o in distractor_pool if o not in {sample_cid, target_cid}]

        # Prefer at least one same-role distractor (e.g. another chain-start or left-hand letter)
        # so the model cannot solve derived entailment by role elimination alone.
        same_role_candidates: list[str] = []
        if task_name == "mutual":
            target_is_left = any(target_cid == a for a, _b in MUTUAL_MET_PAIRS + MUTUAL_ONEWAY_PAIRS)
            same_role_candidates = [
                o
                for o in others
                if any(o == (a if target_is_left else b) for a, b in MUTUAL_MET_PAIRS + MUTUAL_ONEWAY_PAIRS)
            ]
        elif task_name == "combinatorial":
            target_is_start = any(
                target_cid == a for a, _b, _c in COMBINATORIAL_MET_CHAINS + COMBINATORIAL_ONEWAY_CHAINS
            )
            if target_is_start:
                same_role_candidates = [
                    o
                    for o in others
                    if any(o == a for a, _b, _c in COMBINATORIAL_MET_CHAINS + COMBINATORIAL_ONEWAY_CHAINS)
                ]

        if same_role_candidates:
            d_trap = same_role_candidates[int(rng.integers(0, len(same_role_candidates)))]
            remaining = [o for o in others if o != d_trap]
            d_norm = remaining[int(rng.integers(0, len(remaining)))]
        else:
            d_trap, d_norm = rng.choice(others, size=2, replace=False).tolist()

        sample_cut = _pick_cutout(library, sample_cid, split, rng)
        sample_old_bg = CONCEPTS_BY_ID[sample_cid].train_confounder
        sample_bg = (
            _pick_other(bg_pool, sample_old_bg, rng)
            if (hard or is_novel)
            else (sample_old_bg if rng.random() < shortcut_strength else _pick_other(bg_pool, sample_old_bg, rng))
        )
        sample_sc = compose_object_scene(
            library,
            sample_cut,
            sample_bg,
            rng,
            image_size=image_size,
            scale_range=(0.44, 0.58) if hard else (0.48, 0.56),
            center_jitter=0.12 if hard else 0.06,
            rotation_range=(-12.0, 12.0) if hard else (-5.0, 5.0),
            brightness_range=(0.86, 1.14) if hard else (0.96, 1.04),
        )

        if is_novel:
            # Novel unpaired sample (e.g. Z or 0) presented with 3 known distractors -> should flag unknown
            d3 = [o for o in others if o not in {d_trap, d_norm}][0]
            order = [d3, d_trap, d_norm]
            rng.shuffle(order)
            target_idx = -1
            trap_idx = None
            target_cidx = -1
        else:
            order = [target_cid, d_trap, d_norm]
            rng.shuffle(order)
            target_idx = order.index(target_cid)
            trap_idx = order.index(d_trap) if with_trap else None
            target_cidx = CONCEPT_TO_INDEX[target_cid]

        imgs, masks, confs = [], [], []
        target_col_idx = -1
        for slot, item_cid in enumerate(order):
            c_cut = _pick_cutout(library, item_cid, split, rng)
            if slot == target_idx:
                target_col_idx = _color_idx_for_cutout(c_cut)
            if with_trap and trap_idx is not None and slot == trap_idx:
                # Generalization Probe trap: wrong letter/number wears the sample's exact current background!
                c_bg = sample_bg
            elif with_trap and slot == target_idx:
                c_bg = _pick_other(bg_pool, sample_bg, rng)
            elif not hard and slot == target_idx and rng.random() < shortcut_strength:
                c_bg = sample_bg
            else:
                c_bg = (
                    _pick_other(bg_pool, sample_bg, rng)
                    if with_trap
                    else _confounder_for_concept(item_cid, bg_pool, shortcut_strength, swap=hard, rng=rng)
                )

            sc = compose_object_scene(
                library,
                c_cut,
                c_bg,
                rng,
                image_size=image_size,
                scale_range=(0.44, 0.58) if hard else (0.48, 0.56),
                center_jitter=0.12 if hard else 0.06,
                rotation_range=(-12.0, 12.0) if hard else (-5.0, 5.0),
                brightness_range=(0.86, 1.14) if hard else (0.96, 1.04),
            )
            imgs.append(sc.image)
            masks.append(sc.target_mask)
            confs.append(c_bg)

        eps.append(
            RelationalEpisode(
                sample=sample_sc.image,
                sample_mask=sample_sc.target_mask,
                choices=torch.stack(imgs, dim=0),
                choice_masks=torch.stack(masks, dim=0),
                sample_concept_id=sample_cid,
                sample_concept_index=CONCEPT_TO_INDEX[sample_cid],
                target_concept_id=target_cid if not is_novel else "unknown",
                target_concept_index=target_cidx,
                target_index=target_idx,
                trap_index=trap_idx,
                task_name=task_name,
                tier=tier,
                is_novel=is_novel,
                sample_confounder=sample_bg,
                choice_concepts=(order[0], order[1], order[2]),
                choice_confounders=(confs[0], confs[1], confs[2]),
                transfer_tag=transfer_tag,
                sample_color_index=_color_idx_for_cutout(sample_cut),
                target_color_index=target_col_idx,
            )
        )
    return tuple(eps)


def build_evaluation_suites(
    library: AssetLibrary,
    episodes_per_split: int = 80,
    image_size: int = 96,
    sequence_len: int = 4,
    seed: int = 1234,
) -> EvaluationSuites:
    """Build Clean, Tier 1 (Shortcut Traps), Tier 2 (Novelty), and Tier 3 (Cross-Task Transfer)."""
    assert_disjoint_training_stimuli()
    rng = np.random.default_rng(seed)
    n = episodes_per_split

    tact_train = train_concept_ids_for_task("tact")
    listener_train = train_concept_ids_for_task("listener")
    mand_train = train_concept_ids_for_task("mand")
    track_train = train_concept_ids_for_task("tracking")
    match_train = train_concept_ids_for_task("matching")
    mutual_train = train_concept_ids_for_task("mutual")
    comb_train = train_concept_ids_for_task("combinatorial")

    tact_novel = novel_concept_ids_for_task("tact")
    listener_novel = novel_concept_ids_for_task("listener")
    mand_novel = novel_concept_ids_for_task("mand")
    track_novel = novel_concept_ids_for_task("tracking")
    match_novel = novel_concept_ids_for_task("matching")
    mutual_novel = novel_concept_ids_for_task("mutual")
    comb_novel = novel_concept_ids_for_task("combinatorial")

    # Relational pairs for Clean (trained direction) vs Tier 1 (derived reverse / combinatorial jump!)
    mutual_clean_pairs = MUTUAL_ONEWAY_PAIRS
    mutual_tier1_pairs = tuple((b, a) for a, b in MUTUAL_ONEWAY_PAIRS)  # D=? -> C, H=? -> G
    mutual_tier2_pairs = tuple((cid, cid) for cid in mutual_novel)

    comb_clean_pairs = tuple(pair for a, b, c in COMBINATORIAL_ONEWAY_CHAINS for pair in ((a, b), (b, c)))
    comb_tier1_pairs = tuple((c, a) for a, _b, c in COMBINATORIAL_ONEWAY_CHAINS)  # 6=? -> 4, 9=? -> 7 (C=A!)
    comb_tier2_pairs = tuple((cid, cid) for cid in comb_novel)

    # Tier 3 relational cross-task: reverse 1-hop symmetry on numbers (trained only in Combinatorial!)
    numbers_to_mutual_pairs = tuple(pair for a, b, c in COMBINATORIAL_ONEWAY_CHAINS for pair in ((b, a), (c, b)))

    # Cross-task concepts carrying colors shared with Mand (red/blue/gold/silver)
    cross_mand_concepts = ("circle", "square", "triangle", "star", "car", "truck", "plane", "boat")
    any_track_concepts = tact_train + listener_train

    return EvaluationSuites(
        # Clean (in-distribution confounders, train exemplars, light jitter)
        clean_tact=_build_tact_list(library, tact_train, n, "clean", "train", False, False, rng, image_size),
        clean_listener=_build_listener_list(
            library, listener_train, n, "clean", "train", False, False, rng, image_size
        ),
        clean_mand=_build_mand_list(library, mand_train, n, "clean", "train", False, False, rng, image_size),
        clean_tracking=_build_tracking_list(
            library, track_train, n, "clean", "train", False, False, rng, image_size, sequence_len
        ),
        clean_matching=_build_matching_list(
            library, match_train, n, "clean", "train", False, False, False, rng, image_size
        ),
        clean_mutual=_build_relational_list(
            library, mutual_clean_pairs, mutual_train, n, "mutual", "clean", "train", False, False, rng, image_size
        ),
        clean_combinatorial=_build_relational_list(
            library, comb_clean_pairs, comb_train, n, "combinatorial", "clean", "train", False, False, rng, image_size
        ),
        # Tier 1 (swapped confounders, trap distractors, unseen exemplars, derived symmetry & transitivity!)
        tier1_tact=_build_tact_list(library, tact_train, n, "tier1", "unseen", True, False, rng, image_size),
        tier1_listener=_build_listener_list(
            library, listener_train, n, "tier1", "unseen", True, False, rng, image_size
        ),
        tier1_mand=_build_mand_list(library, mand_train, n, "tier1", "unseen", True, False, rng, image_size),
        tier1_tracking=_build_tracking_list(
            library, track_train, n, "tier1", "unseen", True, False, rng, image_size, sequence_len
        ),
        tier1_matching=_build_matching_list(
            library, match_train, n, "tier1", "unseen", True, True, False, rng, image_size
        ),
        tier1_mutual=_build_relational_list(
            library, mutual_tier1_pairs, mutual_train, n, "mutual", "tier1", "unseen", True, False, rng, image_size
        ),
        tier1_combinatorial=_build_relational_list(
            library, comb_tier1_pairs, comb_train, n, "combinatorial", "tier1", "unseen", True, False, rng, image_size
        ),
        # Tier 2 (untrained novel concepts -> "I don't know")
        tier2_tact=_build_tact_list(library, tact_novel, n, "tier2", "unseen", True, True, rng, image_size),
        tier2_listener=_build_listener_list(
            library, listener_novel, n, "tier2", "unseen", False, True, rng, image_size, distractor_pool=listener_train
        ),
        tier2_mand=_build_mand_list(library, mand_novel, n, "tier2", "unseen", True, True, rng, image_size),
        tier2_tracking=_build_tracking_list(
            library,
            track_novel,
            n,
            "tier2",
            "unseen",
            True,
            True,
            rng,
            image_size,
            sequence_len,
            distractor_pool=track_train,
        ),
        tier2_matching=_build_matching_list(
            library, match_novel, n, "tier2", "unseen", False, True, True, rng, image_size, distractor_pool=match_train
        ),
        tier2_mutual=_build_relational_list(
            library, mutual_tier2_pairs, mutual_train, n, "mutual", "tier2", "unseen", False, True, rng, image_size
        ),
        tier2_combinatorial=_build_relational_list(
            library, comb_tier2_pairs, comb_train, n, "combinatorial", "tier2", "unseen", False, True, rng, image_size
        ),
        # Tier 3 (Cross-task emergent transfer, zero-shot)
        tier3_tact_to_matching=_build_matching_list(
            library, tact_train, n, "tier3", "unseen", True, True, False, rng, image_size, transfer_tag="tact->matching"
        ),
        tier3_tact_to_listener=_build_listener_list(
            library, tact_train, n, "tier3", "unseen", True, False, rng, image_size, transfer_tag="tact->listener"
        ),
        tier3_listener_to_tact=_build_tact_list(
            library, listener_train, n, "tier3", "unseen", True, False, rng, image_size, transfer_tag="listener->tact"
        ),
        tier3_any_to_tracking=_build_tracking_list(
            library,
            any_track_concepts,
            n,
            "tier3",
            "unseen",
            True,
            False,
            rng,
            image_size,
            sequence_len,
            transfer_tag="any->tracking",
        ),
        tier3_cross_to_mand=_build_mand_list(
            library, cross_mand_concepts, n, "tier3", "unseen", True, False, rng, image_size, transfer_tag="cross->mand"
        ),
        tier3_numbers_to_mutual=_build_relational_list(
            library,
            numbers_to_mutual_pairs,
            comb_train,
            n,
            "mutual",
            "tier3",
            "unseen",
            True,
            False,
            rng,
            image_size,
            transfer_tag="numbers->mutual",
        ),
        tier3_letters_to_matching=_build_matching_list(
            library,
            mutual_train,
            n,
            "tier3",
            "unseen",
            True,
            True,
            False,
            rng,
            image_size,
            transfer_tag="letters->matching",
        ),
    )
