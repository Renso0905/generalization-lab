"""Verify local curated image/mask loading, exact lock-only masks, and Tier 1 trap distractors."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from engine.assets import build_demo_library, load_asset_library
from engine.compositor import compose_door_lock_scene
from engine.concepts import CONCEPTS_BY_ID
from engine.suites import build_evaluation_suites


def test_local_asset_loader_supports_rgba_explicit_mask_and_raw_rgb(tmp_path: Path) -> None:
    # 1. RGBA cutout with transparent background -> alpha mode
    fork_dir = tmp_path / "everyday_objects" / "fork"
    fork_dir.mkdir(parents=True)
    rgba = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).rectangle([16, 8, 32, 40], fill=(200, 200, 210, 255))
    rgba.save(fork_dir / "fork_alpha.png")

    # 2. RGB image + explicit _mask.png -> explicit_mask mode
    rgb = Image.new("RGB", (48, 48), (240, 240, 240))
    ImageDraw.Draw(rgb).ellipse([12, 12, 36, 36], fill=(180, 40, 40))
    rgb.save(fork_dir / "fork_explicit.png")
    mask = Image.new("L", (48, 48), 0)
    ImageDraw.Draw(mask).ellipse([12, 12, 36, 36], fill=255)
    mask.save(fork_dir / "fork_explicit_mask.png")

    # 3. Raw RGB image without mask -> auto_segmented mode
    raw = Image.new("RGB", (48, 48), (250, 250, 250))
    ImageDraw.Draw(raw).rectangle([14, 14, 34, 34], fill=(40, 90, 200))
    raw.save(fork_dir / "fork_raw.png")

    lib = load_asset_library(tmp_path)
    fork_items = lib.get_cutouts("fork")
    modes = {item.exemplar_id: item.mask_mode for item in fork_items}
    assert modes["fork_fork_alpha"] == "alpha"
    assert modes["fork_fork_explicit"] == "explicit_mask"
    assert modes["fork_fork_raw"] == "auto_segmented"
    for item in fork_items:
        assert 0.05 < float(item.mask.mean()) < 0.80


def test_mand_lock_mask_isolates_lock_only_not_door() -> None:
    lib = build_demo_library()
    rng = np.random.default_rng(7)
    lock_cut = lib.get_cutouts("silver_lock")[0]
    scene = compose_door_lock_scene(lib, lock_cut, "door_brown", rng, image_size=96)
    lock_area = float(scene.target_mask.mean().item())
    # Lock occupies a compact region of the door (< 20% of pixels), leaving > 80% as door/wall confounder
    assert 0.01 < lock_area < 0.20
    assert abs(float((scene.target_mask + scene.confounder_mask).mean().item()) - 1.0) < 1e-5


def test_tier1_listener_and_matching_include_true_shortcut_traps() -> None:
    lib = build_demo_library()
    suites = build_evaluation_suites(lib, episodes_per_split=8, seed=11)

    for ep in suites.tier1_listener:
        assert ep.trap_index is not None
        assert ep.trap_index != ep.target_index
        old_bg = CONCEPTS_BY_ID[ep.query_concept_id].train_confounder
        assert ep.choice_confounders[ep.trap_index] == old_bg
        assert ep.choice_confounders[ep.target_index] != old_bg

    for ep in suites.tier1_matching:
        assert ep.trap_index is not None
        assert ep.trap_index != ep.target_index
        assert ep.is_non_identical is True
        assert ep.choice_confounders[ep.target_index] != ep.choice_confounders[ep.trap_index]


def test_stratified_split_and_visual_color_inference(tmp_path: Path) -> None:
    # Multi-style car folder: clipart + real photos in distinct visual colors
    car_dir = tmp_path / "vehicles" / "car"
    car_dir.mkdir(parents=True)
    specs = [
        ("01_fluent3d_00.png", (215, 45, 55, 255)),
        ("01_fluent3d_01.png", (50, 120, 215, 255)),
        ("02_noto_00.png", (245, 200, 40, 255)),
        ("02_noto_01.png", (215, 45, 55, 255)),
        ("04_photo_00.png", (55, 130, 210, 255)),
        ("04_photo_01.png", (210, 50, 50, 255)),
    ]
    for fname, rgba_col in specs:
        im = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
        ImageDraw.Draw(im).rectangle([10, 12, 38, 36], fill=rgba_col)
        im.save(car_dir / fname)

    lib = load_asset_library(tmp_path)
    train_items = lib.get_cutouts("car", split="train")
    unseen_items = lib.get_cutouts("car", split="unseen")
    assert any("04_photo" in x.exemplar_id for x in train_items)
    assert any("04_photo" in x.exemplar_id for x in unseen_items)
    assert any("01_fluent3d" in x.exemplar_id for x in unseen_items)

    by_id = {x.exemplar_id: x for x in lib.get_cutouts("car")}
    assert by_id["car_04_photo_00"].color_label == "blue"
    assert by_id["car_04_photo_01"].color_label == "red"
    assert by_id["car_02_noto_00"].color_label == "gold"
