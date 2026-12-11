"""Curated local image/clipart RGBA asset loader + deterministic demo cutout library.

Supports loading user-supplied local image folders (`--assets-dir <path>`):
  <root>/
    everyday_objects/fork/*.png
    animals/cat/*.png
    locks/silver_lock/*.png
    shapes/star/*.png
    vehicles/car/*.png
    backgrounds/<bg_name>.png
    doors/<door_name>.png

Masks are obtained in priority order:
  1. RGBA alpha channel (if transparent pixels exist) -> mask_mode="alpha"
  2. Sibling `<stem>_mask.png` or `masks/<stem>.png` -> mask_mode="explicit_mask"
  3. Automatic corner-color foreground cutout -> mask_mode="auto_segmented"
"""

from __future__ import annotations

import colorsys
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from engine.concepts import COLOR_TO_INDEX, CONCEPT_SPECS, CONCEPTS_BY_ID

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class CutoutAsset:
    """A single visual exemplar cutout with an exact binary foreground mask."""

    concept_id: str
    exemplar_id: str
    split: str  # "train" or "unseen"
    rgba: Image.Image  # RGBA PIL image
    mask: np.ndarray  # float32 (H, W) in {0.0, 1.0}
    source: str
    mask_mode: str  # "alpha" | "explicit_mask" | "auto_segmented" | "demo_vector"
    color_label: str = ""  # visual dominant color in COLOR_VOCAB (empty falls back to spec.color)


@dataclass
class AssetLibrary:
    """Collection of cutouts, backgrounds, and doors ready for scene composition."""

    cutouts: dict[str, list[CutoutAsset]]
    backgrounds: dict[str, Image.Image]
    doors: dict[str, Image.Image]
    source_name: str = "demo"

    def get_cutouts(self, concept_id: str, split: str | None = None) -> list[CutoutAsset]:
        items = self.cutouts.get(concept_id, [])
        if split is None:
            return list(items)
        filtered = [item for item in items if item.split == split]
        if filtered:
            return filtered
        if items:
            warnings.warn(
                f"Concept '{concept_id}' has no exemplars in split='{split}'; "
                "falling back to all exemplars (risk of train/eval exemplar overlap).",
                UserWarning,
                stacklevel=2,
            )
        return list(items)

    def get_background(self, name: str) -> Image.Image:
        if name in self.backgrounds:
            return self.backgrounds[name]
        # Fallback deterministically to first background if custom pack omits one
        first_key = sorted(self.backgrounds.keys())[0]
        return self.backgrounds[first_key]

    def get_door(self, name: str) -> Image.Image:
        if name in self.doors:
            return self.doors[name]
        first_key = sorted(self.doors.keys())[0]
        return self.doors[first_key]

    def background_names(self) -> list[str]:
        return sorted(self.backgrounds.keys())

    def door_names(self) -> list[str]:
        return sorted(self.doors.keys())

    def manifest_summary(self) -> dict[str, object]:
        return {
            "source_name": self.source_name,
            "num_concepts": len(self.cutouts),
            "num_backgrounds": len(self.backgrounds),
            "num_doors": len(self.doors),
            "concepts": {
                cid: {
                    "total": len(items),
                    "train": sum(1 for x in items if x.split == "train"),
                    "unseen": sum(1 for x in items if x.split == "unseen"),
                    "mask_modes": sorted({x.mask_mode for x in items}),
                }
                for cid, items in sorted(self.cutouts.items())
            },
        }


def extract_mask_from_image(
    img: Image.Image,
    explicit_mask_path: Path | None = None,
) -> tuple[Image.Image, np.ndarray, str]:
    """Extract an RGBA image and exact float32 binary mask {0.0, 1.0}."""
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)

    if explicit_mask_path is not None and explicit_mask_path.exists():
        mask_img = Image.open(explicit_mask_path).convert("L").resize(rgba.size, Image.Resampling.NEAREST)
        mask_arr = (np.asarray(mask_img, dtype=np.uint8) >= 128).astype(np.float32)
        out_arr = arr.copy()
        out_arr[:, :, 3] = (mask_arr * 255).astype(np.uint8)
        return Image.fromarray(out_arr), mask_arr, "explicit_mask"

    alpha = arr[:, :, 3]
    if int(alpha.min()) < 250 and int(alpha.max()) >= 128:
        mask_arr = (alpha >= 128).astype(np.float32)
        return rgba, mask_arr, "alpha"

    # Automatic corner-background cutout fallback for raw RGB photos/clipart
    rgb = arr[:, :, :3].astype(np.float32)
    h, w, _ = rgb.shape
    corners = np.stack([rgb[0, 0], rgb[0, w - 1], rgb[h - 1, 0], rgb[h - 1, w - 1]], axis=0)
    bg_color = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=-1)
    mask_arr = (dist > 28.0).astype(np.float32)
    if float(mask_arr.mean()) < 0.02:
        # Fallback to central foreground ellipse if image has nearly uniform color
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        mask_arr = (((yy - cy) / (0.4 * h)) ** 2 + ((xx - cx) / (0.4 * w)) ** 2 <= 1.0).astype(np.float32)
    out_arr = arr.copy()
    out_arr[:, :, 3] = (mask_arr * 255).astype(np.uint8)
    return Image.fromarray(out_arr), mask_arr, "auto_segmented"


CANONICAL_COLOR_DOMAINS: frozenset[str] = frozenset({"locks", "shapes", "letters", "numbers"})


def infer_cutout_color(rgba: Image.Image, mask: np.ndarray, fallback: str) -> str:
    """Infer an illumination-tolerant visual color label in COLOR_VOCAB from foreground pixels."""
    arr = np.asarray(rgba.convert("RGBA"), dtype=np.float32)
    fg = mask > 0.5
    if not bool(fg.any()):
        return fallback
    px = arr[fg][:, :3] / 255.0
    cmax = px.max(axis=1)
    cmin = px.min(axis=1)
    delta = cmax - cmin
    # Prefer chromatic pixels when >= 25% of foreground has clear saturation
    chromatic = (delta > 0.16) & (cmax > 0.18)
    if float(chromatic.mean()) >= 0.25:
        rgb = np.median(px[chromatic], axis=0)
    else:
        rgb = np.median(px, axis=0)

    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hue_deg = h * 360.0

    # Achromatic pixels (white / silver / grey / dark metallic)
    if s < 0.18:
        return "silver" if v >= 0.45 else "grey"

    if hue_deg < 16.0 or hue_deg >= 340.0:
        return "red" if v >= 0.35 else "brown"
    if hue_deg < 36.0:
        return "orange" if v >= 0.55 else "brown"
    if hue_deg < 66.0:
        return "gold" if v >= 0.42 else "tan"
    if hue_deg < 160.0:
        return "green"
    if hue_deg < 195.0:
        return "teal"
    if hue_deg < 255.0:
        return "blue" if v >= 0.30 else "navy"
    if hue_deg < 305.0:
        return "purple"
    return "red" if fallback not in COLOR_TO_INDEX else fallback


def tint_cutout_rgba(cutout: CutoutAsset, color_name: str) -> CutoutAsset:
    """Return a copy of a CutoutAsset tinted cleanly to a canonical COLOR_RGB hue (for Tier 3 Mand emblems)."""
    target_rgb = COLOR_RGB.get(color_name, (196, 204, 214))
    arr = np.asarray(cutout.rgba.convert("RGBA"), dtype=np.float32)
    rgb = arr[:, :, :3] / 255.0
    alpha = arr[:, :, 3]
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    lum_scaled = np.clip(0.24 + lum * 0.72, 0.16, 0.96)
    tr, tg, tb = [c / 255.0 for c in target_rgb]
    out = np.zeros_like(arr)
    spec_hi = np.clip((lum - 0.88) / 0.12, 0.0, 1.0) * 0.22
    out[:, :, 0] = np.clip(lum_scaled * tr * 1.10 + spec_hi, 0.0, 1.0) * 255.0
    out[:, :, 1] = np.clip(lum_scaled * tg * 1.10 + spec_hi, 0.0, 1.0) * 255.0
    out[:, :, 2] = np.clip(lum_scaled * tb * 1.10 + spec_hi, 0.0, 1.0) * 255.0
    out[:, :, 3] = alpha
    return CutoutAsset(
        concept_id=cutout.concept_id,
        exemplar_id=f"{cutout.exemplar_id}_tint_{color_name}",
        split=cutout.split,
        rgba=Image.fromarray(out.astype(np.uint8)),
        mask=cutout.mask,
        source=cutout.source,
        mask_mode=cutout.mask_mode,
        color_label=color_name,
    )


def _split_paths_stratified(img_paths: list[Path], is_novel: bool = False) -> list[tuple[Path, str]]:
    """Split exemplars into ('train', 'unseen') stratified across filename style prefixes (e.g. 01_*, 04_photo_*).

    Prevents alphabetical sorting from putting 100% of clipart in train and 100% of real photos in unseen.
    """
    n = len(img_paths)
    if n <= 1:
        return [(p, "train") for p in img_paths]

    # Group by leading style prefix (e.g. "01", "02", "03", "04") when multiple multi-item style groups exist
    groups: dict[str, list[Path]] = {}
    for p in img_paths:
        prefix = p.stem.split("_", 1)[0]
        groups.setdefault(prefix, []).append(p)

    has_multi_item_group = any(len(g) >= 2 for g in groups.values())
    if len(groups) >= 2 and has_multi_item_group:
        split_by_path: dict[Path, str] = {}
        singletons: list[Path] = []
        for g_paths in groups.values():
            if len(g_paths) == 1:
                singletons.append(g_paths[0])
                continue
            n_unseen = max(1, len(g_paths) // 2) if is_novel else max(1, len(g_paths) // 4)
            n_train = max(1, len(g_paths) - n_unseen)
            for idx, p in enumerate(g_paths):
                split_by_path[p] = "train" if idx < n_train else "unseen"

        if singletons:
            if len(singletons) == 1:
                split_by_path[singletons[0]] = "train"
            else:
                n_s_unseen = max(1, len(singletons) // 2) if is_novel else max(1, len(singletons) // 4)
                n_s_train = max(1, len(singletons) - n_s_unseen)
                for idx, p in enumerate(singletons):
                    split_by_path[p] = "train" if idx < n_s_train else "unseen"

        return [(p, split_by_path[p]) for p in img_paths]

    # Flat directories or all-unique prefixes (e.g. 00_font_*..05_font_*)
    if is_novel and n >= 4:
        n_train = max(1, n // 2)
    else:
        n_train = max(1, (n * 3) // 4)
        if n_train >= n:
            n_train = n - 1
    return [(p, "train" if idx < n_train else "unseen") for idx, p in enumerate(img_paths)]


def load_asset_library(assets_dir: str | Path | None = None, seed: int = 42) -> AssetLibrary:
    """Load curated assets from a local directory, filling any missing slots from the demo pack."""
    demo = build_demo_library(seed=seed)
    if assets_dir is None or str(assets_dir).lower() == "demo":
        return demo

    root = Path(assets_dir)
    if not root.exists():
        raise FileNotFoundError(f"Assets directory not found: {root}")

    cutouts: dict[str, list[CutoutAsset]] = {}
    backgrounds: dict[str, Image.Image] = dict(demo.backgrounds)
    doors: dict[str, Image.Image] = dict(demo.doors)

    # Load custom backgrounds if present
    bg_dir = root / "backgrounds"
    if bg_dir.is_dir():
        for p in sorted(bg_dir.iterdir()):
            if p.suffix.lower() in IMAGE_EXTENSIONS and not p.stem.endswith("_mask"):
                backgrounds[p.stem] = Image.open(p).convert("RGB")

    # Load custom doors if present
    door_dir = root / "doors"
    if door_dir.is_dir():
        for p in sorted(door_dir.iterdir()):
            if p.suffix.lower() in IMAGE_EXTENSIONS and not p.stem.endswith("_mask"):
                doors[p.stem] = Image.open(p).convert("RGB")

    # Load concept folders from either <root>/<domain>/<concept> or <root>/<concept>
    for spec in CONCEPT_SPECS:
        candidates = [root / spec.domain / spec.concept_id, root / spec.concept_id]
        found_dir = next((c for c in candidates if c.is_dir()), None)
        if found_dir is None:
            cutouts[spec.concept_id] = demo.cutouts[spec.concept_id]
            continue

        img_paths = [
            p
            for p in sorted(found_dir.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.stem.endswith("_mask")
        ]
        if not img_paths:
            cutouts[spec.concept_id] = demo.cutouts[spec.concept_id]
            continue

        loaded: list[CutoutAsset] = []
        for p, split in _split_paths_stratified(img_paths, is_novel=spec.is_novel):
            sibling_mask = p.with_name(f"{p.stem}_mask.png")
            alt_mask = found_dir / "masks" / f"{p.stem}.png"
            mask_path = sibling_mask if sibling_mask.exists() else (alt_mask if alt_mask.exists() else None)
            rgba, mask, mask_mode = extract_mask_from_image(Image.open(p), explicit_mask_path=mask_path)
            color_lbl = (
                spec.color
                if spec.domain in CANONICAL_COLOR_DOMAINS
                else infer_cutout_color(rgba, mask, fallback=spec.color)
            )
            loaded.append(
                CutoutAsset(
                    concept_id=spec.concept_id,
                    exemplar_id=f"{spec.concept_id}_{p.stem}",
                    split=split,
                    rgba=rgba,
                    mask=mask,
                    source=str(p),
                    mask_mode=mask_mode,
                    color_label=color_lbl,
                )
            )
        cutouts[spec.concept_id] = loaded

    return AssetLibrary(
        cutouts=cutouts,
        backgrounds=backgrounds,
        doors=doors,
        source_name=str(root),
    )


# ---------------------------------------------------------------------------
# Deterministic multi-exemplar demo cutout & texture library (for tests/CI)
# ---------------------------------------------------------------------------

COLOR_RGB: dict[str, tuple[int, int, int]] = {
    "silver": (196, 204, 214),
    "gold": (228, 184, 48),
    "red": (208, 48, 48),
    "blue": (46, 114, 212),
    "purple": (136, 70, 196),
    "ceramic_red": (194, 62, 54),
    "navy": (44, 66, 128),
    "tan": (184, 134, 82),
    "teal": (36, 154, 152),
    "brass": (196, 156, 62),
    "orange": (226, 128, 42),
    "brown": (138, 92, 56),
    "sky_blue": (66, 158, 224),
    "grey": (134, 140, 148),
    "green": (62, 156, 78),
}


def _jitter_color(rgb: tuple[int, int, int], variant: int) -> tuple[int, int, int]:
    offsets = [(0, 0, 0), (16, -10, -8), (-14, 14, -6), (-8, -10, 18)]
    dr, dg, db = offsets[variant % len(offsets)]
    return (
        max(20, min(245, rgb[0] + dr)),
        max(20, min(245, rgb[1] + dg)),
        max(20, min(245, rgb[2] + db)),
    )


def _draw_textured_background(name: str, size: int = 96) -> Image.Image:
    """Create visually distinct, high-signal background textures to trigger shortcut cheating."""
    palette: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], str]] = {
        "kitchen_tile": ((236, 232, 220), (186, 178, 160), "checker"),
        "wood_table": ((142, 92, 54), (104, 64, 34), "hstripes"),
        "library_shelf": ((92, 62, 46), (138, 102, 74), "grid"),
        "hallway_mat": ((156, 142, 116), (112, 98, 74), "dots"),
        "rain_slate": ((74, 92, 108), (114, 134, 152), "diag"),
        "plaster_wall": ((222, 214, 200), (196, 186, 170), "dots"),
        "living_carpet": ((166, 78, 72), (126, 52, 48), "dots"),
        "meadow_grass": ((76, 154, 68), (52, 118, 46), "vstripes"),
        "sky_clouds": ((118, 184, 238), (228, 238, 248), "clouds"),
        "coral_water": ((36, 132, 168), (64, 174, 204), "waves"),
        "savanna_sand": ((214, 182, 112), (178, 144, 78), "hstripes"),
        "pond_moss": ((68, 114, 78), (98, 148, 96), "checker"),
        "arena_sand": ((228, 216, 190), (206, 192, 164), "grid"),
        "arena_mint": ((196, 228, 214), (166, 204, 188), "grid"),
        "arena_ochre": ((232, 208, 162), (206, 180, 132), "grid"),
        "arena_slate": ((198, 208, 220), (172, 184, 198), "grid"),
        "arena_plum": ((214, 198, 224), (186, 168, 198), "grid"),
        "asphalt_road": ((68, 72, 78), (214, 194, 84), "road"),
        "gravel_yard": ((132, 126, 118), (94, 88, 82), "dots"),
        "runway_sky": ((136, 176, 216), (92, 128, 168), "diag"),
        "harbor_waves": ((42, 98, 152), (82, 148, 202), "waves"),
        "rail_ballast": ((112, 102, 96), (76, 68, 62), "hstripes"),
        "brick_path": ((166, 86, 68), (124, 58, 44), "checker"),
    }
    c1, c2, pattern = palette.get(name, ((160, 160, 160), (120, 120, 120), "checker"))
    img = Image.new("RGB", (size, size), c1)
    draw = ImageDraw.Draw(img)

    if pattern == "checker":
        step = 16
        for y in range(0, size, step):
            for x in range(0, size, step):
                if ((x // step) + (y // step)) % 2 == 0:
                    draw.rectangle([x, y, x + step - 1, y + step - 1], fill=c2)
    elif pattern == "hstripes":
        for y in range(0, size, 12):
            draw.rectangle([0, y, size, y + 4], fill=c2)
    elif pattern == "vstripes":
        for x in range(0, size, 10):
            draw.rectangle([x, 0, x + 3, size], fill=c2)
    elif pattern == "grid":
        for i in range(0, size, 16):
            draw.line([(i, 0), (i, size)], fill=c2, width=2)
            draw.line([(0, i), (size, i)], fill=c2, width=2)
    elif pattern == "dots":
        for y in range(8, size, 14):
            for x in range(8, size, 14):
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=c2)
    elif pattern == "diag":
        for offset in range(-size, size * 2, 14):
            draw.line([(offset, 0), (offset + size, size)], fill=c2, width=3)
    elif pattern == "clouds":
        for cx, cy, r in [(22, 24, 14), (36, 22, 12), (68, 34, 15), (78, 36, 11), (30, 70, 13)]:
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c2)
    elif pattern == "waves":
        for y in range(12, size, 16):
            pts = [(x, y + int(4 * math.sin(x * 0.25))) for x in range(0, size + 1, 6)]
            draw.line(pts, fill=c2, width=3)
    elif pattern == "road":
        draw.rectangle([0, size // 2 - 3, size, size // 2 + 3], fill=(92, 96, 102))
        for x in range(6, size, 22):
            draw.rectangle([x, size // 2 - 2, x + 12, size // 2 + 2], fill=c2)
    return img


def _draw_door(name: str, size: int = 96) -> Image.Image:
    """Create visually distinct doors (confounders for Task 3 Mand)."""
    door_palettes: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
        "door_brown": ((132, 78, 42), (96, 54, 28), (192, 184, 170)),
        "door_white": ((236, 236, 232), (198, 198, 192), (146, 154, 164)),
        "door_steel": ((96, 112, 128), (64, 76, 90), (196, 200, 204)),
        "door_oak": ((196, 148, 86), (156, 112, 58), (110, 118, 126)),
        "door_charcoal": ((58, 62, 68), (38, 42, 48), (176, 172, 164)),
    }
    body, panel, wall = door_palettes.get(name, ((130, 90, 60), (95, 62, 40), (180, 180, 180)))
    img = Image.new("RGB", (size, size), wall)
    draw = ImageDraw.Draw(img)
    # Outer door leaf
    draw.rectangle([14, 6, size - 14, size - 4], fill=body, outline=(36, 32, 30), width=2)
    # Upper and lower recessed panels
    draw.rectangle([22, 14, size - 22, 44], fill=panel, outline=body, width=1)
    draw.rectangle([22, 54, size - 22, size - 14], fill=panel, outline=body, width=1)
    # Hinges on left edge
    draw.rectangle([14, 20, 18, 28], fill=(48, 48, 52))
    draw.rectangle([14, 68, 18, 76], fill=(48, 48, 52))
    return img


def _draw_concept_cutout(concept_id: str, variant: int, size: int = 64) -> Image.Image:
    """Render a distinct, recognizable multi-exemplar RGBA cutout for a concept."""
    spec = CONCEPTS_BY_ID[concept_id]
    base_rgb = _jitter_color(COLOR_RGB.get(spec.color, (160, 160, 160)), variant)
    dark_rgb = tuple(max(15, c - 45) for c in base_rgb)
    light_rgb = tuple(min(250, c + 35) for c in base_rgb)
    fill = (*base_rgb, 255)
    dark = (*dark_rgb, 255)
    light = (*light_rgb, 255)
    outline = (24, 24, 28, 255)

    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = size // 2, size // 2

    if concept_id == "fork":
        tines = 3 if variant % 2 == 0 else 4
        # Handle
        d.rounded_rectangle([cx - 4, 28, cx + 4, 58], radius=3, fill=fill, outline=outline, width=2)
        # Neck
        d.rectangle([cx - 10, 22, cx + 10, 30], fill=fill, outline=outline, width=2)
        # Tines
        xs = np.linspace(cx - 9, cx + 9, tines)
        for tx in xs:
            d.rectangle([int(tx) - 2, 6 + (variant % 2) * 2, int(tx) + 2, 24], fill=light, outline=outline, width=1)

    elif concept_id == "cup":
        # Cup body + handle (varies width/height across exemplars)
        w_pad = 14 + (variant % 2) * 3
        d.rounded_rectangle([w_pad, 18, size - w_pad - 4, 54], radius=6, fill=fill, outline=outline, width=2)
        d.arc([size - w_pad - 10, 24, size - 4, 46], start=270, end=90, fill=outline, width=4)
        d.ellipse([w_pad + 2, 15, size - w_pad - 6, 22], fill=light, outline=outline, width=2)

    elif concept_id == "book":
        tilt = (variant % 2) * 4
        d.rectangle([12 + tilt, 12, 52, 54], fill=fill, outline=outline, width=2)
        d.rectangle([12 + tilt, 12, 20 + tilt, 54], fill=dark, outline=outline, width=2)
        d.rectangle([24 + tilt, 20, 46, 28], fill=(242, 236, 220, 255), outline=outline, width=1)
        d.line([(24 + tilt, 36), (46, 36)], fill=light, width=2)

    elif concept_id == "shoe":
        d.polygon([(10, 42), (16, 22), (32, 24), (40, 34), (56, 36), (56, 48), (10, 48)], fill=fill, outline=outline)
        d.rectangle([10, 46, 56, 52], fill=(238, 236, 228, 255), outline=outline, width=2)
        if variant % 2 == 1:
            d.line([(26, 28), (34, 34)], fill=(245, 245, 245, 255), width=2)

    elif concept_id == "umbrella":
        d.pieslice([8, 10, 56, 46], start=180, end=360, fill=fill, outline=outline, width=2)
        d.line([(cx, 10), (cx, 54)], fill=outline, width=3)
        d.arc([cx - 8, 48, cx + 2, 58], start=0, end=180, fill=outline, width=3)

    elif concept_id == "clock":
        d.ellipse([10, 10, 54, 54], fill=fill, outline=outline, width=3)
        d.ellipse([15, 15, 49, 49], fill=(246, 242, 232, 255), outline=outline, width=1)
        d.line([(cx, cy), (cx, 20)], fill=outline, width=2)
        d.line([(cx, cy), (cx + 10, cy + (4 if variant % 2 == 0 else -4))], fill=outline, width=2)

    elif concept_id == "cat":
        # Pointed ears + round face + whiskers
        d.polygon([(14, 24), (16, 8), (28, 18)], fill=fill, outline=outline)
        d.polygon([(50, 24), (48, 8), (36, 18)], fill=fill, outline=outline)
        d.ellipse([12, 16, 52, 54], fill=fill, outline=outline, width=2)
        d.ellipse([21, 28, 27, 34], fill=(24, 24, 24, 255))
        d.ellipse([37, 28, 43, 34], fill=(24, 24, 24, 255))
        d.polygon([(29, 36), (35, 36), (32, 41)], fill=(224, 128, 140, 255))
        d.line([(8, 36), (20, 38)], fill=outline, width=2)
        d.line([(44, 38), (56, 36)], fill=outline, width=2)

    elif concept_id == "dog":
        # Floppy ears + snout
        d.rounded_rectangle([6, 18, 18, 46], radius=5, fill=dark, outline=outline, width=2)
        d.rounded_rectangle([46, 18, 58, 46], radius=5, fill=dark, outline=outline, width=2)
        d.ellipse([14, 14, 50, 52], fill=fill, outline=outline, width=2)
        d.ellipse([22, 32, 42, 48], fill=light, outline=outline, width=1)
        d.ellipse([29, 34, 35, 40], fill=(24, 24, 24, 255))
        d.ellipse([22, 24, 27, 29], fill=(24, 24, 24, 255))
        d.ellipse([37, 24, 42, 29], fill=(24, 24, 24, 255))

    elif concept_id == "bird":
        # Body + wing + beak + tail
        d.ellipse([16, 22, 48, 48], fill=fill, outline=outline, width=2)
        d.ellipse([36, 12, 52, 28], fill=fill, outline=outline, width=2)
        d.polygon([(50, 18), (60, 21), (50, 25)], fill=(238, 174, 36, 255), outline=outline)
        d.polygon([(8, 28), (18, 32), (10, 42)], fill=dark, outline=outline)
        d.ellipse([22, 28, 40, 42], fill=light, outline=outline, width=1)
        d.ellipse([43, 17, 47, 21], fill=(20, 20, 20, 255))

    elif concept_id == "fish":
        d.polygon([(8, 20), (22, 32), (8, 44)], fill=dark, outline=outline)
        d.ellipse([18, 16, 56, 48], fill=fill, outline=outline, width=2)
        d.polygon([(30, 10), (42, 18), (28, 18)], fill=light, outline=outline)
        d.ellipse([44, 26, 49, 31], fill=(20, 20, 20, 255))
        if variant % 2 == 1:
            d.arc([28, 22, 40, 42], start=270, end=90, fill=outline, width=2)

    elif concept_id == "elephant":
        d.ellipse([6, 16, 24, 44], fill=dark, outline=outline, width=2)
        d.ellipse([40, 16, 58, 44], fill=dark, outline=outline, width=2)
        d.ellipse([16, 12, 48, 44], fill=fill, outline=outline, width=2)
        d.rounded_rectangle([27, 34, 37, 58], radius=4, fill=fill, outline=outline, width=2)
        d.ellipse([24, 24, 28, 28], fill=(20, 20, 20, 255))
        d.ellipse([36, 24, 40, 28], fill=(20, 20, 20, 255))

    elif concept_id == "turtle":
        d.ellipse([12, 16, 48, 48], fill=fill, outline=outline, width=2)
        d.ellipse([44, 24, 58, 38], fill=light, outline=outline, width=2)
        d.ellipse([14, 12, 24, 22], fill=dark, outline=outline, width=1)
        d.ellipse([14, 42, 24, 52], fill=dark, outline=outline, width=1)
        d.ellipse([36, 12, 46, 22], fill=dark, outline=outline, width=1)
        d.ellipse([36, 42, 46, 52], fill=dark, outline=outline, width=1)

    elif concept_id.endswith("_lock"):
        # Crisp padlock cutout (distinct shackle + body + keyhole)
        shackle_w = 12 + (variant % 2) * 2
        d.arc([cx - shackle_w, 8, cx + shackle_w, 34], start=180, end=360, fill=outline, width=6)
        d.arc([cx - shackle_w, 8, cx + shackle_w, 34], start=180, end=360, fill=light, width=3)
        d.rounded_rectangle([14, 24, 50, 56], radius=6, fill=fill, outline=outline, width=2)
        d.ellipse([cx - 4, 34, cx + 4, 42], fill=(24, 24, 28, 255))
        d.polygon([(cx - 3, 40), (cx + 3, 40), (cx + 5, 50), (cx - 5, 50)], fill=(24, 24, 28, 255))

    elif concept_id == "circle":
        r = 21 - (variant % 2) * 2
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=3)
        d.ellipse([cx - r + 7, cy - r + 7, cx + r - 7, cy + r - 7], outline=light, width=2)

    elif concept_id == "square":
        r = 20 - (variant % 2) * 2
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=3)
        d.rectangle([cx - r + 6, cy - r + 6, cx + r - 6, cy + r - 6], outline=light, width=2)

    elif concept_id == "triangle":
        d.polygon([(cx, 10), (54, 52), (10, 52)], fill=fill, outline=outline)
        d.line([(cx, 10), (54, 52), (10, 52), (cx, 10)], fill=outline, width=3)

    elif concept_id == "star":
        pts: list[tuple[float, float]] = []
        for i in range(10):
            angle = math.radians(-90 + i * 36)
            rad = 23 if i % 2 == 0 else 10
            pts.append((cx + rad * math.cos(angle), cy + rad * math.sin(angle)))
        d.polygon(pts, fill=fill, outline=outline)

    elif concept_id == "hexagon":
        pts = [(cx + 22 * math.cos(math.radians(60 * i)), cy + 22 * math.sin(math.radians(60 * i))) for i in range(6)]
        d.polygon(pts, fill=fill, outline=outline)

    elif concept_id == "car":
        d.rounded_rectangle([8, 28, 56, 46], radius=6, fill=fill, outline=outline, width=2)
        d.polygon([(16, 28), (22, 16), (42, 16), (48, 28)], fill=light, outline=outline)
        d.ellipse([14, 40, 26, 52], fill=(32, 32, 36, 255), outline=outline, width=2)
        d.ellipse([38, 40, 50, 52], fill=(32, 32, 36, 255), outline=outline, width=2)

    elif concept_id == "truck":
        d.rectangle([8, 16, 40, 44], fill=fill, outline=outline, width=2)
        d.rectangle([40, 24, 56, 44], fill=light, outline=outline, width=2)
        d.ellipse([14, 40, 26, 52], fill=(32, 32, 36, 255), outline=outline, width=2)
        d.ellipse([42, 40, 54, 52], fill=(32, 32, 36, 255), outline=outline, width=2)

    elif concept_id == "plane":
        d.ellipse([8, 26, 56, 38], fill=fill, outline=outline, width=2)
        d.polygon([(24, 28), (34, 8), (40, 28)], fill=light, outline=outline)
        d.polygon([(24, 36), (34, 56), (40, 36)], fill=light, outline=outline)
        d.polygon([(8, 28), (16, 18), (20, 28)], fill=dark, outline=outline)

    elif concept_id == "boat":
        d.polygon([(10, 36), (54, 36), (46, 52), (18, 52)], fill=fill, outline=outline)
        d.polygon([(30, 10), (30, 36), (48, 34)], fill=(244, 240, 230, 255), outline=outline)
        d.line([(30, 10), (30, 36)], fill=outline, width=3)

    elif concept_id == "train":
        d.rectangle([10, 20, 54, 44], fill=fill, outline=outline, width=2)
        d.rectangle([14, 10, 24, 20], fill=dark, outline=outline, width=2)
        d.rectangle([38, 24, 50, 34], fill=light, outline=outline, width=1)
        for wx in (16, 30, 44):
            d.ellipse([wx, 40, wx + 10, 50], fill=(32, 32, 36, 255), outline=outline, width=2)

    elif concept_id == "bicycle":
        d.ellipse([8, 30, 26, 48], outline=outline, width=3)
        d.ellipse([38, 30, 56, 48], outline=outline, width=3)
        d.line([(17, 39), (32, 22), (47, 39), (17, 39)], fill=fill, width=3)
        d.line([(32, 22), (44, 18)], fill=outline, width=3)

    elif concept_id.startswith("letter_") or concept_id.startswith("num_"):
        glyph = concept_id.split("_", 1)[1].upper()
        _draw_glyph_card(d, glyph, variant=variant, fill=fill, light=light, outline=outline)

    else:
        d.ellipse([12, 12, 52, 52], fill=fill, outline=outline, width=2)

    return img


def _draw_glyph_card(
    d: ImageDraw.ImageDraw,
    glyph: str,
    variant: int,
    fill: tuple[int, int, int, int],
    light: tuple[int, int, int, int],
    outline: tuple[int, int, int, int],
) -> None:
    """Draw a crisp, OS-independent multi-exemplar RGBA letter/number badge cutout."""
    # Vary badge silhouette slightly across exemplars (rounded card, chamfered badge, bold pill)
    pad = 6 + (variant % 2) * 2
    radius = 10 if variant % 2 == 0 else 4
    d.rounded_rectangle(
        [pad, pad, 64 - pad, 64 - pad],
        radius=radius,
        fill=(248, 245, 238, 255),
        outline=fill,
        width=4,
    )
    if variant >= 2:
        d.rounded_rectangle(
            [pad + 4, pad + 4, 64 - pad - 4, 64 - pad - 4],
            radius=max(2, radius - 3),
            outline=light,
            width=2,
        )

    # Bold geometric stroke polylines in a 64x64 box (inner glyph box: x in [20..44], y in [16..48])
    stroke_w = 5 if variant % 2 == 0 else 6
    strokes: dict[str, list[list[tuple[int, int]]]] = {
        "A": [[(20, 48), (32, 16), (44, 48)], [(24, 36), (40, 36)]],
        "B": [
            [(22, 16), (22, 48)],
            [(22, 16), (38, 16), (42, 22), (38, 31), (22, 31)],
            [(22, 31), (40, 31), (44, 39), (39, 48), (22, 48)],
        ],
        "C": [[(43, 21), (36, 16), (25, 18), (20, 32), (25, 46), (36, 48), (43, 43)]],
        "D": [[(22, 16), (22, 48)], [(22, 16), (36, 17), (44, 26), (44, 38), (36, 47), (22, 48)]],
        "E": [[(42, 16), (22, 16), (22, 48), (42, 48)], [(22, 32), (38, 32)]],
        "F": [[(42, 16), (22, 16), (22, 48)], [(22, 32), (38, 32)]],
        "G": [[(43, 21), (36, 16), (24, 18), (20, 32), (24, 46), (38, 48), (43, 40), (43, 33), (33, 33)]],
        "H": [[(22, 16), (22, 48)], [(42, 16), (42, 48)], [(22, 32), (42, 32)]],
        "Z": [[(20, 17), (44, 17), (20, 47), (44, 47)]],
        "0": [[(24, 17), (40, 17), (44, 32), (40, 47), (24, 47), (20, 32), (24, 17)], [(26, 41), (38, 23)]],
        "1": [[(25, 22), (33, 16), (33, 48)], [(24, 48), (42, 48)]],
        "2": [[(21, 23), (27, 16), (39, 16), (43, 23), (40, 31), (21, 47), (44, 47)]],
        "3": [[(21, 18), (39, 17), (42, 24), (32, 31), (43, 38), (39, 47), (21, 46)]],
        "4": [[(38, 48), (38, 16), (20, 37), (45, 37)]],
        "5": [[(42, 17), (22, 17), (22, 30), (38, 30), (43, 37), (38, 47), (21, 46)]],
        "6": [[(41, 18), (28, 16), (21, 26), (21, 42), (28, 48), (40, 46), (43, 37), (38, 31), (22, 32)]],
        "7": [[(20, 17), (44, 17), (29, 48)]],
        "8": [
            [
                (26, 31),
                (22, 23),
                (28, 16),
                (36, 16),
                (42, 23),
                (38, 31),
                (26, 31),
                (20, 39),
                (26, 48),
                (38, 48),
                (44, 39),
                (38, 31),
            ]
        ],
        "9": [[(23, 46), (36, 48), (43, 38), (43, 22), (36, 16), (24, 18), (21, 27), (26, 33), (42, 32)]],
    }
    for poly in strokes.get(glyph, [[(20, 20), (44, 44)]]):
        d.line(poly, fill=outline, width=stroke_w + 2, joint="curve")
        d.line(poly, fill=fill, width=stroke_w, joint="curve")


def build_demo_library(seed: int = 42, exemplars_per_concept: int = 4) -> AssetLibrary:
    """Build an offline, deterministic multi-exemplar RGBA cutout library with exact alpha masks."""
    _ = seed  # reserved for future stochastic demo textures
    cutouts: dict[str, list[CutoutAsset]] = {}
    bg_names: set[str] = set()
    door_names: set[str] = set()

    for spec in CONCEPT_SPECS:
        if spec.train_confounder.startswith("door_"):
            door_names.add(spec.train_confounder)
        else:
            bg_names.add(spec.train_confounder)

        items: list[CutoutAsset] = []
        for variant in range(exemplars_per_concept):
            rgba = _draw_concept_cutout(spec.concept_id, variant=variant)
            alpha = np.asarray(rgba, dtype=np.uint8)[:, :, 3]
            mask = (alpha >= 128).astype(np.float32)
            split = "train" if variant < max(1, exemplars_per_concept - 1) else "unseen"
            items.append(
                CutoutAsset(
                    concept_id=spec.concept_id,
                    exemplar_id=f"{spec.concept_id}_v{variant}",
                    split=split,
                    rgba=rgba,
                    mask=mask,
                    source="demo_vector",
                    mask_mode="demo_vector",
                    color_label=spec.color,
                )
            )
        cutouts[spec.concept_id] = items

    backgrounds = {name: _draw_textured_background(name) for name in sorted(bg_names)}
    doors = {name: _draw_door(name) for name in sorted(door_names)}
    return AssetLibrary(cutouts=cutouts, backgrounds=backgrounds, doors=doors, source_name="demo")


def export_demo_assets(target_dir: str | Path) -> Path:
    """Export the demo RGBA cutouts, backgrounds, doors, and manifest.json to disk."""
    lib = build_demo_library()
    root = Path(target_dir)
    root.mkdir(parents=True, exist_ok=True)

    for cid, items in lib.cutouts.items():
        spec = CONCEPTS_BY_ID[cid]
        c_dir = root / spec.domain / cid
        c_dir.mkdir(parents=True, exist_ok=True)
        for item in items:
            item.rgba.save(c_dir / f"{item.exemplar_id}.png")

    bg_dir = root / "backgrounds"
    bg_dir.mkdir(parents=True, exist_ok=True)
    for name, img in lib.backgrounds.items():
        img.save(bg_dir / f"{name}.png")

    door_dir = root / "doors"
    door_dir.mkdir(parents=True, exist_ok=True)
    for name, img in lib.doors.items():
        img.save(door_dir / f"{name}.png")

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(lib.manifest_summary(), indent=2), encoding="utf-8")
    return manifest_path
