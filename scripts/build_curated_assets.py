"""Build a curated Mixed Pack (Multi-style 3D/Flat Clipart + Real rembg-Segmented Photos + Real Photo BGs/Doors).

Uses verified open-license clipart (Microsoft Fluent 3D [MIT], Google Noto [Apache-2.0], Twemoji [CC-BY-4.0]),
human-vetted Wikipedia article lead photographs (fetched via MediaWiki pageimages API and segmented locally via rembg),
and genuine Windows TTF fonts for multi-font visual letter/number cards.

Usage:
  .venv/Scripts/python.exe scripts/build_curated_assets.py --out assets/curated
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from rembg import new_session, remove

from engine.assets import COLOR_RGB, build_demo_library
from engine.concepts import CONCEPTS_BY_ID

UA = "GeneralizationLabAssetBuilder/0.3 (https://github.com/Renso0905/generalization-lab; research benchmark)"
SIZE = 128

CLIPART_SPECS: dict[str, dict[str, object]] = {
    "fork": {
        "fluent3d": [("Fork and knife", "fork_and_knife_3d.png")],
        "hex": ["1f374"],
        "wiki_pages": ["Fork", "Spork", "Salad_fork", "Pastry_fork", "Pitchfork"],
    },
    "cup": {
        "fluent3d": [
            ("Hot beverage", "hot_beverage_3d.png"),
            ("Cup with straw", "cup_with_straw_3d.png"),
            ("Teacup without handle", "teacup_without_handle_3d.png"),
        ],
        "hex": ["2615", "1f964", "1f375"],
        "wiki_pages": ["Coffee_cup", "Mug", "Teacup", "Paper_cup"],
    },
    "book": {
        "fluent3d": [
            ("Open book", "open_book_3d.png"),
            ("Closed book", "closed_book_3d.png"),
            ("Blue book", "blue_book_3d.png"),
        ],
        "hex": ["1f4d6", "1f4d5", "1f4d8"],
        "wiki_pages": ["Book", "Hardcover", "Paperback", "Notebook"],
    },
    "shoe": {
        "fluent3d": [
            ("Running shoe", "running_shoe_3d.png"),
            ("Hiking boot", "hiking_boot_3d.png"),
            ("Mans shoe", "mans_shoe_3d.png"),
        ],
        "hex": ["1f45f", "1f97e", "1f45e"],
        "wiki_pages": ["Sneakers", "Oxford_shoe", "Hiking_boot", "Loafer"],
    },
    "umbrella": {
        "fluent3d": [("Umbrella", "umbrella_3d.png"), ("Closed umbrella", "closed_umbrella_3d.png")],
        "hex": ["2602", "2614"],
        "wiki_pages": ["Umbrella", "Oil-paper_umbrella", "Beach_umbrella"],
    },
    "clock": {
        "fluent3d": [("Alarm clock", "alarm_clock_3d.png"), ("Mantelpiece clock", "mantelpiece_clock_3d.png")],
        "hex": ["23f0", "1f570"],
        "wiki_pages": ["Alarm_clock", "Wall_clock", "Mantel_clock", "Pendulum_clock"],
    },
    "cat": {
        "fluent3d": [("Cat", "cat_3d.png"), ("Cat face", "cat_face_3d.png"), ("Black cat", "black_cat_3d.png")],
        "hex": ["1f408", "1f431"],
        "wiki_pages": ["Tabby_cat", "British_Shorthair", "Siamese_cat", "Maine_Coon"],
    },
    "dog": {
        "fluent3d": [("Dog", "dog_3d.png"), ("Dog face", "dog_face_3d.png"), ("Poodle", "poodle_3d.png")],
        "hex": ["1f415", "1f436", "1f429"],
        "wiki_pages": ["Golden_Retriever", "Beagle", "Labrador_Retriever", "Border_Collie"],
    },
    "bird": {
        "fluent3d": [("Bird", "bird_3d.png"), ("Eagle", "eagle_3d.png"), ("Parrot", "parrot_3d.png")],
        "hex": ["1f426", "1f985", "1f99c"],
        "wiki_pages": ["European_robin", "Blue_jay", "Northern_cardinal", "Bald_eagle"],
    },
    "fish": {
        "fluent3d": [
            ("Fish", "fish_3d.png"),
            ("Tropical fish", "tropical_fish_3d.png"),
            ("Blowfish", "blowfish_3d.png"),
        ],
        "hex": ["1f41f", "1f420", "1f421"],
        "wiki_pages": ["Goldfish", "Ocellaris_clownfish", "Siamese_fighting_fish", "Blue_tang"],
    },
    "elephant": {
        "fluent3d": [("Elephant", "elephant_3d.png")],
        "hex": ["1f418"],
        "wiki_pages": ["African_bush_elephant", "Asian_elephant", "African_forest_elephant"],
    },
    "turtle": {
        "fluent3d": [("Turtle", "turtle_3d.png")],
        "hex": ["1f422"],
        "wiki_pages": ["Green_sea_turtle", "Red-eared_slider", "Eastern_box_turtle"],
    },
    "car": {
        "fluent3d": [
            ("Automobile", "automobile_3d.png"),
            ("Taxi", "taxi_3d.png"),
            ("Sport utility vehicle", "sport_utility_vehicle_3d.png"),
        ],
        "hex": ["1f697", "1f695", "1f699"],
        "wiki_pages": ["Sedan_(automobile)", "Hatchback", "Sports_car", "Station_wagon"],
    },
    "truck": {
        "fluent3d": [
            ("Delivery truck", "delivery_truck_3d.png"),
            ("Pickup truck", "pickup_truck_3d.png"),
            ("Articulated lorry", "articulated_lorry_3d.png"),
        ],
        "hex": ["1f69a", "1f6fb", "1f69b"],
        "wiki_pages": ["Pickup_truck", "Box_truck", "Semi-trailer_truck", "Dump_truck"],
    },
    "plane": {
        "fluent3d": [("Airplane", "airplane_3d.png"), ("Small airplane", "small_airplane_3d.png")],
        "hex": ["2708", "1f6e9"],
        "wiki_pages": ["Cessna_172", "Boeing_737", "Airbus_A320_family", "Biplane"],
    },
    "boat": {
        "fluent3d": [
            ("Sailboat", "sailboat_3d.png"),
            ("Speedboat", "speedboat_3d.png"),
            ("Motor boat", "motor_boat_3d.png"),
        ],
        "hex": ["26f5", "1f6a4", "1f6e5"],
        "wiki_pages": ["Sailboat", "Motorboat", "Rowboat", "Canoe"],
    },
    "train": {
        "fluent3d": [("Locomotive", "locomotive_3d.png"), ("Train", "train_3d.png")],
        "hex": ["1f682", "1f686"],
        "wiki_pages": ["Steam_locomotive", "Diesel_locomotive", "TGV", "Passenger_train"],
    },
    "bicycle": {
        "fluent3d": [("Bicycle", "bicycle_3d.png")],
        "hex": ["1f6b2"],
        "wiki_pages": ["Bicycle", "Road_bicycle", "Mountain_bike", "Utility_bicycle"],
    },
}

LOCK_BASE_SPECS = {
    "fluent3d": [("Locked", "locked_3d.png"), ("Unlocked", "unlocked_3d.png")],
    "hex": ["1f512", "1f513"],
    "wiki_pages": ["Padlock", "Combination_lock", "Master_Lock"],
}

BACKGROUND_PAGES: dict[str, str] = {
    "kitchen_tile": "Ceramic_tile",
    "wood_table": "Parquetry",
    "library_shelf": "Bookcase",
    "hallway_mat": "Burlap",
    "rain_slate": "Slate",
    "plaster_wall": "Stucco",
    "living_carpet": "Carpet",
    "meadow_grass": "Lawn",
    "sky_clouds": "Cumulus_cloud",
    "coral_water": "Coral_reef",
    "savanna_sand": "Sand_dune",
    "pond_moss": "Moss",
    "arena_sand": "Beach",
    "arena_mint": "Meadow",
    "arena_ochre": "Sandstone",
    "arena_slate": "Concrete",
    "arena_plum": "Lavandula",
    "asphalt_road": "Road_surface",
    "gravel_yard": "Gravel",
    "runway_sky": "Stratus_cloud",
    "harbor_waves": "Wind_wave",
    "rail_ballast": "Track_ballast",
    "brick_path": "Brickwork",
}

DOOR_PAGES: dict[str, tuple[str, tuple[int, int, int]]] = {
    "door_brown": ("Mahogany", (132, 78, 42)),
    "door_white": ("Limestone", (232, 232, 228)),
    "door_steel": ("Brushed_metal", (96, 112, 128)),
    "door_oak": ("Plywood", (196, 148, 86)),
    "door_charcoal": ("Basalt", (54, 58, 64)),
}

FONT_FILES = [
    ("georgia_bold", r"C:\Windows\Fonts\georgiab.ttf"),
    ("impact", r"C:\Windows\Fonts\impact.ttf"),
    ("courier_bold", r"C:\Windows\Fonts\courbd.ttf"),
    ("trebuchet_bold", r"C:\Windows\Fonts\trebucbd.ttf"),
    ("comic_bold", r"C:\Windows\Fonts\comicbd.ttf"),
    ("times_bold", r"C:\Windows\Fonts\timesbd.ttf"),
]


def _http_get(url: str, timeout: int = 20, max_retries: int = 3) -> bytes | None:
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = 3.0 * (attempt + 1)
                time.sleep(wait)
                continue
            return None
        except Exception:
            return None
    return None


def _normalize_rgba_cutout(img: Image.Image, target_size: int = SIZE, pad_frac: float = 0.08) -> Image.Image | None:
    """Tightly crop an RGBA cutout around its alpha bounding box and fit cleanly into target_size."""
    rgba = img.convert("RGBA")
    alpha = np.asarray(rgba, dtype=np.uint8)[:, :, 3]
    ys, xs = np.where(alpha >= 96)
    if len(xs) < 25 or len(ys) < 25:
        return None

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cropped = rgba.crop((x0, y0, x1, y1))

    cw, ch = cropped.size
    if cw < 12 or ch < 12 or max(cw, ch) / max(1, min(cw, ch)) > 6.0:
        return None

    inner = int(round(target_size * (1.0 - 2 * pad_frac)))
    scale = min(inner / cw, inner / ch)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    canvas.paste(resized, ((target_size - nw) // 2, (target_size - nh) // 2), resized)

    out_alpha = np.asarray(canvas, dtype=np.uint8)[:, :, 3]
    fg_frac = float((out_alpha >= 128).mean())
    if not (0.06 <= fg_frac <= 0.88):
        return None
    return canvas


def _resolve_wikipedia_pageimages(titles: list[str], thumb_size: int = 360) -> dict[str, tuple[str, str]]:
    """Batch-resolve English Wikipedia article lead images via MediaWiki pageimages API (up to 40 per call)."""
    resolved: dict[str, tuple[str, str]] = {}
    unique_titles = list(dict.fromkeys(titles))
    for i in range(0, len(unique_titles), 40):
        chunk = unique_titles[i : i + 40]
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "titles": "|".join(chunk),
                "redirects": "1",
                "prop": "pageimages",
                "piprop": "thumbnail|name",
                "pithumbsize": str(thumb_size),
                "format": "json",
            }
        )
        raw = _http_get(f"https://en.wikipedia.org/w/api.php?{params}")
        time.sleep(0.35)
        if not raw:
            continue
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            continue

        query = data.get("query", {})
        # Build reverse lookup through normalized + redirects so callers can look up by original title
        norm_map = {n["from"]: n["to"] for n in query.get("normalized", [])}
        redir_map = {r["from"]: r["to"] for r in query.get("redirects", [])}

        page_by_final_title: dict[str, tuple[str, str]] = {}
        for page in query.get("pages", {}).values():
            title = str(page.get("title", ""))
            thumb = page.get("thumbnail", {})
            src = str(thumb.get("source", ""))
            img_name = str(page.get("pageimage", ""))
            if src and not img_name.lower().endswith(".svg"):
                wiki_page = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                page_by_final_title[title] = (src, wiki_page)

        for orig in chunk:
            cur = orig
            cur = norm_map.get(cur, cur)
            cur = redir_map.get(cur, cur)
            cur = norm_map.get(cur, cur)
            if cur in page_by_final_title:
                resolved[orig] = page_by_final_title[cur]
    return resolved


def _download_photo(url: str) -> Image.Image | None:
    raw = _http_get(url)
    time.sleep(0.45)  # polite pacing to Wikimedia CDN
    if not raw:
        return None
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img
    except Exception:
        return None


def _frame_textured_door(tex_rgb: Image.Image, tint_rgb: tuple[int, int, int]) -> Image.Image:
    """Turn a real photographic surface texture into a realistic paneled door tinted toward its door color."""
    fitted = ImageOps.fit(tex_rgb.convert("RGB"), (SIZE, SIZE), method=Image.Resampling.LANCZOS)
    arr = np.asarray(fitted, dtype=np.float32) / 255.0
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    # Preserve real photographic grain/texture while ensuring distinct door-color identity
    tr, tg, tb = [c / 255.0 for c in tint_rgb]
    blended = np.zeros_like(arr)
    for ch, t_val in enumerate((tr, tg, tb)):
        tex_mod = np.clip(0.35 * arr[:, :, ch] + 0.65 * (t_val * (0.62 + 0.72 * lum)), 0.0, 1.0)
        blended[:, :, ch] = tex_mod
    door = Image.fromarray((blended * 255.0).astype(np.uint8))
    d = ImageDraw.Draw(door)
    dark = tuple(max(0, int(c * 0.45)) for c in tint_rgb)
    light = tuple(min(255, int(c * 1.25 + 24)) for c in tint_rgb)
    # Subtle architectural frame + two recessed panels + door-tinted handle (avoid bright gold distraction)
    handle_fill = tuple(min(255, int(c * 0.85 + 28)) for c in tint_rgb)
    d.rectangle([0, 0, SIZE - 1, SIZE - 1], outline=dark, width=6)
    d.rectangle([18, 14, SIZE - 18, 58], outline=dark, width=3)
    d.rectangle([21, 17, SIZE - 21, 55], outline=light, width=1)
    d.rectangle([18, 68, SIZE - 18, SIZE - 14], outline=dark, width=3)
    d.rectangle([21, 71, SIZE - 21, SIZE - 17], outline=light, width=1)
    d.ellipse([SIZE - 28, SIZE // 2 - 6, SIZE - 16, SIZE // 2 + 6], fill=handle_fill, outline=dark, width=2)
    return door


def _tint_lock_rgba(lock_rgba: Image.Image, target_rgb: tuple[int, int, int]) -> Image.Image:
    """Color-grade a padlock RGBA cutout to silver/gold/red/blue/purple without washing out flat icons."""
    arr = np.asarray(lock_rgba.convert("RGBA"), dtype=np.float32)
    rgb = arr[:, :, :3] / 255.0
    alpha = arr[:, :, 3]
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # Map luminance gently into [0.22, 0.96] so flat Twemoji icons keep solid target color instead of pure white
    lum_scaled = np.clip(0.22 + lum * 0.74, 0.15, 0.96)
    tr, tg, tb = [c / 255.0 for c in target_rgb]
    out = np.zeros_like(arr)
    # Only add mild specular highlight on very bright 3D pixels (lum > 0.88)
    spec = np.clip((lum - 0.88) / 0.12, 0.0, 1.0) * 0.25
    out[:, :, 0] = np.clip(lum_scaled * tr * 1.12 + spec, 0.0, 1.0) * 255.0
    out[:, :, 1] = np.clip(lum_scaled * tg * 1.12 + spec, 0.0, 1.0) * 255.0
    out[:, :, 2] = np.clip(lum_scaled * tb * 1.12 + spec, 0.0, 1.0) * 255.0
    out[:, :, 3] = alpha
    return Image.fromarray(out.astype(np.uint8))


def _render_multifont_glyph(glyph: str, rgb: tuple[int, int, int], font_path: str, idx: int) -> Image.Image:
    """Render a crisp multi-font letter/number card using genuine system TTF typography."""
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = 12 + (idx % 2) * 4
    radius = 18 if idx % 2 == 0 else 8
    fill = (*rgb, 255)
    outline = (24, 24, 28, 255)
    d.rounded_rectangle(
        [pad, pad, SIZE - pad, SIZE - pad],
        radius=radius,
        fill=(248, 245, 238, 255),
        outline=fill,
        width=6,
    )
    font = ImageFont.truetype(font_path, size=68)
    bbox = d.textbbox((0, 0), glyph, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (SIZE - tw) / 2.0 - bbox[0]
    ty = (SIZE - th) / 2.0 - bbox[1]
    d.text((tx, ty), glyph, font=font, fill=fill, stroke_width=2, stroke_fill=outline)
    return img


def _render_contact_grid(
    rows_to_show: list[tuple[str, list[Path]]], out_path: Path, tile: int = 72, cols: int = 10
) -> Path:
    label_w = 118
    w = label_w + cols * (tile + 4) + 8
    h = max(1, len(rows_to_show)) * (tile + 6) + 12
    sheet = Image.new("RGB", (w, h), (30, 32, 36))
    draw = ImageDraw.Draw(sheet)

    for r_idx, (label, paths) in enumerate(rows_to_show):
        y = 6 + r_idx * (tile + 6)
        draw.text((8, y + tile // 2 - 6), label, fill=(230, 226, 218))
        for c_idx, p in enumerate(paths[:cols]):
            x = label_w + c_idx * (tile + 4)
            cell = Image.new("RGBA", (tile, tile), (52, 54, 60, 255))
            cd = ImageDraw.Draw(cell)
            for gy in range(0, tile, 12):
                for gx in range(0, tile, 12):
                    if ((gx // 12) + (gy // 12)) % 2 == 0:
                        cd.rectangle([gx, gy, gx + 11, gy + 11], fill=(70, 72, 78, 255))
            im = Image.open(p).convert("RGBA").resize((tile, tile), Image.Resampling.LANCZOS)
            cell.alpha_composite(im)
            sheet.paste(cell.convert("RGB"), (x, y))

    sheet.save(out_path)
    return out_path


def _build_contact_sheets(out_root: Path) -> tuple[Path, Path]:
    """Generate (1) full Mixed Pack contact sheet and (2) real-photos-only QA contact sheet."""
    full_groups = [
        ("Tact: fork", out_root / "everyday_objects" / "fork"),
        ("Tact: cup", out_root / "everyday_objects" / "cup"),
        ("Tact: book", out_root / "everyday_objects" / "book"),
        ("Tact: shoe", out_root / "everyday_objects" / "shoe"),
        ("List: cat", out_root / "animals" / "cat"),
        ("List: dog", out_root / "animals" / "dog"),
        ("List: bird", out_root / "animals" / "bird"),
        ("List: fish", out_root / "animals" / "fish"),
        ("Mand: silver", out_root / "locks" / "silver_lock"),
        ("Mand: gold", out_root / "locks" / "gold_lock"),
        ("Match: car", out_root / "vehicles" / "car"),
        ("Match: truck", out_root / "vehicles" / "truck"),
        ("Match: plane", out_root / "vehicles" / "plane"),
        ("Match: boat", out_root / "vehicles" / "boat"),
        ("Rel: D & 6", out_root / "letters" / "letter_d"),
        ("Doors", out_root / "doors"),
        ("Real BGs", out_root / "backgrounds"),
    ]
    full_rows: list[tuple[str, list[Path]]] = []
    for label, folder in full_groups:
        if folder.is_dir():
            imgs = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".png")
            if imgs:
                full_rows.append((label, imgs[:10]))
    full_sheet = _render_contact_grid(full_rows, out_root / "contact_sheet.png", cols=10)

    # Dedicated real-photos-only QA sheet (all 04_photo_* cutouts + locks + doors + all 23 real BGs)
    photo_rows: list[tuple[str, list[Path]]] = []
    for cid in CLIPART_SPECS:
        concept = CONCEPTS_BY_ID[cid]
        folder = out_root / concept.domain / cid
        if folder.is_dir():
            photos = sorted(p for p in folder.iterdir() if p.name.startswith("04_photo_"))
            if photos:
                photo_rows.append((f"photo:{cid}", photos))
    lock_photos = sorted((out_root / "locks" / "gold_lock").glob("04_photo_*.png"))
    if lock_photos:
        photo_rows.append(("photo:lock", lock_photos))
    if (out_root / "doors").is_dir():
        photo_rows.append(("real doors", sorted((out_root / "doors").glob("*.png"))))
    if (out_root / "backgrounds").is_dir():
        bgs = sorted((out_root / "backgrounds").glob("*.png"))
        for idx in range(0, len(bgs), 10):
            photo_rows.append((f"real BGs {idx // 10 + 1}", bgs[idx : idx + 10]))
    photo_sheet = _render_contact_grid(photo_rows, out_root / "photos_qa_sheet.png", cols=10)
    return full_sheet, photo_sheet


def build_curated_pack(out_root: Path, photos_per_concept: int = 2, clean: bool = True) -> None:
    if clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    rembg_session = new_session("u2netp")
    demo = build_demo_library()

    # Batch-resolve ALL Wikipedia article lead images in just 2-3 API calls!
    all_titles: list[str] = []
    for spec_cfg in CLIPART_SPECS.values():
        all_titles.extend(spec_cfg.get("wiki_pages", []))  # type: ignore[arg-type]
    all_titles.extend(LOCK_BASE_SPECS["wiki_pages"])  # type: ignore[arg-type]
    all_titles.extend(BACKGROUND_PAGES.values())
    all_titles.extend(t for t, _ in DOOR_PAGES.values())
    print(f"Resolving {len(set(all_titles))} Wikipedia article lead photographs...", flush=True)
    wiki_map = _resolve_wikipedia_pageimages(all_titles, thumb_size=360)
    print(f"Resolved {len(wiki_map)}/{len(set(all_titles))} Wikipedia lead images.", flush=True)

    credits: list[str] = [
        "# Curated Assets Attribution & License Manifest",
        "",
        "- **Microsoft Fluent Emoji (3D):** MIT License (`microsoft/fluentui-emoji`)",
        "- **Google Noto Emoji:** Apache 2.0 License (`googlefonts/noto-emoji`)",
        "- **Twemoji:** CC-BY 4.0 License (`jdecked/twemoji`)",
        "- **Real Photographs, Doors & Backgrounds:** English Wikipedia article lead images / "
        "Wikimedia Commons (CC-BY-SA / CC0 / Public Domain; segmented locally with `rembg` u2netp)",
        "",
        "## Downloaded Sources",
        "",
    ]

    # 1. Mixed Pack for Objects, Animals, Vehicles
    for cid, spec_cfg in CLIPART_SPECS.items():
        concept = CONCEPTS_BY_ID[cid]
        c_dir = out_root / concept.domain / cid
        c_dir.mkdir(parents=True, exist_ok=True)
        saved = 0

        for folder_name, fname in spec_cfg.get("fluent3d", []):  # type: ignore[union-attr]
            enc_folder = urllib.parse.quote(folder_name)
            url = f"https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/{enc_folder}/3D/{fname}"
            raw = _http_get(url)
            if raw:
                norm = _normalize_rgba_cutout(Image.open(io.BytesIO(raw)))
                if norm is not None:
                    out_p = c_dir / f"01_fluent3d_{saved:02d}.png"
                    norm.save(out_p)
                    credits.append(f"- `{concept.domain}/{cid}/{out_p.name}`: {url} (MIT)")
                    saved += 1

        for hex_code in spec_cfg.get("hex", []):  # type: ignore[union-attr]
            url = f"https://fonts.gstatic.com/s/e/notoemoji/latest/{hex_code}/512.png"
            raw = _http_get(url)
            if raw:
                norm = _normalize_rgba_cutout(Image.open(io.BytesIO(raw)))
                if norm is not None:
                    out_p = c_dir / f"02_noto_{hex_code}.png"
                    norm.save(out_p)
                    credits.append(f"- `{concept.domain}/{cid}/{out_p.name}`: {url} (Apache-2.0)")
                    saved += 1

        for hex_code in spec_cfg.get("hex", []):  # type: ignore[union-attr]
            url = f"https://cdn.jsdelivr.net/gh/jdecked/twemoji@latest/assets/72x72/{hex_code}.png"
            raw = _http_get(url)
            if raw:
                norm = _normalize_rgba_cutout(Image.open(io.BytesIO(raw)))
                if norm is not None:
                    out_p = c_dir / f"03_twemoji_{hex_code}.png"
                    norm.save(out_p)
                    credits.append(f"- `{concept.domain}/{cid}/{out_p.name}`: {url} (CC-BY-4.0)")
                    saved += 1

        photo_saved = 0
        seen_urls: set[str] = set()
        for page_title in spec_cfg.get("wiki_pages", []):  # type: ignore[union-attr]
            if photo_saved >= photos_per_concept:
                break
            entry = wiki_map.get(str(page_title))
            if not entry:
                continue
            thumb_url, page_url = entry
            if thumb_url in seen_urls:
                continue
            seen_urls.add(thumb_url)
            pil_img = _download_photo(thumb_url)
            if pil_img is None:
                continue
            rgba_in = pil_img.convert("RGBA")
            alpha = np.asarray(rgba_in, dtype=np.uint8)[:, :, 3]
            if int(alpha.min()) < 245 and int(alpha.max()) >= 128:
                cut = rgba_in
            else:
                cut = remove(pil_img.convert("RGB"), session=rembg_session)
            norm = _normalize_rgba_cutout(cut)
            if norm is not None:
                out_p = c_dir / f"04_photo_{photo_saved:02d}.png"
                norm.save(out_p)
                credits.append(f"- `{concept.domain}/{cid}/{out_p.name}`: {page_url} (Wikipedia/Commons, rembg cutout)")
                photo_saved += 1
                saved += 1

        print(f"[{concept.domain}/{cid}] saved {saved} exemplars ({photo_saved} real photos)", flush=True)

    # 2. Locks (Fluent 3D + Noto + Twemoji + real segmented padlock photos, richly tinted per key color!)
    base_locks: list[tuple[str, Image.Image, str]] = []
    for folder_name, fname in LOCK_BASE_SPECS["fluent3d"]:  # type: ignore[index]
        url = f"https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/{urllib.parse.quote(folder_name)}/3D/{fname}"
        raw = _http_get(url)
        if raw:
            norm = _normalize_rgba_cutout(Image.open(io.BytesIO(raw)))
            if norm is not None:
                base_locks.append((f"01_fluent3d_{fname[:-4]}", norm, f"{url} (MIT)"))
    for hex_code in LOCK_BASE_SPECS["hex"]:  # type: ignore[index]
        for tag, url, lic in [
            (
                f"02_noto_{hex_code}",
                f"https://fonts.gstatic.com/s/e/notoemoji/latest/{hex_code}/512.png",
                "Apache-2.0",
            ),
            (
                f"03_twemoji_{hex_code}",
                f"https://cdn.jsdelivr.net/gh/jdecked/twemoji@latest/assets/72x72/{hex_code}.png",
                "CC-BY-4.0",
            ),
        ]:
            raw = _http_get(url)
            if raw:
                norm = _normalize_rgba_cutout(Image.open(io.BytesIO(raw)))
                if norm is not None:
                    base_locks.append((tag, norm, f"{url} ({lic})"))
    lock_photos = 0
    for page_title in LOCK_BASE_SPECS["wiki_pages"]:  # type: ignore[index]
        if lock_photos >= 2:
            break
        entry = wiki_map.get(str(page_title))
        if not entry:
            continue
        thumb_url, page_url = entry
        pil_img = _download_photo(thumb_url)
        if pil_img is None:
            continue
        cut = remove(pil_img.convert("RGB"), session=rembg_session)
        norm = _normalize_rgba_cutout(cut)
        if norm is not None:
            base_locks.append((f"04_photo_lock_{lock_photos:02d}", norm, f"{page_url} (Wikipedia/Commons)"))
            lock_photos += 1

    for lock_cid in ("silver_lock", "gold_lock", "red_lock", "blue_lock", "purple_lock"):
        spec = CONCEPTS_BY_ID[lock_cid]
        c_dir = out_root / "locks" / lock_cid
        c_dir.mkdir(parents=True, exist_ok=True)
        target_rgb = COLOR_RGB[spec.color]
        for tag, base_img, src_info in base_locks:
            tinted = _tint_lock_rgba(base_img, target_rgb)
            out_p = c_dir / f"{tag}.png"
            tinted.save(out_p)
            credits.append(f"- `locks/{lock_cid}/{out_p.name}`: tinted from {src_info}")
        print(f"[locks/{lock_cid}] saved {len(base_locks)} exemplars ({lock_photos} real padlock photos)", flush=True)

    # 3. Shapes (keep exact canonical color for Tier 3 Cross-Task -> Mand consistency)
    shape_fluent = {
        "circle": ("Red circle", "red_circle_3d.png", "1f534"),
        "square": ("Blue square", "blue_square_3d.png", "1f7e6"),
        "triangle": ("Red triangle pointed up", "red_triangle_pointed_up_3d.png", "1f53a"),
        "star": ("Star", "star_3d.png", "2b50"),
    }
    for shape_cid in ("circle", "square", "triangle", "star", "hexagon"):
        spec = CONCEPTS_BY_ID[shape_cid]
        c_dir = out_root / "shapes" / shape_cid
        c_dir.mkdir(parents=True, exist_ok=True)
        count_s = 0
        if shape_cid in shape_fluent:
            fname_dir, fname_file, hex_c = shape_fluent[shape_cid]
            for tag, url in [
                ("01_fluent3d", f"https://raw.githubusercontent.com/microsoft/fluentui-emoji/main/assets/{urllib.parse.quote(fname_dir)}/3D/{fname_file}"),
                ("02_noto", f"https://fonts.gstatic.com/s/e/notoemoji/latest/{hex_c}/512.png"),
                ("03_twemoji", f"https://cdn.jsdelivr.net/gh/jdecked/twemoji@latest/assets/72x72/{hex_c}.png"),
            ]:
                raw = _http_get(url)
                if raw:
                    norm = _normalize_rgba_cutout(Image.open(io.BytesIO(raw)))
                    if norm is not None:
                        if shape_cid in {"triangle", "star"}:
                            norm = _tint_lock_rgba(norm, COLOR_RGB[spec.color])
                        norm.save(c_dir / f"{tag}.png")
                        count_s += 1
        for item in demo.get_cutouts(shape_cid):
            item.rgba.resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(c_dir / f"04_geo_{item.exemplar_id}.png")
            count_s += 1
        print(f"[shapes/{shape_cid}] saved {count_s} exemplars", flush=True)

    # 4. Multi-Font Visual Letter & Number Cards
    available_fonts = [(name, path) for name, path in FONT_FILES if Path(path).exists()]
    for cid, spec in CONCEPTS_BY_ID.items():
        if spec.domain not in {"letters", "numbers"}:
            continue
        c_dir = out_root / spec.domain / cid
        c_dir.mkdir(parents=True, exist_ok=True)
        glyph = cid.split("_", 1)[1].upper()
        rgb = COLOR_RGB[spec.color]
        for idx, (fname, fpath) in enumerate(available_fonts):
            card = _render_multifont_glyph(glyph, rgb, fpath, idx)
            card.save(c_dir / f"{idx:02d}_font_{fname}.png")
    print(f"[letters & numbers] rendered across {len(available_fonts)} distinct TTF fonts", flush=True)

    # 5. Real Photographic Textured Doors (framed from real Wikipedia material photographs)
    doors_dir = out_root / "doors"
    doors_dir.mkdir(parents=True, exist_ok=True)
    real_doors = 0
    for door_name, (page_title, door_tint) in DOOR_PAGES.items():
        entry = wiki_map.get(page_title)
        pil_img = _download_photo(entry[0]) if entry else None
        if pil_img is not None and entry is not None:
            framed = _frame_textured_door(pil_img, door_tint)
            framed.save(doors_dir / f"{door_name}.png")
            credits.append(f"- `doors/{door_name}.png`: {entry[1]} (Wikipedia/Commons textured door)")
            real_doors += 1
            print(f"[doors/{door_name}] real photo-textured door saved", flush=True)
        else:
            demo.get_door(door_name).resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(doors_dir / f"{door_name}.png")
            print(f"[doors/{door_name}] fallback demo door", flush=True)

    # 6. Real Photographic Backgrounds (Wikipedia lead photographs)
    bg_dir = out_root / "backgrounds"
    bg_dir.mkdir(parents=True, exist_ok=True)
    real_bgs = 0
    for bg_name, page_title in BACKGROUND_PAGES.items():
        entry = wiki_map.get(page_title)
        pil_img = _download_photo(entry[0]) if entry else None
        if pil_img is not None and entry is not None:
            fitted = ImageOps.fit(pil_img.convert("RGB"), (SIZE, SIZE), method=Image.Resampling.LANCZOS)
            fitted.save(bg_dir / f"{bg_name}.png")
            credits.append(f"- `backgrounds/{bg_name}.png`: {entry[1]} (Wikipedia/Commons)")
            real_bgs += 1
        else:
            demo.get_background(bg_name).resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(bg_dir / f"{bg_name}.png")
    print(f"[backgrounds] saved {real_bgs}/{len(BACKGROUND_PAGES)} real photographic backgrounds", flush=True)
    print(f"[doors] saved {real_doors}/{len(DOOR_PAGES)} real photo-textured doors", flush=True)

    (out_root / "ASSETS_LICENSE.md").write_text("\n".join(credits) + "\n", encoding="utf-8")
    full_sheet, photo_sheet = _build_contact_sheets(out_root)
    print(f"Contact sheets written to {full_sheet} and {photo_sheet}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and assemble the curated Mixed Pack asset library.")
    parser.add_argument("--out", default="assets/curated", help="Destination folder for curated assets.")
    parser.add_argument(
        "--photos-per-concept", type=int, default=2, help="Real Wikipedia/Commons segmented photos per concept."
    )
    args = parser.parse_args()
    build_curated_pack(Path(args.out), photos_per_concept=args.photos_per_concept)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
