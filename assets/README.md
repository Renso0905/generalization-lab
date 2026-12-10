# Curated Local Assets Directory

Drop or point `--assets-dir` at any local folder structured like this:

```text
<your-assets-root>/
├── everyday_objects/
│   ├── fork/         # 2+ exemplars (PNG w/ transparent RGBA alpha, OR RGB + *_mask.png)
│   ├── cup/
│   ├── book/
│   ├── shoe/
│   ├── umbrella/     # Tier 2 novel
│   └── clock/        # Tier 2 novel
├── animals/
│   ├── cat/
│   ├── dog/
│   ├── bird/
│   ├── fish/
│   ├── elephant/     # Tier 2 novel
│   └── turtle/       # Tier 2 novel
├── locks/
│   ├── silver_lock/
│   ├── gold_lock/
│   ├── red_lock/
│   ├── blue_lock/
│   └── purple_lock/  # Tier 2 novel
├── shapes/
│   ├── circle/
│   ├── square/
│   ├── triangle/
│   ├── star/
│   └── hexagon/      # Tier 2 novel
├── vehicles/
│   ├── car/
│   ├── truck/
│   ├── plane/
│   ├── boat/
│   ├── train/        # Tier 2 novel
│   └── bicycle/      # Tier 2 novel
├── backgrounds/      # Textured background PNG/JPGs (kitchen_tile.png, meadow_grass.png, ...)
└── doors/            # Door PNG/JPGs (door_brown.png, door_white.png, door_steel.png, ...)
```

## Mask Resolution Order

For every concept image file `<name>.png` (or `.jpg` / `.webp`):
1. **Explicit mask:** If `<name>_mask.png` or `masks/<name>.png` exists, it is used directly.
2. **RGBA Alpha:** If the image has transparent pixels, its alpha channel (`alpha >= 128`) is used as the exact segmentation mask.
3. **Auto-segmented fallback:** For raw RGB images without masks, foreground is extracted by corner-background distance.

Any concept or background folder you omit automatically falls back to the built-in deterministic demo cutout pack, so you can swap in your real/clipart datasets incrementally.

Run `python -m engine.cli inspect-assets --assets-dir <path>` to validate your folder and see which mask mode each file uses.
