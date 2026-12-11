# Generalization Lab

Lightweight, laptop-runnable PyTorch testing lab to compare model architectures and learning methods on **generalization**, **cross-task transfer**, **information efficiency**, and **processing efficiency**, while visually exposing shortcut cheating (**stimulus overselectivity**).

See [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and [docs/ROADMAP.md](docs/ROADMAP.md).

## Quickstart

### 1. Python PyTorch Engine (Phase 1 Lab)

```powershell
# Activate or call the project virtual environment directly
.\.venv\Scripts\python.exe -m pytest

# Run a full benchmark sweep across k = 1, 2, 5, 10 shots (demo cutouts or your local --assets-dir)
.\.venv\Scripts\python.exe -m engine.cli run --k-shots 1,2,5,10 --epochs 35 --run-id lab-v1

# Inspect your own local image/clipart dataset folder
.\.venv\Scripts\python.exe -m engine.cli inspect-assets --assets-dir <path-to-your-images>
```

### 2. Interactive Comparison Dashboard

```powershell
npm ci
npm run typecheck
npm test
npm run dev
```

Open the local dashboard to compare Clean vs. Tier 1–3 accuracy gaps, inspect Grad-CAM cheating heatmaps sorted by lowest Focus Score, and plot information/compute efficiency curves.
