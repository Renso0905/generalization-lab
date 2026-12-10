"""End-to-end smoke test verifying benchmark runner JSON + PNG heatmap artifacts."""

import json
from pathlib import Path

from engine.config import LabConfig
from engine.eval.runner import run_benchmark_suite


def test_runner_emits_summary_index_and_heatmap_pngs(tmp_path: Path) -> None:
    cfg = LabConfig(
        k_shots=(1, 2),
        epochs=2,
        eval_episodes_per_split=4,
        heatmap_samples_per_model=2,
        output_dir=str(tmp_path),
        device="cpu",
        seed=5,
    )
    payload = run_benchmark_suite(
        cfg,
        contenders=(("baseline_cnn", "standard_ce"), ("unified_proto", "supcon_focus")),
        run_id="smoke-run",
    )

    summary_path = tmp_path / "smoke-run" / "run_summary.json"
    index_path = tmp_path / "index.json"
    assert summary_path.exists()
    assert index_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["run_id"] == "smoke-run"
    assert len(summary["contenders"]) == 4  # 2 contenders x 2 k-shot levels
    assert isinstance(summary["brackets"], list)
    assert len(summary["brackets"]) >= 2
    assert summary["brackets"][0]["bracket"]["id"] == "flyweight"

    # Highest k-shot slice must have generated PNG cheating strips
    k2_rows = [c for c in summary["contenders"] if c["k_shots"] == 2]
    for row in k2_rows:
        assert len(row["heatmaps"]) == 2
        for hm in row["heatmaps"]:
            rel = hm["image_rel_path"].replace("runs/", "")
            assert (tmp_path / rel).exists()
            assert (tmp_path / rel).stat().st_size > 100
    assert payload["run_id"] == "smoke-run"
