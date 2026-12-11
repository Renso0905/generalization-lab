"""End-to-end smoke test verifying 2D (k x epochs) benchmark runner JSON + PNG heatmap artifacts."""

import json
from pathlib import Path

from engine.config import LabConfig
from engine.eval.runner import run_benchmark_suite


def test_runner_emits_grid_summary_brackets_and_heatmap_pngs(tmp_path: Path) -> None:
    cfg = LabConfig(
        k_shots=(2, 5),
        epoch_checkpoints=(1, 2),
        epochs=2,
        eval_episodes_per_split=4,
        heatmap_samples_per_model=4,
        output_dir=str(tmp_path),
        device="cpu",
        seed=5,
    )
    payload = run_benchmark_suite(
        cfg,
        contenders=(("baseline_cnn", "standard_ce"), ("unified_proto", "supcon_focus")),
        run_id="smoke-grid",
    )

    summary_path = tmp_path / "smoke-grid" / "run_summary.json"
    index_path = tmp_path / "index.json"
    assert summary_path.exists()
    assert index_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["run_id"] == "smoke-grid"
    assert summary["k_shots"] == [2, 5]
    assert summary["epoch_checkpoints"] == [1, 2]
    assert len(summary["contenders"]) == 8  # 2 contenders x 2 k-shots x 2 epoch checkpoints
    assert isinstance(summary["brackets"], list)
    assert [b["bracket"]["id"] for b in summary["brackets"]] == ["lightweight", "middleweight", "heavyweight"]

    # Heaviest (k=5, epoch=2) corner must have generated PNG cheating strips across Tact, Mand, Mutual, Combinatorial
    heavy_rows = [c for c in summary["contenders"] if c["k_shots"] == 5 and c["epochs"] == 2]
    assert len(heavy_rows) == 2
    for row in heavy_rows:
        assert len(row["heatmaps"]) == 4
        assert {"tact", "mand", "mutual", "combinatorial"} == {h["task"] for h in row["heatmaps"]}
        assert {"tact", "mand", "mutual", "combinatorial"} == set(row["focus_by_task"].keys())
        for hm in row["heatmaps"]:
            rel = hm["image_rel_path"].replace("runs/", "")
            assert (tmp_path / rel).exists()
            assert (tmp_path / rel).stat().st_size > 100

    # Non-heavy checkpoints omit imageless heatmap clutter while still computing focus_by_task
    light_rows = [c for c in summary["contenders"] if not (c["k_shots"] == 5 and c["epochs"] == 2)]
    assert len(light_rows) == 6
    for row in light_rows:
        assert row["heatmaps"] == []
        assert {"tact", "mand", "mutual", "combinatorial"} == set(row["focus_by_task"].keys())
    assert payload["run_id"] == "smoke-grid"
