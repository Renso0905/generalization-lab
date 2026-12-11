"""End-to-end 2D (k_shots x epoch_checkpoints) benchmark runner writing JSON + PNG artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from engine.assets import load_asset_library
from engine.brackets import evaluate_run_brackets, load_brackets
from engine.config import LabConfig
from engine.eval.metrics import ContenderReport, evaluate_contender
from engine.methods.trainer import TrainStats, train_model
from engine.models import build_model
from engine.suites import build_evaluation_suites, build_training_bundle

DEFAULT_CONTENDERS: tuple[tuple[str, str], ...] = (
    ("baseline_cnn", "standard_ce"),
    ("baseline_cnn", "aug_wd"),
    ("baseline_cnn", "supcon_focus"),
    ("unified_proto", "supcon_focus"),
)


def run_benchmark_suite(
    config: LabConfig,
    contenders: tuple[tuple[str, str], ...] = DEFAULT_CONTENDERS,
    run_id: str | None = None,
) -> dict[str, object]:
    """Run all contenders across every (k_shot, epoch_checkpoint) cell using single-pass checkpointing."""
    device = config.resolve_device()
    library = load_asset_library(config.assets_dir, seed=config.seed)
    suites = build_evaluation_suites(
        library,
        episodes_per_split=config.eval_episodes_per_split,
        image_size=config.image_size,
        sequence_len=config.sequence_len,
        seed=config.seed + 999,
    )

    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    out_root = config.resolve_output_dir()
    run_dir = out_root / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    rel_prefix = f"runs/{resolved_run_id}/"

    checkpoints = tuple(sorted(set(config.epoch_checkpoints))) if config.epoch_checkpoints else (config.epochs,)
    max_k = max(config.k_shots)
    max_ep = max(checkpoints)
    reports: list[ContenderReport] = []

    for k in config.k_shots:
        train_bundle = build_training_bundle(
            library,
            k_shots=k,
            shortcut_strength=config.shortcut_strength,
            image_size=config.image_size,
            sequence_len=config.sequence_len,
            seed=config.seed,
        )
        for model_name, method_name in contenders:
            torch.manual_seed(config.seed)
            model = build_model(model_name)

            def _on_ckpt(
                ep_num: int,
                stats: TrainStats,
                m=model,
                mn: str = model_name,
                meth: str = method_name,
                k_val: int = k,
            ) -> None:
                cid = f"{mn}__{meth}__k{k_val}__e{ep_num}"
                is_heavy_corner = k_val == max_k and ep_num == max_ep
                report = evaluate_contender(
                    contender_id=cid,
                    model=m,
                    train_stats=stats,
                    k_shots=k_val,
                    suites=suites,
                    device=device,
                    run_dir=run_dir if is_heavy_corner else None,
                    heatmap_rel_prefix=rel_prefix,
                    heatmap_samples=config.heatmap_samples_per_model if is_heavy_corner else 0,
                )
                reports.append(report)

            train_model(
                model,
                train_bundle=train_bundle,
                method_name=method_name,
                epochs=max_ep,
                learning_rate=config.learning_rate,
                device=device,
                seed=config.seed,
                checkpoint_epochs=checkpoints,
                on_checkpoint=_on_ckpt,
            )

    brackets = load_brackets(config.brackets_config)
    bracket_standings = evaluate_run_brackets(reports, brackets=brackets)

    payload: dict[str, object] = {
        "run_id": resolved_run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "assets_source": library.source_name,
        "image_size": config.image_size,
        "shortcut_strength": config.shortcut_strength,
        "k_shots": list(config.k_shots),
        "epoch_checkpoints": list(checkpoints),
        "epochs": max_ep,
        "eval_episodes_per_split": config.eval_episodes_per_split,
        "contenders": [r.to_dict() for r in reports],
        "brackets": [s.to_dict() for s in bracket_standings],
    }

    summary_path = run_dir / "run_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _update_runs_index(out_root, resolved_run_id, payload)
    return payload


def _update_runs_index(out_root: Path, run_id: str, payload: dict[str, object]) -> None:
    index_path = out_root / "index.json"
    entries: list[dict[str, object]] = []
    if index_path.exists():
        try:
            existing = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("runs"), list):
                entries = [e for e in existing["runs"] if e.get("run_id") != run_id]
        except json.JSONDecodeError:
            entries = []

    entries.insert(
        0,
        {
            "run_id": run_id,
            "created_at": payload["created_at"],
            "assets_source": payload["assets_source"],
            "device": payload["device"],
            "k_shots": payload["k_shots"],
            "epoch_checkpoints": payload["epoch_checkpoints"],
            "summary_path": f"runs/{run_id}/run_summary.json",
        },
    )
    index_path.write_text(json.dumps({"runs": entries[:20]}, indent=2), encoding="utf-8")
