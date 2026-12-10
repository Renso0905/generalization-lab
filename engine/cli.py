"""Command-line interface for running Generalization Lab sweeps and inspecting local assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.assets import export_demo_assets, load_asset_library
from engine.config import LabConfig
from engine.eval.runner import DEFAULT_CONTENDERS, run_benchmark_suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="generalization-lab",
        description="Run VB-MAPP generalization, cross-task transfer, and shortcut-cheating benchmarks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a multi-model benchmark sweep and emit dashboard artifacts.")
    run_p.add_argument("--assets-dir", default=None, help="Local curated assets folder (defaults to demo cutouts).")
    run_p.add_argument(
        "--brackets-config", default=None, help="Path to brackets.json (defaults to repo brackets.json)."
    )
    run_p.add_argument("--output-dir", default="public/runs", help="Directory where JSON + PNG artifacts are written.")
    run_p.add_argument("--run-id", default=None, help="Optional fixed run ID (e.g., baseline-v1).")
    run_p.add_argument("--k-shots", default="1,2,5,10", help="Comma-separated few-shot counts per concept.")
    run_p.add_argument("--epochs", type=int, default=35, help="Training epochs per contender.")
    run_p.add_argument("--eval-episodes", type=int, default=24, help="Evaluation episodes per split.")
    run_p.add_argument(
        "--shortcut-strength", type=float, default=1.0, help="Confounder correlation during training [0..1]."
    )
    run_p.add_argument("--device", default="auto", help="PyTorch device: auto, cpu, or cuda.")
    run_p.add_argument("--seed", type=int, default=42, help="Random seed.")

    inspect_p = sub.add_parser("inspect-assets", help="Validate a local curated image folder and print its manifest.")
    inspect_p.add_argument("--assets-dir", required=True, help="Local image directory to inspect.")

    export_p = sub.add_parser(
        "export-demo-assets", help="Export the demo RGBA cutout pack to inspect its folder layout."
    )
    export_p.add_argument("--target-dir", default="assets/demo", help="Destination folder.")

    args = parser.parse_args(argv)

    if args.command == "inspect-assets":
        lib = load_asset_library(args.assets_dir)
        print(json.dumps(lib.manifest_summary(), indent=2))
        return 0

    if args.command == "export-demo-assets":
        manifest = export_demo_assets(Path(args.target_dir))
        print(f"Exported demo RGBA assets and manifest to {manifest}")
        return 0

    if args.command == "run":
        k_tuple = tuple(int(x.strip()) for x in args.k_shots.split(",") if x.strip())
        cfg = LabConfig(
            k_shots=k_tuple,
            shortcut_strength=args.shortcut_strength,
            seed=args.seed,
            device=args.device,
            assets_dir=args.assets_dir,
            brackets_config=args.brackets_config,
            output_dir=args.output_dir,
            eval_episodes_per_split=args.eval_episodes,
            epochs=args.epochs,
        )
        payload = run_benchmark_suite(cfg, contenders=DEFAULT_CONTENDERS, run_id=args.run_id)
        contenders = payload["contenders"]
        assert isinstance(contenders, list)
        print(f"\nRun complete: {payload['run_id']} on {payload['device']} (assets: {payload['assets_source']})")
        header = (
            f"{'Contender':<36} {'Clean':>7} {'Tier1':>7} {'Gap':>7} "
            f"{'Tier2':>7} {'Tier3':>7} {'Focus':>7} {'Params':>9}"
        )
        print(header)
        print("-" * 96)
        for row in contenders:
            print(
                f"{row['contender_id']:<36} "
                f"{row['clean_macro'] * 100:6.1f}% "
                f"{row['tier1_macro'] * 100:6.1f}% "
                f"{row['generalization_gap'] * 100:6.1f}% "
                f"{row['tier2_abstention_acc'] * 100:6.1f}% "
                f"{row['tier3_macro'] * 100:6.1f}% "
                f"{row['mean_focus_score'] * 100:6.1f}% "
                f"{row['parameter_count']:>9,}"
            )

        brackets = payload.get("brackets")
        if isinstance(brackets, list) and brackets:
            print("\nTraining Brackets (Weight Classes):")
            print(f"{'Bracket':<24} {'Cap':>6} {'Winner / Status':<38} {'Passed':>8}")
            print("-" * 82)
            for b in brackets:
                spec = b["bracket"]
                winner = b["winner_contender_id"] or "UNCLAIMED (0 passed all gates)"
                print(
                    f"{spec['name']:<24} "
                    f"k<={spec['max_k_shots']:<3} "
                    f"{winner:<38} "
                    f"{b['passed_count']}/{b['eligible_count']:>6}"
                )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
