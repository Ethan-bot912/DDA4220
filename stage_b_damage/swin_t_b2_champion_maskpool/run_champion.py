"""Run the seed42 B1, localization and champion damage stages."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .runtime import atomic_json, load_config


def run(command: list[str]) -> None:
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("b1", "localization", "damage", "all"), default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-open-files", type=int)
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--max-val", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume-b1", action="store_true")
    parser.add_argument("--resume-localization", action="store_true")
    parser.add_argument("--resume-damage", action="store_true")
    args = parser.parse_args()

    config, root, _ = load_config(args.config)
    if int(config["seed"]) != 42:
        raise ValueError("This launcher is frozen for seed42")
    repo = root
    python = sys.executable
    stages = ["b1", "localization", "damage"] if args.stage == "all" else [args.stage]
    outputs = {}
    for stage in stages:
        if stage == "b1":
            output = (root / "runs/within_event_7events/b1/seed42").resolve()
            command = [
                python,
                "-u",
                str(repo / "stage_b_damage/swin_t_expanded/train_b1.py"),
                "--config",
                str(repo / "configs/within_event_7events_b1_seed42.json"),
                "--output-dir",
                str(output),
                "--device",
                args.device,
            ]
            if args.resume_b1:
                command.append("--resume")
            outputs[stage] = output
        elif stage == "localization":
            output = (config["stage1_localization"]["output_dir"])
            output = (args.config.parent / output).resolve()
            command = [
                python,
                "-u",
                "-m",
                "stage_b_damage.swin_t_b2_champion_maskpool.train_localization",
                "--config",
                str(args.config.resolve()),
                "--output-dir",
                str(output),
                "--device",
                args.device,
            ]
            if args.resume_localization:
                command.append("--resume")
            outputs[stage] = output
        else:
            output = (args.config.parent / config["stage2_damage"]["output_dir"] / "real").resolve()
            command = [
                python,
                "-u",
                "-m",
                "stage_b_damage.swin_t_b2_champion_maskpool.train_damage",
                "--config",
                str(args.config.resolve()),
                "--output-dir",
                str(output),
                "--intervention",
                "real",
                "--device",
                args.device,
            ]
            if args.resume_damage:
                command.append("--resume")
            outputs[stage] = output
        for flag, value in (
            ("--num-workers", args.num_workers),
            ("--max-open-files", args.max_open_files),
            ("--max-train", args.max_train),
            ("--max-val", args.max_val),
            ("--epochs", args.epochs),
        ):
            if value is not None:
                command.extend((flag, str(value)))
        run(command)
    atomic_json(
        root / "runs/within_event_7events/b2_champion_maskpool/seed42/pipeline_summary.json",
        {
            "config": str(args.config.resolve()),
            "stages": stages,
            "outputs": {name: str(path) for name, path in outputs.items()},
            "test_evaluated": False,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
