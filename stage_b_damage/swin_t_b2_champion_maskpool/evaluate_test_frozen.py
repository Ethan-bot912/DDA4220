"""Evaluate one frozen Champion checkpoint on the seven-event sealed test split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from evaluation.external_manifest import validate_external_manifest
from .dataset import ChampionDamageDataset
from .modeling import ChampionDamageModel
from .runtime import (
    atomic_json,
    choose_device,
    load_config,
    normalize_images,
    seed_everything,
    sha256_file,
    stable_hash,
)
from .train_damage import evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-open-files", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--test-manifest", type=Path)
    parser.add_argument("--expected-test-manifest-sha256")
    parser.add_argument("--external-test-event", action="append", default=[])
    parser.add_argument("--allow-test", action="store_true")
    return parser.parse_args()


def require_empty_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Test output directory is not empty: {path}")


def main() -> int:
    args = parse_args()
    if not args.allow_test:
        raise SystemExit("Refusing sealed-test evaluation without --allow-test")

    config, root, training_manifest = load_config(args.config)
    config_hash = stable_hash(config)
    training_manifest_hash = sha256_file(training_manifest)
    if training_manifest_hash != config["manifest_sha256"]:
        raise RuntimeError("Training manifest SHA256 differs from frozen config")

    checkpoint_path = args.checkpoint.resolve()
    stage1_path = args.stage1_checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("config_sha256") != config_hash:
        raise RuntimeError("Checkpoint canonical config SHA256 differs from config")
    if checkpoint.get("manifest_sha256") != training_manifest_hash:
        raise RuntimeError("Checkpoint training manifest SHA256 differs from config")
    stage1_hash = sha256_file(stage1_path)
    if checkpoint.get("stage1_checkpoint_sha256") != stage1_hash:
        raise RuntimeError("Stage 1 checkpoint SHA256 differs from checkpoint metadata")

    external_test = args.test_manifest is not None
    if external_test:
        if not args.expected_test_manifest_sha256:
            raise ValueError("External testing requires --expected-test-manifest-sha256")
        if not args.external_test_event:
            raise ValueError("External testing requires --external-test-event")
        training_events = (
            list(config.get("train_events", []))
            + list(config.get("val_events", []))
            + list(config.get("test_events", []))
        )
        test_manifest = args.test_manifest.resolve()
        test_manifest_hash = validate_external_manifest(
            test_manifest,
            expected_sha256=args.expected_test_manifest_sha256,
            expected_events=args.external_test_event,
            training_events=training_events,
        )
        test_events = sorted(set(args.external_test_event))
    else:
        if args.expected_test_manifest_sha256 or args.external_test_event:
            raise ValueError(
                "External manifest hash/events require --test-manifest"
            )
        test_manifest = training_manifest
        test_manifest_hash = training_manifest_hash
        test_events = config["test_events"]

    output = args.output_dir.resolve()
    require_empty_dir(output)

    device = choose_device(args.device)
    seed_everything(int(config["seed"]), bool(config["runtime"].get("deterministic", True)))
    crop = config["crop"]
    dataset = ChampionDamageDataset(
        test_manifest,
        "test",
        project_root=root,
        crop_size=int(crop["crop_size"]),
        context=int(crop["context"]),
        max_open_files=int(args.max_open_files or config["runtime"].get("max_open_files", 64)),
        augmentation={},
        alignment=config.get("alignment", {}),
        intervention="real",
        allow_test=True,
        seed=int(config["seed"]),
    )
    workers = int(args.num_workers if args.num_workers is not None else config["runtime"].get("num_workers", 4))
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size or config["training"]["batch_size"]),
        shuffle=False,
        num_workers=workers,
        pin_memory=bool(config["runtime"].get("pin_memory", True)),
        persistent_workers=workers > 0 and bool(config["runtime"].get("persistent_workers", True)),
        prefetch_factor=int(config["runtime"].get("prefetch_factor", 2)) if workers > 0 else None,
    )
    model = ChampionDamageModel(pretrained=False, num_classes=len(config["task"]["labels"]), head_dropout=0.2)
    state = checkpoint.get("ema_model") or checkpoint.get("model")
    if not isinstance(state, dict):
        raise TypeError("Checkpoint does not contain a model state")
    model.load_state_dict(state)
    model = model.to(device).to(memory_format=torch.channels_last)
    amp_enabled = bool(config["runtime"].get("amp", True)) and device.type == "cuda"
    amp_dtype = torch.float16 if config["runtime"].get("amp_dtype", "float16") == "float16" else torch.bfloat16
    metrics, rows = evaluate(model, loader, device, amp_enabled, amp_dtype)

    output.mkdir(parents=True, exist_ok=False)
    with (output / "predictions_test.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "experiment_id": config["experiment_id"],
        "split": "test",
        "intervention": "real",
        "seed": int(config["seed"]),
        "test_events": test_events,
        "rows": len(dataset),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_best_epoch": int(checkpoint["best_epoch"]),
        "config_sha256": config_hash,
        "training_manifest_sha256": training_manifest_hash,
        "test_manifest_sha256": test_manifest_hash,
        "manifest_sha256": test_manifest_hash,
        "external_test": external_test,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "stage1_checkpoint_sha256": stage1_hash,
        "test_evaluated": True,
        "metrics": metrics,
    }
    atomic_json(output / "metrics_test.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    dataset.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
