"""Evaluate a saved Swin-T B1 checkpoint on FE-001 val or sealed test."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import XBDPostDataset
from evaluation.external_manifest import validate_external_manifest
from metrics import LABELS, metrics_from_predictions
from modeling import build_model
from train_b1 import (
    choose_device,
    load_config,
    make_amp,
    make_loader,
    prepare_images,
    sha256_file,
    stable_hash,
)


def evaluate_export(model, loader: DataLoader, device: torch.device, config: dict):
    amp_enabled, amp_dtype, _ = make_amp(device, config)
    model.eval()
    actual: list[int] = []
    predicted: list[int] = []
    rows: list[dict] = []
    with torch.inference_mode():
        for batch in loader:
            images = prepare_images(batch["image"], device, config)
            if amp_enabled:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    logits = model(images)
            else:
                logits = model(images)
            probabilities = torch.softmax(logits.float(), dim=1).cpu()
            predictions = probabilities.argmax(dim=1)
            labels = batch["label"]
            actual.extend(labels.tolist())
            predicted.extend(predictions.tolist())
            meta = batch.get("meta", {})
            for index in range(len(labels)):
                row = {
                    "event": meta.get("event", [""])[index],
                    "tile_id": meta.get("tile_id", [""])[index],
                    "building_index": meta.get("building_index", [""])[index],
                    "actual": LABELS[int(labels[index])],
                    "predicted": LABELS[int(predictions[index])],
                }
                for class_index, name in enumerate(LABELS):
                    row[f"p_{name}"] = float(probabilities[index, class_index])
                rows.append(row)
    return metrics_from_predictions(actual, predicted, torch.tensor(
        [
            [row[f"p_{name}"] for name in LABELS]
            for row in rows
        ], dtype=torch.float32
    ).numpy()), rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config_fe001_swin_t.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--test-manifest", type=Path)
    parser.add_argument("--expected-test-manifest-sha256")
    parser.add_argument("--external-test-event", action="append", default=[])
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        raise RuntimeError("Test evaluation is guarded; pass --allow-test only after protocol freeze")

    config, project_root, training_manifest = load_config(args.config)
    training_manifest_hash = sha256_file(training_manifest)
    if training_manifest_hash != config["manifest_sha256"]:
        raise RuntimeError("Training manifest SHA256 does not match config")
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("config_sha256") != stable_hash(config):
        raise RuntimeError("Checkpoint canonical config SHA256 does not match config")
    if checkpoint.get("manifest_sha256") != training_manifest_hash:
        raise RuntimeError("Checkpoint training manifest SHA256 does not match config")

    external_test = args.test_manifest is not None
    if external_test:
        if args.split != "test":
            raise ValueError("External testing requires --split test")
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

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    device = choose_device(args.device or config["device"])
    dataset = XBDPostDataset(
        test_manifest,
        config["test_split"] if args.split == "test" else config["val_split"],
        project_root=project_root,
        crop_size=config["crop_size"],
        context=config["context"],
        return_meta=True,
        max_open_files=config["max_open_files"],
    )
    loader = make_loader(dataset, config, train=False, seed=int(config["seed"]) + 17)
    model, _ = build_model(num_classes=int(config["num_classes"]), pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model = model.to(device).eval()
    if config["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    metrics, rows = evaluate_export(model, loader, device, config)

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "metrics.json").write_text(
        json.dumps({
            "split": args.split,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "checkpoint_best_epoch": int(checkpoint["best_epoch"]),
            "test_events": test_events,
            "training_manifest_sha256": training_manifest_hash,
            "test_manifest_sha256": test_manifest_hash,
            "manifest_sha256": test_manifest_hash,
            "external_test": external_test,
            "metrics": metrics,
        }, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if rows:
        with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

