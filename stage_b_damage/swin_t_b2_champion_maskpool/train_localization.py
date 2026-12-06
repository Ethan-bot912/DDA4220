"""Train the pre-image Swin-T U-Net building localization stage."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import ChampionLocalizationDataset
from .losses import LocalizationLoss
from .metrics import dice_from_logits
from .modeling import ChampionLocalizationModel
from .runtime import (
    RunningAverage,
    amp_context,
    atomic_json,
    atomic_torch_save,
    choose_device,
    environment_metadata,
    load_config,
    make_grad_scaler,
    normalize_images,
    seed_everything,
    sha256_file,
    stable_hash,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--max-val", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-open-files", type=int)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def make_datasets(config: dict, manifest: Path, root: Path, args: argparse.Namespace):
    crop = config["crop"]
    workers = int(args.max_open_files or config["runtime"].get("max_open_files", 64))
    train = ChampionLocalizationDataset(
        manifest,
        "train",
        project_root=root,
        crop_size=int(crop["crop_size"]),
        context=int(crop["context"]),
        max_rows=int(args.max_train or config["runtime"].get("max_train", 0)),
        max_open_files=workers,
        augmentation=config["augmentation"],
        seed=int(config["seed"]),
    )
    val = ChampionLocalizationDataset(
        manifest,
        "val",
        project_root=root,
        crop_size=int(crop["crop_size"]),
        context=int(crop["context"]),
        max_rows=int(args.max_val or config["runtime"].get("max_val", 0)),
        max_open_files=workers,
        augmentation={},
        seed=int(config["seed"]) + 1,
    )
    return train, val


def loader_kwargs(config: dict, args: argparse.Namespace, training: bool):
    runtime = config["runtime"]
    workers = int(args.num_workers if args.num_workers is not None else runtime.get("num_workers", 4))
    values = {
        "batch_size": int(config["training"]["batch_size"]),
        "num_workers": workers,
        "pin_memory": bool(runtime.get("pin_memory", True)),
        "persistent_workers": bool(training and workers > 0 and runtime.get("persistent_workers", True)),
    }
    if workers > 0:
        values["prefetch_factor"] = int(runtime.get("prefetch_factor", 2))
    return values


def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    device,
    accumulation: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.train()
    loss_meter = RunningAverage()
    dice_meter = RunningAverage()
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, start=1):
        image = normalize_images(batch["pre"], device)
        target = batch["mask"].to(device)
        with amp_context(device, amp_enabled, amp_dtype):
            output = model(image)
            loss, components = criterion(output["mask_logits"], target)
            scaled = loss / accumulation
        scaler.scale(scaled).backward()
        if step % accumulation == 0 or step == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        batch_size = int(image.shape[0])
        loss_meter.update(float(loss.detach()), batch_size)
        dice_meter.update(
            dice_from_logits(output["mask_logits"].detach(), target),
            batch_size,
        )
        if step % 50 == 0:
            print(
                json.dumps(
                    {
                        "batch": step,
                        "batches": len(loader),
                        "loss": round(loss_meter.mean(), 6),
                        "train_dice": round(dice_meter.mean(), 6),
                    }
                ),
                flush=True,
            )
    return {"loss": loss_meter.mean(), "train_dice": dice_meter.mean()}


@torch.inference_mode()
def evaluate(model, loader, device, amp_enabled: bool, amp_dtype: torch.dtype):
    model.eval()
    dice_meter = RunningAverage()
    loss_meter = RunningAverage()
    criterion = nn.BCEWithLogitsLoss()
    for batch in loader:
        image = normalize_images(batch["pre"], device)
        target = batch["mask"].to(device)
        with amp_context(device, amp_enabled, amp_dtype):
            logits = model(image)["mask_logits"]
        loss_meter.update(float(criterion(logits.float(), target)), int(image.shape[0]))
        dice_meter.update(dice_from_logits(logits, target), int(image.shape[0]))
    return {"mask_dice": dice_meter.mean(), "mask_bce": loss_meter.mean()}


def main() -> int:
    args = parse_args()
    config, root, manifest = load_config(args.config)
    if sha256_file(manifest) != config["manifest_sha256"]:
        raise RuntimeError("Manifest hash differs from frozen config")
    if bool(config["publication_boundary"].get("test_evaluated")):
        raise RuntimeError("This experiment must start with sealed test disabled")
    shared_stage1 = config.get("shared_stage1")
    if shared_stage1 and not bool(shared_stage1.get("allow_stage1_training", False)):
        raise RuntimeError(
            "This config uses a shared Stage 1 checkpoint; "
            "run only train_damage with --stage1-checkpoint"
        )
    output_dir = (
        args.output_dir
        or (args.config.parent / config["stage1_localization"]["output_dir"])
    ).resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"Nonempty output directory: {output_dir}; use --resume")
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config["seed"])
    seed_everything(seed, bool(config["runtime"].get("deterministic", True)))
    device = choose_device(args.device)
    amp_enabled = bool(config["runtime"].get("amp", True)) and device.type == "cuda"
    amp_dtype = torch.float16 if config["runtime"].get("amp_dtype", "float16") == "float16" else torch.bfloat16
    scaler = make_grad_scaler(amp_enabled)

    train_ds, val_ds = make_datasets(config, manifest, root, args)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        generator=generator,
        **loader_kwargs(config, args, True),
    )
    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        **loader_kwargs(config, args, False),
    )

    pretrained = bool(config["stage1_localization"].get("encoder_pretrained", True))
    model = ChampionLocalizationModel(pretrained=pretrained).to(device)
    model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=float(config["training"].get("weight_decay", 0.01)),
    )
    max_epochs = int(args.epochs or config["stage1_localization"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    criterion = LocalizationLoss(config["stage1_localization"]["loss"])
    history = []
    best_dice = -1.0
    best_epoch = 0
    start_epoch = 1
    last_path = output_dir / "last.pt"
    config_hash = stable_hash(config)
    if args.resume:
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("config_sha256") != config_hash:
            raise RuntimeError("Resume config differs from checkpoint")
        if checkpoint.get("manifest_sha256") != config["manifest_sha256"]:
            raise RuntimeError("Resume manifest differs from checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint.get("history", [])
        best_dice = float(checkpoint.get("best_dice", -1.0))
        best_epoch = int(checkpoint.get("best_epoch", 0))
        start_epoch = int(checkpoint.get("epoch", 0)) + 1

    metadata = {
        "experiment_id": config["experiment_id"],
        "stage": "localization",
        "seed": seed,
        "config_sha256": config_hash,
        "config": config,
        "manifest_sha256": sha256_file(manifest),
        "manifest": str(manifest),
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "class_counts": train_ds.class_counts(),
        "environment": environment_metadata(),
        "pretrained": pretrained,
        "test_evaluated": False,
    }
    atomic_json(output_dir / "run_metadata.json", metadata)
    started = time.perf_counter()
    patience = int(config["stage1_localization"].get("early_stopping_patience", 0))
    stale = 0
    for epoch in range(start_epoch, max_epochs + 1):
        epoch_start = time.perf_counter()
        train_values = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            device,
            int(config["training"].get("gradient_accumulation_steps", 1)),
            amp_enabled,
            amp_dtype,
        )
        val_values = evaluate(model, val_loader, device, amp_enabled, amp_dtype)
        scheduler.step()
        record = {
            "epoch": epoch,
            **train_values,
            "val": val_values,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.perf_counter() - epoch_start,
        }
        history.append(record)
        improved = val_values["mask_dice"] > best_dice
        if improved:
            best_dice = val_values["mask_dice"]
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_dice": best_dice,
            "history": history,
            "config": config,
            "config_sha256": config_hash,
            "manifest_sha256": sha256_file(manifest),
        }
        atomic_torch_save(last_path, checkpoint)
        if improved:
            atomic_torch_save(output_dir / "best.pt", checkpoint)
        with (output_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if patience > 0 and stale >= patience:
            break
    summary = {
        **metadata,
        "status": "complete",
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_dice": best_dice,
        "training_seconds": time.perf_counter() - started,
        "history": history,
    }
    atomic_json(output_dir / "summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
