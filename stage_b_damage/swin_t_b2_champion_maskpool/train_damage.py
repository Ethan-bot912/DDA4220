"""Train the champion-style shared Siamese damage stage."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import ChampionDamageDataset, LABEL_TO_ID
from .losses import DamageLoss
from .metrics import confusion_matrix, event_metrics, metrics_from_confusion
from .modeling import ChampionDamageModel, load_localization_weights
from .runtime import (
    ModelEMA,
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
    parser.add_argument("--stage1-checkpoint", type=Path)
    parser.add_argument("--intervention", choices=("real", "zero_pre", "shuffled_pre"), default="real")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--max-val", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-open-files", type=int)
    parser.add_argument("--max-tasks-per-child", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def make_datasets(config: dict, manifest: Path, root: Path, args: argparse.Namespace):
    crop = config["crop"]
    max_open = int(args.max_open_files or config["runtime"].get("max_open_files", 64))
    loader_args = {
        "project_root": root,
        "crop_size": int(crop["crop_size"]),
        "context": int(crop["context"]),
        "max_open_files": max_open,
        "seed": int(config["seed"]),
        "alignment": config.get("alignment", {}),
    }
    train = ChampionDamageDataset(
        manifest,
        "train",
        max_rows=int(args.max_train or config["runtime"].get("max_train", 0)),
        augmentation=config["augmentation"],
        intervention=args.intervention,
        **loader_args,
    )
    val = ChampionDamageDataset(
        manifest,
        "val",
        max_rows=int(args.max_val or config["runtime"].get("max_val", 0)),
        augmentation={},
        # B1 must be selected and evaluated with the same intervention used
        # during training; otherwise it would see real pre-disaster imagery.
        intervention=args.intervention,
        **loader_args,
    )
    return train, val


def make_loader(dataset, config: dict, args: argparse.Namespace, *, train: bool, sampler=None):
    runtime = config["runtime"]
    workers = int(args.num_workers if args.num_workers is not None else runtime.get("num_workers", 4))
    kwargs = {
        "dataset": dataset,
        "batch_size": int(config["training"]["batch_size"]),
        "shuffle": train and sampler is None,
        "sampler": sampler,
        "num_workers": workers,
        "pin_memory": bool(runtime.get("pin_memory", True)),
        "drop_last": False,
    }
    if workers > 0:
        max_tasks = int(getattr(args, "max_tasks_per_child", 0) or 0)
        kwargs["persistent_workers"] = (
            bool(runtime.get("persistent_workers", True)) and max_tasks <= 0
        )
        kwargs["prefetch_factor"] = int(runtime.get("prefetch_factor", 2))
    return DataLoader(**kwargs)


def class_weights(dataset: ChampionDamageDataset) -> torch.Tensor:
    counts = dataset.class_counts()
    total = float(sum(counts.values()))
    weights = torch.tensor(
        [(total / max(counts[name], 1)) ** 0.7 for name in ("no_damage", "minor", "major", "destroyed")],
        dtype=torch.float32,
    )
    return weights / weights.mean()


def sampler_for(dataset: ChampionDamageDataset, config: dict, seed: int):
    enabled = config["training"]["class_sampling"]
    if not enabled.get("enabled", False):
        return None
    multiplier = float(enabled.get("minor_major_destroyed_multiplier", 2.0))
    weights = [
        multiplier if LABEL_TO_ID[row["damage"]] in (1, 2, 3) else 1.0
        for row in dataset.rows
    ]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        weights,
        num_samples=len(weights),
        replacement=bool(enabled.get("replacement", True)),
        generator=generator,
    )


def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    device,
    accumulation,
    amp_enabled,
    amp_dtype,
    recycle_every=0,
    ema=None,
):
    model.train()
    totals = Counter()
    seen = 0
    optimizer.zero_grad(set_to_none=True)
    iterator = iter(loader)
    batches = len(loader)
    for step in range(1, batches + 1):
        batch = next(iterator)
        pre = normalize_images(batch["pre"], device)
        post = normalize_images(batch["post"], device)
        labels = batch["label"].to(device)
        mask = batch["mask"].to(device)
        with amp_context(device, amp_enabled, amp_dtype):
            outputs = model(pre, post)
            loss, components = criterion(outputs, labels, mask)
            scaled = loss / accumulation
        scaler.scale(scaled).backward()
        if step % accumulation == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)
        batch_size = int(labels.numel())
        seen += batch_size
        totals["total"] += float(loss.detach()) * batch_size
        for name, value in components.items():
            totals[name] += float(value) * batch_size
        if step % 50 == 0:
            print(
                json.dumps(
                    {"batch": step, "batches": len(loader), "loss": round(totals["total"] / max(seen, 1), 6)}
                ),
                flush=True,
            )
        if recycle_every > 0 and step < batches and step % recycle_every == 0:
            del iterator
            iterator = iter(loader)
    return {name: value / max(seen, 1) for name, value in totals.items()}


@torch.inference_mode()
def evaluate(model, loader, device, amp_enabled, amp_dtype):
    model.eval()
    labels, predictions, events, rows = [], [], [], []
    dice_values = []
    for batch in loader:
        pre = normalize_images(batch["pre"], device)
        post = normalize_images(batch["post"], device)
        with amp_context(device, amp_enabled, amp_dtype):
            outputs = model(pre, post)
        probabilities = torch.softmax(outputs["logits"].float(), dim=1)
        batch_predictions = probabilities.argmax(1)
        mask_probability = torch.sigmoid(outputs["mask_logits"].float()) > 0.5
        target_mask = batch["mask"].to(device) > 0.5
        labels.extend(batch["label"].tolist())
        predictions.extend(batch_predictions.cpu().tolist())
        events.extend(batch["meta"]["event"])
        for index in range(len(batch_predictions)):
            intersection = (mask_probability[index] & target_mask[index]).sum().item()
            denominator = mask_probability[index].sum().item() + target_mask[index].sum().item()
            dice_values.append((2.0 * intersection + 1.0) / (denominator + 1.0))
            rows.append(
                {
                    "key": "|".join(
                        (
                            batch["meta"]["event"][index],
                            batch["meta"]["tile_id"][index],
                            batch["meta"]["building_index"][index],
                        )
                    ),
                    "event": batch["meta"]["event"][index],
                    "tile_id": batch["meta"]["tile_id"][index],
                    "building_index": batch["meta"]["building_index"][index],
                    "label": int(batch["label"][index]),
                    "prediction": int(batch_predictions[index]),
                    "alignment_dx": int(batch["alignment"]["dx"][index]),
                    "alignment_dy": int(batch["alignment"]["dy"][index]),
                    "alignment_score": float(batch["alignment"]["score"][index]),
                    "alignment_applied": bool(batch["alignment"]["applied"][index]),
                    **{f"prob_{i}": float(probabilities[index, i]) for i in range(4)},
                }
            )
    metrics = metrics_from_confusion(confusion_matrix(labels, predictions))
    metrics["mask_dice"] = float(sum(dice_values) / max(len(dice_values), 1))
    metrics["per_event"] = event_metrics(labels, predictions, events)
    return metrics, rows


def selection_score(metrics: dict) -> tuple[float, float]:
    return (
        float(metrics["macro_f1_damage_classes"]),
        float(metrics["macro_f1"]),
    )


def main() -> int:
    args = parse_args()
    config, root, manifest = load_config(args.config)
    if sha256_file(manifest) != config["manifest_sha256"]:
        raise RuntimeError("Manifest hash differs from frozen config")
    if bool(config["publication_boundary"].get("test_evaluated")):
        raise RuntimeError("This experiment must start with sealed test disabled")
    stage1_checkpoint = (
        args.stage1_checkpoint
        or (args.config.parent / config["stage1_localization"]["output_dir"] / "best.pt")
    ).resolve()
    if not stage1_checkpoint.is_file():
        raise FileNotFoundError(f"Stage-1 localization checkpoint missing: {stage1_checkpoint}")
    shared_stage1 = config.get("shared_stage1")
    if shared_stage1:
        expected_stage1_hash = str(shared_stage1["sha256"])
        actual_stage1_hash = sha256_file(stage1_checkpoint)
        if actual_stage1_hash != expected_stage1_hash:
            raise RuntimeError(
                "Stage-1 checkpoint SHA256 differs from the shared checkpoint: "
                f"actual={actual_stage1_hash}, expected={expected_stage1_hash}"
            )
    output_dir = (
        args.output_dir
        or (args.config.parent / config["stage2_damage"]["output_dir"])
        / args.intervention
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
    sampler = sampler_for(train_ds, config, seed)
    train_loader = make_loader(train_ds, config, args, train=True, sampler=sampler)
    val_loader = make_loader(val_ds, config, args, train=False)
    model = ChampionDamageModel(
        # Stage 1 already contains the pretrained encoder and localization
        # decoder weights; avoid downloading and constructing a second
        # ImageNet model that will be overwritten immediately.
        pretrained=False,
        num_classes=len(config["task"]["labels"]),
        head_dropout=0.2,
    ).to(device)
    warm_start = load_localization_weights(
        model,
        str(stage1_checkpoint),
        expected_manifest_sha256=config["manifest_sha256"],
    )
    model = model.to(memory_format=torch.channels_last)
    weights = class_weights(train_ds)
    criterion = DamageLoss(config["training"]["loss"], weights)
    groups = [
        {"params": [p for n, p in model.named_parameters() if n.startswith("backbone.swin")], "lr": float(config["training"]["backbone_learning_rate"])},
        {"params": [p for n, p in model.named_parameters() if n.startswith("backbone.") and not n.startswith("backbone.swin")], "lr": float(config["training"]["decoder_learning_rate"])},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("backbone.")], "lr": float(config["training"]["head_learning_rate"])},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=float(config["training"]["weight_decay"]))
    max_epochs = int(args.epochs or config["training"]["stage2_epochs"])
    warmup_epochs = int(config["training"].get("warmup_epochs", 0))
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs),
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs - warmup_epochs)),
        ],
        milestones=[warmup_epochs],
    ) if warmup_epochs > 0 and warmup_epochs < max_epochs else torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    ema = ModelEMA(model, float(config["training"].get("ema_decay", 0.999))) if config["training"].get("ema") else None
    config_hash = stable_hash(config)
    history = []
    best_score = None
    best_epoch = 0
    start_epoch = 1
    last_path = output_dir / "last.pt"
    if args.resume:
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("config_sha256") != config_hash:
            raise RuntimeError("Resume config differs from checkpoint")
        model.load_state_dict(checkpoint["model"])
        if ema is not None and checkpoint.get("ema_model") is not None:
            ema.module.load_state_dict(checkpoint["ema_model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint.get("history", [])
        best_score = checkpoint.get("best_score")
        best_epoch = int(checkpoint.get("best_epoch", 0))
        start_epoch = int(checkpoint.get("epoch", 0)) + 1

    metadata = {
        "experiment_id": config["experiment_id"],
        "stage": "damage",
        "intervention": args.intervention,
        "seed": seed,
        "config_sha256": config_hash,
        "config": config,
        "manifest_sha256": sha256_file(manifest),
        "manifest": str(manifest),
        "stage1_checkpoint": str(stage1_checkpoint),
        "stage1_checkpoint_sha256": sha256_file(stage1_checkpoint),
        "warm_start": warm_start,
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "class_counts": train_ds.class_counts(),
        "class_weights": weights.tolist(),
        "environment": environment_metadata(),
        "test_evaluated": False,
    }
    atomic_json(output_dir / "run_metadata.json", metadata)
    started = time.perf_counter()
    patience = int(config["training"].get("early_stopping_patience", 0))
    stale = 0
    for epoch in range(start_epoch, max_epochs + 1):
        epoch_start = time.perf_counter()
        train_values = train_epoch(
            model, train_loader, optimizer, criterion, scaler, device,
            int(config["training"]["gradient_accumulation_steps"]),
            amp_enabled, amp_dtype,
            int(args.max_tasks_per_child or 0),
            ema,
        )
        eval_model = ema.module if ema is not None else model
        metrics, rows = evaluate(eval_model, val_loader, device, amp_enabled, amp_dtype)
        scheduler.step()
        score = selection_score(metrics)
        record = {
            "epoch": epoch,
            "train": train_values,
            "val": metrics,
            "epoch_seconds": time.perf_counter() - epoch_start,
            "selection_score": list(score),
        }
        history.append(record)
        improved = best_score is None or score > tuple(best_score)
        if improved:
            best_score = list(score)
            best_epoch = epoch
            stale = 0
            with (output_dir / "predictions_val.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        else:
            stale += 1
        checkpoint = {
            "model": model.state_dict(),
            "ema_model": ema.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_score": best_score,
            "history": history,
            "config": config,
            "config_sha256": config_hash,
            "manifest_sha256": sha256_file(manifest),
            "stage1_checkpoint_sha256": sha256_file(stage1_checkpoint),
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
        "best_score": best_score,
        "training_seconds": time.perf_counter() - started,
        "history": history,
    }
    atomic_json(output_dir / "summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
