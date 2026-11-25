"""Contract checks for the champion-style seed42 configuration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import ChampionDamageDataset, _extract_polygon
from .runtime import load_config, sha256_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=0)
    args = parser.parse_args()
    config, root, manifest = load_config(args.config)
    if sha256_file(manifest) != config["manifest_sha256"]:
        raise RuntimeError("Manifest SHA256 mismatch")
    if int(config["seed"]) != 42:
        raise ValueError("This branch is frozen for seed42")
    if config["publication_boundary"].get("test_evaluated"):
        raise ValueError("Sealed test must remain disabled")
    crop = config["crop"]
    if int(crop["crop_size"]) != 448 or int(crop["context"]) != 32:
        raise ValueError("Unexpected crop contract")
    if config["stage2_damage"]["input_order"] != ["pre", "post"]:
        raise ValueError("Input order must remain pre,post")
    train = ChampionDamageDataset(
        manifest,
        "train",
        project_root=root,
        crop_size=int(crop["crop_size"]),
        context=int(crop["context"]),
        max_rows=max(args.samples, 1),
        max_open_files=8,
        augmentation={},
        intervention="real",
        seed=int(config["seed"]),
    )
    sample = train[0]
    if tuple(sample["pre"].shape) != (3, 448, 448):
        raise ValueError("Unexpected pre shape")
    if tuple(sample["post"].shape) != (3, 448, 448):
        raise ValueError("Unexpected post shape")
    if tuple(sample["mask"].shape) != (1, 448, 448):
        raise ValueError("Unexpected mask shape")
    if float(sample["mask"].sum()) <= 0.0:
        raise ValueError("Localization target mask is empty")
    polygon_rows = sum(bool(_extract_polygon(row.get("pre_geometry_json", ""))) for row in train.rows)
    print(
        json.dumps(
            {
                "status": "ok",
                "manifest_sha256": sha256_file(manifest),
                "train_rows": len(train.rows),
                "sample_shapes": {
                    "pre": list(sample["pre"].shape),
                    "post": list(sample["post"].shape),
                    "mask": list(sample["mask"].shape),
                },
                "polygon_geometry_rows": polygon_rows,
                "test_evaluated": False,
            },
            indent=2,
        )
    )
    train.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
