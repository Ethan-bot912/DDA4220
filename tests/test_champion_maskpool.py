"""Fast contracts for the champion-style crop implementation."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

from stage_b_damage.swin_t_b2_champion_maskpool.dataset import (
    ChampionDamageDataset,
    ChampionLocalizationDataset,
    _estimate_phase_translation,
    _translate_spatial,
)
from stage_b_damage.swin_t_b2_champion_maskpool.metrics import metrics_from_confusion
from stage_b_damage.swin_t_b2_champion_maskpool.modeling import (
    ChampionDamageModel,
    ChampionLocalizationModel,
    load_localization_weights,
)
from stage_b_damage.swin_t_b2_champion_maskpool.runtime import ModelEMA


ROOT = Path(__file__).resolve().parents[1]


def _write_fixture(root: Path) -> Path:
    data = np.zeros((3, 96, 96), dtype=np.uint8)
    data[0] = 40
    data[1] = 100
    data[2] = 180
    rows = []
    for split in ("train", "val"):
        for phase in ("pre", "post"):
            path = root / f"{split}_{phase}.tif"
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                height=96,
                width=96,
                count=3,
                dtype="uint8",
                transform=from_origin(0, 96, 1, 1),
            ) as handle:
                handle.write(data)
        geometry = json.dumps(
            {"wkt": "POLYGON ((32 32, 64 32, 64 64, 32 64, 32 32))"}
        )
        rows.append(
            {
                "split": split,
                "event": "synthetic",
                "tile_id": "00000001",
                "building_index": "0",
                "damage_raw": "major-damage",
                "damage": "major",
                "pre_image": str(root / f"{split}_pre.tif"),
                "post_image": str(root / f"{split}_post.tif"),
                "pre_label": str(root / "pre.json"),
                "post_label": str(root / "post.json"),
                "post_bbox_xmin": "32",
                "post_bbox_ymin": "32",
                "post_bbox_xmax": "64",
                "post_bbox_ymax": "64",
                "post_geometry_json": geometry,
                "pre_geometry_json": geometry,
            }
        )
    manifest = root / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


class ChampionContracts(unittest.TestCase):
    def test_dataset_masks_and_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest = _write_fixture(root)
            localization = ChampionLocalizationDataset(
                manifest,
                "train",
                project_root=root,
                crop_size=64,
                context=8,
                max_open_files=4,
                augmentation={},
            )
            damage = ChampionDamageDataset(
                manifest,
                "train",
                project_root=root,
                crop_size=64,
                context=8,
                max_open_files=4,
                augmentation={},
            )
            pre_item = localization[0]
            pair_item = damage[0]
            self.assertEqual(tuple(pre_item["pre"].shape), (3, 64, 64))
            self.assertEqual(tuple(pair_item["post"].shape), (3, 64, 64))
            self.assertEqual(tuple(pair_item["image"].shape), (6, 64, 64))
            self.assertEqual(tuple(pair_item["mask"].shape), (1, 64, 64))
            self.assertGreater(float(pair_item["mask"].sum()), 0.0)
            localization.close()
            damage.close()

    def test_stage_models_and_warm_start_contract(self) -> None:
        torch.manual_seed(42)
        localization = ChampionLocalizationModel(pretrained=False)
        damage = ChampionDamageModel(pretrained=False)
        image = torch.rand(2, 3, 64, 64)
        stage1 = localization(image)
        stage2 = damage(image, image)
        self.assertEqual(tuple(stage1["mask_logits"].shape), (2, 1, 64, 64))
        self.assertEqual(tuple(stage2["logits"].shape), (2, 4))
        self.assertEqual(tuple(stage2["ordinal"].shape), (2, 3))
        self.assertEqual(tuple(stage2["damage"].shape), (2,))
        with tempfile.TemporaryDirectory() as raw:
            checkpoint = Path(raw) / "localization.pt"
            torch.save(
                {
                    "model": localization.state_dict(),
                    "manifest_sha256": "manifest",
                    "config_sha256": "config",
                },
                checkpoint,
            )
            report = load_localization_weights(damage, str(checkpoint))
            self.assertEqual(report["manifest_sha256"], "manifest")
            self.assertGreater(report["new_tensor_count"], 0)
            report = load_localization_weights(
                damage,
                str(checkpoint),
                expected_manifest_sha256="manifest",
            )
            self.assertEqual(report["manifest_sha256"], "manifest")
            with self.assertRaisesRegex(RuntimeError, "manifest differs"):
                load_localization_weights(
                    damage,
                    str(checkpoint),
                    expected_manifest_sha256="different-manifest",
                )

    def test_damaged_class_macro_f1_keeps_no_damage_errors(self) -> None:
        matrix = np.array(
            [
                [10, 2, 0, 0],
                [1, 5, 1, 0],
                [0, 1, 4, 1],
                [0, 0, 1, 5],
            ],
            dtype=np.int64,
        )
        metrics = metrics_from_confusion(matrix)
        expected = np.mean(
            [
                2 * 5 / (2 * 5 + 3 + 2),
                2 * 4 / (2 * 4 + 2 + 2),
                2 * 5 / (2 * 5 + 1 + 1),
            ]
        )
        self.assertAlmostEqual(metrics["macro_f1_damage_classes"], float(expected))

    def test_phase_translation_aligns_shifted_pre_image(self) -> None:
        image = torch.zeros(3, 64, 64)
        image[:, 16:40, 20:44] = 1.0
        pre = torch.zeros_like(image)
        post = torch.zeros_like(image)
        pre[:, 10:34, 12:36] = image[:, 10:34, 12:36]
        post[:, 14:38, 18:42] = image[:, 10:34, 12:36]
        dy, dx, score, applied = _estimate_phase_translation(
            pre,
            post,
            downsample=4,
            max_shift=8,
            min_score=0.01,
        )
        self.assertTrue(applied)
        self.assertGreater(score, 0.01)
        self.assertEqual((dy, dx), (4, 6))
        aligned = _translate_spatial(pre, dy, dx)
        self.assertTrue(torch.equal(aligned, post))

    def test_ema_update_tracks_each_optimizer_step(self) -> None:
        model = torch.nn.Linear(2, 2)
        ema = ModelEMA(model, decay=0.5)
        initial = ema.module.weight.detach().clone()
        with torch.no_grad():
            model.weight.fill_(2.0)
        ema.update(model)
        expected = initial * 0.5 + 2.0 * 0.5
        self.assertTrue(torch.allclose(ema.module.weight, expected))


if __name__ == "__main__":
    unittest.main()
