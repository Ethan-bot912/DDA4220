"""Building-crop datasets for champion-style localization and damage models.

This is an adaptation of the xView2 first-place recipe to the project's frozen
building-crop manifest.  The post building window is projected into the pre
image coordinate system.  Localization targets use the pre polygon when
available and otherwise the projected post box.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
import torchvision.transforms.functional as TF
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.windows import Window
from torch.utils.data import Dataset


LABEL_TO_ID = {
    "no_damage": 0,
    "minor": 1,
    "major": 2,
    "destroyed": 3,
}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
REQUIRED_COLUMNS = {
    "split",
    "event",
    "tile_id",
    "building_index",
    "damage",
    "pre_image",
    "post_image",
    "pre_label",
    "post_label",
    "post_bbox_xmin",
    "post_bbox_ymin",
    "post_bbox_xmax",
    "post_bbox_ymax",
    "post_geometry_json",
    "pre_geometry_json",
}


def _normalise_path(value: str) -> Path:
    return Path(value.replace("\\", os.sep))


def _extract_polygon(value: str) -> list[tuple[float, float]]:
    if not value:
        return []
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return []
    wkt = payload.get("wkt", "") if isinstance(payload, dict) else str(payload)
    if not wkt or "EMPTY" in wkt.upper():
        return []
    numbers = [
        float(number)
        for number in re.findall(r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", wkt)
    ]
    if len(numbers) < 8 or len(numbers) % 2:
        return []
    return list(zip(numbers[0::2], numbers[1::2]))


def _translate_spatial(tensor: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Translate a CHW or 1HW tensor without wrapping at the image boundary."""
    if dy == 0 and dx == 0:
        return tensor
    height, width = tensor.shape[-2:]
    output = torch.zeros_like(tensor)
    if dy >= 0:
        source_y0, source_y1 = 0, height - dy
        target_y0, target_y1 = dy, height
    else:
        source_y0, source_y1 = -dy, height
        target_y0, target_y1 = 0, height + dy
    if dx >= 0:
        source_x0, source_x1 = 0, width - dx
        target_x0, target_x1 = dx, width
    else:
        source_x0, source_x1 = -dx, width
        target_x0, target_x1 = 0, width + dx
    if source_y1 > source_y0 and source_x1 > source_x0:
        output[..., target_y0:target_y1, target_x0:target_x1] = tensor[
            ..., source_y0:source_y1, source_x0:source_x1
        ]
    return output


def _estimate_phase_translation(
    pre: torch.Tensor,
    post: torch.Tensor,
    *,
    downsample: int,
    max_shift: int,
    min_score: float,
) -> tuple[int, int, float, bool]:
    """Estimate the integer shift that moves the pre image onto the post image."""
    factor = max(1, int(downsample))
    pre_gray = pre.float().mean(dim=0, keepdim=True)
    post_gray = post.float().mean(dim=0, keepdim=True)
    if pre_gray.shape != post_gray.shape:
        raise ValueError("Pre and post images must have matching shapes")
    pre_np = pre_gray.squeeze(0).cpu().numpy()
    post_np = post_gray.squeeze(0).cpu().numpy()
    if float(pre_np.std()) < 1e-6 or float(post_np.std()) < 1e-6:
        return 0, 0, 0.0, False

    def phase_correlation(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        height, width = first.shape
        window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
        first = (first - first.mean()) * window
        second = (second - second.mean()) * window
        spectrum = np.fft.fft2(second) * np.conj(np.fft.fft2(first))
        power = spectrum / np.maximum(np.abs(spectrum), 1e-8)
        return np.fft.ifft2(power).real

    # Use the configured downsampling for a cheap correlation pre-check.
    if factor > 1:
        height, width = pre_np.shape
        height = height // factor * factor
        width = width // factor * factor
        coarse_pre = pre_np[:height, :width].reshape(
            height // factor, factor, width // factor, factor
        ).mean(axis=(1, 3))
        coarse_post = post_np[:height, :width].reshape(
            height // factor, factor, width // factor, factor
        ).mean(axis=(1, 3))
        coarse_correlation = phase_correlation(coarse_pre, coarse_post)
        if float(coarse_correlation.max()) < float(min_score):
            return 0, 0, float(coarse_correlation.max()), False

    # Resolve the final integer displacement at native crop resolution.  The
    # configured motion is only a few pixels, so 4x-only estimation would lose
    # the difference between, for example, a 5 px and 6 px shift.
    correlation = phase_correlation(pre_np, post_np)
    height, width = pre_np.shape
    peak_y, peak_x = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    score = float(correlation[peak_y, peak_x])
    if score < float(min_score):
        return 0, 0, score, False

    def subpixel_peak(center: int, axis: int) -> float:
        size = correlation.shape[axis]
        before = [peak_y, peak_x]
        after = [peak_y, peak_x]
        before[axis] = (center - 1) % size
        after[axis] = (center + 1) % size
        left = float(correlation[tuple(before)])
        middle = float(correlation[tuple((peak_y, peak_x))])
        right = float(correlation[tuple(after)])
        denominator = left - 2.0 * middle + right
        return 0.0 if abs(denominator) < 1e-12 else 0.5 * (left - right) / denominator

    coarse_y = peak_y - height if peak_y > height // 2 else peak_y
    coarse_x = peak_x - width if peak_x > width // 2 else peak_x
    dy = int(round(coarse_y + subpixel_peak(peak_y, 0)))
    dx = int(round(coarse_x + subpixel_peak(peak_x, 1)))
    if abs(dy) > int(max_shift) or abs(dx) > int(max_shift):
        return 0, 0, score, False
    return dy, dx, score, True


class ChampionCropBase(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        *,
        project_root: str | Path,
        crop_size: int = 448,
        context: int = 32,
        max_rows: int = 0,
        return_meta: bool = True,
        max_open_files: int = 64,
        augmentation: dict[str, Any] | None = None,
        alignment: dict[str, Any] | None = None,
        allow_test: bool = False,
        seed: int = 42,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {split}")
        if split == "test" and not allow_test:
            raise RuntimeError("Sealed test split is disabled")
        self.manifest_path = Path(manifest_path).resolve()
        self.project_root = Path(project_root).resolve()
        self.split = split
        self.crop_size = int(crop_size)
        self.context = int(context)
        self.return_meta = bool(return_meta)
        self.max_open_files = max(1, int(max_open_files))
        self.augmentation = dict(augmentation or {}) if split == "train" else {}
        self.alignment = dict(alignment or {})
        self.seed = int(seed)
        self._handles: OrderedDict[str, rasterio.DatasetReader] = OrderedDict()
        with self.manifest_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError("Manifest has no header")
            missing = REQUIRED_COLUMNS - set(reader.fieldnames)
            if missing:
                raise ValueError(f"Manifest missing columns: {sorted(missing)}")
            rows = [
                row
                for row in reader
                if row.get("split") == split and row.get("damage") in LABEL_TO_ID
            ]
        if max_rows:
            rows = rows[: int(max_rows)]
        if not rows:
            raise ValueError(f"No labelled rows found for split={split!r}")
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def class_counts(self) -> dict[str, int]:
        counts = {name: 0 for name in LABEL_TO_ID}
        for row in self.rows:
            counts[row["damage"]] += 1
        return counts

    def events(self) -> list[str]:
        return sorted({row["event"] for row in self.rows})

    def _resolve(self, value: str) -> Path:
        path = _normalise_path(value)
        return path if path.is_absolute() else self.project_root / path

    def _open(self, path: Path) -> rasterio.DatasetReader:
        key = str(path)
        if key in self._handles:
            handle = self._handles.pop(key)
            self._handles[key] = handle
            return handle
        handle = rasterio.open(path)
        self._handles[key] = handle
        while len(self._handles) > self.max_open_files:
            _, old = self._handles.popitem(last=False)
            old.close()
        return handle

    @staticmethod
    def _bbox(row: dict[str, str]) -> tuple[float, float, float, float]:
        return (
            float(row["post_bbox_xmin"]),
            float(row["post_bbox_ymin"]),
            float(row["post_bbox_xmax"]),
            float(row["post_bbox_ymax"]),
        )

    def _post_window(self, row: dict[str, str]) -> Window:
        xmin, ymin, xmax, ymax = self._bbox(row)
        width = max(xmax - xmin, 1.0)
        height = max(ymax - ymin, 1.0)
        side = max(2.0, max(width, height) + 2.0 * self.context)
        center_x = (xmin + xmax) / 2.0
        center_y = (ymin + ymax) / 2.0
        return Window(
            math.floor(center_x - side / 2.0),
            math.floor(center_y - side / 2.0),
            side,
            side,
        )

    def _pre_window(
        self,
        row: dict[str, str],
        post_source: rasterio.DatasetReader,
        pre_source: rasterio.DatasetReader,
    ) -> Window:
        xmin, ymin, xmax, ymax = self._bbox(row)
        corners = [
            post_source.transform * (xmin, ymin),
            post_source.transform * (xmax, ymin),
            post_source.transform * (xmax, ymax),
            post_source.transform * (xmin, ymax),
        ]
        pre_corners = [~pre_source.transform * point for point in corners]
        xs = [point[0] for point in pre_corners]
        ys = [point[1] for point in pre_corners]
        side = max(
            2.0,
            max(max(xs) - min(xs), max(ys) - min(ys)) + 2.0 * self.context,
        )
        center_x = (min(xs) + max(xs)) / 2.0
        center_y = (min(ys) + max(ys)) / 2.0
        return Window(
            math.floor(center_x - side / 2.0),
            math.floor(center_y - side / 2.0),
            side,
            side,
        )

    def _read_image(
        self,
        source: rasterio.DatasetReader,
        window: Window,
    ) -> torch.Tensor:
        array = source.read(
            out_shape=(source.count, self.crop_size, self.crop_size),
            window=window,
            boundless=True,
            fill_value=source.nodata if source.nodata is not None else -99,
            resampling=Resampling.bilinear,
        ).astype(np.float32, copy=False)
        if array.shape[0] < 3:
            raise ValueError(f"Expected RGB GeoTIFF, got {array.shape}")
        array = np.clip(array[:3], 0, 255) / 255.0
        return torch.from_numpy(np.ascontiguousarray(array))

    def _target_mask(
        self,
        row: dict[str, str],
        window: Window,
        pre_source: rasterio.DatasetReader,
        post_source: rasterio.DatasetReader,
    ) -> torch.Tensor:
        polygon = _extract_polygon(row.get("pre_geometry_json", ""))
        if not polygon:
            xmin, ymin, xmax, ymax = self._bbox(row)
            polygon_world = [
                post_source.transform * (xmin, ymin),
                post_source.transform * (xmax, ymin),
                post_source.transform * (xmax, ymax),
                post_source.transform * (xmin, ymax),
            ]
            polygon = [~pre_source.transform * point for point in polygon_world]
        sx = self.crop_size / float(window.width)
        sy = self.crop_size / float(window.height)
        points = [
            ((x - window.col_off) * sx, (y - window.row_off) * sy)
            for x, y in polygon
        ]
        if len(points) >= 3:
            mask = rasterize(
                [({"type": "Polygon", "coordinates": [points]}, 1)],
                out_shape=(self.crop_size, self.crop_size),
                transform=Affine.identity(),
                fill=0,
                dtype="uint8",
                all_touched=True,
            )
        else:
            mask = np.zeros((self.crop_size, self.crop_size), dtype=np.uint8)
        return torch.from_numpy(mask).float().unsqueeze(0)

    def _spatial_augment(
        self,
        images: list[torch.Tensor],
        mask: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        if not self.augmentation.get("d4", False):
            return images, mask
        k = int(torch.randint(0, 4, ()).item())
        flip = bool(torch.rand(()) < 0.5)

        def spatial(tensor: torch.Tensor) -> torch.Tensor:
            tensor = torch.rot90(tensor, k, dims=(-2, -1))
            return torch.flip(tensor, dims=(-1,)) if flip else tensor

        return [spatial(image) for image in images], spatial(mask)

    def _photometric_augment(
        self,
        images: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        if not self.augmentation.get("enabled", False):
            return images
        probability = float(self.augmentation.get("photometric_probability", 0.0))
        if probability <= 0.0 or float(torch.rand(())) >= probability:
            return images
        brightness = float(self.augmentation.get("brightness", 0.0))
        contrast = float(self.augmentation.get("contrast", 0.0))
        gamma = float(self.augmentation.get("gamma", 0.0))
        bf = 1.0 + (2.0 * float(torch.rand(())) - 1.0) * brightness
        cf = 1.0 + (2.0 * float(torch.rand(())) - 1.0) * contrast
        gf = math.exp((2.0 * float(torch.rand(())) - 1.0) * gamma)
        output = []
        for image in images:
            image = TF.adjust_brightness(image, bf)
            image = TF.adjust_contrast(image, cf)
            image = image.clamp_min(1e-6).pow(gf).clamp(0.0, 1.0)
            output.append(image.contiguous())
        return output

    @staticmethod
    def _misalign_pre(pre: torch.Tensor, pixels: int) -> torch.Tensor:
        if pixels <= 0:
            return pre
        dy = int(torch.randint(-pixels, pixels + 1, ()).item())
        dx = int(torch.randint(-pixels, pixels + 1, ()).item())
        if dy == 0 and dx == 0:
            return pre
        return torch.roll(pre, shifts=(dy, dx), dims=(-2, -1))

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handles"] = OrderedDict()
        return state

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class ChampionLocalizationDataset(ChampionCropBase):
    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        pre_source = self._open(self._resolve(row["pre_image"]))
        post_source = self._open(self._resolve(row["post_image"]))
        window = self._pre_window(row, post_source, pre_source)
        pre = self._read_image(pre_source, window)
        mask = self._target_mask(row, window, pre_source, post_source)
        images, mask = self._spatial_augment([pre], mask)
        pre, = self._photometric_augment(images)
        item: dict[str, Any] = {
            "pre": pre.contiguous(),
            "image": pre.contiguous(),
            "mask": mask.float(),
            "label": torch.tensor(LABEL_TO_ID[row["damage"]], dtype=torch.long),
        }
        if self.return_meta:
            item["meta"] = {
                "event": row["event"],
                "tile_id": row["tile_id"],
                "building_index": row["building_index"],
            }
        return item


class ChampionDamageDataset(ChampionCropBase):
    def __init__(self, *args: Any, intervention: str = "real", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.intervention = intervention
        self._shuffle_indices = None
        if intervention == "shuffled_pre":
            generator = random.Random(self.seed)
            self._shuffle_indices = list(range(len(self.rows)))
            generator.shuffle(self._shuffle_indices)
        elif intervention not in {"real", "zero_pre"}:
            raise ValueError(f"Unsupported pre intervention: {intervention}")

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        pre_row = self.rows[self._shuffle_indices[index]] if self._shuffle_indices else row
        post_source = self._open(self._resolve(row["post_image"]))
        pre_source = self._open(self._resolve(pre_row["pre_image"]))
        post_window = self._post_window(row)
        pre_window = self._pre_window(row, post_source, pre_source)
        pre = self._read_image(pre_source, pre_window)
        post = self._read_image(post_source, post_window)
        mask = self._target_mask(row, pre_window, pre_source, post_source)
        alignment = {"dx": 0, "dy": 0, "score": 0.0, "applied": False}
        if self.alignment.get("enabled", False):
            method = str(self.alignment.get("method", "phase_translation"))
            if method != "phase_translation":
                raise ValueError(f"Unsupported alignment method: {method}")
            dy, dx, score, applied = _estimate_phase_translation(
                pre,
                post,
                downsample=int(self.alignment.get("downsample", 4)),
                max_shift=int(self.alignment.get("max_shift", 6)),
                min_score=float(self.alignment.get("min_score", 0.05)),
            )
            alignment.update({"dx": dx, "dy": dy, "score": score, "applied": applied})
            if applied:
                pre = _translate_spatial(pre, dy, dx)
                mask = _translate_spatial(mask, dy, dx)
        images, mask = self._spatial_augment([pre, post], mask)
        pre, post = self._photometric_augment(images)
        if self.augmentation.get("enabled", False):
            probability = float(self.augmentation.get("misalignment_probability", 0.0))
            if probability > 0.0 and float(torch.rand(())) < probability:
                pre = self._misalign_pre(
                    pre, int(self.augmentation.get("misalignment_pixels", 0))
                )
        if self.intervention == "zero_pre":
            pre = torch.zeros_like(pre)
        item: dict[str, Any] = {
            "pre": pre.contiguous(),
            "post": post.contiguous(),
            "image": torch.cat((pre, post), dim=0).contiguous(),
            "mask": mask.float(),
            "label": torch.tensor(LABEL_TO_ID[row["damage"]], dtype=torch.long),
            "alignment": alignment,
        }
        if self.return_meta:
            item["meta"] = {
                "event": row["event"],
                "tile_id": row["tile_id"],
                "building_index": row["building_index"],
            }
        return item
