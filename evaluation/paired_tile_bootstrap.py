"""Paired tile-level bootstrap from two building-level prediction CSV files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


LABELS = ("no_damage", "minor", "major", "destroyed")


def parse_label(value: str) -> int:
    if value in LABELS:
        return LABELS.index(value)
    index = int(value)
    if index < 0 or index >= len(LABELS):
        raise ValueError(f"Label index out of range: {index}")
    return index


def load_predictions(path: Path) -> dict[str, tuple[str, str, int, int]]:
    rows: dict[str, tuple[str, str, int, int]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        actual_column = "actual" if "actual" in (reader.fieldnames or ()) else "label"
        predicted_column = "predicted" if "predicted" in (reader.fieldnames or ()) else "prediction"
        for row in reader:
            key = "|".join((row["event"], row["tile_id"], row["building_index"]))
            if key in rows:
                raise ValueError(f"Duplicate prediction key: {key}")
            try:
                actual = parse_label(row[actual_column])
                predicted = parse_label(row[predicted_column])
            except (ValueError, KeyError) as error:
                raise ValueError(f"Invalid prediction row for {key}") from error
            rows[key] = (row["event"], row["tile_id"], actual, predicted)
    return rows


def metrics_from_confusion(matrix: np.ndarray) -> dict[str, float]:
    denominator = matrix.sum(axis=1) + matrix.sum(axis=0)
    f1 = np.divide(
        2.0 * np.diag(matrix),
        denominator,
        out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator != 0,
    )
    support = matrix.sum(axis=1)
    recall = np.divide(
        np.diag(matrix),
        support,
        out=np.zeros_like(support, dtype=np.float64),
        where=support != 0,
    )
    total = float(matrix.sum())
    damaged_tp = float(matrix[1:, 1:].sum())
    binary_denominator = float(matrix[1:, :].sum() + matrix[:, 1:].sum())
    return {
        "accuracy": float(np.trace(matrix) / total) if total else 0.0,
        "macro_f1": float(f1.mean()),
        "damage_macro_f1": float(f1[1:].mean()),
        "balanced_accuracy": float(recall.mean()),
        "binary_damage_f1": (
            2.0 * damaged_tp / binary_denominator if binary_denominator else 0.0
        ),
    }


def tile_matrices(rows: dict[str, tuple[str, str, int, int]]) -> dict[tuple[str, str], np.ndarray]:
    matrices: dict[tuple[str, str], np.ndarray] = {}
    for _, tile_id, actual, predicted in rows.values():
        matrix = matrices.setdefault((_, tile_id), np.zeros((4, 4), dtype=np.int64))
        matrix[actual, predicted] += 1
    return matrices


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True, help="Baseline predictions, e.g. B1")
    parser.add_argument("--b", type=Path, required=True, help="Compared predictions, e.g. B2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    a_rows = load_predictions(args.a)
    b_rows = load_predictions(args.b)
    if set(a_rows) != set(b_rows):
        raise ValueError("Prediction keys differ between model A and model B")
    for key in a_rows:
        if a_rows[key][0:2] != b_rows[key][0:2] or a_rows[key][2] != b_rows[key][2]:
            raise ValueError(f"Event/tile/label mismatch for {key}")

    a_tiles = tile_matrices(a_rows)
    b_tiles = tile_matrices(b_rows)
    tile_keys = sorted(a_tiles)
    a_array = np.stack([a_tiles[key] for key in tile_keys])
    b_array = np.stack([b_tiles[key] for key in tile_keys])

    point_a = metrics_from_confusion(a_array.sum(axis=0))
    point_b = metrics_from_confusion(b_array.sum(axis=0))
    rng = np.random.default_rng(args.seed)
    weights = rng.multinomial(
        len(tile_keys),
        np.full(len(tile_keys), 1.0 / len(tile_keys)),
        size=args.repetitions,
    )
    sampled_a = np.einsum("rt,tij->rij", weights, a_array, optimize=True)
    sampled_b = np.einsum("rt,tij->rij", weights, b_array, optimize=True)
    metric_names = (
        "accuracy",
        "macro_f1",
        "damage_macro_f1",
        "balanced_accuracy",
        "binary_damage_f1",
    )
    deltas = {
        name: np.asarray(
            [
                metrics_from_confusion(sampled_b[index])[name]
                - metrics_from_confusion(sampled_a[index])[name]
                for index in range(args.repetitions)
            ]
        )
        for name in metric_names
    }
    payload = {
        "a": str(args.a),
        "b": str(args.b),
        "rows": len(a_rows),
        "tiles": len(tile_keys),
        "repetitions": args.repetitions,
        "seed": args.seed,
        "point": {"a": point_a, "b": point_b},
        "delta_b_minus_a": {
            name: {
                "point": float(point_b[name] - point_a[name]),
                "lower_95": float(np.quantile(deltas[name], 0.025)),
                "upper_95": float(np.quantile(deltas[name], 0.975)),
            }
            for name in metric_names
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
