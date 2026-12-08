"""Summarize a frozen test prediction CSV without running model inference."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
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


def average_precision(target: np.ndarray, score: np.ndarray) -> float:
    positives = int(target.sum())
    if positives == 0:
        return 0.0
    order = np.argsort(-score, kind="mergesort")
    target = target[order]
    true_positives = np.cumsum(target, dtype=np.float64)
    false_positives = np.cumsum(1 - target, dtype=np.float64)
    precision = true_positives / np.maximum(true_positives + false_positives, 1.0)
    recall = true_positives / positives
    previous_recall = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - previous_recall) * precision))


def metrics(labels: np.ndarray, predictions: np.ndarray, probabilities: np.ndarray) -> dict:
    matrix = np.zeros((4, 4), dtype=np.int64)
    for actual, predicted in zip(labels, predictions):
        matrix[int(actual), int(predicted)] += 1
    f1_values = []
    recalls = []
    per_class = {}
    for index, name in enumerate(LABELS):
        tp = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        f1_values.append(f1)
        if support:
            recalls.append(recall)
    total = int(matrix.sum())
    damage_tp = float(matrix[1:, 1:].sum())
    binary_denominator = float(matrix[1:, :].sum() + matrix[:, 1:].sum())
    return {
        "n": total,
        "accuracy": float(np.trace(matrix) / total) if total else 0.0,
        "macro_f1": float(np.mean(f1_values)),
        "damage_macro_f1": float(np.mean(f1_values[1:])),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "binary_damage_f1": 2 * damage_tp / binary_denominator if binary_denominator else 0.0,
        "macro_ap": float(
            np.mean(
                [
                    average_precision((labels == index).astype(np.int64), probabilities[:, index])
                    for index in range(4)
                ]
            )
        ),
        "per_class": per_class,
        "confusion": matrix.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = list(csv.DictReader(args.predictions.open(newline="", encoding="utf-8")))
    if not rows:
        raise ValueError("Prediction CSV is empty")
    actual_column = "actual" if "actual" in rows[0] else "label"
    predicted_column = "predicted" if "predicted" in rows[0] else "prediction"
    named_probabilities = all(f"p_{name}" in rows[0] for name in LABELS)
    labels = np.asarray([parse_label(row[actual_column]) for row in rows], dtype=np.int64)
    predictions = np.asarray([parse_label(row[predicted_column]) for row in rows], dtype=np.int64)
    if named_probabilities:
        probabilities = np.asarray(
            [[float(row[f"p_{name}"]) for name in LABELS] for row in rows],
            dtype=np.float64,
        )
    else:
        probabilities = np.asarray(
            [[float(row[f"prob_{index}"]) for index in range(4)] for row in rows],
            dtype=np.float64,
        )

    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row["event"]].append(index)
    per_event = {
        event: metrics(labels[indexes], predictions[indexes], probabilities[indexes])
        for event, indexes in sorted(grouped.items())
    }
    payload = {
        "rows": len(rows),
        "metrics": metrics(labels, predictions, probabilities),
        "per_event": per_event,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
