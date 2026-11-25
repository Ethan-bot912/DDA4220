"""Metrics for building-level champion-style predictions."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np
import torch


LABELS = ("no_damage", "minor", "major", "destroyed")
DAMAGE_IDS = (1, 2, 3)


def confusion_matrix(actual: Iterable[int], predicted: Iterable[int]) -> np.ndarray:
    matrix = np.zeros((4, 4), dtype=np.int64)
    for label, prediction in zip(actual, predicted):
        matrix[int(label), int(prediction)] += 1
    return matrix


def class_f1(matrix: np.ndarray, class_id: int) -> float:
    tp = float(matrix[class_id, class_id])
    fp = float(matrix[:, class_id].sum() - matrix[class_id, class_id])
    fn = float(matrix[class_id, :].sum() - matrix[class_id, class_id])
    return 2.0 * tp / (2.0 * tp + fp + fn) if 2.0 * tp + fp + fn else 0.0


def binary_damage_f1(matrix: np.ndarray) -> float:
    damaged = matrix[1:, :].sum()
    predicted = matrix[:, 1:].sum()
    true_positive = matrix[1:, 1:].sum()
    denominator = damaged + predicted
    return float(2.0 * true_positive / denominator) if denominator else 0.0


def metrics_from_confusion(matrix: np.ndarray) -> dict:
    matrix = np.asarray(matrix, dtype=np.int64)
    total = int(matrix.sum())
    per_class = {}
    recalls = []
    fixed_f1 = []
    for class_id, name in enumerate(LABELS):
        tp = int(matrix[class_id, class_id])
        support = int(matrix[class_id, :].sum())
        predicted = int(matrix[:, class_id].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        fixed_f1.append(f1)
        if support:
            recalls.append(recall)
    damage_f1 = [fixed_f1[class_id] for class_id in DAMAGE_IDS]
    return {
        "n": total,
        "accuracy": float(np.trace(matrix) / total) if total else 0.0,
        "macro_f1": float(np.mean(fixed_f1)),
        "macro_f1_damage_classes": float(np.mean(damage_f1)),
        "binary_damage_f1": binary_damage_f1(matrix),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "per_class": per_class,
        "confusion": matrix.tolist(),
    }


def dice_from_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
) -> float:
    prediction = torch.sigmoid(logits.float()) > threshold
    target = target.bool()
    intersection = (prediction & target).sum().item()
    denominator = prediction.sum().item() + target.sum().item()
    return float((2.0 * intersection + 1.0) / (denominator + 1.0))


def event_metrics(
    actual: list[int],
    predicted: list[int],
    events: list[str],
) -> dict[str, dict]:
    grouped_actual = defaultdict(list)
    grouped_predicted = defaultdict(list)
    for label, prediction, event in zip(actual, predicted, events):
        grouped_actual[event].append(label)
        grouped_predicted[event].append(prediction)
    return {
        event: metrics_from_confusion(
            confusion_matrix(grouped_actual[event], grouped_predicted[event])
        )
        for event in sorted(grouped_actual)
    }
