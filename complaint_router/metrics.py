from __future__ import annotations

from collections import Counter

import numpy as np


def accuracy_score(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true:
        return 0.0
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def macro_f1_score(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    scores: list[float] = []
    for label in labels:
        tp = sum(true == label and pred == label for true, pred in zip(y_true, y_pred))
        fp = sum(true != label and pred == label for true, pred in zip(y_true, y_pred))
        fn = sum(true == label and pred != label for true, pred in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores.append(f1)
    return float(np.mean(scores)) if scores else 0.0


def mean_absolute_error(y_true: list[float], y_pred: list[float]) -> float:
    if not y_true:
        return 0.0
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))


def top_k_accuracy(y_true: list[str], y_pred_ranked: list[list[str]], k: int = 3) -> float:
    if not y_true:
        return 0.0
    hits = 0
    for true_label, ranked in zip(y_true, y_pred_ranked):
        if true_label in ranked[:k]:
            hits += 1
    return hits / len(y_true)


def confusion_matrix_counts(y_true: list[str], y_pred: list[str]) -> dict[str, dict[str, int]]:
    labels = sorted(set(y_true) | set(y_pred))
    matrix = {label: {inner: 0 for inner in labels} for label in labels}
    for true_label, predicted_label in zip(y_true, y_pred):
        matrix[true_label][predicted_label] += 1
    return matrix


def label_distribution(labels: list[str]) -> dict[str, int]:
    return dict(Counter(labels))
