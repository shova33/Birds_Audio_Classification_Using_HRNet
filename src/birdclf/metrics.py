"""Metrics computed from class probabilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def top_k_accuracy(probs: np.ndarray, labels: np.ndarray, k: int) -> float:
    top = np.argsort(-probs, axis=1)[:, :k]
    return float((top == labels[:, None]).any(axis=1).mean())


def summarize(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    preds = probs.argmax(axis=1)
    per_class_recall = [(preds[labels == c] == c).mean() for c in np.unique(labels)]
    return {
        "accuracy": float((preds == labels).mean()),
        "top5_accuracy": top_k_accuracy(probs, labels, 5),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "balanced_accuracy": float(np.mean(per_class_recall)),
    }
