"""Competition metric (MAP@3) plus supporting classification metrics."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .constants import LABEL2IDX, LABELS, TOP_K


def to_indices(y: Sequence) -> np.ndarray:
    """Accept answer letters ("A".."E") or integer class indices."""
    arr = np.asarray(list(y))
    if arr.dtype.kind in "iu":
        return arr.astype(int)
    return np.array([LABEL2IDX[str(v)] for v in arr], dtype=int)


def top_k_indices(probs: np.ndarray, k: int = TOP_K) -> np.ndarray:
    """Indices of the k highest-scoring options (stable on ties)."""
    return np.argsort(-probs, axis=1, kind="stable")[:, :k]


def indices_to_letters(idx: np.ndarray) -> list[list[str]]:
    return [[LABELS[i] for i in row] for row in idx]


def map_at_k(y_true: Sequence, probs: np.ndarray, k: int = TOP_K) -> float:
    """Mean Average Precision @k with exactly one relevant item per question."""
    y = to_indices(y_true)
    topk = top_k_indices(probs, k)
    hits = topk == y[:, None]
    ranks = hits.argmax(axis=1)  # 0-based rank of first hit
    scores = np.where(hits.any(axis=1), 1.0 / (ranks + 1), 0.0)
    return float(scores.mean())


def log_loss(y_true: Sequence, probs: np.ndarray, eps: float = 1e-12) -> float:
    y = to_indices(y_true)
    p = np.clip(probs[np.arange(len(y)), y], eps, 1.0)
    return float(-np.log(p).mean())


def compute_metrics(probs: np.ndarray, y_true: Sequence) -> dict[str, float]:
    """accuracy, macro-F1, MAP@3, top-3 accuracy and log-loss for a [n, 5] matrix."""
    y = to_indices(y_true)
    pred = probs.argmax(axis=1)
    topk = top_k_indices(probs, TOP_K)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "map3": map_at_k(y, probs, TOP_K),
        "top3_acc": float((topk == y[:, None]).any(axis=1).mean()),
        "log_loss": log_loss(y, probs),
    }
