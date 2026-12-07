"""Probability-level ensembling with a simple weight search.

Weights are chosen by validation MAP@3, with validation log-loss as the
tie-breaker. The tie-break matters: on an easy validation set many weight
vectors reach MAP@3 = 1.0 and log-loss picks the best-calibrated one instead
of an arbitrary first row.
"""
from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import compute_metrics


def blend(probs: Mapping[str, np.ndarray], weights: Mapping[str, float]) -> np.ndarray:
    """Weighted average of per-model probability matrices (renormalised)."""
    total = sum(weights.values())
    return sum(weights[name] * probs[name] for name in weights) / total


def simplex_grid(n_models: int, step: float) -> list[tuple[float, ...]]:
    """All weight vectors with entries that are multiples of `step` and sum to 1."""
    units = round(1 / step)
    if not np.isclose(units * step, 1.0):
        raise ValueError(f"step={step} must divide 1 evenly (e.g. 0.1, 0.05, 0.25)")
    grid = []
    for combo in itertools.product(range(units + 1), repeat=n_models):
        if sum(combo) == units:
            grid.append(tuple(c / units for c in combo))
    return grid


def search_weights(
    val_probs: Mapping[str, np.ndarray], y_true: Sequence, step: float = 0.1
) -> pd.DataFrame:
    """Evaluate every simplex weight vector; best first."""
    names = list(val_probs)
    rows = []
    for w in simplex_grid(len(names), step):
        weights = dict(zip(names, w, strict=True))
        m = compute_metrics(blend(val_probs, weights), y_true)
        rows.append({**{f"w_{n}": v for n, v in weights.items()}, **m})
    table = pd.DataFrame(rows)
    return table.sort_values(["map3", "log_loss"], ascending=[False, True]).reset_index(drop=True)


@dataclass
class EnsembleResult:
    strategy: str
    weights: dict[str, float]
    val_metrics: dict[str, float]
    uniform_metrics: dict[str, float]
    search_table: pd.DataFrame | None = None


def fit_ensemble(
    val_probs: Mapping[str, np.ndarray],
    y_true: Sequence,
    strategy: str = "weighted",
    step: float = 0.1,
) -> EnsembleResult:
    names = list(val_probs)
    uniform = {n: 1 / len(names) for n in names}
    uniform_metrics = compute_metrics(blend(val_probs, uniform), y_true)

    if strategy == "simple" or len(names) == 1:
        return EnsembleResult("simple", uniform, uniform_metrics, uniform_metrics)
    if strategy != "weighted":
        raise ValueError(f"Unknown ensemble strategy: {strategy!r}")

    table = search_weights(val_probs, y_true, step)
    best = table.iloc[0]
    weights = {n: float(best[f"w_{n}"]) for n in names}
    best_metrics = {k: float(best[k]) for k in uniform_metrics}

    beats_uniform = (best_metrics["map3"], -best_metrics["log_loss"]) > (
        round(uniform_metrics["map3"], 12), -uniform_metrics["log_loss"]
    )
    if not beats_uniform:  # a fancier scheme isn't worth it without a gain
        return EnsembleResult("simple", uniform, uniform_metrics, uniform_metrics, table)
    return EnsembleResult("weighted", weights, best_metrics, uniform_metrics, table)
