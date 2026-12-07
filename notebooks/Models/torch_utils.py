"""Helpers shared by the two neural models."""
from __future__ import annotations

import math


class EarlyStopper:
    """Tracks the best epoch by MAP@3, breaking ties on lower validation loss.

    Tie-breaking matters here: on an easy dataset MAP@3 saturates at 1.0 after
    a couple of epochs and a score-only rule would stop (or keep) arbitrarily.
    """

    def __init__(self, patience: int | None = None) -> None:
        self.patience = patience
        self.best_score = -math.inf
        self.best_loss = math.inf
        self.best_epoch = 0
        self.bad_epochs = 0

    def update(self, score: float, loss: float, epoch: int) -> bool:
        """Record an epoch. Returns True if it is the new best."""
        improved = score > self.best_score or (
            math.isclose(score, self.best_score) and loss < self.best_loss
        )
        if improved:
            self.best_score, self.best_loss, self.best_epoch = score, loss, epoch
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.patience is not None and self.bad_epochs >= self.patience
