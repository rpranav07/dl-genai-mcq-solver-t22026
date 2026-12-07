"""Common interface every model implements.

Models take *raw* DataFrames (prompt + A..E columns) and own their own text
cleaning, so a saved model can be reloaded and used on new data as-is.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd


class BaseMCQModel(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> dict:
        """Train the model. Returns a dict of training diagnostics."""

    @abstractmethod
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return an [n_rows, 5] matrix of option probabilities (rows sum to 1)."""

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: Path, device: str = "auto") -> BaseMCQModel: ...
