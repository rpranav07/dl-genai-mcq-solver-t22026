"""Load trained artifacts and score new questions."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import ID_COL, LABELS, NUM_OPTIONS, TOP_K
from .data.loader import prepare_text_columns, validate_frame
from .ensemble import blend
from .metrics import indices_to_letters, top_k_indices
from .models import BaseMCQModel, load_model
from .utils import load_json


class Predictor:
    """Weighted ensemble of saved models.

    >>> p = Predictor.from_artifacts("artifacts")
    >>> p.predict_question("2 + 2 = ?", ["3", "4", "5", "6", "7"])
    [('B', 0.91), ('A', 0.04), ('C', 0.02)]
    """

    def __init__(self, models: dict[str, BaseMCQModel], weights: dict[str, float]) -> None:
        self.models = models
        self.weights = weights

    @classmethod
    def from_artifacts(cls, artifacts_dir: str | Path, device: str = "auto") -> Predictor:
        root = Path(artifacts_dir)
        ens = load_json(root / "ensemble.json")
        models = {n: load_model(n, root / "models" / n, device) for n in ens["weights"]}
        return cls(models, ens["weights"])

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        validate_frame(df, ["prompt", *LABELS], "input")
        df = prepare_text_columns(df)
        probs = {n: m.predict_proba(df) for n, m in self.models.items()}
        return blend(probs, self.weights)

    def predict_topk(self, df: pd.DataFrame, k: int = TOP_K) -> list[list[str]]:
        return indices_to_letters(top_k_indices(self.predict_proba(df), k))

    def predict_question(
        self, prompt: str, options: Sequence[str], k: int = TOP_K
    ) -> list[tuple[str, float]]:
        if len(options) != NUM_OPTIONS:
            raise ValueError(f"Expected {NUM_OPTIONS} options, got {len(options)}")
        row = {ID_COL: 0, "prompt": prompt, **dict(zip(LABELS, options, strict=True))}
        probs = self.predict_proba(pd.DataFrame([row]))[0]
        return [(LABELS[i], float(probs[i])) for i in top_k_indices(probs[None], k)[0]]
