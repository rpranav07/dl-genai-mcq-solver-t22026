"""Model registry. Heavy imports (transformers) are deferred until needed."""
from __future__ import annotations

from pathlib import Path

import torch

from ..config import Config
from ..tracking import Tracker
from .base import BaseMCQModel

AVAILABLE_MODELS = ("tfidf", "bilstm", "roberta")


def _model_class(name: str) -> type[BaseMCQModel]:
    if name == "tfidf":
        from .tfidf_lr import TfidfLRModel
        return TfidfLRModel
    if name == "bilstm":
        from .bilstm import BiLSTMModel
        return BiLSTMModel
    if name == "roberta":
        from .roberta import RobertaMCQModel
        return RobertaMCQModel
    raise ValueError(f"Unknown model '{name}'. Choose from {AVAILABLE_MODELS}.")


def build_model(
    name: str, cfg: Config, device: torch.device, tracker: Tracker | None = None
) -> BaseMCQModel:
    model_cfg = getattr(cfg, name)
    return _model_class(name)(model_cfg, seed=cfg.seed, device=device, tracker=tracker)


def load_model(name: str, path: Path, device: str = "auto") -> BaseMCQModel:
    return _model_class(name).load(path, device=device)


__all__ = ["AVAILABLE_MODELS", "BaseMCQModel", "build_model", "load_model"]
