"""Typed configuration, loaded from YAML with dotted-key overrides.

Every tunable lives in `configs/default.yaml`; nothing is hard-coded in the
training code. Unknown keys raise immediately, so typos fail loudly.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    dir: str = "data/raw"
    train_file: str = "train.csv"
    test_file: str = "test.csv"
    sample_submission_file: str = "sample_submission.csv"
    val_size: float = 0.15


@dataclass
class TfidfConfig:
    ngram_range: tuple = (1, 3)
    min_df: int = 1
    max_df: float = 0.95
    sublinear_tf: bool = True
    C: float = 4.0
    max_iter: int = 1000
    class_weight: str | None = "balanced"


@dataclass
class BiLSTMConfig:
    batch_size: int = 16
    epochs: int = 6
    lr: float = 1e-3
    embed_dim: int = 128
    hidden_dim: int = 128
    dropout: float = 0.3
    max_len: int = 192
    min_freq: int = 2
    max_vocab: int = 30000
    patience: int = 2
    grad_clip: float = 1.0
    num_workers: int = 0


@dataclass
class RobertaConfig:
    model_name: str = "roberta-base"
    max_len: int = 160
    batch_size: int = 8
    grad_accum_steps: int = 1
    epochs: int = 3
    lr: float = 2e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    fp16: bool = True
    patience: int | None = None
    num_workers: int = 0


@dataclass
class EnsembleConfig:
    strategy: str = "weighted"  # "simple" | "weighted"
    weight_step: float = 0.1


@dataclass
class TrackingConfig:
    enabled: bool = False
    project: str = "smart-mcq-solver"
    mode: str = "online"  # "online" | "offline" | "disabled"


@dataclass
class Config:
    seed: int = 42
    device: str = "auto"
    artifacts_dir: str = "artifacts"
    models: list = field(default_factory=lambda: ["tfidf", "bilstm", "roberta"])
    data: DataConfig = field(default_factory=DataConfig)
    tfidf: TfidfConfig = field(default_factory=TfidfConfig)
    bilstm: BiLSTMConfig = field(default_factory=BiLSTMConfig)
    roberta: RobertaConfig = field(default_factory=RobertaConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)


def _build(cls: type, raw: dict[str, Any], path: str = "") -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"Unknown config key(s) under '{path or 'root'}': {sorted(unknown)}")
    defaults = cls()
    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        current = getattr(defaults, name)
        if is_dataclass(current):
            kwargs[name] = _build(type(current), value or {}, f"{path}.{name}".lstrip("."))
        elif isinstance(current, tuple) and isinstance(value, list):
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _set_dotted(raw: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    node = raw
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load YAML (if given) and apply `section.key=value` overrides."""
    raw: dict[str, Any] = {}
    if path is not None:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    raw = copy.deepcopy(raw)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got: {item!r}")
        key, value = item.split("=", 1)
        _set_dotted(raw, key.strip(), yaml.safe_load(value))
    return _build(Config, raw)
