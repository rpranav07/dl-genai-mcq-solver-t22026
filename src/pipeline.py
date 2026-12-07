"""Orchestration: train -> save probabilities -> ensemble -> submission."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .constants import ANSWER_COL, ID_COL, TOP_K
from .data import load_competition_data, train_val_split
from .ensemble import EnsembleResult, blend, fit_ensemble
from .metrics import compute_metrics, indices_to_letters, top_k_indices
from .models import AVAILABLE_MODELS, build_model
from .reporting import save_comparison
from .tracking import Tracker
from .utils import (
    ensure_dir,
    get_logger,
    load_json,
    resolve_device,
    save_json,
    seed_everything,
)

logger = get_logger(__name__)


@dataclass
class Paths:
    root: Path

    @property
    def models(self) -> Path:
        return ensure_dir(self.root / "models")

    @property
    def predictions(self) -> Path:
        return ensure_dir(self.root / "predictions")

    @property
    def metrics(self) -> Path:
        return ensure_dir(self.root / "metrics")

    @property
    def submissions(self) -> Path:
        return ensure_dir(self.root / "submissions")

    @property
    def ensemble_json(self) -> Path:
        return self.root / "ensemble.json"


@dataclass
class DataBundle:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame | None
    sample_submission: pd.DataFrame | None


def load_data(cfg: Config) -> DataBundle:
    train, test, sample = load_competition_data(cfg.data)
    train_df, val_df = train_val_split(train, cfg.data.val_size, cfg.seed)
    logger.info("Split: train=%d val=%d", len(train_df), len(val_df))
    return DataBundle(train_df, val_df, test, sample)


def _validate_models(names: list[str]) -> list[str]:
    bad = [n for n in names if n not in AVAILABLE_MODELS]
    if bad:
        raise ValueError(f"Unknown model(s) {bad}. Choose from {AVAILABLE_MODELS}.")
    return names


def train_models(cfg: Config, names: list[str], data: DataBundle) -> dict[str, dict]:
    """Train each model, persist weights + validation/test probabilities."""
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    paths = Paths(Path(cfg.artifacts_dir))
    logger.info("Device: %s", device)

    np.save(paths.predictions / "val_ids.npy", data.val_df[ID_COL].values)
    results: dict[str, dict] = {}

    for name in _validate_models(names):
        logger.info("=== Training %s ===", name)
        seed_everything(cfg.seed)  # each model starts from the same seed
        model_cfg = getattr(cfg, name)
        with Tracker(cfg.tracking, f"model_{name}", dict(vars(model_cfg))) as tracker:
            model = build_model(name, cfg, device, tracker)
            info = model.fit(data.train_df, data.val_df)

            val_probs = model.predict_proba(data.val_df)
            metrics = compute_metrics(val_probs, data.val_df[ANSWER_COL])
            logger.info("%s validation: %s", name,
                        {k: round(v, 4) for k, v in metrics.items()})
            tracker.summary({f"best_{k}": v for k, v in metrics.items()})

            model.save(paths.models / name)
            np.save(paths.predictions / f"{name}_val_probs.npy", val_probs)
            if data.test_df is not None:
                np.save(paths.predictions / f"{name}_test_probs.npy",
                        model.predict_proba(data.test_df))
            save_json({"metrics": metrics, **info}, paths.metrics / f"{name}.json")
            tracker.log_artifact(paths.models / name, f"{name}_model", "model")
        results[name] = metrics
    return results


def _load_probs(paths: Paths, names: list[str], split: str) -> dict[str, np.ndarray]:
    out = {}
    for n in names:
        f = paths.predictions / f"{n}_{split}_probs.npy"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing - run `smart-mcq train --models {n}` first.")
        out[n] = np.load(f)
    return out


def run_ensemble(cfg: Config, names: list[str], data: DataBundle) -> EnsembleResult:
    paths = Paths(Path(cfg.artifacts_dir))
    names = _validate_models(names)
    val_probs = _load_probs(paths, names, "val")

    stored_ids = np.load(paths.predictions / "val_ids.npy", allow_pickle=True)
    if not np.array_equal(stored_ids, data.val_df[ID_COL].values):
        raise RuntimeError("Saved validation ids differ from the current split; retrain.")

    result = fit_ensemble(
        val_probs, data.val_df[ANSWER_COL], cfg.ensemble.strategy, cfg.ensemble.weight_step
    )
    logger.info("Ensemble (%s) weights=%s", result.strategy, result.weights)
    logger.info("Ensemble validation: %s",
                {k: round(v, 4) for k, v in result.val_metrics.items()})

    save_json(
        {"models": names, "strategy": result.strategy, "weights": result.weights,
         "val_metrics": result.val_metrics, "uniform_val_metrics": result.uniform_metrics},
        paths.ensemble_json,
    )
    if result.search_table is not None:
        result.search_table.to_csv(paths.metrics / "weight_search.csv", index=False)

    with Tracker(cfg.tracking, "ensemble", {"weights": result.weights}) as tracker:
        tracker.log(result.val_metrics)
    return result


def format_submission(
    probs: np.ndarray, test_df: pd.DataFrame, sample: pd.DataFrame | None
) -> pd.DataFrame:
    letters = indices_to_letters(top_k_indices(probs, TOP_K))
    cols = list(sample.columns) if sample is not None else [ID_COL, "prediction"]
    return pd.DataFrame({cols[0]: test_df[ID_COL].values,
                         cols[1]: [" ".join(row) for row in letters]})


def write_submission(cfg: Config, names: list[str], data: DataBundle) -> Path | None:
    if data.test_df is None:
        logger.warning("No test set available; skipping submission.")
        return None
    paths = Paths(Path(cfg.artifacts_dir))
    weights = load_json(paths.ensemble_json)["weights"]
    test_probs = _load_probs(paths, list(weights), "test")
    submission = format_submission(blend(test_probs, weights), data.test_df, data.sample_submission)
    if data.sample_submission is not None and len(submission) != len(data.sample_submission):
        logger.warning("Submission has %d rows, sample has %d",
                       len(submission), len(data.sample_submission))
    out = paths.submissions / "submission.csv"
    submission.to_csv(out, index=False)
    logger.info("Wrote %s", out)
    return out


def run_all(cfg: Config, names: list[str] | None = None) -> dict:
    names = names or list(cfg.models)
    data = load_data(cfg)
    per_model = train_models(cfg, names, data)
    ens = run_ensemble(cfg, names, data)
    write_submission(cfg, names, data)

    paths = Paths(Path(cfg.artifacts_dir))
    table = save_comparison({**per_model, "ensemble": ens.val_metrics}, paths.metrics)
    logger.info("\n%s", table.round(4).to_string())
    return {"models": per_model, "ensemble": ens.val_metrics, "weights": ens.weights}
