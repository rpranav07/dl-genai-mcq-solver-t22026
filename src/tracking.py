"""Optional Weights & Biases tracking that degrades to a no-op.

The pipeline always talks to `Tracker`; whether W&B is installed, configured
or even wanted is decided in one place.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import TrackingConfig
from .utils import get_logger

logger = get_logger(__name__)


class Tracker:
    def __init__(
        self,
        cfg: TrackingConfig,
        run_name: str,
        config: dict[str, Any] | None = None,
    ) -> None:
        self._run = None
        if not cfg.enabled or cfg.mode == "disabled":
            return
        try:
            import wandb

            self._run = wandb.init(
                project=cfg.project,
                name=run_name,
                config=config or {},
                mode=cfg.mode,
                reinit=True,
            )
        except Exception as exc:  # missing package, no API key, no network...
            logger.warning("W&B tracking disabled (%s: %s)", type(exc).__name__, exc)

    @property
    def active(self) -> bool:
        return self._run is not None

    def log(self, metrics: dict[str, Any]) -> None:
        if self._run is not None:
            self._run.log(metrics)

    def summary(self, metrics: dict[str, Any]) -> None:
        if self._run is not None:
            for key, value in metrics.items():
                self._run.summary[key] = value

    def log_artifact(self, path: str | Path, name: str, kind: str) -> None:
        if self._run is None:
            return
        import wandb

        artifact = wandb.Artifact(name, type=kind)
        path = Path(path)
        artifact.add_dir(str(path)) if path.is_dir() else artifact.add_file(str(path))
        self._run.log_artifact(artifact)

    def finish(self) -> None:
        if self._run is not None:
            self._run.finish()
            self._run = None

    def __enter__(self) -> Tracker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.finish()
