"""Turn per-model metrics into a comparison table and chart."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .utils import ensure_dir  # noqa: E402

PLOT_METRICS = ["accuracy", "macro_f1", "map3", "top3_acc"]


def comparison_table(metrics: dict[str, dict[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(metrics).T.rename_axis("model")


def save_comparison(metrics: dict[str, dict[str, float]], out_dir: Path) -> pd.DataFrame:
    out_dir = ensure_dir(out_dir)
    table = comparison_table(metrics)
    table.to_csv(out_dir / "comparison.csv")

    ax = table[PLOT_METRICS].plot(kind="bar", figsize=(9, 5), rot=15)
    ax.set_title("Validation metrics by model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.figure.tight_layout()
    ax.figure.savefig(out_dir / "comparison.png", dpi=150)
    plt.close(ax.figure)
    return table
