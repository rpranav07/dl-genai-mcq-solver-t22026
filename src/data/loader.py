"""Reading and validating the competition CSVs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import DataConfig
from ..constants import ANSWER_COL, ID_COL, LABELS, PROMPT_COL
from ..utils import get_logger

logger = get_logger(__name__)

TEXT_COLUMNS = [PROMPT_COL, *LABELS]


def validate_frame(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required column(s): {missing}")


def prepare_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy where prompt/option columns are non-null strings."""
    out = df.copy()
    for col in TEXT_COLUMNS:
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str)
    return out


def load_competition_data(
    cfg: DataConfig,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None]:
    """Load train (required), test and sample submission (optional)."""
    root = Path(cfg.dir)
    train_path = root / cfg.train_file
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. See the 'Data' section of the README to download it."
        )

    train = prepare_text_columns(pd.read_csv(train_path))
    validate_frame(train, [ID_COL, *TEXT_COLUMNS, ANSWER_COL], "train")
    if not set(train[ANSWER_COL]).issubset(LABELS):
        raise ValueError(f"train['{ANSWER_COL}'] contains values outside {LABELS}")

    test = sample = None
    test_path = root / cfg.test_file
    if test_path.exists():
        test = prepare_text_columns(pd.read_csv(test_path))
        validate_frame(test, [ID_COL, *TEXT_COLUMNS], "test")
    else:
        logger.warning("No test file at %s; skipping test-set predictions.", test_path)

    sample_path = root / cfg.sample_submission_file
    if sample_path.exists():
        sample = pd.read_csv(sample_path)

    logger.info(
        "Loaded train=%s test=%s", train.shape, None if test is None else test.shape
    )
    return train, test, sample
