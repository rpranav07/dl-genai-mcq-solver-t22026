"""Deterministic, stratified train/validation split."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from ..constants import ANSWER_COL, ID_COL, LABEL2IDX, LABEL_COL


def train_val_split(
    train: pd.DataFrame, val_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratify on the answer label and sort by id.

    Sorting by id guarantees every model's validation probabilities line up
    row-for-row, which is what makes the ensemble step safe.
    """
    df = train.copy()
    df[LABEL_COL] = df[ANSWER_COL].map(LABEL2IDX)
    train_df, val_df = train_test_split(
        df, test_size=val_size, random_state=seed, stratify=df[LABEL_COL]
    )
    train_df = train_df.sort_values(ID_COL).reset_index(drop=True)
    val_df = val_df.sort_values(ID_COL).reset_index(drop=True)
    return train_df, val_df
