import pandas as pd
import pytest

from smart_mcq.config import DataConfig
from smart_mcq.data import clean_text_neural, clean_text_tfidf, train_val_split
from smart_mcq.data.loader import load_competition_data


def test_cleaners():
    assert clean_text_tfidf("Hello, World!") == "hello world"
    assert clean_text_neural("Hello,   World!!") == "hello world"
    assert clean_text_neural(None) == "none"


def test_split_is_stratified_sorted_and_disjoint(synthetic_train):
    train_df, val_df = train_val_split(synthetic_train, 0.2, seed=0)
    assert len(val_df) == 48 and len(train_df) == 192
    assert train_df["id"].is_monotonic_increasing and val_df["id"].is_monotonic_increasing
    assert set(train_df["id"]).isdisjoint(val_df["id"])
    assert train_df["answer"].value_counts(normalize=True).sub(
        val_df["answer"].value_counts(normalize=True)).abs().max() < 0.05


def test_split_is_deterministic(synthetic_train):
    a, _ = train_val_split(synthetic_train, 0.2, seed=7)
    b, _ = train_val_split(synthetic_train, 0.2, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_loader_validates_columns(tmp_path, synthetic_train):
    synthetic_train.drop(columns=["C"]).to_csv(tmp_path / "train.csv", index=False)
    with pytest.raises(ValueError, match="missing required"):
        load_competition_data(DataConfig(dir=str(tmp_path)))


def test_loader_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_competition_data(DataConfig(dir=str(tmp_path)))


def test_loader_fills_nulls(tmp_path, synthetic_train):
    df = synthetic_train.copy()
    df.loc[0, "B"] = None
    df.to_csv(tmp_path / "train.csv", index=False)
    train, test, sample = load_competition_data(DataConfig(dir=str(tmp_path)))
    assert train.loc[0, "B"] == "" and test is None and sample is None
