"""Model 1: TF-IDF + Logistic Regression over (question, option) pairs.

Each question becomes five binary examples ("is this option the answer?").
The five positive-class probabilities are renormalised to sum to one.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ..config import TfidfConfig
from ..constants import ANSWER_COL, LABELS, NUM_OPTIONS
from ..data.preprocessing import clean_text_tfidf
from ..utils import get_logger
from .base import BaseMCQModel

logger = get_logger(__name__)


def build_pair_texts(df: pd.DataFrame) -> list[str]:
    """Row-major list of n*5 strings: question A, question B, ... question E."""
    texts: list[str] = []
    for prompt, *options in df[["prompt", *LABELS]].itertuples(index=False, name=None):
        q = clean_text_tfidf(prompt)
        for opt in options:
            o = str(opt).lower()
            texts.append(f"question: {q} option: {o} both: {q} {o}")
    return texts


class TfidfLRModel(BaseMCQModel):
    name = "tfidf"

    def __init__(self, cfg: TfidfConfig, seed: int = 42, **_: object) -> None:
        self.cfg = cfg
        self.seed = seed
        self.vectorizer: TfidfVectorizer | None = None
        self.classifier: LogisticRegression | None = None

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> dict:
        texts = build_pair_texts(train_df)
        targets = np.zeros((len(train_df), NUM_OPTIONS), dtype=int)
        targets[np.arange(len(train_df)), train_df[ANSWER_COL].map(LABELS.index).values] = 1

        self.vectorizer = TfidfVectorizer(
            ngram_range=tuple(self.cfg.ngram_range),
            min_df=self.cfg.min_df,
            max_df=self.cfg.max_df,
            sublinear_tf=self.cfg.sublinear_tf,
            strip_accents="unicode",
        )
        X = self.vectorizer.fit_transform(texts)  # vocabulary fitted on train only
        self.classifier = LogisticRegression(
            C=self.cfg.C,
            max_iter=self.cfg.max_iter,
            class_weight=self.cfg.class_weight,
            random_state=self.seed,
        )
        self.classifier.fit(X, targets.ravel())
        logger.info("TF-IDF: %d features, %d pair examples", X.shape[1], X.shape[0])
        return {"n_features": int(X.shape[1])}

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.vectorizer is None or self.classifier is None:
            raise RuntimeError("Model is not fitted.")
        X = self.vectorizer.transform(build_pair_texts(df))
        scores = self.classifier.predict_proba(X)[:, 1].reshape(-1, NUM_OPTIONS)
        return scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-12, None)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"cfg": self.cfg, "seed": self.seed, "vectorizer": self.vectorizer,
             "classifier": self.classifier},
            path / "model.joblib",
        )

    @classmethod
    def load(cls, path: Path, device: str = "auto") -> TfidfLRModel:
        state = joblib.load(Path(path) / "model.joblib")
        model = cls(state["cfg"], state["seed"])
        model.vectorizer, model.classifier = state["vectorizer"], state["classifier"]
        return model
