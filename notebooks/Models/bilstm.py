"""Model 2: BiLSTM + additive attention, built from scratch (no pretrained weights).

Every (question, option) pair is encoded as ``question <sep> option``, passed
through a shared BiLSTM, pooled with attention and scored by a linear head. A
softmax over the five scores gives the answer distribution.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from ..config import BiLSTMConfig
from ..constants import ANSWER_COL, LABEL2IDX, LABELS, NUM_OPTIONS
from ..data.preprocessing import clean_text_neural
from ..metrics import compute_metrics
from ..tracking import Tracker
from ..utils import get_logger, resolve_device
from .base import BaseMCQModel
from .torch_utils import EarlyStopper

logger = get_logger(__name__)

PAD, UNK, SEP = "<pad>", "<unk>", "<sep>"
_TOKEN = re.compile(r"<sep>|\b\w+\b")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(str(text).lower())


class Vocabulary:
    """Word -> id lookup built from training text only (unseen words -> <unk>)."""

    def __init__(self, token2idx: dict[str, int]) -> None:
        self.token2idx = token2idx
        self.pad_idx = token2idx[PAD]
        self.unk_idx = token2idx[UNK]

    def __len__(self) -> int:
        return len(self.token2idx)

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int, max_size: int) -> Vocabulary:
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize(text))
        token2idx = {tok: i for i, tok in enumerate([PAD, UNK, SEP])}
        frequent = sorted(
            (kv for kv in counter.items() if kv[1] >= min_freq), key=lambda kv: (-kv[1], kv[0])
        )
        for word, _ in frequent[: max_size - len(token2idx)]:
            token2idx.setdefault(word, len(token2idx))
        return cls(token2idx)

    def encode(self, text: str, max_len: int) -> tuple[list[int], int]:
        ids = [self.token2idx.get(t, self.unk_idx) for t in tokenize(text)][:max_len]
        length = max(len(ids), 1)
        return ids + [self.pad_idx] * (max_len - len(ids)), length


def build_pair_texts(df: pd.DataFrame) -> list[str]:
    """Row-major list of n*5 strings: ``clean(question) <sep> clean(option)``."""
    texts: list[str] = []
    for prompt, *options in df[["prompt", *LABELS]].itertuples(index=False, name=None):
        q = clean_text_neural(prompt)
        texts.extend(f"{q} {SEP} {clean_text_neural(o)}" for o in options)
    return texts


class Attention(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, outputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(torch.tanh(self.proj(outputs))).squeeze(-1)
        weights = torch.softmax(scores.masked_fill(~mask, -1e9), dim=1)
        return torch.bmm(weights.unsqueeze(1), outputs).squeeze(1)


class BiLSTMAttentionMCQ(nn.Module):
    def __init__(
        self, vocab_size: int, embed_dim: int, hidden_dim: int, pad_idx: int, dropout: float
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = Attention(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch, n_opts, seq_len = x.shape
        x = x.view(batch * n_opts, seq_len)
        lengths = lengths.view(batch * n_opts)

        packed = nn.utils.rnn.pack_padded_sequence(
            self.embedding(x), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=seq_len)

        mask = torch.arange(seq_len, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)
        context = self.dropout(self.attention(out, mask))
        return self.classifier(context).squeeze(-1).view(batch, n_opts)


class BiLSTMModel(BaseMCQModel):
    name = "bilstm"

    def __init__(
        self,
        cfg: BiLSTMConfig,
        device: str | torch.device = "auto",
        tracker: Tracker | None = None,
        **_: object,
    ) -> None:
        self.cfg = cfg
        self.device = device if isinstance(device, torch.device) else resolve_device(device)
        self.tracker = tracker
        self.vocab: Vocabulary | None = None
        self.net: BiLSTMAttentionMCQ | None = None

    # ---- data -----------------------------------------------------------
    def _tensors(self, df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.vocab is not None
        encoded = [self.vocab.encode(t, self.cfg.max_len) for t in build_pair_texts(df)]
        ids = torch.tensor([e[0] for e in encoded], dtype=torch.long)
        lengths = torch.tensor([e[1] for e in encoded], dtype=torch.long)
        return ids.view(len(df), NUM_OPTIONS, -1), lengths.view(len(df), NUM_OPTIONS)

    def _loader(self, df: pd.DataFrame, shuffle: bool, with_labels: bool) -> DataLoader:
        tensors = list(self._tensors(df))
        if with_labels:
            tensors.append(torch.tensor(df[ANSWER_COL].map(LABEL2IDX).values, dtype=torch.long))
        return DataLoader(
            TensorDataset(*tensors),
            batch_size=self.cfg.batch_size,
            shuffle=shuffle,
            num_workers=self.cfg.num_workers,
        )

    # ---- inference ------------------------------------------------------
    @torch.no_grad()
    def _logits(self, loader: DataLoader) -> torch.Tensor:
        assert self.net is not None
        self.net.eval()
        chunks = [self.net(b[0].to(self.device), b[1].to(self.device)).cpu() for b in loader]
        return torch.cat(chunks)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Model is not fitted.")
        logits = self._logits(self._loader(df, shuffle=False, with_labels=False))
        return F.softmax(logits, dim=1).numpy()

    def _evaluate(self, loader: DataLoader, y: torch.Tensor) -> tuple[float, dict]:
        logits = self._logits(loader)
        loss = F.cross_entropy(logits, y).item()
        return loss, compute_metrics(F.softmax(logits, dim=1).numpy(), y.numpy())

    # ---- training -------------------------------------------------------
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> dict:
        cfg = self.cfg
        self.vocab = Vocabulary.build(
            build_pair_texts(train_df), cfg.min_freq, cfg.max_vocab
        )
        logger.info("BiLSTM vocab size: %d", len(self.vocab))
        self.net = BiLSTMAttentionMCQ(
            len(self.vocab), cfg.embed_dim, cfg.hidden_dim, self.vocab.pad_idx, cfg.dropout
        ).to(self.device)

        train_loader = self._loader(train_df, shuffle=True, with_labels=True)
        val_loader = y_val = None
        if val_df is not None:
            val_loader = self._loader(val_df, shuffle=False, with_labels=True)
            y_val = torch.tensor(val_df[ANSWER_COL].map(LABEL2IDX).values, dtype=torch.long)

        optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        stopper = EarlyStopper(cfg.patience)
        best_state, history = None, []

        for epoch in range(1, cfg.epochs + 1):
            self.net.train()
            losses = []
            for x, lengths, y in tqdm(train_loader, desc=f"BiLSTM {epoch}", leave=False):
                optimizer.zero_grad()
                loss = F.cross_entropy(self.net(x.to(self.device), lengths.to(self.device)),
                                       y.to(self.device))
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip)
                optimizer.step()
                losses.append(loss.item())

            row = {"epoch": epoch, "train_loss": float(np.mean(losses))}
            if val_loader is not None:
                val_loss, m = self._evaluate(val_loader, y_val)
                row.update({"val_loss": val_loss, **{f"val_{k}": v for k, v in m.items()}})
                if stopper.update(m["map3"], val_loss, epoch):
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            history.append(row)
            if self.tracker:
                self.tracker.log(row)
            logger.info(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in row.items()))
            if stopper.should_stop:
                logger.info("Early stopping at epoch %d (best: %d)", epoch, stopper.best_epoch)
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        return {"history": history, "best_epoch": stopper.best_epoch or len(history)}

    # ---- persistence ----------------------------------------------------
    def save(self, path: Path) -> None:
        assert self.net is not None and self.vocab is not None
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "vocab": self.vocab.token2idx,
                "cfg": self.cfg.__dict__,
            },
            path / "model.pt",
        )

    @classmethod
    def load(cls, path: Path, device: str = "auto") -> BiLSTMModel:
        ckpt = torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=True)
        model = cls(BiLSTMConfig(**ckpt["cfg"]), device=device)
        model.vocab = Vocabulary(ckpt["vocab"])
        model.net = BiLSTMAttentionMCQ(
            len(model.vocab), model.cfg.embed_dim, model.cfg.hidden_dim,
            model.vocab.pad_idx, model.cfg.dropout,
        ).to(model.device)
        model.net.load_state_dict(ckpt["state_dict"])
        return model
