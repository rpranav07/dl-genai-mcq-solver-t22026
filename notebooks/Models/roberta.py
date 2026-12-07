"""Model 3: fine-tuned RoBERTa via HuggingFace `AutoModelForMultipleChoice`.

Each option is paired with the question as a (question, option) sequence pair;
the model scores all five jointly and a softmax picks the answer.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForMultipleChoice,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from ..config import RobertaConfig
from ..constants import ANSWER_COL, LABEL2IDX, LABELS, NUM_OPTIONS
from ..metrics import compute_metrics
from ..tracking import Tracker
from ..utils import get_logger, load_json, resolve_device, save_json
from .base import BaseMCQModel
from .torch_utils import EarlyStopper

logger = get_logger(__name__)
_WRAPPER_CFG = "smart_mcq_config.json"


class RobertaMCQModel(BaseMCQModel):
    name = "roberta"

    def __init__(
        self,
        cfg: RobertaConfig,
        device: str | torch.device = "auto",
        tracker: Tracker | None = None,
        **_: object,
    ) -> None:
        self.cfg = cfg
        self.device = device if isinstance(device, torch.device) else resolve_device(device)
        self.tracker = tracker
        self.tokenizer = None
        self.model = None

    # ---- data -----------------------------------------------------------
    def _loader(self, df: pd.DataFrame, shuffle: bool, with_labels: bool) -> DataLoader:
        n = len(df)
        questions = np.repeat(df["prompt"].astype(str).values, NUM_OPTIONS).tolist()
        options = df[LABELS].astype(str).values.reshape(-1).tolist()  # row-major: A..E per row
        enc = self.tokenizer(
            questions, options, truncation=True, max_length=self.cfg.max_len,
            padding="max_length", return_tensors="pt",
        )
        tensors = [enc["input_ids"].view(n, NUM_OPTIONS, -1),
                   enc["attention_mask"].view(n, NUM_OPTIONS, -1)]
        if with_labels:
            tensors.append(torch.tensor(df[ANSWER_COL].map(LABEL2IDX).values, dtype=torch.long))
        return DataLoader(TensorDataset(*tensors), batch_size=self.cfg.batch_size,
                          shuffle=shuffle, num_workers=self.cfg.num_workers)

    # ---- inference ------------------------------------------------------
    @property
    def _use_amp(self) -> bool:
        return self.cfg.fp16 and self.device.type == "cuda"

    @torch.no_grad()
    def _logits(self, loader: DataLoader) -> torch.Tensor:
        self.model.eval()
        chunks = []
        for batch in tqdm(loader, desc="Predicting", leave=False):
            ids, mask = batch[0].to(self.device), batch[1].to(self.device)
            with torch.autocast(device_type=self.device.type, enabled=self._use_amp):
                chunks.append(self.model(input_ids=ids, attention_mask=mask).logits.float().cpu())
        return torch.cat(chunks)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        logits = self._logits(self._loader(df, shuffle=False, with_labels=False))
        return F.softmax(logits, dim=1).numpy()

    # ---- training -------------------------------------------------------
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None) -> dict:
        cfg = self.cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.model = AutoModelForMultipleChoice.from_pretrained(cfg.model_name).to(self.device)

        train_loader = self._loader(train_df, shuffle=True, with_labels=True)
        val_loader = y_val = None
        if val_df is not None:
            val_loader = self._loader(val_df, shuffle=False, with_labels=True)
            y_val = torch.tensor(val_df[ANSWER_COL].map(LABEL2IDX).values, dtype=torch.long)

        accum = max(cfg.grad_accum_steps, 1)
        steps_per_epoch = math.ceil(len(train_loader) / accum)
        total_steps = steps_per_epoch * cfg.epochs
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(cfg.warmup_ratio * total_steps), total_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=self._use_amp)
        stopper = EarlyStopper(cfg.patience)
        best_state, history = None, []

        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            losses = []
            optimizer.zero_grad(set_to_none=True)
            for step, (ids, mask, y) in enumerate(
                tqdm(train_loader, desc=f"RoBERTa {epoch}", leave=False), start=1
            ):
                with torch.autocast(device_type=self.device.type, enabled=self._use_amp):
                    loss = self.model(
                        input_ids=ids.to(self.device),
                        attention_mask=mask.to(self.device),
                        labels=y.to(self.device),
                    ).loss
                scaler.scale(loss / accum).backward()
                losses.append(loss.item())
                if step % accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            row = {"epoch": epoch, "train_loss": float(np.mean(losses))}
            if val_loader is not None:
                logits = self._logits(val_loader)
                val_loss = F.cross_entropy(logits, y_val).item()
                m = compute_metrics(F.softmax(logits, dim=1).numpy(), y_val.numpy())
                row.update({"val_loss": val_loss, **{f"val_{k}": v for k, v in m.items()}})
                if stopper.update(m["map3"], val_loss, epoch):
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in self.model.state_dict().items()}
            history.append(row)
            if self.tracker:
                self.tracker.log(row)
            logger.info(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in row.items()))
            if stopper.should_stop:
                logger.info("Early stopping at epoch %d (best: %d)", epoch, stopper.best_epoch)
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return {"history": history, "best_epoch": stopper.best_epoch or len(history)}

    # ---- persistence ----------------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        save_json(self.cfg.__dict__, path / _WRAPPER_CFG)

    @classmethod
    def load(cls, path: Path, device: str = "auto") -> RobertaMCQModel:
        path = Path(path)
        cfg = RobertaConfig(**load_json(path / _WRAPPER_CFG))
        model = cls(cfg, device=device)
        model.tokenizer = AutoTokenizer.from_pretrained(path)
        model.model = AutoModelForMultipleChoice.from_pretrained(path).to(model.device)
        return model
