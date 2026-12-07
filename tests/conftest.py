"""Synthetic MCQ data with a learnable signal, so tests run in seconds offline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from smart_mcq.constants import LABELS


def make_synthetic(n: int, seed: int = 0, with_answer: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    topics = [f"topic{i}" for i in range(12)]
    rows = []
    for i in range(n):
        t = rng.integers(len(topics))
        ans = rng.integers(5)
        opts = [f"wrong{rng.integers(40)} filler{rng.integers(40)}" for _ in range(5)]
        opts[ans] = f"{topics[t]} correct answer"
        row = {"id": i, "prompt": f"Which statement is about {topics[t]}?"}
        row.update(dict(zip(LABELS, opts, strict=True)))
        if with_answer:
            row["answer"] = LABELS[ans]
        rows.append(row)
    return pd.DataFrame(row for row in rows)


@pytest.fixture(scope="session")
def synthetic_train() -> pd.DataFrame:
    return make_synthetic(240, seed=1)


@pytest.fixture(scope="session")
def synthetic_test() -> pd.DataFrame:
    return make_synthetic(40, seed=2, with_answer=False)


@pytest.fixture(scope="session")
def split(synthetic_train):
    from smart_mcq.data import train_val_split

    return train_val_split(synthetic_train, val_size=0.2, seed=0)


@pytest.fixture(scope="session")
def tiny_roberta_dir(tmp_path_factory, synthetic_train):
    """A ~100k-parameter RoBERTa + word-level tokenizer saved locally (no downloads)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaForMultipleChoice

    texts = synthetic_train["prompt"].tolist()
    for col in LABELS:
        texts += synthetic_train[col].tolist()

    specials = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(texts, trainers.WordLevelTrainer(special_tokens=specials))
    tok.post_processor = processors.RobertaProcessing(
        ("</s>", tok.token_to_id("</s>")), ("<s>", tok.token_to_id("<s>"))
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<s>", eos_token="</s>", sep_token="</s>",
        cls_token="<s>", unk_token="<unk>", pad_token="<pad>", mask_token="<mask>",
    )
    cfg = RobertaConfig(
        vocab_size=tok.get_vocab_size(), hidden_size=32, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=64, max_position_embeddings=70,
        pad_token_id=1, bos_token_id=0, eos_token_id=2,
    )
    out = tmp_path_factory.mktemp("tiny_roberta")
    RobertaForMultipleChoice(cfg).save_pretrained(out)
    fast.save_pretrained(out)
    return str(out)
