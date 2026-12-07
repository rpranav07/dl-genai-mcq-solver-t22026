import numpy as np
import pytest

from smart_mcq.config import BiLSTMConfig, RobertaConfig, TfidfConfig
from smart_mcq.metrics import compute_metrics
from smart_mcq.models.bilstm import BiLSTMModel, Vocabulary, tokenize
from smart_mcq.models.tfidf_lr import TfidfLRModel, build_pair_texts
from smart_mcq.models.torch_utils import EarlyStopper


def assert_valid_probs(p, n):
    assert p.shape == (n, 5)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-4)
    assert (p >= 0).all()


def test_pair_texts_are_row_major(split):
    train_df, _ = split
    texts = build_pair_texts(train_df.head(2))
    assert len(texts) == 10
    assert str(train_df.loc[0, "C"]).lower() in texts[2]


def test_tfidf_learns_and_roundtrips(split, tmp_path):
    train_df, val_df = split
    model = TfidfLRModel(TfidfConfig())
    model.fit(train_df)
    probs = model.predict_proba(val_df)
    assert_valid_probs(probs, len(val_df))
    assert compute_metrics(probs, val_df["answer"])["accuracy"] > 0.9

    model.save(tmp_path)
    np.testing.assert_allclose(TfidfLRModel.load(tmp_path).predict_proba(val_df), probs)


def test_vocab_unknown_and_padding():
    vocab = Vocabulary.build(["a a b <sep> c", "a b"], min_freq=2, max_size=100)
    assert "c" not in vocab.token2idx  # below min_freq
    ids, length = vocab.encode("a zzz", max_len=4)
    assert length == 2 and ids[1] == vocab.unk_idx and ids[2:] == [vocab.pad_idx] * 2
    assert tokenize("A <sep> B") == ["a", "<sep>", "b"]


def test_empty_text_has_length_one():
    vocab = Vocabulary.build(["a"], 1, 10)
    assert vocab.encode("", 5)[1] == 1  # pack_padded_sequence rejects length 0


def test_bilstm_trains_and_roundtrips(split, tmp_path):
    train_df, val_df = split
    cfg = BiLSTMConfig(epochs=8, embed_dim=24, hidden_dim=24, batch_size=16, min_freq=1,
                       lr=5e-3, max_len=24, patience=None)
    model = BiLSTMModel(cfg, device="cpu")
    info = model.fit(train_df, val_df)
    assert len(info["history"]) == 8
    probs = model.predict_proba(val_df)
    assert_valid_probs(probs, len(val_df))
    assert compute_metrics(probs, val_df["answer"])["accuracy"] > 0.5

    model.save(tmp_path)
    reloaded = BiLSTMModel.load(tmp_path, device="cpu")
    np.testing.assert_allclose(reloaded.predict_proba(val_df), probs, atol=1e-5)


def test_bilstm_loop_breaks_when_stopper_fires(split, monkeypatch):
    train_df, val_df = split
    monkeypatch.setattr(EarlyStopper, "update", lambda self, *a: setattr(
        self, "bad_epochs", self.bad_epochs + 1) or False)
    cfg = BiLSTMConfig(epochs=30, embed_dim=16, hidden_dim=16, min_freq=1, max_len=24, patience=2)
    info = BiLSTMModel(cfg, device="cpu").fit(train_df, val_df)
    assert len(info["history"]) == 2


def test_early_stopper_tie_breaks_on_loss():
    s = EarlyStopper(patience=2)
    assert s.update(1.0, 0.5, 1)
    assert s.update(1.0, 0.2, 2)       # same score, lower loss -> better
    assert not s.update(1.0, 0.9, 3)
    assert not s.should_stop
    assert not s.update(0.9, 0.1, 4) and s.should_stop and s.best_epoch == 2


def test_roberta_trains_and_roundtrips(split, tiny_roberta_dir, tmp_path):
    from smart_mcq.models.roberta import RobertaMCQModel

    train_df, val_df = split
    cfg = RobertaConfig(model_name=tiny_roberta_dir, max_len=32, batch_size=8,
                        grad_accum_steps=2, epochs=2, lr=3e-3, fp16=False)
    model = RobertaMCQModel(cfg, device="cpu")
    info = model.fit(train_df, val_df)
    assert len(info["history"]) == 2
    probs = model.predict_proba(val_df)
    assert_valid_probs(probs, len(val_df))

    model.save(tmp_path / "rb")
    reloaded = RobertaMCQModel.load(tmp_path / "rb", device="cpu")
    np.testing.assert_allclose(reloaded.predict_proba(val_df), probs, atol=1e-4)


def test_unfitted_models_raise(split):
    _, val_df = split
    with pytest.raises(RuntimeError):
        TfidfLRModel(TfidfConfig()).predict_proba(val_df)
    with pytest.raises(RuntimeError):
        BiLSTMModel(BiLSTMConfig(), device="cpu").predict_proba(val_df)
