import pytest

from smart_mcq.config import load_config


def test_defaults_and_yaml_roundtrip():
    cfg = load_config("configs/default.yaml")
    assert cfg.tfidf.ngram_range == (1, 3)
    assert cfg.roberta.model_name == "roberta-base"
    assert cfg.models == ["tfidf", "bilstm", "roberta"]


def test_overrides():
    cfg = load_config(None, ["bilstm.epochs=2", "tracking.enabled=true", "seed=7"])
    assert (cfg.bilstm.epochs, cfg.tracking.enabled, cfg.seed) == (2, True, 7)


def test_unknown_key_fails_loudly():
    with pytest.raises(ValueError, match="Unknown config key"):
        load_config(None, ["bilstm.epohcs=2"])
