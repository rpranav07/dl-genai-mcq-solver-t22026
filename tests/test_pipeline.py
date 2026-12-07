"""End-to-end: CSVs in -> models trained -> ensemble -> submission -> reload & predict."""
import numpy as np
import pandas as pd
import pytest

from smart_mcq.cli import main
from smart_mcq.config import load_config
from smart_mcq.inference import Predictor
from smart_mcq.pipeline import run_all


@pytest.fixture(scope="module")
def workdir(tmp_path_factory, synthetic_train, synthetic_test, tiny_roberta_dir):
    root = tmp_path_factory.mktemp("e2e")
    data = root / "data"
    data.mkdir()
    synthetic_train.to_csv(data / "train.csv", index=False)
    synthetic_test.to_csv(data / "test.csv", index=False)
    pd.DataFrame({"id": synthetic_test["id"], "prediction": "A B C"}).to_csv(
        data / "sample_submission.csv", index=False)

    cfg = load_config(None, [
        f"data.dir={data}", f"artifacts_dir={root / 'artifacts'}", "device=cpu",
        "bilstm.epochs=4", "bilstm.embed_dim=24", "bilstm.hidden_dim=24", "bilstm.min_freq=1",
        "bilstm.max_len=24", "bilstm.lr=0.005",
        f"roberta.model_name={tiny_roberta_dir}", "roberta.max_len=32", "roberta.epochs=1",
        "roberta.fp16=false", "roberta.lr=0.003",
    ])
    results = run_all(cfg)
    return root, cfg, results


def test_artifacts_are_written(workdir):
    root, _, _ = workdir
    art = root / "artifacts"
    for name in ["tfidf", "bilstm", "roberta"]:
        assert (art / "models" / name).is_dir()
        assert (art / "predictions" / f"{name}_val_probs.npy").exists()
        assert (art / "predictions" / f"{name}_test_probs.npy").exists()
        assert (art / "metrics" / f"{name}.json").exists()
    for f in ["ensemble.json", "metrics/comparison.csv", "metrics/comparison.png",
              "submissions/submission.csv"]:
        assert (art / f).exists(), f


def test_submission_format(workdir, synthetic_test):
    root, _, _ = workdir
    sub = pd.read_csv(root / "artifacts/submissions/submission.csv")
    assert list(sub.columns) == ["id", "prediction"]
    assert sub["id"].tolist() == synthetic_test["id"].tolist()
    for pred in sub["prediction"]:
        letters = pred.split(" ")
        assert len(letters) == 3 and len(set(letters)) == 3
        assert set(letters) <= set("ABCDE")


def test_weights_sum_to_one_and_ensemble_not_worse_than_worst_model(workdir):
    _, _, results = workdir
    assert sum(results["weights"].values()) == pytest.approx(1.0)
    worst = min(m["map3"] for m in results["models"].values())
    assert results["ensemble"]["map3"] >= worst


def test_predictor_matches_saved_test_probs(workdir, synthetic_test):
    root, cfg, results = workdir
    predictor = Predictor.from_artifacts(cfg.artifacts_dir, "cpu")
    probs = predictor.predict_proba(synthetic_test)

    from smart_mcq.ensemble import blend
    saved = {n: np.load(root / f"artifacts/predictions/{n}_test_probs.npy")
             for n in results["weights"]}
    np.testing.assert_allclose(probs, blend(saved, results["weights"]), atol=1e-4)


def test_predict_single_question(workdir):
    _, cfg, _ = workdir
    predictor = Predictor.from_artifacts(cfg.artifacts_dir, "cpu")
    out = predictor.predict_question("Which statement is about topic3?",
                                     ["wrong1 filler2", "topic3 correct answer", "x", "y", "z"])
    assert len(out) == 3 and out[0][1] >= out[1][1] >= out[2][1]
    with pytest.raises(ValueError):
        predictor.predict_question("q", ["only", "two"])


def test_cli_predict(workdir, tmp_path):
    root, cfg, _ = workdir
    out = tmp_path / "preds.csv"
    main(["predict", "-i", str(root / "data/test.csv"), "-o", str(out),
          "--set", f"artifacts_dir={cfg.artifacts_dir}", "--set", "device=cpu"])
    assert len(pd.read_csv(out)) == 40
