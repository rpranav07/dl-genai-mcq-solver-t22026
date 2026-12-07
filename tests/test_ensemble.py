import numpy as np
import pytest

from smart_mcq.ensemble import blend, fit_ensemble, simplex_grid
from smart_mcq.metrics import map_at_k


def test_simplex_grid_sums_to_one():
    grid = simplex_grid(3, 0.1)
    assert len(grid) == 66 and all(abs(sum(w) - 1) < 1e-9 for w in grid)


def test_bad_step_rejected():
    with pytest.raises(ValueError):
        simplex_grid(3, 0.3)


def test_blend_normalises():
    p = {"a": np.eye(5)[[0]], "b": np.eye(5)[[1]]}
    out = blend(p, {"a": 2.0, "b": 1.0})
    assert out.sum() == pytest.approx(1.0) and out[0, 0] > out[0, 1]


def test_weighted_ensemble_prefers_the_informative_model():
    rng = np.random.default_rng(0)
    y = rng.integers(5, size=200)
    good = np.eye(5)[y] * 0.7 + 0.06
    noise = rng.dirichlet(np.ones(5), size=200)
    res = fit_ensemble({"good": good, "noise": noise}, y, "weighted", 0.1)
    assert res.weights["good"] > res.weights["noise"]
    assert res.val_metrics["map3"] >= map_at_k(y, blend({"good": good, "noise": noise},
                                                        {"good": .5, "noise": .5}))


def test_simple_strategy_is_uniform():
    y = np.array([0, 1])
    res = fit_ensemble({"a": np.eye(5)[y], "b": np.eye(5)[y]}, y, "simple")
    assert res.weights == {"a": 0.5, "b": 0.5}
