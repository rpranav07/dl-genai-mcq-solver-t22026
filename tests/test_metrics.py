import numpy as np
import pytest

from smart_mcq.metrics import compute_metrics, map_at_k, top_k_indices


def probs_for(order):
    """Probabilities that rank the options in the given index order."""
    p = np.zeros(5)
    for rank, idx in enumerate(order):
        p[idx] = 5 - rank
    return p / p.sum()


@pytest.mark.parametrize(
    "order, expected",
    [([0, 1, 2, 3, 4], 1.0), ([1, 0, 2, 3, 4], 0.5), ([2, 3, 0, 1, 4], 1 / 3),
     ([2, 3, 4, 0, 1], 0.0)],
)
def test_map3_matches_competition_examples(order, expected):
    assert map_at_k(["A"], probs_for(order)[None]) == pytest.approx(expected)


def test_map3_averages_over_rows():
    probs = np.stack([probs_for([0, 1, 2, 3, 4]), probs_for([1, 0, 2, 3, 4])])
    assert map_at_k(["A", "A"], probs) == pytest.approx(0.75)


def test_accepts_letters_or_indices():
    probs = np.eye(5)[[0, 3]] * 0.6 + 0.08
    assert compute_metrics(probs, ["A", "D"]) == compute_metrics(probs, [0, 3])


def test_top_k_is_ranked_and_stable_on_ties():
    probs = np.array([[0.2, 0.2, 0.2, 0.2, 0.2]])
    assert top_k_indices(probs, 3).tolist() == [[0, 1, 2]]


def test_perfect_predictions():
    probs = np.eye(5)[[0, 1, 2, 3, 4]]
    m = compute_metrics(probs, [0, 1, 2, 3, 4])
    assert m["accuracy"] == m["map3"] == m["top3_acc"] == 1.0
